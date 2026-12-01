"""Inferred structure -> QuestionDocument, with answer decisions and checks.

Answer evidence of every kind is collected per question and only then
decided:
  * key_table     -- aligned key blocks (keys.align_blocks)
  * answer_line   -- "Answer: b" inside the question
  * side_mark     -- an isolated letter beside the question; accepted only
                     if the document does this for most questions
  * marked_option -- * / check mark always; a style difference only if the
                     document does it for most questions
Disagreeing evidence is kept and flagged; nothing is invented.

Every question is validated; each problem becomes an anomaly string, and
`extraction_confidence` is derived from them. Anomalies drive
needs_review exactly like the rest of the pipeline (compute_rollup).
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

from question_schemas import (AnswerEvidence, ChapterInfo, ExtractionProvenance, Option,
                              QuestionDocument, QuestionRecord, QuestionType, SourceSpan,
                              Suggestion, UnmatchedAnswerKeyEntry)

from . import EXTRACTOR_VERSION
from .keys import GroupInfo, align_blocks
from .layout import DocLayout
from .markers import LETTERS, normalize_tags, section_tags
from .structure import Inferred, QItem

SEVERE = {
    "no_options", "empty_stem", "repeated_option_sequence_possible_merged_questions",
    "answer_sources_disagree", "answer_not_in_options", "option_contains_numbered_question",
    "stem_contains_option_sequence", "duplicate_option_labels", "duplicate_number_in_chapter",
}


_OCR_CONFUSABLE = {"g": "c", "e": "c", "h": "b", "f": "e"}


def parse_filename(path: Path, input_root: Optional[Path]) -> dict:
    """'Anatomy | 205 | Neck | Galal.pdf' -> subject/module/topic/author.
    Falls back to the folder convention (input/<subject>/<topic>/file)."""
    stem = path.stem
    parts = [p.strip() for p in re.split(r"\s*\|\s*", stem) if p.strip()]
    meta = {"subject": None, "module": None, "topic": None, "author": None}
    if len(parts) >= 2:
        meta["subject"] = parts[0]
        rest = parts[1:]
        mod = next((p for p in rest if re.fullmatch(r"\d{2,4}", p)), None)
        meta["module"] = mod
        rest = [p for p in rest if p != mod]
        if rest:
            meta["author"] = rest[-1]
        if len(rest) >= 2:
            meta["topic"] = rest[0]
    if input_root is not None:
        try:
            rel = path.resolve().relative_to(input_root.resolve()).parts[:-1]
        except ValueError:
            rel = ()
        if rel and not meta["subject"]:
            meta["subject"] = rel[0]
        if len(rel) >= 2 and not meta["topic"]:
            meta["topic"] = rel[1]
    return meta


def _abbr(s: Optional[str], n: int, default: str) -> str:
    if not s:
        return default
    letters = re.sub(r"[^A-Za-z]", "", s).upper()
    return letters[:n] if len(letters) >= n else (letters or default).ljust(n, "X")


def _decide_doc_conventions(groups) -> dict:
    qs = [q for g in groups for q in g.questions]
    n = max(1, len(qs))
    one_side = sum(1 for q in qs if len({m[0] for m in q.side_marks}) == 1)
    one_marked_style = sum(1 for q in qs if sum(1 for o in q.options if o.marked) == 1)
    return {
        "side_marks": len(qs) >= 5 and one_side / n >= 0.5,
        "style_marks": len(qs) >= 5 and one_marked_style / n >= 0.5,
    }


def build_document(doc: DocLayout, inf: Inferred, document_id: str, path: Path,
                   input_root: Optional[Path], file_hash: str) -> QuestionDocument:
    meta = parse_filename(path, input_root)
    subj, mod = _abbr(meta["subject"], 2, "XX"), _abbr(meta["topic"], 3, "GEN")
    conv = _decide_doc_conventions(inf.groups)

    # ---- key blocks -> chapters
    ginfo = []
    for g in inf.groups:
        rows = [r.index for q in g.questions for r in q.rows]
        ginfo.append(GroupInfo(g.index, {q.number for q in g.questions}, g.title,
                               min(rows) if rows else 0, max(rows) if rows else 0))
    assign = align_blocks(inf.key_blocks, ginfo)
    evidence: dict[int, list[AnswerEvidence]] = defaultdict(list)  # id(QItem) -> evidence
    unreadable: dict[int, list[str]] = defaultdict(list)
    unmatched: list[UnmatchedAnswerKeyEntry] = []
    doc_anoms: list[str] = []
    block_titles_by_group: dict[int, list[str]] = defaultdict(list)
    by_group_num: dict[tuple[int, int], list[QItem]] = defaultdict(list)
    for g in inf.groups:
        for q in g.questions:
            by_group_num[(g.index, q.number)].append(q)
    for bi, b in enumerate(inf.key_blocks):
        gi = assign.get(bi)
        label = b.title or f"key@p{b.first_row.page}"
        if gi is None:
            doc_anoms.append(f"key_block_not_aligned:{label}")
        else:
            block_titles_by_group[gi].append(label)
        for e in b.entries:
            targets = by_group_num.get((gi, e.number), []) if gi is not None else []
            if len(targets) != 1:
                hint = []
                prev_gi = assign.get(bi - 1)
                if gi is None and prev_gi is not None and inf.key_blocks[bi - 1].numbers:
                    nxt = max(inf.key_blocks[bi - 1].numbers) + 1
                    if by_group_num.get((prev_gi, nxt)):
                        hint = [Suggestion(kind="answer_key_position",
                                           message=f"by its position this entry probably belongs to question {nxt} "
                                                   f"of chapter {prev_gi + 1} (printed as {e.number})")]
                unmatched.append(UnmatchedAnswerKeyEntry(
                    raw_token=str(e.number), raw_value=",".join(e.letters) or "?",
                    section_type=QuestionType.MCQ, page=e.row.page,
                    suggestions=[Suggestion(kind="key_alignment",
                                            message=(f"block '{label}' aligned to chapter {gi + 1}"
                                                     if gi is not None else f"block '{label}' not aligned")
                                            + ("" if targets else f"; no question {e.number} there")
                                            + (f"; {len(targets)} questions numbered {e.number}" if len(targets) > 1 else ""))] + hint))
                continue
            q = targets[0]
            if not e.letters:
                unreadable[id(q)].append(e.row.ref)
                continue
            conf = e.conf
            evidence[id(q)].append(AnswerEvidence(kind="key_table", value=",".join(e.letters),
                                                  ref=e.row.ref, block_title=b.title,
                                                  ocr_confidence=conf if conf < 1.0 else None))
            if e.explanation:
                q.explanation_parts.append(e.explanation)

    any_key = bool(inf.key_blocks)
    any_lines = any(q.answer_lines for g in inf.groups for q in g.questions)
    opt_counts = Counter(len(q.options) for g in inf.groups for q in g.questions if q.options)
    mode_opts = opt_counts.most_common(1)[0][0] if opt_counts else 0

    records: list[QuestionRecord] = []
    chapters: list[ChapterInfo] = []
    seen_codes: Counter = Counter()
    for g in inf.groups:
        nums = Counter(q.number for q in g.questions)
        chapters.append(ChapterInfo(
            index=g.index + 1, title=g.title, heading_path=g.heading_path,
            question_count=len(g.questions),
            first_page=g.questions[0].pages[0] if g.questions and g.questions[0].pages else None,
            key_blocks=block_titles_by_group.get(g.index, []),
        ))
        group_has_key = g.index in block_titles_by_group
        prev_num = None
        for q in g.questions:
            anoms = list(q.anomalies)
            ev = list(evidence.get(id(q), []))
            for letters, p in q.answer_lines:
                ev.append(AnswerEvidence(kind="answer_line", value=",".join(letters), ref=p.row.ref))
            side = {m[0] for m in q.side_marks}
            if side:
                if conv["side_marks"] and len(side) == 1:
                    p = q.side_marks[0][1]
                    ev.append(AnswerEvidence(kind="side_mark", value=next(iter(side)), ref=p.row.ref,
                                             ocr_confidence=p.seg.conf if p.seg.src == "ocr" else None))
                else:
                    anoms.append("isolated_letters_unexplained:" + ",".join(sorted(side)))
            marked = [o for o in q.options if o.marked]
            text_marked = [o for o in marked if o.text_mark]
            if len(text_marked) == 1:
                ev.append(AnswerEvidence(kind="marked_option", value=text_marked[0].label, ref=text_marked[0].first.row.ref))
            elif conv["style_marks"] and len(marked) == 1:
                ev.append(AnswerEvidence(kind="marked_option", value=marked[0].label, ref=marked[0].first.row.ref))

            suggestions: list[Suggestion] = []
            # ---- answer decision
            source_answer = None
            values = []
            for e in ev:
                if e.value not in values:
                    values.append(e.value)
            if values:
                source_answer = values[0]  # evidence is ordered by explicitness
                if len(values) > 1:
                    anoms.append("answer_sources_disagree:" + "|".join(f"{e.kind}={e.value}" for e in ev))
                if "," in source_answer:
                    anoms.append("multiple_answers_in_source")
                labels = {o.label for o in q.options}
                bad = [x for x in source_answer.split(",") if labels and x not in labels]
                if bad:
                    anoms.append(f"answer_not_in_options:{','.join(bad)}")
                    ocr_read = any(doc.page(int(e.ref.split(":")[0][1:])).mode == "ocr" for e in ev if e.ref)
                    for x in bad:
                        alt = _OCR_CONFUSABLE.get(x)
                        if ocr_read and alt and alt in labels:
                            suggestions.append(Suggestion(
                                kind="answer_ocr_confusion",
                                message=f"key letter '{x}' was read by OCR and is not an option; "
                                        f"'{x.upper()}' and '{alt.upper()}' are easily confused -- check the source"))
                low = [e for e in ev if e.ocr_confidence is not None and e.ocr_confidence < 0.7]
                if low:
                    anoms.append("answer_read_with_low_ocr_confidence")
            elif unreadable.get(id(q)):
                anoms.append("answer_key_cell_unreadable")
            elif group_has_key:
                anoms.append("answer_missing_in_key")
            elif any_key or any_lines or conv["side_marks"]:
                anoms.append("no_answer_key_for_chapter")

            # ---- structure checks
            stem = q.stem
            if not stem:
                anoms.append("empty_stem")
            if not q.options:
                anoms.append("no_options")
            else:
                labels = [o.label for o in q.options]
                idx = [LETTERS.lower().index(l) for l in labels]
                if idx != list(range(idx[0], idx[0] + len(idx))) or idx[0] != 0:
                    anoms.append("option_labels_not_contiguous:" + ",".join(labels))
                    if idx == list(range(idx[0], idx[0] + len(idx))):
                        # e.g. e) f) g) h): a list numbering that continued from
                        # the previous question -- suggest, never relabel
                        shifted = {o.label: LETTERS.lower()[i] for i, o in enumerate(q.options)}
                        msg = "labels look shifted: " + ", ".join(f"{a}->{b}" for a, b in shifted.items())
                        if source_answer and source_answer in shifted.values():
                            inv = {b: a for a, b in shifted.items()}
                            txt = next(o.text for o in q.options if o.label == inv[source_answer])
                            msg += f"; with that reading the key answer '{source_answer}' is '{txt}'"
                        suggestions.append(Suggestion(kind="option_labels_shifted", message=msg))
                # 3-6 contiguous options are all normal; a lost option shows up
                # as a label gap or as an answer outside the options instead
                if len(q.options) <= 2 or len(q.options) >= 8:
                    anoms.append(f"option_count:{len(q.options)}(usual {mode_opts})")
                for o in q.options:
                    if not o.text.strip():
                        anoms.append(f"empty_option:{o.label}")
                    if re.search(r"(?:^|\s)\d{1,3}\s*[-.)]\s+[A-Z][a-z]+\s+\w+", o.text) and len(o.text) > 60:
                        anoms.append(f"option_contains_numbered_question:{o.label}")
            if re.search(r"(?:^|\s)\(?[a-dA-D][\)\.]\s+\S+.*\s\(?[b-eB-E][\)\.]\s+\S+", stem) and q.options:
                anoms.append("stem_contains_option_sequence")
            if nums[q.number] > 1:
                anoms.append("duplicate_number_in_chapter")
            if prev_num is not None and q.number - prev_num > 1:
                anoms.append(f"numbering_gap:{prev_num + 1}-{q.number - 1}_missing")
            prev_num = q.number
            if q.trailing:
                anoms.append("unclassified_text_in_question")
            low_ocr = [s.conf for r in q.rows for s in r.segs if s.src == "ocr" and s.conf < 0.8]
            if low_ocr:
                anoms.append("low_ocr_confidence_text")

            # ---- tags / code
            raw_tags = list(q.tags_raw)
            tags = normalize_tags(raw_tags)
            for h in [g.title, q.section_heading]:
                for t in section_tags(h):
                    if t not in tags:
                        tags.append(t)
            code = f"{subj}-{mod}-{g.index + 1:02d}-{q.number:02d}"
            seen_codes[code] += 1
            if seen_codes[code] > 1:
                code = f"{code}-{seen_codes[code]}"

            sev = sum(1 for a in anoms if a.split(":")[0] in SEVERE)
            conf = max(0.0, 1.0 - 0.45 * sev - 0.15 * (len(anoms) - sev))
            rows = q.rows
            records.append(QuestionRecord(
                question_id=f"{document_id}-{code}",
                document_id=document_id,
                section_type=QuestionType.MCQ,
                question_number=str(q.number),
                group_label=g.title,
                question_text=stem,
                options=[Option(label=o.label, text=o.text, label_source=o.label_source) for o in q.options],
                source_answer=source_answer,
                source_spans=[SourceSpan(pages=q.pages)],
                extraction=ExtractionProvenance(
                    method=EXTRACTOR_VERSION,
                    first_line_ref=rows[0].ref if rows else None,
                    last_line_ref=rows[-1].ref if rows else None,
                    answer_ref=ev[0].ref if ev else None,
                ),
                anomalies=sorted(set(anoms), key=anoms.index),
                suggestions=suggestions,
                code=code,
                chapter_index=g.index + 1,
                chapter_title=g.title,
                section_heading=q.section_heading,
                source_tags=tags,
                source_tags_raw=raw_tags,
                source_code=q.source_code,
                explanation=(" ".join(q.explanation_parts).strip() or None),
                answer_evidence=ev,
                unclassified_text=(" ".join(p.text for p in q.trailing).strip() or None),
                extraction_confidence=round(conf, 2),
            ))

    if unmatched:
        doc_anoms.append(f"unmatched_answer_key_entries:{len(unmatched)}")
    for c in chapters:
        if not c.title:
            doc_anoms.append(f"chapter_{c.index}_title_not_found")
    for pl in doc.pages:
        if "ocr_unavailable" in pl.notes:
            doc_anoms.append(f"page_{pl.number}_ocr_unavailable")
    loose = [r for r in inf.unassigned_rows if r.index >= 0 and len(r.text.split()) >= 4]
    after_start = [r for r in loose if records and r.page >= (records[0].source_spans[0].pages[0])]
    if after_start:
        doc_anoms.append(f"text_outside_questions:{len(after_start)}_rows")

    report = {
        "pages": len(doc.pages),
        "ocr_engine": doc.ocr_engine,
        "pages_ocr_full": [p.number for p in doc.pages if p.mode == "ocr"],
        "question_number_style": inf.question_style,
        "option_label_style": inf.option_style,
        "answer_conventions": conv,
        "key_blocks": [{"title": b.title, "page": b.first_row.page, "entries": len(b.entries),
                        "aligned_chapter": (assign[i] + 1) if i in assign else None}
                       for i, b in enumerate(inf.key_blocks)],
        "rows_outside_questions_sample": [f"p{r.page}: {r.text[:90]}" for r in after_start[:15]],
        "stats": inf.stats,
        "warnings": doc.warnings,
    }
    qd = QuestionDocument(
        document_id=document_id,
        original_filename=path.name,
        subject=meta["subject"], topic=meta["topic"], subtopic=None,
        module=meta["module"], author=meta["author"], file_hash=file_hash,
        extractor_version=EXTRACTOR_VERSION,
        questions=records,
        unmatched_answer_key_entries=unmatched,
        document_anomalies=doc_anoms,
        chapters=chapters,
        extraction_report=report,
    )
    qd.compute_rollup()
    return qd
