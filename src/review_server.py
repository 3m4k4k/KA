"""
Human-review stage -- Layer 4.

Serves a small local web page for reviewing the `needs_review` bucket
computed by ai_parser.py's routing rule, with the original scanned
page image shown next to the parsed question -- important because a
real chunk of needs_review entries here are vision-transcription
issues on the scanned document, where "does this parsed text actually
match the page" is a question a human can only answer by looking at
the page.

This stage is deliberately NOT another parsing/AI pass. It doesn't
re-derive question_text/options/matching_pairs/source_answer -- those
stay exactly as segmentation produced them, permanently, for audit.
What it writes are two independent kinds of human decision, tracked
with their own timestamp each (a reviewer might resolve one without
having an opinion on the other yet):

    verified_answer / verified_at / verification_note
        "is the answer correct" -- verified_answer is already reserved
        on QuestionRecord from Layer 3 onward, always null until now.

    duplicate_of_question_id / verified_question_text /
    verified_options / verified_matching_pairs / structural_reviewed_at
        "is the record itself well-formed" -- structural corrections,
        added for the case where a question's *text or options* are
        broken (duplicated, garbled, mis-merged), not its answer.
        duplicate_of_question_id points at another question_id
        (possibly in a different document) that this one is a repeat
        of; the "how many times has this been duplicated" count is
        never stored -- it's computed fresh from these pointers every
        time the queue is built (see ReviewStore._duplicate_components),
        so it can't drift when a third copy turns up later.
        verified_question_text/verified_options/verified_matching_pairs
        hold a reviewer's correction ALONGSIDE the untouched original
        -- same non-destructive discipline as verified_answer next to
        source_answer.

Nothing else on the record is touched. Writes go to the SAME canonical
per-document QuestionDocument JSON files that ai_parser.py writes to
(--reviewed-dir, matching ai_parser.py's --output) -- never to the
ephemeral _needs_review.json bucket view, which is just a computed
snapshot and gets regenerated from scratch by ai_parser.py on its next
run anyway.

Routing logic (which questions are "in the queue") is imported
directly from ai_parser.route() rather than re-implemented here, so
there is exactly one place in the whole pipeline that decides
auto_import vs needs_review.

Idempotent like every other stage: a question with verified_at already
set is left out of the queue on a normal run (skip already-verified,
matching the pattern in ollama_vision_fill.py / ai_parser.py) unless
--force is passed, which re-shows every needs_review question
regardless of prior verification -- useful for a second review pass,
not a routine re-run.

Image lookup: QuestionRecord doesn't carry rendered_image_path itself
(that lives on SourceDocument/PageExtraction, from the ingestion
layer) -- source_spans gives page numbers, and this stage cross-
references --source-dir/<document_id>.json (main.py's output) to find
each page's rendered_image_path, if any. extract_questions.py only
saves renders for pages holding a question with an extraction anomaly,
so any other page (e.g. a clean text-layer page whose question is in
the queue because of an AI concern or answer-check disagreement) is
rendered on demand from the original PDF and cached under
--source-dir/_renders, the same place and naming extraction uses.

Why a bespoke http.server instead of a framework: this is a single-
user local tool run by one person reviewing their own files, not a
deployed service -- no auth, no concurrency concerns beyond "don't
corrupt a JSON file if two writes race", which a simple lock handles.
Keeping it stdlib-only means no new dependency for something this
small.

Usage:
    python review_server.py --reviewed-dir ../reviewed --source-dir ../output
    # then open http://localhost:8765 in a browser

Flags:
    --port           default 8765
    --threshold      must match the threshold ai_parser.py was run
                      with, so the queue reflects the same
                      auto_import/needs_review split (default 0.75,
                      same default as ai_parser.py)
    --force          include already-verified questions in the queue too
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

sys.path.insert(0, str(Path(__file__).resolve().parent))

from question_schemas import (  # noqa: E402
    MatchingPair,
    Option,
    QuestionDocument,
    QuestionRecord,
)
from schemas import SourceDocument  # noqa: E402
from ai_parser import route  # noqa: E402  -- single source of truth for routing

# Same DPI extract_questions.py uses for its renders.
RENDER_DPI = 110


# -- review categories -------------------------------------------------
#
# Every queued question gets ONE primary category (the most serious
# reason it's here) plus the full list of categories that apply. The
# queue is ordered by file, then by primary category in the order
# below, so the reviewer works through the worst problems in each file
# first. This is display/ordering only -- routing (in or out of the
# queue) is still decided solely by ai_parser.route().

REVIEW_CATEGORIES: list[tuple[str, str]] = [
    ("wrong_key", "Answer key looks wrong"),
    ("garbled", "Garbled / unreadable text"),
    ("answer_issue", "Answer missing or not in options"),
    ("structure", "Options / numbering broken"),
    ("checker", "Answer checker raised concerns"),
    ("low_confidence", "Low AI confidence"),
    ("other", "Other"),
]
_CATEGORY_RANK = {key: i for i, (key, _) in enumerate(REVIEW_CATEGORIES)}
_CATEGORY_LABEL = dict(REVIEW_CATEGORIES)

# Known anomaly names from qextract/build.py; anything not listed falls
# back to keyword matching in _anomaly_category().
_ANOMALY_CATEGORY = {
    "low_ocr_confidence_text": "garbled",
    "unclassified_text_in_question": "garbled",
    "isolated_letters_unexplained": "garbled",
    "unused_numbered_line_inside": "garbled",
    "answer_not_in_options": "answer_issue",
    "answer_missing_in_key": "answer_issue",
    "answer_key_cell_unreadable": "answer_issue",
    "answer_read_with_low_ocr_confidence": "answer_issue",
    "no_answer_key_for_chapter": "answer_issue",
    "multiple_answers_in_source": "answer_issue",
    "option_labels_not_contiguous": "structure",
    "option_label_irregular": "structure",
    "option_style_differs_from_document": "structure",
    "duplicate_option_labels": "structure",
    "repeated_option_sequence_possible_merged_questions": "structure",
    "question_number_not_found_inferred_from_sequence": "structure",
}

_GARBLED_WORDS = ("garbl", "unreadable", "illegible", "truncat", "cut_off", "cut off",
                  "duplicated_question_text", "ocr", "corrupt", "noise")
_ANSWER_WORDS = ("answer", "no_matching_option", "key")
_STRUCTURE_WORDS = ("option", "label", "duplicate", "number", "merged", "pair")


def _anomaly_category(anomaly: str) -> str:
    name = anomaly.split(":", 1)[0].strip()
    if name in _ANOMALY_CATEGORY:
        return _ANOMALY_CATEGORY[name]
    low = name.lower()
    if any(w in low for w in _ANSWER_WORDS):
        return "answer_issue"
    if any(w in low for w in _GARBLED_WORDS):
        return "garbled"
    return "structure"


def _concern_category(concern: str) -> str:
    """ai_concerns are free text from the model, so keyword-match them."""
    low = concern.lower()
    if "incorrect" in low or "wrong answer" in low or "answer_is_wrong" in low:
        return "wrong_key"
    if any(w in low for w in _GARBLED_WORDS):
        return "garbled"
    if any(w in low for w in _ANSWER_WORDS):
        return "answer_issue"
    if any(w in low for w in _STRUCTURE_WORDS):
        return "structure"
    return "other"


def review_categories(q: QuestionRecord, threshold: float) -> list[str]:
    """All categories that apply to q, most serious first."""
    found: set[str] = set()
    if q.check_agrees is False:
        found.add("wrong_key")
    for a in q.anomalies:
        if a.startswith("duplicate_question_merged"):
            continue  # informational only, see ai_parser._INFORMATIONAL_ANOMALY_PREFIXES
        found.add(_anomaly_category(a))
    for c in q.ai_concerns or []:
        found.add(_concern_category(c))
    if q.check_concerns:
        found.add("checker")
    if q.ai_confidence is None or q.ai_confidence < threshold:
        found.add("low_confidence")
    if not found:
        found.add("other")
    return sorted(found, key=_CATEGORY_RANK.__getitem__)


def _options_key(opts: list[Option] | None) -> tuple | None:
    if opts is None:
        return None
    return tuple((o.label, o.text) for o in opts)


def _matching_pairs_key(pairs: list[MatchingPair] | None) -> tuple | None:
    if pairs is None:
        return None
    return tuple(
        (p.left_label, p.left_text, p.right_label, p.right_text) for p in pairs
    )

_REF_PAGE_RE = re.compile(r"^p(\d+):")


def _ref_page(ref: str | None) -> int | None:
    """Page number from a qextract row ref like "p36:r812"."""
    if not ref:
        return None
    m = _REF_PAGE_RE.match(ref)
    return int(m.group(1)) if m else None


def _answer_key_info(q: QuestionRecord) -> tuple[list[int], list[dict]]:
    """Where this question's answer was read from, so the review page can
    show the answer-key page next to the question's own page(s).

    Returns (pages, evidence): every page referenced by
    extraction.answer_ref or answer_evidence[*].ref (in first-seen order,
    including pages the question itself sits on -- the frontend decides
    what to show), plus a compact list of the evidence entries.
    """
    pages: list[int] = []

    def add(pg: int | None) -> None:
        if pg is not None and pg not in pages:
            pages.append(pg)

    if q.extraction is not None:
        add(_ref_page(q.extraction.answer_ref))
    evidence = []
    for ev in q.answer_evidence:
        pg = _ref_page(ev.ref)
        add(pg)
        evidence.append(
            {
                "kind": ev.kind,
                "value": ev.value,
                "page": pg,
                "block_title": ev.block_title,
            }
        )
    return pages, evidence


STATIC_DIR = Path(__file__).resolve().parent / "review_static"


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class ReviewStore:
    """In-memory index over the reviewed QuestionDocuments and their
    source SourceDocuments, with disk as the durable copy. Loaded once
    at startup; every verification write updates memory AND rewrites
    the owning document's JSON file immediately, so a crash never loses
    more than the single in-flight write, and there is never a moment
    where memory and disk disagree except mid-write (guarded by
    `_lock`).
    """

    def __init__(self, reviewed_dir: Path, source_dir: Path, threshold: float, force: bool):
        self.reviewed_dir = reviewed_dir
        self.source_dir = source_dir
        self.threshold = threshold
        self.force = force
        self._lock = threading.Lock()
        self._render_lock = threading.Lock()

        self._doc_paths: dict[str, Path] = {}
        self._docs: dict[str, QuestionDocument] = {}
        self._source_docs: dict[str, SourceDocument] = {}
        # Flat index over EVERY question in EVERY loaded document,
        # regardless of routing/verification status -- duplicate
        # marking is cross-document and a duplicate target may well be
        # a question that's already auto_import or already verified,
        # not just something currently sitting in the needs_review
        # queue. Built once at load time; safe to hold onto because
        # QuestionRecord objects are mutated in place (question_id
        # never changes), so this index never goes stale.
        self._question_index: dict[str, tuple[str, QuestionRecord]] = {}

        self._load()

    def _load(self) -> None:
        doc_paths = sorted(self.reviewed_dir.glob("DOC-*.json"))
        if not doc_paths:
            print(
                f"[warning] no QuestionDocument files found in {self.reviewed_dir} "
                "-- run ai_parser.py first."
            )
        for p in doc_paths:
            doc = QuestionDocument(**json.loads(p.read_text()))
            self._doc_paths[doc.document_id] = p
            self._docs[doc.document_id] = doc

        for p in sorted(self.source_dir.glob("DOC-*.json")):
            src = SourceDocument(**json.loads(p.read_text()))
            self._source_docs[src.document_id] = src

        for document_id, doc in self._docs.items():
            for q in doc.questions:
                self._question_index[q.question_id] = (document_id, q)

    # -- duplicates ----------------------------------------------------

    def _duplicate_components(self) -> dict[str, set[str]]:
        """Cross-document duplicate groups, computed fresh every call --
        same "never store a derived value" discipline as ai_parser.route().
        A manually-maintained count/group would drift the moment a third
        copy of a question turns up; recomputing from the raw
        duplicate_of_question_id pointers means it never can.

        Uses union-find over ALL questions in the corpus (not just the
        current queue) so a duplicate group is correct even if some
        members have already been verified or auto-imported. Returns,
        for every question that's part of a >1-member group, the full
        set of member question_ids (including itself). Questions with
        no duplicate relationship at all are simply absent from the
        returned dict.
        """
        parent: dict[str, str] = {qid: qid for qid in self._question_index}

        def find(x: str) -> str:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a: str, b: str) -> None:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

        for qid, (_, q) in self._question_index.items():
            target = q.duplicate_of_question_id
            if target and target in parent:
                union(qid, target)

        groups: dict[str, set[str]] = {}
        for qid in parent:
            groups.setdefault(find(qid), set()).add(qid)

        by_member: dict[str, set[str]] = {}
        for members in groups.values():
            if len(members) > 1:
                for m in members:
                    by_member[m] = members
        return by_member

    # -- identical questions with a key ---------------------------------

    @staticmethod
    def _content_key(q: QuestionRecord) -> tuple | None:
        """Normalized (stem, options) of the question as it currently
        stands (reviewer overrides win), or None if too thin to compare."""
        text = q.verified_question_text or q.question_text or ""
        opts = q.verified_options if q.verified_options is not None else q.options

        def norm(t: str) -> str:
            return re.sub(r"[^a-z0-9]+", " ", t.lower()).strip()

        stem = norm(text)
        if len(stem) < 12:
            return None
        return (stem, tuple(norm(o.text) for o in opts))

    def _identical_index(self) -> dict[tuple, list[str]]:
        """content key -> question_ids, over the whole corpus. Computed fresh
        on every request, like the duplicate groups."""
        index: dict[tuple, list[str]] = {}
        for qid, (_, q) in self._question_index.items():
            k = self._content_key(q)
            if k is not None:
                index.setdefault(k, []).append(qid)
        return index

    def _identical_answered(self, q: QuestionRecord, index: dict[tuple, list[str]]) -> list[dict]:
        """Other questions with exactly the same stem + options that DO
        have an answer (e.g. a chapter reprinted later in the file without
        its key). Shown to the reviewer as a hint only -- never copied
        into this record's source_answer."""
        k = self._content_key(q)
        if k is None:
            return []
        out = []
        for other_id in index.get(k, []):
            if other_id == q.question_id:
                continue
            doc_id, other = self._question_index[other_id]
            answer = other.verified_answer or other.source_answer
            if not answer:
                continue
            out.append(
                {
                    "question_id": other_id,
                    "document_id": doc_id,
                    "original_filename": self._docs[doc_id].original_filename,
                    "chapter_title": other.chapter_title or other.group_label,
                    "question_number": other.question_number,
                    "answer": answer,
                    "answer_from": "verified" if other.verified_answer else "source key",
                }
            )
        return out

    # -- queue -----------------------------------------------------

    def _in_queue(self, q: QuestionRecord) -> bool:
        if route(q, self.threshold) != "needs_review":
            return False
        if q.verified_at is not None and not self.force:
            return False
        return True

    def build_queue(self) -> list[dict]:
        items: list[dict] = []
        with self._lock:
            ident = self._identical_index()
            for document_id, doc in self._docs.items():
                for q in doc.questions:
                    if not self._in_queue(q):
                        continue
                    items.append(self._to_queue_item(doc, q, ident))
        # Grouped by file, then most serious problem first (see
        # REVIEW_CATEGORIES), then question order within the file.
        def sort_key(item):
            num = item["question_number"]
            num_key = int(num) if num.isdigit() else float("inf")
            return (
                (item["original_filename"] or item["document_id"]).lower(),
                item["document_id"],
                item["review_category_rank"],
                item["section_type"],
                item["group_label"] or "",
                num_key,
            )

        items.sort(key=sort_key)
        return items

    def _to_queue_item(
        self, doc: QuestionDocument, q: QuestionRecord, ident: dict[tuple, list[str]] | None = None
    ) -> dict:
        if ident is None:
            ident = self._identical_index()
        pages = sorted({p for span in q.source_spans for p in span.pages})
        image_urls = [
            f"/api/image?doc={doc.document_id}&page={pg}" for pg in pages
        ]

        dup_components = self._duplicate_components()
        dup_members = dup_components.get(q.question_id)
        duplicate_group = []
        if dup_members:
            for member_id in sorted(dup_members):
                if member_id == q.question_id:
                    continue
                entry = self._question_index.get(member_id)
                if entry is None:
                    continue
                member_doc_id, member_q = entry
                duplicate_group.append(
                    {
                        "question_id": member_id,
                        "document_id": member_doc_id,
                        "question_number": member_q.question_number,
                        "section_type": member_q.section_type.value,
                    }
                )
        # "how many times has this question been duplicated" -- total
        # copies in the group including this one, so a lone question
        # with no duplicates at all reads as 0, not 1.
        duplicate_count = len(dup_members) if dup_members else 0

        categories = review_categories(q, self.threshold)
        primary = categories[0]

        answer_pages, answer_evidence = _answer_key_info(q)

        return {
            "question_id": q.question_id,
            "document_id": doc.document_id,
            "review_category": primary,
            "review_category_label": _CATEGORY_LABEL[primary],
            "review_category_rank": _CATEGORY_RANK[primary],
            "review_categories": [
                {"key": k, "label": _CATEGORY_LABEL[k]} for k in categories
            ],
            "original_filename": doc.original_filename,
            "subject": doc.subject,
            "topic": doc.topic,
            "section_type": q.section_type.value,
            "question_number": q.question_number,
            "group_label": q.group_label,
            "question_text": q.question_text,
            "options": [o.model_dump() for o in q.options],
            "matching_pairs": [m.model_dump() for m in q.matching_pairs],
            "source_answer": q.source_answer,
            "verified_answer": q.verified_answer,
            "verified_at": q.verified_at,
            "verification_note": q.verification_note,
            "anomalies": q.anomalies,
            "ai_confidence": q.ai_confidence,
            "ai_concerns": q.ai_concerns,
            "ai_notes": q.ai_notes,
            "check_given_answer": q.check_given_answer,
            "check_agrees": q.check_agrees,
            "check_suggested_answer": q.check_suggested_answer,
            "check_explanation": q.check_explanation,
            "check_why_others_wrong": q.check_why_others_wrong,
            "check_concerns": q.check_concerns,
            "check_model_used": q.check_model_used,
            "check_status": q.check_status,
            "check_votes": q.check_votes,
            "pages": pages,
            "image_urls": image_urls,
            # where source_answer was read from (answer-key page(s)); may
            # overlap `pages` when the key sits on the question's own page
            "answer_pages": answer_pages,
            "answer_image_urls": [
                f"/api/image?doc={doc.document_id}&page={pg}" for pg in answer_pages
            ],
            "answer_evidence": answer_evidence,
            "identical_answered": self._identical_answered(q, ident),
            # -- structural review (Layer 4 addition) --
            "duplicate_of_question_id": q.duplicate_of_question_id,
            "duplicate_group": duplicate_group,
            "duplicate_count": duplicate_count,
            "verified_question_text": q.verified_question_text,
            "verified_options": (
                [o.model_dump() for o in q.verified_options]
                if q.verified_options is not None
                else None
            ),
            "verified_matching_pairs": (
                [m.model_dump() for m in q.verified_matching_pairs]
                if q.verified_matching_pairs is not None
                else None
            ),
            "structural_reviewed_at": q.structural_reviewed_at,
        }

    # -- images ------------------------------------------------------

    def find_image_path(self, document_id: str, page: int) -> Path | None:
        src = self._source_docs.get(document_id)
        if src is None:
            return None
        render_dir = self.source_dir / "_renders"
        for p in src.pages:
            if p.page != page:
                continue
            if p.rendered_image_path:
                stored = Path(p.rendered_image_path)
                if stored.exists():
                    return stored
                # Portability fallback: the path was recorded on whatever
                # machine ran ingestion. If this tool is running somewhere
                # else (or the project folder moved), try the same
                # basename under this machine's --source-dir/_renders.
                fallback = render_dir / stored.name
                if fallback.exists():
                    return fallback
            # No render saved at extraction time (extract_questions.py only
            # renders pages holding a question with an extraction anomaly,
            # but questions also reach the queue via AI concerns or
            # answer-check disagreements). Render the page from the
            # original PDF now and cache it under --source-dir/_renders.
            return self._render_on_demand(src, page, render_dir)
        return None

    def _resolve_original(self, src: SourceDocument) -> Path | None:
        """original_path is recorded relative to wherever extraction ran
        (usually src/, e.g. "../input/<name>.pdf"), so try a few anchors."""
        candidates = []
        if src.original_path:
            raw = Path(src.original_path)
            candidates.append(raw)
            if not raw.is_absolute():
                candidates.append(Path(__file__).resolve().parent / raw)
                candidates.append(self.source_dir / raw)
        candidates.append(self.source_dir.parent / "input" / src.original_filename)
        for c in candidates:
            try:
                if c.is_file():
                    return c.resolve()
            except OSError:
                continue
        # Last resort: the file may sit in a subject/topic subfolder.
        input_dir = self.source_dir.parent / "input"
        if input_dir.is_dir():
            for hit in input_dir.rglob(src.original_filename):
                if hit.is_file():
                    return hit.resolve()
        return None

    def _render_on_demand(self, src: SourceDocument, page: int, render_dir: Path) -> Path | None:
        target = render_dir / f"{src.document_id}_p{page:04d}.png"
        if target.exists():
            return target
        if src.file_type.value != "pdf":
            return None
        pdf_path = self._resolve_original(src)
        if pdf_path is None:
            print(f"[image] {src.document_id} p{page}: original file not found "
                  f"({src.original_path!r})")
            return None
        try:
            import pymupdf
        except ImportError:
            print("[image] pymupdf not installed; can't render pages on demand")
            return None
        with self._render_lock:
            if target.exists():  # another request rendered it meanwhile
                return target
            try:
                render_dir.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix(".tmp.png")
                with pymupdf.open(pdf_path) as pdf:
                    if not 1 <= page <= pdf.page_count:
                        return None
                    pdf[page - 1].get_pixmap(dpi=RENDER_DPI).save(str(tmp))
                tmp.replace(target)
            except Exception as exc:  # noqa: BLE001 -- report, don't crash the server
                print(f"[image] {src.document_id} p{page}: render failed: {exc}")
                return None
        return target

    # -- writes --------------------------------------------------------

    def verify(
        self,
        question_id: str,
        document_id: str,
        verified_answer: str,
        note: str,
        duplicate_of_question_id: str,
        verified_question_text: str,
        verified_options: list[dict] | None,
        verified_matching_pairs: list[dict] | None,
    ) -> dict:
        """Writes both the answer-verification fields (always) and the
        structural-review fields (only if actually different from what's
        already stored). Every field here is sent in full on every save
        -- same "always send the full current state, empty clears it"
        convention verified_answer already used -- so there's no
        partial-update ambiguity to resolve.

        Raises ValueError for a bad duplicate_of_question_id (self-
        reference or unknown target) -- distinct from KeyError, which
        means the record being edited itself couldn't be found.
        """
        with self._lock:
            doc = self._docs.get(document_id)
            if doc is None:
                raise KeyError(f"unknown document_id: {document_id}")
            target: QuestionRecord | None = None
            for q in doc.questions:
                if q.question_id == question_id:
                    target = q
                    break
            if target is None:
                raise KeyError(f"unknown question_id: {question_id}")

            target.verified_answer = verified_answer if verified_answer != "" else None
            target.verification_note = note if note != "" else None
            target.verified_at = _now_iso()

            structural_changed = False

            dup_id = duplicate_of_question_id or None
            if dup_id == question_id:
                raise ValueError("a question cannot be marked as a duplicate of itself")
            if dup_id is not None and dup_id not in self._question_index:
                raise ValueError(f"unknown duplicate_of_question_id target: {dup_id}")
            if dup_id != target.duplicate_of_question_id:
                target.duplicate_of_question_id = dup_id
                structural_changed = True

            new_text = verified_question_text or None
            if new_text != target.verified_question_text:
                target.verified_question_text = new_text
                structural_changed = True

            new_opts = (
                [Option(**o) for o in verified_options]
                if verified_options is not None
                else None
            )
            if _options_key(new_opts) != _options_key(target.verified_options):
                target.verified_options = new_opts
                structural_changed = True

            new_pairs = (
                [MatchingPair(**m) for m in verified_matching_pairs]
                if verified_matching_pairs is not None
                else None
            )
            if _matching_pairs_key(new_pairs) != _matching_pairs_key(
                target.verified_matching_pairs
            ):
                target.verified_matching_pairs = new_pairs
                structural_changed = True

            if structural_changed:
                target.structural_reviewed_at = _now_iso()

            path = self._doc_paths[document_id]
            path.write_text(json.dumps(doc.model_dump(), indent=2, default=str))

            return self._to_queue_item(doc, target)


# ---------------------------------------------------------------------------
# HTTP layer
# ---------------------------------------------------------------------------


def make_handler(store: ReviewStore):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):  # noqa: A002 -- quieter default logging
            print(f"[http] {self.address_string()} {fmt % args}")

        def _send_json(self, payload: dict | list, status: int = 200) -> None:
            body = json.dumps(payload, default=str).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _send_file(self, path: Path, content_type: str) -> None:
            data = path.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):  # noqa: N802 -- stdlib method name
            parsed = urlparse(self.path)

            if parsed.path == "/" or parsed.path == "/index.html":
                self._send_file(STATIC_DIR / "index.html", "text/html; charset=utf-8")
                return

            if parsed.path == "/app.js":
                self._send_file(STATIC_DIR / "app.js", "application/javascript; charset=utf-8")
                return

            if parsed.path == "/api/queue":
                self._send_json(
                    {
                        "threshold": store.threshold,
                        "force": store.force,
                        "items": store.build_queue(),
                    }
                )
                return

            if parsed.path == "/api/image":
                qs = parse_qs(parsed.query)
                doc_id = (qs.get("doc") or [None])[0]
                page_raw = (qs.get("page") or [None])[0]
                if not doc_id or page_raw is None:
                    self._send_json({"error": "missing doc/page"}, status=400)
                    return
                try:
                    page = int(page_raw)
                except ValueError:
                    self._send_json({"error": "page must be an integer"}, status=400)
                    return
                image_path = store.find_image_path(doc_id, page)
                if image_path is None:
                    self._send_json(
                        {"error": "no page image available for this page"}, status=404
                    )
                    return
                content_type = "image/png" if image_path.suffix.lower() == ".png" else "image/jpeg"
                self._send_file(image_path, content_type)
                return

            self._send_json({"error": "not found"}, status=404)

        def do_POST(self):  # noqa: N802 -- stdlib method name
            parsed = urlparse(self.path)
            if parsed.path != "/api/verify":
                self._send_json({"error": "not found"}, status=404)
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length) if length else b"{}"
            try:
                body = json.loads(raw)
            except json.JSONDecodeError:
                self._send_json({"error": "invalid JSON body"}, status=400)
                return

            question_id = body.get("question_id")
            document_id = body.get("document_id")
            verified_answer = body.get("verified_answer", "")
            note = body.get("verification_note", "")
            duplicate_of_question_id = body.get("duplicate_of_question_id", "")
            verified_question_text = body.get("verified_question_text", "")
            verified_options = body.get("verified_options")  # list[dict] or None
            verified_matching_pairs = body.get("verified_matching_pairs")  # list[dict] or None

            if not question_id or not document_id:
                self._send_json(
                    {"error": "question_id and document_id are required"}, status=400
                )
                return

            try:
                updated = store.verify(
                    question_id,
                    document_id,
                    verified_answer,
                    note,
                    duplicate_of_question_id,
                    verified_question_text,
                    verified_options,
                    verified_matching_pairs,
                )
            except KeyError as exc:
                self._send_json({"error": str(exc)}, status=404)
                return
            except ValueError as exc:
                self._send_json({"error": str(exc)}, status=400)
                return

            self._send_json({"ok": True, "item": updated})

    return Handler


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Local web tool for human review of the needs_review bucket."
    )
    parser.add_argument(
        "--reviewed-dir",
        default="../reviewed",
        type=Path,
        help="Directory of QuestionDocument JSON files written by ai_parser.py "
        "(its --output). Verification decisions are written back here, in place.",
    )
    parser.add_argument(
        "--source-dir",
        default="../output",
        type=Path,
        help="Directory of SourceDocument JSON files written by main.py (its "
        "--output). Used to look up rendered_image_path for each question's pages.",
    )
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.75,
        help="Must match the --threshold ai_parser.py was run with, so the queue "
        "reflects the same auto_import/needs_review split.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Include already-verified questions in the queue too (a second "
        "review pass), instead of only unreviewed needs_review questions.",
    )
    args = parser.parse_args()

    reviewed_dir: Path = args.reviewed_dir.resolve()
    source_dir: Path = args.source_dir.resolve()

    if not reviewed_dir.exists():
        print(f"Reviewed-document directory not found: {reviewed_dir}")
        print("Run ai_parser.py first (its --output is this stage's --reviewed-dir).")
        return

    if not STATIC_DIR.exists():
        print(f"Missing static assets directory: {STATIC_DIR}")
        return

    store = ReviewStore(reviewed_dir, source_dir, args.threshold, args.force)
    queue_len = len(store.build_queue())
    print(f"Loaded {len(store._docs)} document(s) from {reviewed_dir}")
    print(f"Loaded {len(store._source_docs)} source document(s) from {source_dir}")
    print(f"Pending review queue: {queue_len} question(s) (threshold={args.threshold})")

    handler = make_handler(store)
    server = ThreadingHTTPServer(("localhost", args.port), handler)
    print(f"\nReview tool running at http://localhost:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
