"""Generic structure inference over visual rows.

Decisions are statistical and geometric, never per-layout:

* question starts  -- the enumerator style whose numbers form the best
                      +1 sequence (restarts allowed) is chosen by dynamic
                      programming; a start that is followed by option
                      labels scores higher.
* options          -- label sequences (a,b,c... / A,B,C... / graphical
                      labels) of the document's dominant label style;
                      wrapped lines are attached by column geometry, so
                      grids and multi-line options work the same way.
* chapters         -- numbering restarts; the title is the nearest
                      heading-like row before the restart.
* tags             -- provenance groups such as (2019 - 2020), (DEP BOOK),
                      "COMMON IPKA Batches 194 · 196".
* in-question answer evidence -- "Answer: b" lines, isolated letters in a
                      side column, options marked by * / ✓ or by a style
                      that differs from their siblings.
"""

from __future__ import annotations

import re
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Optional

from .keys import KeyBlock, find_key_sections, is_table_header
from .layout import DocLayout, Row, Seg
from .markers import (ANSWER_LINE_RE, EXPLANATION_RE, LONE_LETTER_RE, OPTION_MARK_RE,
                      LETTERS, parse_let, parse_num, split_tags, is_tag_text)


@dataclass
class Piece:
    """One segment's worth of text inside a question region."""

    text: str
    seg: Seg
    row: Row

    @property
    def x0(self):
        return self.seg.x0

    @property
    def x1(self):
        return self.seg.x1

    @property
    def y0(self):
        return self.seg.y0

    @property
    def y1(self):
        return self.seg.y1


@dataclass
class OptionItem:
    label: str  # lower-case a..h
    label_source: str  # text | glyph | inline
    parts: list[str]
    first: Piece
    last_y1: float
    text_x0: float
    style_sig: tuple = ()
    marked: bool = False
    text_mark: bool = False  # '*' / check mark printed on the option (removed from its text)

    @property
    def text(self) -> str:
        t = " ".join(p for p in self.parts if p).strip()
        return re.sub(r"\s+", " ", t)


@dataclass
class QItem:
    number: int
    style: str
    rows: list[Row]
    stem_parts: list[str] = field(default_factory=list)
    options: list[OptionItem] = field(default_factory=list)
    tags_raw: list[str] = field(default_factory=list)
    source_code: Optional[str] = None
    side_marks: list[tuple[str, Piece]] = field(default_factory=list)
    answer_lines: list[tuple[list[str], Piece]] = field(default_factory=list)
    explanation_parts: list[str] = field(default_factory=list)
    trailing: list[Piece] = field(default_factory=list)
    headings_after: list[Piece] = field(default_factory=list)
    anomalies: list[str] = field(default_factory=list)
    group: int = 0
    section_heading: Optional[str] = None
    number_inferred: bool = False
    second_sequence_row: Optional[int] = None  # row position (in q.rows) where a 2nd option run begins

    @property
    def stem(self) -> str:
        return re.sub(r"\s+", " ", " ".join(p for p in self.stem_parts if p)).strip()

    @property
    def pages(self) -> list[int]:
        return sorted({r.page for r in self.rows})


@dataclass
class Group:
    index: int
    title: Optional[str]
    heading_path: list[str]
    questions: list[QItem]


@dataclass
class Inferred:
    groups: list[Group]
    key_blocks: list[KeyBlock]
    question_style: Optional[str]
    option_style: Optional[str]
    preamble_rows: int
    unassigned_rows: list[Row]
    stats: dict


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def _content_rows(doc: DocLayout) -> list[Row]:
    rows = []
    for r in doc.rows:
        segs = [s for s in r.segs if not s.furniture]
        if not segs:
            continue
        if len(segs) != len(r.segs):
            r = Row(page=r.page, segs=segs, leaf=r.leaf, index=r.index)
        rows.append(r)
    return rows


def _lone_label(text: str) -> Optional[str]:
    m = LONE_LETTER_RE.match(text)
    return m.group("l").lower() if m else None


def _option_start(piece_text: str, seg: Seg) -> Optional[tuple[str, str, str]]:
    """(label, style, rest) if the piece starts an option."""
    m = parse_let(piece_text, seg.glyph_label if seg.glyph_label else None)
    if m is None:
        return None
    return m.value, m.style, m.rest


class _Ctx:
    def __init__(self, doc: DocLayout, rows: list[Row]):
        self.doc = doc
        sizes = [s.size for r in rows for s in r.segs if len(s.text) > 15]
        self.body_size = statistics.median(sizes) if sizes else 10.0
        hs = [s.h for r in rows for s in r.segs if len(s.text) > 15]
        self.line_h = statistics.median(hs) if hs else 10.0

    def page_w(self, p: int) -> float:
        return self.doc.page(p).width


def heading_like(ctx: _Ctx, row: Row) -> bool:
    t = row.text.strip()
    words = t.split()
    if not words or len(words) > 14 or len(t) < 3:
        return False
    if parse_num(t) or parse_let(t) or any(s.glyph_label for s in row.segs):
        return False
    if t.endswith("?") or re.search(r"\b\d+\s+questions?\b", t, re.I):
        return False
    if is_tag_text(t, allow_caps=False):
        return False
    letters = [c for c in t if c.isalpha()]
    if len(letters) < 3:
        return False
    ocr = any(sg.src == "ocr" for sg in row.segs)
    # OCR box heights are a noisy font-size estimate: demand a clearer jump
    big = row.size >= (1.5 if ocr else 1.12) * ctx.body_size
    if t[0].isalpha() and t[0].islower() and not big:
        return False  # wrapped text, not a heading
    caps = sum(c.isupper() for c in letters) >= 0.85 * len(letters) and len(letters) >= 3
    pw = ctx.page_w(row.page)
    centered = abs((row.x0 + row.x1) / 2 - pw / 2) < 0.08 * pw and (row.x1 - row.x0) < 0.7 * pw
    return big or caps or (row.bold and centered) or (centered and len(words) <= 6)


# --------------------------------------------------------------------------
# question starts
# --------------------------------------------------------------------------

def _choose_chain(cands: list[tuple[int, int, str, bool]]) -> list[int]:
    """cands: (row_pos, number, style, has_options_after). Returns chosen
    candidate indices forming the best numbering chain."""
    if not cands:
        return []
    style_score = Counter()
    for _, _, st, has in cands:
        style_score[st] += 2 if has else 1
    dominant = style_score.most_common(1)[0][0]
    NEG = float("-inf")
    n = len(cands)
    best = [NEG] * n
    prev = [-1] * n

    def node(i):
        _, _, st, has = cands[i]
        return (1.0 if st == dominant else 0.25) + (0.6 if has else 0.0)

    for j in range(n):
        nj = cands[j][1]
        start_pen = 0.0 if nj == 1 else 0.4 + 0.1 * min(nj, 10)
        best[j] = node(j) - start_pen
        for i in range(max(0, j - 120), j):
            if best[i] == NEG:
                continue
            ni = cands[i][1]
            d = nj - ni
            if d == 1:
                pen = 0.0
            elif 2 <= d <= 6:
                pen = 0.9 * (d - 1)
            elif nj == 1:
                pen = 0.3
            elif nj <= 3 and nj < ni:
                pen = 0.3 + 0.9 * (nj - 1)  # restart whose first number was not read
            else:
                continue
            v = best[i] + node(j) - pen
            if v > best[j]:
                best[j] = v
                prev[j] = i
    j = max(range(n), key=lambda k: best[k])
    chain = []
    while j != -1:
        chain.append(j)
        j = prev[j]
    return chain[::-1]


# --------------------------------------------------------------------------
# main entry
# --------------------------------------------------------------------------

def infer(doc: DocLayout) -> Inferred:
    rows = _content_rows(doc)
    ctx = _Ctx(doc, rows)
    key_rows, key_blocks = find_key_sections(rows, lambda r: heading_like(ctx, r))

    # candidate question starts
    num_marks = {}
    let_rows = []
    for pos, r in enumerate(rows):
        if pos in key_rows:
            continue
        m = parse_num(r.text)
        if m is not None:
            num_marks[pos] = m
        if any(_option_start(s.full_text if not s.glyph_label else s.text, s) for s in r.segs):
            let_rows.append(pos)
    # does an option sequence follow before the next same-style start?
    by_style = defaultdict(list)
    for pos, m in num_marks.items():
        by_style[m.style].append(pos)
    let_set = set(let_rows)
    has_opts = {}
    for st, poss in by_style.items():
        poss.sort()
        for k, pos in enumerate(poss):
            end = poss[k + 1] if k + 1 < len(poss) else len(rows)
            cnt = sum(1 for p in range(pos + 1, min(end, pos + 60)) if p in let_set and p not in key_rows)
            has_opts[pos] = cnt >= 2
    cands = sorted((pos, int(m.value), m.style, has_opts.get(pos, False)) for pos, m in num_marks.items())
    chain_idx = _choose_chain(cands)
    starts = [cands[i][0] for i in chain_idx]
    q_style = Counter(cands[i][2] for i in chain_idx).most_common(1)[0][0] if chain_idx else None

    # regions
    qitems: list[QItem] = []
    start_set = set(starts)
    for k, pos in enumerate(starts):
        end = starts[k + 1] if k + 1 < len(starts) else len(rows)
        region = []
        for p in range(pos, end):
            if p in key_rows:
                break
            region.append(rows[p])
        m = num_marks[pos]
        qi = QItem(number=int(m.value), style=m.style, rows=region)
        # a numbered line of the same style that the chain did not use, inside
        # this question: a repeated question or a merge -- say so explicitly
        inner = [num_marks[p].value for p in range(pos + 1, pos + len(region))
                 if p in num_marks and num_marks[p].style == m.style and p not in start_set]
        if inner:
            qi.anomalies.append("unused_numbered_line_inside:" + ",".join(inner))
        qitems.append(qi)

    # dominant option style across the document
    style_counts = Counter()
    for q in qitems:
        for r in q.rows:
            for s in r.segs:
                o = _option_start(s.full_text if not s.glyph_label else s.text, s)
                if o:
                    style_counts[o[1]] += 1
    opt_style = style_counts.most_common(1)[0][0] if style_counts else None

    for q in qitems:
        _assemble(ctx, q, num_marks, opt_style)
    qitems = _infer_unnumbered(ctx, qitems, rows, starts, key_rows, num_marks, opt_style)
    starts = _positions(qitems, rows)

    _reassign_side_marks(qitems)
    _option_marks(qitems)

    # rows never assigned to a question or a key (outside regions)
    covered = set(key_rows)
    rpos = {id(r): i for i, r in enumerate(rows)}
    for q in qitems:
        for r in q.rows:
            if id(r) in rpos:
                covered.add(rpos[id(r)])
    first_start = starts[0] if starts else len(rows)
    unassigned = [rows[p] for p in range(len(rows)) if p not in covered]

    groups = _group(ctx, qitems, rows, starts, key_rows)
    stats = {
        "content_rows": len(rows),
        "key_rows": len(key_rows),
        "question_rows": len(covered) - len(key_rows),
        "unassigned_rows": len(unassigned),
        "candidates": len(cands),
        "chain": len(starts),
        "body_size": round(ctx.body_size, 2),
    }
    return Inferred(groups, key_blocks, q_style, opt_style, first_start, unassigned, stats)


# --------------------------------------------------------------------------
# assembling one question region
# --------------------------------------------------------------------------

def _pieces(q: QItem, num_rest: str) -> list[Piece]:
    out: list[Piece] = []
    first = q.rows[0]
    lead = first.segs[0]
    if q.number_inferred:
        for r in q.rows:
            for sg in r.segs:
                out.append(Piece(sg.full_text, sg, r))
        return out
    m = parse_num(lead.full_text)
    if m is not None and m.value == str(q.number):
        out.append(Piece(m.rest, lead, first))  # "12- stem text..."
        rest_segs = first.segs[1:]
    elif re.fullmatch(r"\W*(?:Q\s*)?\d{1,3}\W*", lead.full_text.strip(), re.I):
        out.append(Piece("", lead, first))  # number alone in its own box ("01" | "Nissl ...")
        rest_segs = first.segs[1:]
    else:
        out.append(Piece(num_rest, lead, first))
        rest_segs = []
    for sg in rest_segs:
        out.append(Piece(sg.full_text, sg, first))
    for r in q.rows[1:]:
        for sg in r.segs:
            out.append(Piece(sg.full_text, sg, r))
    return out


def _split_inline(text: str, style: str) -> list[tuple[str, str]]:
    """Split 'a) X b) Y c) Z' (one run of text) into labelled parts."""
    if style in ("glyph",) or style.endswith(" "):
        return []
    open_ = "(" if style.startswith("(") else ("[" if style.startswith("[") else "")
    close = style[-1]
    cls = "A-H" if "U" in style else "a-h"
    rx = re.compile(rf"(?:^|(?<=\s)){re.escape(open_)}([{cls}]){re.escape(close)}\s+")
    hits = list(rx.finditer(text))
    if len(hits) < 2:
        return []
    labels = [h.group(1).lower() for h in hits]
    if labels != [LETTERS[i].lower() for i in range(LETTERS.lower().index(labels[0]), LETTERS.lower().index(labels[0]) + len(labels))]:
        return []
    parts = []
    for i, h in enumerate(hits):
        end = hits[i + 1].start() if i + 1 < len(hits) else len(text)
        parts.append((h.group(1).lower(), text[h.end():end].strip()))
    lead = text[: hits[0].start()].strip()
    if lead:
        parts.insert(0, ("", lead))
    return parts


def _positions(qitems, rows) -> list[int]:
    pos = {id(r): i for i, r in enumerate(rows)}
    return [pos.get(id(q.rows[0]), -1) for q in qitems]


def _count_options(ctx, rows: list[Row], opt_style) -> int:
    labels = []
    for r in rows:
        for sg in r.segs:
            o = _option_start(sg.full_text if not sg.glyph_label else sg.text, sg)
            if o and o[1] == opt_style:
                labels.append(o[0])
    return len(labels) if labels and labels[0] == "a" and len(set(labels)) == len(labels) else 0


def _infer_unnumbered(ctx, qitems, rows, starts, key_rows, num_marks, opt_style) -> list[QItem]:
    """A question whose number was not printed/read leaves two traces: a
    gap of exactly one in the numbering, and an extra complete option run
    (inside the previous question, or just before a chapter's first
    question). Only when both agree is a question created, with
    number_inferred=True and a flag; otherwise the merge stays flagged."""
    out: list[QItem] = []
    pos = {id(r): i for i, r in enumerate(rows)}
    for k, q in enumerate(qitems):
        nxt = qitems[k + 1] if k + 1 < len(qitems) else None
        prev = out[-1] if out else None
        # (1) before a chapter start that begins at 2: rows since the last region / key
        if q.number == 2 and (prev is None or prev.number >= 2):
            first = pos.get(id(q.rows[0]), 0)
            lo = first
            while lo > 0 and (lo - 1) not in key_rows and (prev is None or id(rows[lo - 1]) not in {id(r) for r in prev.rows}):
                lo -= 1
            cand = [r for r in rows[lo:first] if not heading_like(ctx, r)]
            # keep from the first non-heading row
            if cand and _count_options(ctx, cand, opt_style) >= 2:
                i0 = rows.index(cand[0], lo)
                nq = QItem(number=1, style=q.style, rows=rows[i0:first], number_inferred=True)
                _assemble(ctx, nq, num_marks, opt_style)
                if nq.stem and len(nq.options) >= 2 and not any(a.startswith("repeated") for a in nq.anomalies):
                    nq.anomalies.append("question_number_not_found_inferred_from_sequence")
                    out.append(nq)
        # (2) a second option run inside q, and the next number skips exactly one
        if (q.second_sequence_row is not None and nxt is not None and nxt.number == q.number + 2):
            cut = q.second_sequence_row
            head = QItem(number=q.number, style=q.style, rows=q.rows[:cut])
            tail = QItem(number=q.number + 1, style=q.style, rows=q.rows[cut:], number_inferred=True)
            _assemble(ctx, head, num_marks, opt_style)
            _assemble(ctx, tail, num_marks, opt_style)
            if head.options and tail.options and tail.stem:
                tail.anomalies.append("question_number_not_found_inferred_from_sequence")
                out += [head, tail]
                continue
        out.append(q)
    return out


def _assemble(ctx: _Ctx, q: QItem, num_marks, opt_style: Optional[str]) -> None:
    m0 = parse_num(q.rows[0].text)
    pieces = _pieces(q, m0.rest if m0 else "")
    # classify
    kinds: list[tuple] = []
    for i, p in enumerate(pieces):
        t = p.text.strip()
        if not t:
            kinds.append(("empty",))
            continue
        ll = _lone_label(t) if not p.seg.glyph_label else None
        if ll is not None and i > 0:
            kinds.append(("lone", ll))
            continue
        am = ANSWER_LINE_RE.match(t)
        if am:
            letters = [am.group("a").lower()]
            kinds.append(("answer", letters, am.group("rest").strip()))
            continue
        em = EXPLANATION_RE.match(t)
        if em:
            kinds.append(("expl", em.group("rest").strip()))
            continue
        o = _option_start(t if not p.seg.glyph_label else p.seg.text, p.seg)
        if o and i > 0 or (o and p.seg.glyph_label):
            kinds.append(("opt", o[0], o[1], o[2]))
            continue
        kinds.append(("text",))

    # "b-" alone in its box: the next box on the same row is its text,
    # whatever it starts with ("C-8 enters ..." is not option c)
    for i, k in enumerate(kinds[:-1]):
        if k[0] == "opt" and not k[3] and pieces[i + 1].row is pieces[i].row:
            kinds[i + 1] = ("text",)

    # pick option candidates of the document's style (fall back to the
    # region's own consistent style)
    opt_idx = [i for i, k in enumerate(kinds) if k[0] == "opt" and k[2] == opt_style]
    if not opt_idx:
        styles = Counter(k[2] for k in kinds if k[0] == "opt")
        if styles:
            st, c = styles.most_common(1)[0]
            if c >= 2:
                opt_idx = [i for i, k in enumerate(kinds) if k[0] == "opt" and k[2] == st]
                labs = sorted(kinds[i][1] for i in opt_idx)
                if labs != [LETTERS.lower()[j] for j in range(len(labs))]:
                    q.anomalies.append(f"option_style_differs_from_document:{st}")
    for i, k in enumerate(kinds):
        if k[0] == "opt" and i not in opt_idx:
            kinds[i] = ("text",)
    # resolve duplicated labels: a stem that starts like "A 25-year-old..."
    seen: dict[str, list[int]] = defaultdict(list)
    for i in opt_idx:
        seen[kinds[i][1]].append(i)
    dup_labels = {l for l, v in seen.items() if len(v) > 1}
    if dup_labels:
        a_pos = seen.get("a", [])
        if len(a_pos) > 1:
            # options start at the 'a' after which the labels are unique
            chosen_a = None
            for ap in a_pos:
                later = [kinds[i][1] for i in opt_idx if i >= ap]
                if len(later) == len(set(later)):
                    chosen_a = ap
                    break
            first_set = [i for i in opt_idx if i < (chosen_a if chosen_a is not None else 10 ** 9)]
            if chosen_a is not None and len(first_set) <= 1:
                for i in first_set:
                    kinds[i] = ("text",)
                opt_idx = [i for i in opt_idx if i >= chosen_a]
            else:
                q.anomalies.append("repeated_option_sequence_possible_merged_questions")
                # keep the first full sequence; the rest is left unclassified
                cut = a_pos[1]
                # the unnumbered question's stem starts after the first run's
                # last option: the first piece that is not that option's text
                last_first = max(i for i in opt_idx if i < cut)
                stem_start = cut
                for i in range(last_first + 1, cut):
                    if kinds[i][0] == "text" and pieces[i].row is not pieces[last_first].row:
                        tgt_opts = [pieces[j] for j in opt_idx if j < cut]
                        lh = ctx.line_h
                        cont = any(pieces[i].row.leaf == t.row.leaf and 0 <= pieces[i].y0 - t.y1 < 1.6 * lh
                                   and abs(pieces[i].x0 - t.x0) < 4 * lh for t in tgt_opts)
                        if not cont:
                            stem_start = i
                            break
                q.second_sequence_row = next(k for k, r in enumerate(q.rows) if r is pieces[stem_start].row)
                for i in opt_idx:
                    if i >= cut:
                        kinds[i] = ("extra",)
                opt_idx = [i for i in opt_idx if i < cut]
        else:
            q.anomalies.append("duplicate_option_labels:" + ",".join(sorted(dup_labels)))

    # a label missing from the sequence but printed with an irregular closer
    # ("a· text" among "b- c- d-") is accepted when it sits exactly where the
    # sequence needs it
    if opt_idx:
        have = {kinds[i][1]: i for i in opt_idx}
        order = sorted(have, key=lambda l: LETTERS.lower().index(l))
        last = LETTERS.lower().index(order[-1])
        for li in range(0, last):
            l = LETTERS.lower()[li]
            if l in have:
                continue
            before = [have[x] for x in have if LETTERS.lower().index(x) < li]
            after = [have[x] for x in have if LETTERS.lower().index(x) > li]
            lo = max(before) if before else 0
            hi = min(after) if after else len(kinds)
            cand = [i for i in range(lo + 1 if before else 1, hi)
                    if pieces[i].text and (parse_let(pieces[i].text) or None) is not None
                    and parse_let(pieces[i].text).value == l
                    and parse_let(pieces[i].text).style[:-1] == (opt_style or "l-")[:-1]]
            if len(cand) == 1:
                i = cand[0]
                m = parse_let(pieces[i].text)
                kinds[i] = ("opt", l, opt_style, m.rest)
                opt_idx.append(i)
                have[l] = i
                q.anomalies.append(f"option_label_irregular:{l}")
        opt_idx.sort()
        # ...and the same for the label right after the last one ("d." after "a- b- c-")
        while opt_idx:
            last_i = max(opt_idx)
            nxt = LETTERS.lower().index(kinds[last_i][1]) + 1
            if nxt >= len(LETTERS):
                break
            l = LETTERS.lower()[nxt]
            hit = None
            for i in range(last_i + 1, len(pieces)):
                if kinds[i][0] not in ("text", "opt"):
                    break
                m = parse_let(pieces[i].text) if pieces[i].text else None
                if m and pieces[i].seg is pieces[i].row.segs[0]:
                    if m.value == l and m.style[:-1] == (opt_style or "l-")[:-1]:
                        hit = (i, m)
                    break
            if not hit:
                break
            i, m = hit
            kinds[i] = ("opt", l, opt_style, m.rest)
            opt_idx.append(i)
            q.anomalies.append(f"option_label_irregular:{l}")

    # walk pieces in order
    stage = "stem"
    options: list[OptionItem] = []
    expl_open = False
    for i, (p, k) in enumerate(zip(pieces, kinds)):
        kind = k[0]
        if kind == "empty":
            continue
        if kind == "lone":
            q.side_marks.append((k[1], p))
            continue
        if kind == "answer":
            q.answer_lines.append((k[1], p))
            if k[2]:
                q.explanation_parts.append(k[2])
            expl_open = True
            continue
        if kind == "expl":
            q.explanation_parts.append(k[1])
            expl_open = True
            continue
        if kind == "extra":
            q.trailing.append(p)
            stage = "trailing"
            continue
        if kind == "opt":
            label, style, rest = k[1], k[2], k[3]
            src = "glyph" if style == "glyph" else "text"
            options.append(OptionItem(label, src, [rest], p, p.y1, p.x0 if src == "glyph" else _text_x0(p),
                                      (p.seg.color, p.seg.bold)))
            stage = "options"
            expl_open = False
            continue
        # plain text
        if expl_open:
            if p.row.size >= 1.12 * ctx.body_size and heading_like(ctx, p.row):
                q.trailing.append(p)  # a heading ends the explanation
                expl_open = False
                stage = "trailing"
                continue
            q.explanation_parts.append(p.text)
            continue
        if stage == "stem":
            q.stem_parts.append(p.text)
            continue
        target = _continuation_target(ctx, options, p)
        if target is not None:
            target.parts.append(p.text)
            target.last_y1 = max(target.last_y1, p.y1)
        else:
            stage = "trailing"
            q.trailing.append(p)

    # inline option runs inside one text piece
    if not options and opt_style:
        parts = _split_inline(q.stem, opt_style)
        if parts and len([x for x in parts if x[0]]) >= 2:
            lead = [t for l, t in parts if not l]
            q.stem_parts = lead
            for l, t in parts:
                if l:
                    options.append(OptionItem(l, "inline", [t], pieces[0], pieces[0].y1, 0.0))
    else:
        expanded = []
        st = opt_style or "l)"
        for o in options:
            open_ = st[0] if st[0] in "([" else ""
            lab = o.label.upper() if "U" in st else o.label
            parts = _split_inline(f"{open_}{lab}{st[-1]} {o.text}", st)
            if parts and len(parts) >= 2 and all(l for l, _ in parts):
                for l, t in parts:
                    expanded.append(OptionItem(l, "inline", [t], o.first, o.last_y1, o.text_x0, o.style_sig))
            else:
                expanded.append(o)
        options = expanded

    options.sort(key=lambda o: LETTERS.lower().index(o.label))
    q.options = options

    # trailing rows: headings for the next chapter vs. unclassified text
    keep = []
    for p in q.trailing:
        if heading_like(ctx, p.row):
            q.headings_after.append(p)
        else:
            keep.append(p)
    # a heading followed by more text means the "heading" was content
    q.trailing = keep

    # tags and source code from the stem
    stem, tags, code = split_tags(q.stem)
    q.stem_parts = [stem]
    q.tags_raw = tags
    q.source_code = code


def _text_x0(p: Piece) -> float:
    """x where an option's text (after its label) starts -- wrapped lines align here."""
    seg = p.seg
    t = seg.text
    m = re.match(r"^\s*[\(\[]?[A-Ha-h]\s*[\.\)\]\-–—:]?\s*", t)
    if not m or not t:
        return seg.x0
    frac = len(m.group(0)) / max(1, len(t))
    return seg.x0 + frac * seg.w


def _continuation_target(ctx: _Ctx, options: list[OptionItem], p: Piece) -> Optional[OptionItem]:
    """The option a wrapped line belongs to: same column region, started
    above, vertically adjacent, and the best horizontal alignment with the
    option's text start (this is what keeps 2x2 option grids apart)."""
    lh = ctx.line_h
    cands = []
    for o in options:
        f = o.first
        if f.row.page != p.row.page or f.row.leaf != p.row.leaf:
            continue
        if f.y0 > p.y0 + 0.5 * lh:
            continue
        if p.y0 - o.last_y1 > 1.6 * lh:
            continue
        if p.x0 < min(f.x0, o.text_x0) - 1.5 * lh:
            continue
        if heading_like(ctx, p.row) and not heading_like(ctx, f.row) and len(p.row.segs) == 1 \
                and abs((p.x0 + p.x1) / 2 - ctx.page_w(p.row.page) / 2) < 0.1 * ctx.page_w(p.row.page):
            continue  # a centred heading is never the wrapped tail of an option
        tol = 0.15 if (p.seg.src == "text" and f.seg.src == "text") else 0.45  # OCR sizes are noisy
        if abs(p.seg.size - f.seg.size) > tol * max(p.seg.size, f.seg.size):
            continue  # a differently sized line is a heading/footer, not wrapped option text
        cands.append(o)
    if not cands:
        return None
    return min(cands, key=lambda o: (round(abs(p.x0 - o.text_x0) / (0.8 * lh)), -o.first.y0))


def _reassign_side_marks(qitems: list[QItem]) -> None:
    """An isolated letter in a side column belongs to the question whose
    first line is vertically nearest on the same page (table cells do not
    always align their text), not simply to the region it was read in."""
    marks = [(m, q) for q in qitems for m in q.side_marks]
    if not marks:
        return
    for q in qitems:
        q.side_marks = []
    for (letter, p), owner in marks:
        best, bd = owner, None
        for q in qitems:
            r0 = q.rows[0]
            if r0.page != p.row.page or q.number_inferred:
                continue
            d = abs((r0.y0 + r0.y1) / 2 - (p.y0 + p.y1) / 2)
            if bd is None or d < bd:
                best, bd = q, d
        best.side_marks.append((letter, p))


def _option_marks(qitems: list[QItem]) -> None:
    """An option visibly marked (* / ✓) or styled differently from all its
    siblings (colour / weight) is answer evidence, if the document does this
    consistently -- decided in build.py."""
    for q in qitems:
        for o in q.options:
            if OPTION_MARK_RE.search(o.text):
                o.marked = True
                o.text_mark = True
                o.parts = [OPTION_MARK_RE.sub(" ", o.text).strip()]
        sigs = [o.style_sig for o in q.options]
        if len(sigs) >= 3:
            c = Counter(sigs)
            if len(c) == 2:
                (common, nc), (odd, no) = c.most_common(2)
                if no == 1:
                    for o in q.options:
                        if o.style_sig == odd:
                            o.marked = o.marked or True


# --------------------------------------------------------------------------
# chapters
# --------------------------------------------------------------------------

def _heading_rows_between(ctx, rows, lo, hi, key_rows) -> list[Row]:
    out = []
    for p in range(lo, hi):
        if p in key_rows:
            continue
        if heading_like(ctx, rows[p]) and not is_table_header(rows[p]):
            out.append(rows[p])
    return out


def _join_heading(rows: list[Row]) -> list[str]:
    """Merge heading rows that continue each other (same size, adjacent)."""
    out: list[list[Row]] = []
    for r in rows:
        if out:
            last = out[-1][-1]
            if last.page == r.page and abs(last.size - r.size) < 0.6 and 0 <= r.y0 - last.y1 < 1.2 * last.size:
                out[-1].append(r)
                continue
        out.append([r])
    return [" ".join(x.text for x in grp).strip() for grp in out]


def _group(ctx, qitems: list[QItem], rows: list[Row], starts: list[int], key_rows) -> list[Group]:
    groups: list[Group] = []
    pos_of = {id(q): starts[i] for i, q in enumerate(qitems)}
    cur: Optional[Group] = None
    section = None
    for i, q in enumerate(qitems):
        restart = i == 0 or q.number <= qitems[i - 1].number
        start_pos = pos_of[id(q)]
        if restart:
            # headings: trailing headings of the previous question + rows in between
            heads = []
            if i > 0:
                heads += [p.row for p in qitems[i - 1].headings_after]
                prev_end_pos = pos_of[id(qitems[i - 1])] + len(qitems[i - 1].rows)
            else:
                prev_end_pos = 0
            heads += _heading_rows_between(ctx, rows, prev_end_pos, start_pos, key_rows)
            uniq = []
            for h in heads:
                if h not in uniq:
                    uniq.append(h)
            path = _join_heading(uniq)[-3:]
            title = path[-1] if path else None
            cur = Group(len(groups), title, path, [])
            groups.append(cur)
            section = None
        else:
            prev = qitems[i - 1]
            if prev.headings_after:
                section = _join_heading([p.row for p in prev.headings_after])[-1]
        q.group = cur.index
        q.section_heading = section
        cur.questions.append(q)
    return groups
