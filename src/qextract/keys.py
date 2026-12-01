"""Answer keys printed separately from the questions.

A key is recognised by what it is made of -- visual rows dominated by
number->letter pairs ("1-d", "1 B", "10) c", table cells "1 | A") -- not by
where it sits or what it is called. Pairing happens on one visual row,
so it works for lists, grids, multi-column tables, per-page strips and
OCR'd pills alike.

Key rows are grouped into blocks (split at title rows and wherever a
number repeats), then every block is aligned to a chapter of questions
by a monotonic dynamic programme that scores number overlap, title
similarity and adjacency. Entries are only ever attached to the question
whose printed number matches inside the aligned chapter; everything else
becomes an unmatched entry, never a guess.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher
from typing import Optional

from .layout import Row
from .markers import (ANSWER_HEADING_RE, find_pairs, pair_coverage, parse_let,
                      unpaired_numbers)

_TABLE_HEADER_RE = re.compile(r"^\s*((question|answer|ans|key|q|no\.?|#)\s*)+$", re.I)


@dataclass
class KeyEntry:
    number: int
    letters: list[str]  # empty = cell present but unreadable
    row: Row
    explanation: Optional[str] = None
    conf: float = 1.0  # recognition confidence of the text the letter was read from


def _span_conf(row: Row, start: int, end: int) -> float:
    """Lowest confidence among the segments covering row.text[start:end]."""
    pos, confs = 0, []
    for sg in row.segs:
        t = sg.full_text
        a, b = pos, pos + len(t)
        if a < end and b > start:
            confs.append(sg.conf)
        pos = b + 1  # Row.text joins segments with one space
    return min(confs) if confs else 1.0


@dataclass
class KeyBlock:
    entries: list[KeyEntry]
    title: Optional[str]
    first_row: Row
    rows: list[Row] = field(default_factory=list)

    @property
    def numbers(self) -> set[int]:
        return {e.number for e in self.entries}


def is_key_row(row: Row) -> bool:
    t = row.text
    cov, pairs = pair_coverage(t)
    if not pairs:
        return False
    # a row that is mostly "n x" pairs; one lone pair needs a short row
    if cov >= 0.7 and (len(pairs) >= 2 or len(t) <= 14):
        return True
    return False


def _expl_key_row(row: Row) -> Optional[tuple[int, list[str], str]]:
    """'12- b: because ...' -- a key entry carrying an explanation."""
    m = re.match(r"^\s*(\d{1,3})\s*[-.:)]?\s*\(?([A-Ha-h])\)?\s*[:\-–.)]\s+(\S.{3,})$", row.text)
    if not m:
        return None
    return int(m.group(1)), [m.group(2).lower()], m.group(3).strip()


def is_table_header(row: Row) -> bool:
    return bool(_TABLE_HEADER_RE.match(row.text))


def find_key_sections(rows: list[Row], is_heading=None) -> tuple[set[int], list[KeyBlock]]:
    """Return (indices of rows consumed by keys, key blocks in reading order).

    `rows` are content rows (furniture removed) in reading order; indices
    refer to positions in that list.
    """
    n = len(rows)
    is_key = [is_key_row(r) for r in rows]
    heading = is_heading or (lambda r: True)

    def title_ok(r: Row) -> bool:
        # a key title is a heading, a table header or names the key
        return _is_title_like(r) and (heading(r) or is_table_header(r) or bool(ANSWER_HEADING_RE.search(r.text)))

    consumed: set[int] = set()
    blocks: list[KeyBlock] = []
    i = 0
    while i < n:
        if not is_key[i]:
            i += 1
            continue
        # extend a run: key rows, with short non-question rows between them
        j = i
        run = [i]
        while j + 1 < n:
            k = j + 1
            gap = []
            while k < n and not is_key[k] and len(gap) < 4 and title_ok(rows[k]):
                gap.append(k)
                k += 1
            if k < n and is_key[k]:
                run += gap + [k]
                j = k
            else:
                break
        # look back for the section's own heading / table header (<= 3 rows)
        back = []
        k = i - 1
        while k >= 0 and len(back) < 3 and k not in consumed and title_ok(rows[k]) \
                and not is_key[k]:
            back.insert(0, k)
            k -= 1
            if back and ANSWER_HEADING_RE.search(rows[back[0]].text):
                break
        run = back + run
        # explanation-carrying key rows directly after an answer heading
        blocks += _blocks_from_run(rows, run, is_key)
        consumed.update(run)
        i = run[-1] + 1
    # rows like "12- b: explanation..." under an explicit answer heading
    for bi, r in enumerate(rows):
        if bi in consumed:
            continue
        got = _expl_key_row(r)
        if got and _under_answer_heading(rows, bi, consumed):
            num, letters, expl = got
            blocks.append(KeyBlock([KeyEntry(num, letters, r, expl)], None, r, [r]))
            consumed.add(bi)
    blocks.sort(key=lambda b: b.first_row.index)
    return consumed, _merge_adjacent_singletons(blocks)


def _under_answer_heading(rows, idx, consumed) -> bool:
    for k in range(idx - 1, max(-1, idx - 40), -1):
        if ANSWER_HEADING_RE.search(rows[k].text) and _is_title_like(rows[k]):
            return True
        if _expl_key_row(rows[k]) is None and k not in consumed and parse_let(rows[k].text):
            return False
    return False


def _merge_adjacent_singletons(blocks: list[KeyBlock]) -> list[KeyBlock]:
    out: list[KeyBlock] = []
    for b in blocks:
        if out and b.title is None and len(b.entries) == 1 and out[-1].entries \
                and out[-1].entries[-1].explanation is not None and b.entries[0].explanation is not None \
                and b.entries[0].number not in out[-1].numbers:
            out[-1].entries += b.entries
            out[-1].rows += b.rows
        else:
            out.append(b)
    return out


def _is_title_like(row: Row) -> bool:
    t = row.text.strip()
    if not t or len(t.split()) > 12:
        return False
    if is_table_header(row):
        return True
    if parse_let(t) or any(sg.glyph_label for sg in row.segs):
        return False  # option-like: belongs to a question, never a key title
    if re.match(r"^\s*\d{1,3}\s*[-.)]?\s+\w+", t):  # looks like a numbered question
        return False
    return True


def _blocks_from_run(rows: list[Row], run: list[int], is_key: list[bool]) -> list[KeyBlock]:
    blocks: list[KeyBlock] = []
    title_parts: list[str] = []
    cur: Optional[KeyBlock] = None
    for idx in run:
        r = rows[idx]
        if not is_key[idx]:
            if is_table_header(r):
                continue
            if cur is not None:
                cur = None
                title_parts = []
            title_parts.append(r.text.strip())
            continue
        entries = []
        for n, letters, a, b in find_pairs(r.text):
            # the letter is the last token of the pair; judge its own box
            entries.append(KeyEntry(n, letters, r, conf=_span_conf(r, b - 1, b)))
        entries += [KeyEntry(n, [], r) for n in unpaired_numbers(r.text)]
        for e in entries:
            if cur is None or e.number in cur.numbers:
                title = " ".join(title_parts).strip() or None
                if cur is not None:
                    title = None  # a restart inside one titled block
                cur = KeyBlock([], title, r, [])
                blocks.append(cur)
                title_parts = []
            cur.entries.append(e)
            if r not in cur.rows:
                cur.rows.append(r)
    return blocks


# --------------------------------------------------------------------------
# alignment of key blocks to chapters
# --------------------------------------------------------------------------

_STOP = {"answer", "answers", "key", "keys", "model", "the", "of", "and", "mcq", "mcqs", "questions",
         "question", "chapter", "for", "to", "in"}


def _norm_title(t: Optional[str]) -> str:
    if not t:
        return ""
    words = [w for w in re.findall(r"[a-z]+", t.lower()) if w not in _STOP]
    return "".join(words)


def title_similarity(a: Optional[str], b: Optional[str]) -> float:
    na, nb = _norm_title(a), _norm_title(b)
    if not na or not nb:
        return 0.0
    if na in nb or nb in na:
        return 1.0 if min(len(na), len(nb)) >= 4 else 0.5
    return SequenceMatcher(None, na, nb).ratio()


@dataclass
class GroupInfo:
    gid: int
    numbers: set[int]
    title: Optional[str]
    first_row_index: int
    last_row_index: int


def align_blocks(blocks: list[KeyBlock], groups: list[GroupInfo]) -> dict[int, int]:
    """Monotonic alignment block -> group. Returns {block_idx: group_idx}."""
    if not blocks or not groups:
        return {}
    B, G = len(blocks), len(groups)
    NEG = float("-inf")

    def score(b: KeyBlock, gi: int) -> float:
        g = groups[gi]
        nb = b.numbers
        inter = len(nb & g.numbers)
        if inter == 0:
            return NEG
        s = 2.0 * inter / len(nb) + inter / max(1, len(g.numbers))
        ts = title_similarity(b.title, g.title)
        if b.title and g.title:
            s += 2.0 * ts - (0.5 if ts < 0.5 else 0.0)
        nxt = groups[gi + 1].first_row_index if gi + 1 < G else float("inf")
        if g.first_row_index < b.first_row.index < g.last_row_index:
            s += 2.0  # printed among this chapter's questions (e.g. a key per page)
        elif g.last_row_index < b.first_row.index < nxt:
            s += 1.5  # the key sits right after this chapter's questions
        if b.first_row.index < g.first_row_index:
            s -= 3.0  # a key printed before its questions is unusual
        return s

    S = [[score(b, g) for g in range(G)] for b in blocks]
    # dp[b][g]: best total with block b assigned to g (or skipped, carrying g)
    dp = [[NEG] * G for _ in range(B)]
    back: list[list[tuple]] = [[None] * G for _ in range(B)]
    for g in range(G):
        dp[0][g] = max(S[0][g], -0.2)
        back[0][g] = ("assign" if S[0][g] > -0.2 else "skip", None)
    for b in range(1, B):
        best_prefix = NEG
        best_g = None
        for g in range(G):
            if dp[b - 1][g] > best_prefix:
                best_prefix, best_g = dp[b - 1][g], g
            # two consecutive blocks on one chapter must not repeat numbers
            if best_g == g and back[b - 1][g] is not None and back[b - 1][g][0] == "assign" \
                    and blocks[b - 1].numbers & blocks[b].numbers:
                alt = max((dp[b - 1][x] for x in range(g)), default=NEG)
                cand_assign = alt + S[b][g] if S[b][g] > NEG and alt > NEG else NEG
                src_g = max(range(g), key=lambda x: dp[b - 1][x]) if g > 0 else None
            else:
                cand_assign = best_prefix + S[b][g] if S[b][g] > NEG else NEG
                src_g = best_g
            cand_skip = dp[b - 1][g] - 0.2
            if cand_assign >= cand_skip:
                dp[b][g] = cand_assign
                back[b][g] = ("assign", src_g)
            else:
                dp[b][g] = cand_skip
                back[b][g] = ("skip", g)
    g = max(range(G), key=lambda x: dp[B - 1][x])
    out: dict[int, int] = {}
    for b in range(B - 1, -1, -1):
        act, prev = back[b][g]
        if act == "assign" and S[b][g] > NEG:
            out[b] = g
        if b > 0:
            g = prev if prev is not None else g
    return out
