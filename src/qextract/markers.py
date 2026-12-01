"""Generic token grammar: enumerators, answer-key pairs, provenance tags.

These describe *shapes* that occur in question banks of any design
(a number followed by some closer, a letter label, "number then letter"
pairs), never a specific document's layout. Which shapes a document
actually uses is decided statistically in structure.py.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

LETTERS = "ABCDEFGH"

# A question/option enumerator at the start of a text run.
#   1-   1.   1)   (1)   [1]   1:   Q1.   Question 1:   01 <text>   1 <text>
NUM_RE = re.compile(
    r"^(?P<pre>(?:Q|Ques\.?|Question|No\.?)\s*)?(?P<open>[\(\[])?(?P<n>\d{1,3})"
    r"(?P<close>\s*[\.\)\]\-–—:/](?!\d)|\s+(?=\S))\s*(?P<rest>.*)$",
    re.I,
)

#   a-  a.  a)  (a)  [a]  a:  A <text>   (bare letter + space)
LET_RE = re.compile(
    r"^(?P<open>[\(\[])?(?P<l>[A-Ha-h])(?P<close>\s*[\.\)\]\-–—:·•›](?![A-Za-z]\.)|\s+(?=\S))\s*(?P<rest>.*)$"
)

# number -> letter(s) pairs as printed in answer keys: 1-d  1 B  10) c  8-a & c  Q3: B
PAIR_RE = re.compile(
    r"(?<![\d.])(?:Q\s*)?(?P<n>\d{1,3})\s*(?:[-–—.:)=/>→]+\s*|\s+)\(?(?P<a>[A-Ha-h])\)?"
    r"(?P<more>(?:\s*(?:&|and|,|\+|/|or)\s*\(?[A-Ha-h]\)?(?![A-Za-z]))*)(?![A-Za-z])",
)

ANSWER_LINE_RE = re.compile(
    r"^\s*(?:the\s+)?(?:correct\s+|right\s+)?(?:answer|ans|key)\b\.?\s*(?:is\b)?\s*[:.\-–=)]*\s*"
    r"\(?(?P<a>[A-Ha-h])\)?(?![\w])\s*[:.\-)]?\s*(?P<rest>.*)$",
    re.I,
)
EXPLANATION_RE = re.compile(
    r"^\s*(?:explanation|explain|rationale|reason|justification|comment|note|ref(?:erence)?)\s*[:.\-]\s*(?P<rest>.*)$",
    re.I,
)
ANSWER_HEADING_RE = re.compile(r"\b(answers?|key|model\s+answers?|solutions?)\b", re.I)

LONE_LETTER_RE = re.compile(r"^\s*[\(\[]?(?P<l>[A-Ha-h])[\)\]]?\s*$")

# marks that put the answer on an option itself
OPTION_MARK_RE = re.compile(r"(^\s*[\*✓✔√]\s*|\s*[\*✓✔√]\s*$|\(\s*correct\s*\)|\[\s*correct\s*\])", re.I)


@dataclass
class Marker:
    kind: str  # num | let
    value: str  # "12" or "c"
    style: str  # normalised appearance, e.g. "n-", "(n)", "n ", "l)", "glyph"
    rest: str


def _close_style(close: str) -> str:
    c = close.strip()
    if not c:
        return " "
    if c in "–—":
        return "-"
    if c in "·•›":
        return "·"
    return c


def parse_num(text: str) -> Optional[Marker]:
    m = NUM_RE.match(text)
    if not m:
        return None
    n = int(m.group("n"))
    if n == 0:
        return None
    pre = "Q" if m.group("pre") else ""
    style = f"{pre}{m.group('open') or ''}n{_close_style(m.group('close'))}"
    return Marker("num", str(n), style, m.group("rest").strip())


def parse_let(text: str, glyph: Optional[str] = None) -> Optional[Marker]:
    if glyph:
        return Marker("let", glyph.lower(), "glyph", text.strip())
    m = LET_RE.match(text)
    if not m:
        return None
    l = m.group("l")
    close = _close_style(m.group("close"))
    case = "U" if l.isupper() else "l"
    style = f"{m.group('open') or ''}{case}{close}"
    rest = m.group("rest").strip()
    if close == " " and not rest:
        return None
    return Marker("let", l.lower(), style, rest)


def find_pairs(text: str) -> list[tuple[int, list[str], int, int]]:
    """All number->letter pairs in a text: (number, letters, start, end)."""
    out = []
    for m in PAIR_RE.finditer(text):
        letters = [m.group("a").lower()]
        if m.group("more"):
            letters += [x.lower() for x in re.findall(r"[A-Ha-h]", m.group("more"))]
        out.append((int(m.group("n")), letters, m.start(), m.end()))
    return out


def pair_coverage(text: str) -> tuple[float, list]:
    """Share of visible characters explained by number->letter pairs (plus
    stray bare numbers, i.e. key cells whose letter could not be read)."""
    pairs = find_pairs(text)
    if not pairs:
        return 0.0, []

    def vis(s: str) -> int:
        return len(re.sub(r"\s", "", s))

    covered = sum(vis(text[s:e]) for _, _, s, e in pairs)
    covered += sum(len(str(n)) for n in unpaired_numbers(text))
    return min(1.0, covered / max(1, vis(text))), pairs


def unpaired_numbers(text: str) -> list[int]:
    rest = text
    for _, _, s, e in reversed(find_pairs(text)):
        rest = rest[:s] + " " * (e - s) + rest[e:]
    return [int(x) for x in re.findall(r"(?<![\w.])\d{1,3}(?![\w.])", rest)]


# --------------------------------------------------------------------------
# provenance tags: "(2019 - 2020)", "(DEP BOOK)", "COMMON IPKA Batches 194 · 196"
# --------------------------------------------------------------------------

_TAG_WORDS = {
    "dept", "dep", "department", "book", "ipka", "common", "formative", "summative",
    "midterm", "mid", "term", "final", "finals", "batch", "batches", "old", "exam", "exams",
    "quiz", "previous", "year", "years", "past", "problem", "solving", "ps", "repeated",
    "new", "sheet", "lecture", "revision", "assessment", "self", "practical", "oral",
}
YEAR_RE = re.compile(r"^(19[5-9]\d|20[0-4]\d)$")
CODE_RE = re.compile(r"^[A-Z]{2,4}(?:-[A-Z0-9]{1,6}){2,4}$")


def _tag_tokens(s: str) -> list[str]:
    return [t for t in re.split(r"[\s,;/&·•|+\-–—]+", s) if t]


def is_tag_text(s: str, allow_caps: bool = True) -> bool:
    toks = _tag_tokens(s.strip().strip(".:"))
    if not toks:
        return False
    strong = 0
    for t in toks:
        tl = t.lower().strip("()[]")
        if YEAR_RE.match(tl) or tl in _TAG_WORDS or CODE_RE.match(t):
            strong += 1
        elif re.fullmatch(r"\d{2,3}", tl):  # batch numbers "194"
            continue
        elif allow_caps and re.fullmatch(r"[A-Z]{2,6}", t):
            continue
        else:
            return False
    return strong > 0


TRAILING_TAG_RE = re.compile(r"[\(\[]\s*(?P<t>[^()\[\]]{2,80}?)\s*[\)\]]\s*[.:,;]*\s*$")
LEADING_TAG_RE = re.compile(r"^\s*[\(\[]\s*(?P<t>[^()\[\]]{2,80}?)\s*[\)\]]\s*")


def split_tags(text: str) -> tuple[str, list[str], Optional[str]]:
    """Strip provenance tags from a stem. Returns (clean_text, raw_tags, source_code)."""
    tags: list[str] = []
    code = None
    t = text.strip()
    changed = True
    while changed:
        changed = False
        m = TRAILING_TAG_RE.search(t)
        if m and is_tag_text(m.group("t")):
            tags.insert(0, m.group("t").strip())
            t = t[: m.start()].rstrip()
            changed = True
            continue
        m = LEADING_TAG_RE.match(t)
        if m and is_tag_text(m.group("t")):
            tags.append(m.group("t").strip())
            t = t[m.end():].lstrip()
            changed = True
    # a whole run of tag tokens (e.g. the header line of a coded bank)
    if t and is_tag_text(t) and not re.search(r"[?:]\s*$", t):
        for tok in t.split():
            if CODE_RE.match(tok):
                code = tok
        rest = " ".join(tok for tok in t.split() if not CODE_RE.match(tok))
        if rest:
            tags.append(rest)
        t = ""
    else:
        # a leading run of provenance tokens before the stem proper:
        # "AN-NEU-01-01 COMMON IPKA Batches 194 · 196 In performing ..."
        toks = t.split()
        k, strong, n_vocab = 0, False, 0
        while k < len(toks):
            tok = toks[k].strip(",;")
            low = tok.lower()
            if CODE_RE.match(tok):
                code = code or tok
                strong = True
            elif YEAR_RE.match(low) or low in ("batch", "batches"):
                strong = True
            elif tok.isupper() and low in _TAG_WORDS:
                n_vocab += 1
            elif re.fullmatch(r"\d{2,3}|[·•|/&,\-–]", tok) and k > 0:
                pass
            else:
                break
            k += 1
        if (strong or n_vocab >= 2) and k > 0:
            run = [x for x in toks[:k] if not CODE_RE.match(x.strip(",;"))]
            if run:
                tags.append(" ".join(run))
            t = " ".join(toks[k:])
            if t:
                t2, more, _ = split_tags(t)
                tags += more
                t = t2
    return t.strip(), tags, code


def normalize_tags(raw: list[str]) -> list[str]:
    out: list[str] = []

    def add(x):
        if x not in out:
            out.append(x)

    for r in raw:
        low = r.lower()
        for y in re.findall(r"(?<!\d)(19[5-9]\d|20[0-4]\d)(?!\d)", r):
            add(y)
        if re.search(r"\bdep(t|artment)?\.?\s*book\b", low):
            add("DEPT BOOK")
        for w, tag in (("ipka", "IPKA"), ("common", "COMMON"), ("formative", "FORMATIVE"),
                       ("summative", "SUMMATIVE"), ("midterm", "MIDTERM"), ("final", "FINAL"),
                       ("problem solving", "PROBLEM SOLVING"), ("quiz", "QUIZ")):
            if re.search(rf"\b{w}\b", low):
                add(tag)
        if re.search(r"\b(previous|past|old)\s+(years?|exams?)\b", low):
            add("PREVIOUS YEARS")
        m = re.search(r"\bbatch(?:es)?\b(.*)", low)
        if m:
            for b in re.findall(r"\b(\d{2,3})\b", m.group(1)):
                add(f"BATCH {b}")
    return out


SECTION_TAG_PATTERNS = [
    (re.compile(r"\bdep(t|artment)?\.?\s*book\b", re.I), "DEPT BOOK"),
    (re.compile(r"\b(previous|past|old)\s+(years?|exams?)\b", re.I), "PREVIOUS YEARS"),
    (re.compile(r"\bformative\b", re.I), "FORMATIVE"),
    (re.compile(r"\bproblem\s+solving\b", re.I), "PROBLEM SOLVING"),
    (re.compile(r"\bbatch\s*(\d{2,3})\b", re.I), "BATCH {0}"),
]


def section_tags(heading: Optional[str]) -> list[str]:
    if not heading:
        return []
    out = []
    for rx, tag in SECTION_TAG_PATTERNS:
        m = rx.search(heading)
        if m:
            out.append(tag.format(*m.groups()) if "{0}" in tag else tag)
    return out
