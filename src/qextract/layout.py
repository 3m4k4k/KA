"""PDF -> positioned, styled text in reading order.

Output is a DocLayout: per page, a list of visual Rows; each Row is a list
of Segs (a run of text with a bounding box and style). Every later stage
works on these rows, never on flattened page text -- position, columns,
row alignment and style are exactly the signals that identify structure
without knowing a layout in advance.

Generic steps (no per-document rules):

1. Text layer: PyMuPDF character boxes, split into segments at large
   horizontal gaps (so "a) X     b) Y" or a side-column answer letter
   become separate segments).
2. OCR: pages without a usable text layer are OCR'd with boxes; on pages
   that do have one, text that lives in images / vector art (banners,
   headings, key tables pasted as pictures) is recovered by OCR and kept
   only where it does not overlap the text layer.
3. Furniture: text repeated on many pages at the same height (running
   headers/footers, watermarks, page numbers) and vertical side tabs are
   marked, not deleted.
4. Reading order: column gutters are detected from where text is absent;
   full-width lines split the page into bands; each band is read column
   by column. Within a column, segments sharing a baseline form a Row.
"""

from __future__ import annotations

import re
import statistics
from collections import defaultdict
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from . import ocr as ocrmod

_LIGATURES = str.maketrans({
    "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl",
    " ": " ", " ": " ", "​": "", " ": " ", " ": " ",
    "‐": "-", "‑": "-", "": "•",
})


def clean_text(t: str) -> str:
    t = t.translate(_LIGATURES)
    return re.sub(r"\s+", " ", t).strip()


@dataclass
class Seg:
    page: int
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    size: float = 10.0
    bold: bool = False
    color: int = 0
    src: str = "text"  # text | ocr
    conf: float = 1.0
    upside_down: bool = False
    glyph_label: Optional[str] = None  # recovered graphical option label
    furniture: bool = False
    rotated: bool = False

    @property
    def w(self) -> float:
        return self.x1 - self.x0

    @property
    def h(self) -> float:
        return self.y1 - self.y0

    @property
    def yc(self) -> float:
        return (self.y0 + self.y1) / 2

    @property
    def full_text(self) -> str:
        if self.glyph_label:
            return f"{self.glyph_label}) {self.text}"
        return self.text


@dataclass
class Row:
    page: int
    segs: list[Seg]
    leaf: str = ""  # id of the column region the row was read from
    index: int = -1  # global position in the document

    @property
    def text(self) -> str:
        return " ".join(s.full_text for s in self.segs).strip()

    @property
    def x0(self) -> float:
        return min(s.x0 for s in self.segs)

    @property
    def x1(self) -> float:
        return max(s.x1 for s in self.segs)

    @property
    def y0(self) -> float:
        return min(s.y0 for s in self.segs)

    @property
    def y1(self) -> float:
        return max(s.y1 for s in self.segs)

    @property
    def size(self) -> float:
        return max(s.size for s in self.segs)

    @property
    def bold(self) -> bool:
        return all(s.bold for s in self.segs)

    @property
    def furniture(self) -> bool:
        return all(s.furniture for s in self.segs)

    @property
    def ref(self) -> str:
        return f"p{self.page}:r{self.index}"


@dataclass
class PageLayout:
    number: int
    width: float
    height: float
    mode: str  # text | ocr | empty
    rows: list[Row] = field(default_factory=list)
    ocr_used: bool = False
    notes: list[str] = field(default_factory=list)


@dataclass
class DocLayout:
    path: str
    pages: list[PageLayout]
    ocr_engine: Optional[str]
    warnings: list[str] = field(default_factory=list)

    @property
    def rows(self) -> list[Row]:
        return [r for p in self.pages for r in p.rows]

    def page(self, n: int) -> PageLayout:
        return self.pages[n - 1]


# --------------------------------------------------------------------------
# 1. text layer
# --------------------------------------------------------------------------

def _text_layer_segs(page, pno: int) -> list[Seg]:
    out: list[Seg] = []
    raw = page.get_text("rawdict", flags=0)
    for block in raw.get("blocks", []):
        if block.get("type") != 0:
            continue
        for line in block["lines"]:
            dx, dy = line.get("dir", (1.0, 0.0))
            vertical = abs(dy) > 0.5
            upside = dx < -0.5
            chars = []
            for sp in line["spans"]:
                for ch in sp["chars"]:
                    chars.append((ch, sp))
            if not chars:
                continue
            # split at large gaps between consecutive visible characters
            groups: list[list] = [[]]
            last_x1 = None
            for ch, sp in chars:
                c = ch["c"]
                x0, y0, x1, y1 = ch["bbox"]
                if upside:
                    x0, x1 = -x1, -x0  # logical order runs right-to-left on the page
                if c.strip() and last_x1 is not None and not vertical:
                    if x0 - last_x1 > max(1.0, sp["size"]) * 1.0:
                        groups.append([])
                groups[-1].append((ch, sp))
                if c.strip():
                    last_x1 = x1
            for g in groups:
                text = clean_text("".join(ch["c"] for ch, _ in g))
                if not text:
                    continue
                vis = [(ch, sp) for ch, sp in g if ch["c"].strip()]
                bx = [ch["bbox"] for ch, _ in vis]
                sizes = [sp["size"] for _, sp in vis]
                bold_n = sum(1 for _, sp in vis if (sp["flags"] & 16) or "bold" in sp["font"].lower()
                             or "black" in sp["font"].lower() or "heavy" in sp["font"].lower())
                colors = [sp["color"] for _, sp in vis]
                out.append(Seg(
                    page=pno,
                    x0=min(b[0] for b in bx), y0=min(b[1] for b in bx),
                    x1=max(b[2] for b in bx), y1=max(b[3] for b in bx),
                    text=text,
                    size=round(statistics.median(sizes), 1),
                    bold=bold_n >= 0.6 * len(vis),
                    color=max(set(colors), key=colors.count),
                    src="text", upside_down=upside, rotated=vertical,
                ))
    return out


# --------------------------------------------------------------------------
# 2. OCR
# --------------------------------------------------------------------------

def _render_gray(page, dpi: int) -> np.ndarray:
    import cv2

    pix = page.get_pixmap(dpi=dpi, alpha=False)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
    if pix.n == 1:
        return img.copy()
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)


def _ocr_segs(engine, gray: np.ndarray, pno: int, scale: float,
              text_segs: list[Seg], supplement: bool, min_conf: float) -> list[Seg]:
    import cv2

    boxes = engine.page(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR))
    boxes += ocrmod.read_dark_badges(engine, gray, boxes)
    out: list[Seg] = []
    occupied = [(b.x0, b.y0, b.x1, b.y1) for b in boxes]
    occupied += [(s.x0 * scale, s.y0 * scale, s.x1 * scale, s.y1 * scale) for s in text_segs]
    for b in boxes:
        if abs(b.angle) > 8:  # diagonal watermark / rotated tab
            continue
        if b.conf < 0.9:
            b = ocrmod.re_recognize(engine, gray, b)
        text = clean_text(b.text)
        if sum(c.isalnum() for c in text) < 1:
            continue
        if supplement:
            area = max(1.0, (b.x1 - b.x0) * (b.y1 - b.y0))
            inter = 0.0
            for s in text_segs:
                ix = min(b.x1, s.x1 * scale) - max(b.x0, s.x0 * scale)
                iy = min(b.y1, s.y1 * scale) - max(b.y0, s.y0 * scale)
                if ix > 0 and iy > 0:
                    inter += ix * iy
            if inter / area > 0.1:
                continue  # already covered by the text layer (or a watermark over it)
            if b.conf < min_conf or sum(c.isalpha() for c in text) < 2:
                continue
            crop = gray[max(0, int(b.y0)):int(b.y1) + 1, max(0, int(b.x0)):int(b.x1) + 1]
            if crop.size and float(np.percentile(crop, 5)) > 170:
                continue  # faint, low-contrast text: a watermark, not content
        seg = Seg(
            page=pno, x0=b.x0 / scale, y0=b.y0 / scale, x1=b.x1 / scale, y1=b.y1 / scale,
            text=text, size=round((b.y1 - b.y0) / scale * 0.75, 1), src="ocr", conf=round(b.conf, 3),
        )
        out.append(seg)
    out = _absorb_detached_labels(out)
    # graphical option labels (circled / boxed letters) left of OCR'd text
    _attach_glyphs(engine, gray, out, scale, occupied)
    return out


_DETACHED_LABEL = re.compile(r"^[\(\[]?([A-Ha-h])[\)\]\.]?$")


def _absorb_detached_labels(segs: list[Seg]) -> list[Seg]:
    """OCR often returns a label ("B", "(c)") as its own box, separate from
    the option text to its right. Such a box becomes the label of the text
    it introduces: the nearest box to its right on the same line(s) that
    starts with a word. Isolated letters with nothing to their right (e.g.
    answers in a side column) are left alone."""
    out = list(segs)
    drop = set()
    for i, s in enumerate(segs):
        m = _DETACHED_LABEL.match(s.text.strip())
        if not m:
            continue
        h = max(1.0, s.h)
        best = None
        for j, t in enumerate(segs):
            if j == i or t.glyph_label or t.x0 < s.x1 - 0.2 * h or t.x0 - s.x1 > 2.5 * h:
                continue
            if not re.match(r"^[^\W\d_]", t.text) or len(t.text) < 4:
                continue
            ov = min(s.y1, t.y1) - max(s.y0, t.y0)
            if ov < 0.4 * min(s.h, t.h) and not (t.y0 - h <= s.yc <= t.y1 + h):
                continue
            key = (abs(t.yc - s.yc) // (0.6 * h), t.y0)
            if best is None or key < best[0]:
                best = (key, j)
        if best is not None:
            segs[best[1]].glyph_label = m.group(1).upper()
            drop.add(i)
    return [s for k, s in enumerate(out) if k not in drop]


def _attach_glyphs(engine, gray: np.ndarray, segs: list[Seg], scale: float, occupied: list[tuple]) -> None:
    claims = []
    for i, s in enumerate(segs):
        if s.rotated or s.upside_down or len(s.text) < 2:
            continue
        if re.match(r"^\(?[A-Ha-h1-9]{1,2}[\.\)\-:]", s.text):
            continue
        me = (s.x0 * scale, s.y0 * scale, s.x1 * scale, s.y1 * scale)
        others = [o for o in occupied if not (abs(o[0] - me[0]) < 1 and abs(o[1] - me[1]) < 1)]
        got = ocrmod.recover_glyph_label(engine, gray, *me, others)
        if got:
            claims.append((i, me[1], me[3], got[0], got[2]))
    for i, letter in ocrmod.assign_glyphs(claims).items():
        segs[i].glyph_label = letter


def _glyph_labels_for_text_segs(engine, gray: np.ndarray, segs: list[Seg], scale: float,
                                extra_occupied: list[Seg]) -> None:
    occ = [(s.x0 * scale, s.y0 * scale, s.x1 * scale, s.y1 * scale) for s in segs + extra_occupied]
    _attach_glyphs(engine, gray, segs, scale, occ)


# --------------------------------------------------------------------------
# 3. furniture
# --------------------------------------------------------------------------

_PAGE_NO = re.compile(r"^\W*(page\s*)?\d{1,4}(\s*(\||/|of)\s*(\d+|p\s*a\s*g\s*e))?\W*$", re.I)


def _furniture_key(text: str) -> str:
    t = re.sub(r"\d+", "0", text.lower())  # page numbers etc. vary; the rest repeats
    return re.sub(r"[\s\W_]+", "", t)


def mark_furniture(pages: list[PageLayout], all_segs: dict[int, list[Seg]]) -> None:
    n_pages = len(pages)
    heights = {p.number: p.height for p in pages}
    body = [s.size for segs in all_segs.values() for s in segs if len(s.text) > 15]
    body_size = statistics.median(body) if body else 10.0
    by_key: dict[str, list[Seg]] = defaultdict(list)
    for pno, segs in all_segs.items():
        for s in segs:
            if s.rotated:
                s.furniture = True
                continue
            if re.fullmatch(r"\W*\d{1,4}\W*", s.text):
                continue  # bare numbers: handled by the page-number rule below
            k = _furniture_key(s.text)
            if len(k) >= 3:  # a lone letter/number is never a running header
                by_key[k].append(s)
    for k, segs in by_key.items():
        pages_hit = {s.page for s in segs}
        rel = [s.yc / heights[s.page] for s in segs]
        med = statistics.median(rel)
        consistent = [s for s, r in zip(segs, rel) if abs(r - med) < 0.04]
        hit = len({s.page for s in consistent})
        in_margin = med < 0.08 or med > 0.92
        # repeated text at a consistent height = running header/footer/watermark;
        # in the page margins three pages are enough (two could be a page the
        # source simply prints twice)
        need = 3 if in_margin else max(3, int(0.25 * n_pages + 0.999))
        short = max(len(x.text.split()) for x in segs) <= 6 and not re.search(r"[?:]\s*$", segs[0].text)
        small = statistics.median(x.size for x in segs) <= 1.15 * body_size
        if in_margin and short and small and (med < 0.07 or med > 0.93):
            need = 2  # a short running header at the very edge of the page
        if len(pages_hit) >= need and hit >= need:
            for s in consistent:
                s.furniture = True
    # page numbers: a margin number whose value tracks the page index
    offsets: dict[int, list[Seg]] = defaultdict(list)
    for p in pages:
        for s in all_segs.get(p.number, []):
            rel = s.yc / p.height
            m = _PAGE_NO.match(s.text)
            if (rel < 0.12 or rel > 0.88) and m:
                d = re.search(r"\d+", s.text)
                if d:
                    offsets[int(d.group()) - p.number].append(s)
    widths = {p.number: p.width for p in pages}
    for off, segs in offsets.items():
        # page numbers sit at the same place on most pages (books alternate
        # left/right, so places are counted separately); a question number at
        # the top of a column only coincides with the page index by chance
        places: dict[tuple, list[Seg]] = defaultdict(list)
        for x in segs:
            places[(round(x.yc / heights[x.page] * 20), round((x.x0 + x.x1) / 2 / widths[x.page] * 8))].append(x)
        hit = [x for grp in places.values() if len({y.page for y in grp}) >= 2 for x in grp]
        if len({x.page for x in hit}) >= max(2, int(0.4 * n_pages + 0.999)):
            for x in hit:
                x.furniture = True


# --------------------------------------------------------------------------
# 4. reading order
# --------------------------------------------------------------------------

def _wordy(t: str) -> bool:
    return len(re.findall(r"[^\W\d_]", t)) >= 6


def _gutter_ok(segs: list[Seg], narrow: list[Seg], g: float) -> Optional[float]:
    """Validity of a column split at x=g; returns a balance score or None."""
    left = [s for s in narrow if s.x1 <= g]
    right = [s for s in narrow if s.x0 >= g]

    def ok(side):
        # a real text column carries running text, not just table cells
        # (a number column and its letter column must never be split apart)
        return len(side) >= 3 and sum(1 for s in side if len(s.full_text) >= 15) >= 3

    def is_cell(x):
        return re.fullmatch(r"\(?\d{1,3}\)?|[A-Ha-h]|\d{1,3}\s*[-.):]?\s*[A-Ha-h]"
                            r"(\s+\d{1,3}\s*[-.):]?\s*[A-Ha-h])*", x.full_text.strip()) is not None

    def keyish(side):
        # an answer-key grid printed beside a column of questions. The grid
        # is judged by what sits around it, not by the whole side: a page
        # footer or a line far below the grid is not part of it (a key strip
        # of 7 cells + its title + "Dr. X" in the footer used to fail the
        # 85% test and glue the key onto the question beside it).
        side = [x for x in side if not x.furniture]
        cells = [x for x in side if is_cell(x)]
        if len(cells) < 4:
            return False
        ch = float(np.median([c.h for c in cells]))
        cy0, cy1 = min(c.y0 for c in cells), max(c.y1 for c in cells)
        near = [x for x in side if x.y1 > cy0 - 4 * ch and x.y0 < cy1 + 4 * ch]
        return len(cells) >= 0.85 * len(near)

    # each side of a real column layout starts questions of its own; an
    # option grid inside one column has every enumerator on its left side
    W = max(s.x1 for s in segs) - min(s.x0 for s in segs)

    def starts(side):
        # numbered lines that sit at the side's own left margin: a column
        # starts its questions at its left edge, an option grid never does
        edge = float(np.percentile([s.x0 for s in side], 5))
        n = 0
        for s in side:
            if s.x0 > edge + 0.06 * W:
                continue
            t = s.full_text.strip()
            m = re.match(r"^\(?(?:Q\s*)?\d{1,3}\s*[\.\)\-–:]?\s+(.*)$", t)
            if m and _wordy(m.group(1)):
                n += 1
            elif re.fullmatch(r"\(?(?:Q\s*)?\d{1,3}[\.\)\-–:]?", t):
                # a bare number box: the rest of its line must be text
                line = [o for o in segs if o is not s and o.x0 >= s.x1 - 1 and abs(o.yc - s.yc) < 0.6 * s.h]
                line.sort(key=lambda o: o.x0)
                # ("12 | B" key cells do not count: the neighbour is a lone letter)
                if line and line[0].x0 - s.x1 < 3 * s.h and len(re.findall(r"[^\W\d_]", line[0].full_text)) >= 2:
                    n += 1
        return n

    def beside(key_side, text_side):
        # the key grid must stand next to running text, not below it
        ky0, ky1 = min(x.y0 for x in key_side), max(x.y1 for x in key_side)
        rows_text = sum(1 for x in text_side if len(x.full_text) >= 15 and x.y1 > ky0 and x.y0 < ky1)
        # ...and the grid must not continue on the text side (a grid cut in two)
        cells_here = sum(1 for x in text_side if is_cell(x) and x.y1 > ky0 and x.y0 < ky1)
        return rows_text >= 2 and cells_here <= 1

    lt = ok(left) and starts(left) > 0
    rt = ok(right) and starts(right) > 0
    if not ((lt and rt) or (lt and keyish(right) and beside(right, left))
            or (rt and keyish(left) and beside(left, right))):
        return None
    cl = sum(len(s.full_text) for s in left)
    cr = sum(len(s.full_text) for s in right)
    if min(cl, cr) < 0.04 * (cl + cr):  # a short last column is still a column
        return None
    ly0, ly1 = min(s.y0 for s in left), max(s.y1 for s in left)
    ry0, ry1 = min(s.y0 for s in right), max(s.y1 for s in right)
    overlap = min(ly1, ry1) - max(ly0, ry0)
    if overlap < 0.3 * min(ly1 - ly0, ry1 - ry0):
        return None
    return min(cl, cr) / (cl + cr)


def _find_gutter(segs: list[Seg], x0: float, x1: float) -> Optional[float]:
    """The column gutter of a region: among all vertical stripes no (narrow)
    text crosses, the valid split that leaves the most balanced columns."""
    W = x1 - x0
    if W < 50:
        return None
    narrow = [s for s in segs if s.w < 0.55 * W]
    if len(narrow) < 6:
        return None
    n = int(W) + 2
    cov = np.zeros(n, dtype=np.int32)
    for s in narrow:
        a = max(0, int(s.x0 - x0))
        b = min(n - 1, int(s.x1 - x0) + 1)
        cov[a:b] += 1
    lo, hi = int(0.18 * W), int(0.82 * W)
    gaps = []
    i = lo
    while i < hi:
        if cov[i] == 0:
            j = i
            while j < hi and cov[j] == 0:
                j += 1
            if j - i >= max(6.0, 0.012 * W):
                gaps.append(x0 + (i + j) / 2)
            i = j
        else:
            i += 1
    best = None
    for g in gaps:
        score = _gutter_ok(segs, narrow, g)
        if score is not None and (best is None or score > best[0]):
            best = (score, g)
    return best[1] if best else None


def _rows_of(segs: list[Seg], leaf: str, pno: int) -> list[Row]:
    rows: list[Row] = []
    for s in sorted(segs, key=lambda s: (s.yc, s.x0)):
        placed = False
        for r in rows[-3:]:
            ry0, ry1 = r.y0, r.y1
            h = min(s.h, ry1 - ry0)
            ov = min(s.y1, ry1) - max(s.y0, ry0)
            ratio = max(s.h, ry1 - ry0) / max(0.1, h)
            def xov(o):  # OCR boxes of neighbouring words may overlap slightly
                return min(s.x1, o.x1) - max(s.x0, o.x0)
            if h > 0 and ov >= 0.5 * h and ratio <= 2.2 and all(
                    xov(o) <= min(0.5 * min(s.w, o.w), 0.8 * h) for o in r.segs):
                r.segs.append(s)
                r.segs.sort(key=lambda z: z.x0)
                placed = True
                break
        if not placed:
            rows.append(Row(page=pno, segs=[s], leaf=leaf))
    rows.sort(key=lambda r: (r.y0 + r.y1) / 2)
    return rows


def order_rows(segs: list[Seg], pno: int, x0: float, x1: float, leaf: str = "L", depth: int = 0) -> list[Row]:
    if not segs:
        return []
    g = _find_gutter(segs, x0, x1) if depth < 3 else None
    if g is None:
        return _rows_of(segs, leaf, pno)
    wide = sorted([s for s in segs if s.x0 < g < s.x1], key=lambda s: s.yc)
    rest = [s for s in segs if not (s.x0 < g < s.x1)]
    # a narrow box on the same text line as a full-width one belongs to its
    # row (e.g. a question number badge beside a full-width stem)
    attached: dict[int, list[Seg]] = defaultdict(list)
    for s in list(rest):
        for wi, w in enumerate(wide):
            h = min(s.h, w.h)
            ov = min(s.y1, w.y1) - max(s.y0, w.y0)
            near = (0 <= w.x0 - s.x1 < 3 * h) or (0 <= s.x0 - w.x1 < 3 * h)
            if h > 0 and ov >= 0.5 * h and near:
                attached[wi].append(s)
                rest.remove(s)
                break
    out: list[Row] = []
    cuts = [w.yc for w in wide] + [float("inf")]
    prev = float("-inf")
    for bi, cut in enumerate(cuts):
        band = [s for s in rest if prev <= s.yc < cut]
        left = [s for s in band if (s.x0 + s.x1) / 2 < g]
        right = [s for s in band if (s.x0 + s.x1) / 2 >= g]
        out += order_rows(left, pno, x0, g, f"{leaf}{bi}l", depth + 1)
        out += order_rows(right, pno, g, x1, f"{leaf}{bi}r", depth + 1)
        if bi < len(wide):
            out += _rows_of([wide[bi]] + attached.get(bi, []), f"{leaf}w{bi}", pno)
        prev = cut
    return out


def reorder(doc: DocLayout) -> DocLayout:
    """Recompute furniture and reading order from the segments already found (no OCR)."""
    page_segs = {}
    for pl in doc.pages:
        segs = [s for r in pl.rows for s in r.segs]
        ocr = _absorb_detached_labels([s for s in segs if s.src == "ocr"])
        page_segs[pl.number] = [s for s in segs if s.src != "ocr"] + ocr
        pl.rows = [Row(page=pl.number, segs=[s]) for s in page_segs[pl.number]]
    for segs in page_segs.values():
        for s in segs:
            s.furniture = False
    mark_furniture(doc.pages, page_segs)
    idx = 0
    for pl in doc.pages:
        segs = [s for r in pl.rows for s in r.segs]
        if segs:
            pl.rows = order_rows(segs, pl.number, min(s.x0 for s in segs), max(s.x1 for s in segs))
        for r in pl.rows:
            r.index = idx
            idx += 1
    return doc


# --------------------------------------------------------------------------
# driver
# --------------------------------------------------------------------------

def analyze_pdf(path: str, ocr: str = "auto", supplement_ocr: bool = True,
                ocr_dpi: int = 250, supplement_dpi: int = 150,
                progress=None) -> DocLayout:
    import pymupdf

    doc = pymupdf.open(path)
    engine = ocrmod.get_engine(ocr) if ocr != "none" else None
    warnings: list[str] = []
    pages: list[PageLayout] = []
    page_segs: dict[int, list[Seg]] = {}
    for i, page in enumerate(doc):
        pno = i + 1
        if progress:
            progress(pno, len(doc))
        W, H = page.rect.width, page.rect.height
        segs = _text_layer_segs(page, pno)
        visible = sum(len(s.text.replace(" ", "")) for s in segs if not s.rotated)
        pl = PageLayout(number=pno, width=W, height=H, mode="text")
        if visible < 25:
            pl.mode = "ocr"
            if engine is None:
                pl.mode = "empty"
                pl.notes.append("ocr_unavailable")
            else:
                gray = _render_gray(page, ocr_dpi)
                segs = [s for s in segs if s.rotated] + _ocr_segs(
                    engine, gray, pno, ocr_dpi / 72.0, [], supplement=False, min_conf=0.0)
                pl.ocr_used = True
        elif engine is not None and supplement_ocr:
            gray = _render_gray(page, supplement_dpi)
            scale = supplement_dpi / 72.0
            text_segs = [s for s in segs if not s.rotated]
            extra = _ocr_segs(engine, gray, pno, scale, segs, supplement=True, min_conf=0.85)
            _glyph_labels_for_text_segs(engine, gray, text_segs, scale, extra)
            segs += extra
            pl.ocr_used = bool(extra)
        page_segs[pno] = segs
        pages.append(pl)
    mark_furniture(pages, page_segs)
    idx = 0
    for pl in pages:
        segs = [s for s in page_segs[pl.number] if not s.rotated]
        if segs:
            x0 = min(s.x0 for s in segs)
            x1 = max(s.x1 for s in segs)
            pl.rows = order_rows(segs, pl.number, x0, x1)
        for r in pl.rows:
            r.index = idx
            idx += 1
    if engine is None and any(p.mode == "empty" for p in pages):
        warnings.append("ocr_unavailable: install `pip install rapidocr onnxruntime` (or tesseract) "
                        "to read image-only pages")
    return DocLayout(path=str(path), pages=pages, ocr_engine=getattr(engine, "name", None), warnings=warnings)
