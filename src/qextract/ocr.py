"""OCR backends that return text WITH geometry.

Layout inference needs to know where text is, so plain-text OCR is not
enough. Backends, in order of preference:

  * rapidocr (pip install rapidocr onnxruntime) -- PP-OCR models via ONNX,
    CPU-only, runs fine on an 8GB M1. Line-level boxes + confidence.
  * tesseract binary (brew install tesseract) -- word boxes via TSV,
    grouped into lines. Used only if rapidocr is missing.

If neither is available, `get_engine()` returns None and the caller flags
the affected pages (`ocr_unavailable`) instead of inventing text.

Two generic quality steps live here because they need pixels:

  * re_recognize(): a box whose recognition confidence is low is
    re-recognised on a tight grayscale crop (fixes e.g. white-on-colour
    banners that the full-page pass garbles). The better-scoring reading
    wins; nothing is ever "corrected" by guessing.
  * recover_glyph_label(): option labels drawn as graphics (circled or
    boxed letters) are invisible to normal OCR. If an ink blob sits just
    left of a text box, its interior is recognised as a single character.
    Only a single letter A-H / digit with high confidence is accepted.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np


@dataclass
class OcrBox:
    x0: float
    y0: float
    x1: float
    y1: float
    text: str
    conf: float
    angle: float = 0.0  # degrees; boxes far from horizontal are watermarks/side tabs


class _RapidEngine:
    name = "rapidocr"

    def __init__(self) -> None:
        logging.getLogger("RapidOCR").setLevel(logging.ERROR)
        from rapidocr import RapidOCR  # type: ignore

        self._eng = RapidOCR()

    def page(self, img: np.ndarray) -> list[OcrBox]:
        res = self._eng(img, use_det=True, use_cls=True, use_rec=True)
        out: list[OcrBox] = []
        if res is None or res.boxes is None:
            return out
        for box, txt, sc in zip(res.boxes, res.txts, res.scores):
            box = np.asarray(box, dtype=float)
            (ax, ay), (bx, by) = box[0], box[1]
            angle = float(np.degrees(np.arctan2(by - ay, bx - ax)))
            out.append(
                OcrBox(
                    float(box[:, 0].min()), float(box[:, 1].min()),
                    float(box[:, 0].max()), float(box[:, 1].max()),
                    str(txt), float(sc), angle,
                )
            )
        return out

    def recognize(self, img: np.ndarray) -> tuple[str, float]:
        if img.ndim == 2:
            import cv2

            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        res = self._eng(img, use_det=False, use_cls=False, use_rec=True)
        if res is None or not res.txts:
            return "", 0.0
        return str(res.txts[0]), float(res.scores[0])


class _TesseractEngine:
    name = "tesseract"

    def __init__(self) -> None:
        if not shutil.which("tesseract"):
            raise RuntimeError("tesseract binary not found")

    def _run(self, img: np.ndarray, psm: str) -> str:
        import cv2

        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "i.png"
            cv2.imwrite(str(p), img)
            r = subprocess.run(
                ["tesseract", str(p), "-", "--psm", psm, "tsv"],
                capture_output=True, text=True, timeout=120,
            )
            return r.stdout

    def page(self, img: np.ndarray) -> list[OcrBox]:
        tsv = self._run(img, "3")
        lines: dict[tuple, list] = {}
        for row in tsv.splitlines()[1:]:
            f = row.split("\t")
            if len(f) < 12 or not f[11].strip():
                continue
            try:
                conf = float(f[10])
            except ValueError:
                continue
            key = (f[2], f[3], f[4])  # block, paragraph, line
            x, y, w, h = map(float, f[6:10])
            lines.setdefault(key, []).append((x, y, x + w, y + h, f[11], conf))
        out = []
        for words in lines.values():
            # split a tesseract "line" at large gaps so columns are not glued
            words.sort()
            cur = [words[0]]
            groups = [cur]
            for w in words[1:]:
                h = max(1.0, w[3] - w[1])
                if w[0] - cur[-1][2] > 2.5 * h:
                    cur = [w]
                    groups.append(cur)
                else:
                    cur.append(w)
            for g in groups:
                out.append(
                    OcrBox(
                        min(w[0] for w in g), min(w[1] for w in g),
                        max(w[2] for w in g), max(w[3] for w in g),
                        " ".join(w[4] for w in g),
                        float(np.mean([max(0.0, w[5]) for w in g])) / 100.0,
                    )
                )
        return out

    def recognize(self, img: np.ndarray) -> tuple[str, float]:
        tsv = self._run(img, "7")
        words, confs = [], []
        for row in tsv.splitlines()[1:]:
            f = row.split("\t")
            if len(f) >= 12 and f[11].strip():
                words.append(f[11])
                try:
                    confs.append(float(f[10]) / 100.0)
                except ValueError:
                    pass
        return " ".join(words), (float(np.mean(confs)) if confs else 0.0)


_ENGINE = None
_ENGINE_TRIED = False


def get_engine(preferred: str = "auto"):
    """Return a cached OCR engine or None if no backend is installed."""
    global _ENGINE, _ENGINE_TRIED
    if _ENGINE_TRIED:
        return _ENGINE
    _ENGINE_TRIED = True
    order = ["rapidocr", "tesseract"] if preferred == "auto" else [preferred]
    for name in order:
        try:
            _ENGINE = _RapidEngine() if name == "rapidocr" else _TesseractEngine()
            return _ENGINE
        except Exception:  # missing package/binary -> try next
            continue
    return None


def re_recognize(engine, gray: np.ndarray, box: OcrBox, scale: float = 1.0) -> OcrBox:
    """Re-read a low-confidence box from a tight crop; keep the better reading."""
    h, w = gray.shape[:2]
    pad = 4
    x0, y0 = max(0, int(box.x0) - pad), max(0, int(box.y0) - pad)
    x1, y1 = min(w, int(box.x1) + pad), min(h, int(box.y1) + pad)
    if x1 - x0 < 4 or y1 - y0 < 4:
        return box
    crop = gray[y0:y1, x0:x1]
    best_t, best_s = box.text, box.conf
    for im in (crop, 255 - crop):
        t, s = engine.recognize(im)
        if t and s > best_s + 0.05:
            best_t, best_s = t, s
    return OcrBox(box.x0, box.y0, box.x1, box.y1, best_t, best_s, box.angle)


_LABEL_CHARS = set("ABCDEFGHabcdefgh")


def read_dark_badges(engine, gray: np.ndarray, boxes: list[OcrBox]) -> list[OcrBox]:
    """Recover short text printed in light colour on small dark filled shapes
    (answer 'pills', numbered badges). Text detectors often skip these; each
    unread solid dark blob of text-like size is recognised on an inverted
    crop. Returns only confident readings."""
    import cv2

    if not boxes:
        return []
    th = float(np.median([b.y1 - b.y0 for b in boxes]))
    dark = (gray < 120).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    found: list[OcrBox] = []
    for i in range(1, n):
        x, y, w, h, area = stats[i]
        if 0.7 * th <= h <= 3.0 * th and w > 6 * h and area >= 0.6 * w * h:
            # a dark banner: read the parts no text box covers (e.g. a white
            # question number at its left end)
            covered = sorted((max(x, int(b.x0)), min(x + w, int(b.x1))) for b in boxes
                             if b.y1 > y and b.y0 < y + h and b.x1 > x and b.x0 < x + w)
            cur = x + int(0.15 * h)
            gaps = []
            for a, b_ in covered + [(x + w, x + w)]:
                if a - cur >= 0.6 * th:
                    gaps.append((cur, a))
                cur = max(cur, b_)
            for gx0, gx1 in gaps[:3]:
                crop = gray[y + int(0.1 * h): y + h - int(0.1 * h), gx0:gx1]
                if crop.size == 0 or (crop > 160).mean() < 0.03:
                    continue  # no light ink in this stretch
                inv = cv2.copyMakeBorder(255 - crop, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=int(np.median(255 - crop)))
                t, sc = engine.recognize(cv2.resize(inv, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC))
                t = t.strip()
                if t and sc >= 0.8 and len(found) < 400:
                    found.append(OcrBox(float(gx0), float(y), float(gx1), float(y + h), t, sc))
            continue
        if not (0.7 * th <= h <= 3.0 * th and 0.6 * h <= w <= 6 * h):
            continue
        if area < 0.5 * w * h:  # must be a filled shape, not a glyph outline
            continue
        if any(not (x + w < b.x0 or x > b.x1 or y + h < b.y0 or y > b.y1) for b in boxes):
            continue
        readings = []
        for fx in (0.15, 0.22):
            crop = 255 - gray[y + int(0.08 * h): y + h - int(0.08 * h), x + int(fx * w): x + w - int(fx * w)]
            if crop.size == 0:
                continue
            crop = cv2.copyMakeBorder(crop, 10, 10, 10, 10, cv2.BORDER_CONSTANT, value=int(np.median(crop)))
            for sc in (1, 2):
                t, sc_ = engine.recognize(cv2.resize(crop, None, fx=sc, fy=sc, interpolation=cv2.INTER_CUBIC))
                t = t.strip().strip("()[]{}【】「」|")
                readings.append((t, sc_))
        texts = {t.upper() for t, _ in readings if t}
        if len(texts) != 1:
            continue
        t = texts.pop()
        conf = max(sc_ for _, sc_ in readings)
        # a short reading that every crop agrees on is accepted at lower confidence
        if conf >= 0.8 or (len(t) <= 2 and len(readings) >= 3 and conf >= 0.55):
            if len(found) < 400:
                found.append(OcrBox(float(x), float(y), float(x + w), float(y + h), t, conf))
    return found


def recover_glyph_label(engine, gray: np.ndarray, x0: float, y0: float, x1: float,
                        y1: float, occupied: list[tuple]) -> Optional[tuple[str, float]]:
    """Look for a graphical label (circled/boxed letter) just left of a box.

    Coordinates are pixel coordinates of `gray`. `occupied` holds pixel
    boxes of other recognised text, so a neighbouring word is never
    mistaken for a label. Returns (letter, confidence, glyph_box) or None;
    the caller resolves glyphs claimed by several boxes (assign_glyphs).
    """
    import cv2

    h = max(4.0, y1 - y0)
    H, W = gray.shape[:2]
    rx0 = int(max(0, x0 - 2.6 * h))
    rx1 = int(max(0, x0 - 1))
    ry0 = int(max(0, y0 - 1.1 * h))
    ry1 = int(min(H, y1 + 1.1 * h))
    if rx1 - rx0 < 4 or ry1 - ry0 < 4:
        return None
    region = gray[ry0:ry1, rx0:rx1]
    bg = float(np.median(region))
    ink = (np.abs(region.astype(np.int16) - bg) > 60).astype(np.uint8)
    if ink.mean() < 0.01:
        return None
    n, labels, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    best = None
    for i in range(1, n):
        cx, cy, cw, ch, area = stats[i]
        if ch < 0.6 * h or ch > 2.4 * h or cw < 0.5 * ch or cw > 1.8 * ch:
            continue
        gx0, gy0 = rx0 + cx, ry0 + cy
        gx1, gy1 = gx0 + cw, gy0 + ch
        if x0 - gx1 > 1.4 * h:  # too far from the text it would label
            continue
        if any(not (gx1 < a or gx0 > c or gy1 < b or gy0 > d) for a, b, c, d in occupied):
            continue
        if best is None or gx1 > best[2]:
            best = (gx0, gy0, gx1, gy1, (labels[cy:cy + ch, cx:cx + cw] == i).astype(np.uint8))
    if best is None:
        return None
    gx0, gy0, gx1, gy1, comp = best
    # Only enclosed glyphs (a ring or box around a letter) are accepted:
    # an open shape (the rounded end of a banner, a bracket, a bullet) has
    # no interior and would otherwise read as "C" or "D".
    padded = cv2.copyMakeBorder(comp, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    inv = (1 - padded).astype(np.uint8)
    ffmask = np.zeros((inv.shape[0] + 2, inv.shape[1] + 2), np.uint8)
    cv2.floodFill(inv, ffmask, (0, 0), 0)  # everything reachable from outside
    hole = int(inv.sum())  # background pixels enclosed by the glyph
    if hole < 0.25 * comp.size:
        return None
    glyph = gray[gy0:gy1, gx0:gx1]
    gh, gw = glyph.shape
    best_read = ("", 0.0)
    for f in (0.2, 0.25):
        inner = glyph[int(gh * f): int(gh * (1 - f)), int(gw * f): int(gw * (1 - f))]
        if inner.size == 0:
            continue
        im = cv2.copyMakeBorder(inner, 12, 12, 12, 12, cv2.BORDER_CONSTANT, value=int(bg))
        im = cv2.resize(im, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        t, s = engine.recognize(im)
        t = t.strip().strip("()[]{}.")
        if len(t) == 1 and t in _LABEL_CHARS and s > best_read[1]:
            best_read = (t, s)
    t, s = best_read
    if t and s >= 0.8:
        return t.upper(), s, (gx0, gy0, gx1, gy1)
    return None


def assign_glyphs(claims: list[tuple]) -> dict[int, str]:
    """claims: (item_id, item_y0, item_y1, letter, glyph_box). A glyph that
    sits beside a wrapped (multi-line) text is seen from several lines; it
    belongs to the line whose vertical centre is closest to the glyph's,
    and on a tie (glyph centred on a two-line item) to the upper line --
    the first line of the item it labels."""
    by_glyph: dict[int, list] = {}
    centers: list[tuple] = []
    for c in claims:
        gb = c[4]
        cx, cy, size = (gb[0] + gb[2]) / 2, (gb[1] + gb[3]) / 2, max(gb[2] - gb[0], gb[3] - gb[1])
        for k, (kx, ky, ks) in enumerate(centers):
            if abs(kx - cx) < 0.5 * ks and abs(ky - cy) < 0.5 * ks:
                by_glyph[k].append(c)
                break
        else:
            centers.append((cx, cy, size))
            by_glyph[len(centers) - 1] = [c]
    out: dict[int, str] = {}
    for cs in by_glyph.values():
        gy = (cs[0][4][1] + cs[0][4][3]) / 2
        gh = cs[0][4][3] - cs[0][4][1]
        def dist(c):
            return abs((c[1] + c[2]) / 2 - gy)
        best_d = min(dist(c) for c in cs)
        near = [c for c in cs if dist(c) <= best_d + 0.25 * gh]
        winner = min(near, key=lambda c: c[1])
        out[winner[0]] = winner[3]
    return out
