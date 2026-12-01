"""Layout-independent PDF question extraction (replaces main.py +
segmentation.py / adaptive_segmentation.py for PDFs).

    cd src
    python extract_questions.py                      # all PDFs in ../input
    python extract_questions.py --only "Neck"        # file names containing "Neck"
    python extract_questions.py --force              # re-extract even if unchanged

Writes, per PDF:
    ../questions/DOC-<hash>.questions.json   QuestionDocument (read by ai_parser.py,
                                             answer_check.py, review_server.py)
    ../output/DOC-<hash>.json                SourceDocument: page text in reading order
                                             + page renders for pages with flagged
                                             questions (review_server --source-dir)
    ../output/DOC-<hash>.layout.txt          (--debug-layout) every visual row as read

Idempotent: a document is skipped when its questions file was produced
from the same file hash by the same extractor version (use --force).
OCR: `pip install rapidocr onnxruntime` (preferred) or `brew install tesseract`.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

from hashing import hash_file
from qextract import EXTRACTOR_VERSION
from qextract.build import build_document
from qextract.layout import analyze_pdf
from qextract.structure import infer
from schemas import ExtractionMethod, FileType, PageExtraction, SourceDocument


def _source_document(layout, doc_id, path, file_hash, qd, render_dir: Path, render: bool) -> SourceDocument:
    import pymupdf

    flagged_pages = {p for q in qd.questions if q.anomalies for s in q.source_spans for p in s.pages}
    pages = []
    pdf = pymupdf.open(path) if render else None
    for pl in layout.pages:
        text = "\n".join(r.text for r in pl.rows if not r.furniture)
        img = None
        if pdf is not None and pl.number in flagged_pages:
            render_dir.mkdir(parents=True, exist_ok=True)
            img = render_dir / f"{doc_id}_p{pl.number:04d}.png"
            if not img.exists():
                pdf[pl.number - 1].get_pixmap(dpi=110).save(str(img))
        method = {"text": ExtractionMethod.PDF_TEXT, "ocr": ExtractionMethod.PDF_PAGE_OCR,
                  "empty": ExtractionMethod.PENDING_VISION}[pl.mode]
        pages.append(PageExtraction(
            page=pl.number, text=text, extraction_method=method,
            confidence=1.0 if pl.mode == "text" else (0.8 if pl.mode == "ocr" else 0.0),
            char_count=len(text), rendered_image_path=str(img) if img else None,
        ))
    sd = SourceDocument(
        document_id=doc_id, original_filename=path.name, original_path=str(path),
        file_type=FileType.PDF, file_hash=file_hash, subject=qd.subject, topic=qd.topic, pages=pages,
    )
    sd.compute_rollup()
    return sd


def _dump_layout(layout, out: Path) -> None:
    lines = []
    for pl in layout.pages:
        lines.append(f"===== page {pl.number} ({pl.mode})")
        for r in pl.rows:
            tag = "F" if r.furniture else " "
            src = "".join("o" if s.src == "ocr" else "t" for s in r.segs)
            lines.append(f"{tag} {r.ref:>12} {r.leaf:6} x{r.x0:5.0f} y{r.y0:5.0f} s{r.size:4.1f} {src:5} | {r.text}")
    out.write_text("\n".join(lines), encoding="utf-8")


def process(path: Path, args) -> dict:
    file_hash = hash_file(path)
    doc_id = f"DOC-{file_hash[:12]}"
    qpath = args.output / f"{doc_id}.questions.json"
    if qpath.exists():
        try:
            old = json.loads(qpath.read_text(encoding="utf-8"))
        except Exception:
            old = {}
        if not old.get("extractor_version") and not args.replace_old:
            # written by the old segmentation.py: question ids differ, and a
            # reviewed/ copy may hold human decisions keyed on those ids
            return {"file": path.name, "doc": doc_id,
                    "status": (f"skipped: {qpath.name} was made by the old segmentation "
                               "(different question ids; reviewed/ decisions are keyed on them). "
                               "Re-run with --replace-old to replace it.")}
        if (not args.force and old.get("extractor_version") == EXTRACTOR_VERSION
                and old.get("file_hash") == file_hash):
            return {"file": path.name, "status": "skipped (unchanged)", "doc": doc_id}
    t0 = time.time()
    layout = analyze_pdf(str(path), ocr=args.ocr, supplement_ocr=not args.no_ocr_supplement,
                         progress=(lambda i, n: print(f"\r  page {i}/{n}", end="", flush=True)) if args.verbose else None)
    if args.verbose:
        print()
    inf = infer(layout)
    qd = build_document(layout, inf, doc_id, path, args.input, file_hash)
    args.output.mkdir(parents=True, exist_ok=True)
    qpath.write_text(qd.model_dump_json(indent=2), encoding="utf-8")
    if args.source_out:
        args.source_out.mkdir(parents=True, exist_ok=True)
        sd = _source_document(layout, doc_id, path, file_hash, qd, args.source_out / "_renders", not args.no_render)
        (args.source_out / f"{doc_id}.json").write_text(sd.model_dump_json(indent=2), encoding="utf-8")
        if args.debug_layout:
            _dump_layout(layout, args.source_out / f"{doc_id}.layout.txt")
    n = len(qd.questions)
    answered = sum(1 for q in qd.questions if q.source_answer)
    flagged = sum(1 for q in qd.questions if q.anomalies)
    return {
        "file": path.name, "status": "ok", "doc": doc_id, "questions": n, "chapters": len(qd.chapters),
        "answered": answered, "flagged": flagged, "unmatched_key": len(qd.unmatched_answer_key_entries),
        "doc_anomalies": qd.document_anomalies, "seconds": round(time.time() - t0, 1),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--input", type=Path, default=Path("../input"))
    ap.add_argument("--output", type=Path, default=Path("../questions"))
    ap.add_argument("--source-out", type=Path, default=Path("../output"),
                    help="where SourceDocument JSON + page renders go (for review_server --source-dir)")
    ap.add_argument("--only", default=None, help="process only files whose name contains this text")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--replace-old", action="store_true",
                    help="overwrite questions files produced by the old segmentation.py")
    ap.add_argument("--ocr", default="auto", choices=["auto", "rapidocr", "tesseract", "none"])
    ap.add_argument("--no-ocr-supplement", action="store_true",
                    help="do not OCR text inside images on pages that have a text layer (faster)")
    ap.add_argument("--no-render", action="store_true")
    ap.add_argument("--debug-layout", action="store_true")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    files = sorted(p for p in args.input.rglob("*") if p.suffix.lower() == ".pdf")
    if args.only:
        files = [p for p in files if args.only.lower() in p.name.lower()]
    if not files:
        print(f"no PDFs under {args.input}")
        return 1
    results = []
    for p in files:
        print(f"[{p.name}]")
        try:
            r = process(p, args)
        except Exception as e:  # one bad file never stops the batch
            traceback.print_exc()
            r = {"file": p.name, "status": f"failed: {e!r}"}
        results.append(r)
        if r.get("status") == "ok":
            print(f"  {r['questions']} questions in {r['chapters']} chapters, {r['answered']} with answers, "
                  f"{r['flagged']} flagged, {r['unmatched_key']} unmatched key entries ({r['seconds']}s)")
            for a in r["doc_anomalies"][:8]:
                print(f"  ! {a}")
        else:
            print(f"  {r['status']}")
    return 0 if all(r.get("status", "").startswith(("ok", "skipped")) for r in results) else 2


if __name__ == "__main__":
    sys.exit(main())
