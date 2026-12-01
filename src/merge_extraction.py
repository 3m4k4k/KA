"""Bring a re-extracted document into ../reviewed WITHOUT losing work.

Re-running ai_parser.py the normal way (../questions -> ../reviewed)
rebuilds every reviewed file from scratch and throws away human review
decisions and answer_check results. After an extraction fix, use this
instead:

    cd src
    python extract_questions.py --only "Histology" --force
    python merge_extraction.py --only "Histology"          # --dry-run first if you like
    python ai_parser.py --input ../reviewed --output ../reviewed
    python answer_check.py

For each document in --questions whose filename matches --only, the
fresh extraction becomes the new record, and per question_id this is
carried over from the existing reviewed copy:

  * human review (verified_answer, verified_at, verification_note,
    duplicate_of_question_id, verified_question_text, verified_options,
    verified_matching_pairs, structural_reviewed_at) -- always. If the
    extracted content under a human decision changed, it is listed so
    you can look again.
  * ai_* -- only when the extracted content (text, options, pairs,
    source_answer, anomalies) is unchanged. Otherwise it is left empty
    and the in-place ai_parser run above reviews just those questions.
  * check_* -- always. answer_check.py fingerprints what it checked and
    re-checks any question whose text/options/answer no longer match,
    so carrying a stale check over is harmless.

A question that existed before but is gone from the new extraction is
reported; if it held a human decision, nothing is written unless you
pass --allow-dropped. The previous reviewed file is kept under
reviewed/_backups/.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from question_schemas import QuestionDocument, QuestionRecord  # noqa: E402

HUMAN_FIELDS = (
    "verified_answer",
    "verified_at",
    "verification_note",
    "duplicate_of_question_id",
    "verified_question_text",
    "verified_options",
    "verified_matching_pairs",
    "structural_reviewed_at",
)
AI_FIELDS = ("ai_confidence", "ai_concerns", "ai_notes", "ai_model_used", "ai_reviewed_at")


def _check_fields() -> list[str]:
    return [f for f in QuestionRecord.model_fields if f.startswith("check_")]


def content_key(q: QuestionRecord) -> str:
    """What the AI parser judged: if any of this changed, its verdict is stale."""
    return json.dumps(
        [
            q.question_text,
            [[o.label, o.text] for o in q.options],
            [m.model_dump() for m in q.matching_pairs],
            q.source_answer,
            sorted(q.anomalies),
        ],
        ensure_ascii=False,
        default=str,
    )


def has_human_decision(q: QuestionRecord) -> bool:
    return q.verified_at is not None or q.structural_reviewed_at is not None


def merge(new: QuestionDocument, old: QuestionDocument) -> tuple[QuestionDocument, dict]:
    old_by_id = {q.question_id: q for q in old.questions}
    new_ids = {q.question_id for q in new.questions}
    check_fields = _check_fields()
    report = {
        "kept_ai": 0, "needs_ai": [], "human_carried": 0,
        "human_content_changed": [], "added": [], "dropped": [], "dropped_with_decision": [],
        "answer_changed": [],
    }

    for q in new.questions:
        prev = old_by_id.get(q.question_id)
        if prev is None:
            report["added"].append(q.question_id)
            report["needs_ai"].append(q.question_id)
            continue
        same = content_key(q) == content_key(prev)
        for f in HUMAN_FIELDS:
            setattr(q, f, getattr(prev, f))
        if has_human_decision(prev):
            report["human_carried"] += 1
            if not same:
                report["human_content_changed"].append(q.question_id)
        for f in check_fields:
            setattr(q, f, getattr(prev, f))
        if same:
            for f in AI_FIELDS:
                setattr(q, f, getattr(prev, f))
            report["kept_ai"] += 1
        else:
            report["needs_ai"].append(q.question_id)
            if q.source_answer != prev.source_answer:
                report["answer_changed"].append((q.question_id, prev.source_answer, q.source_answer))

    for qid, prev in old_by_id.items():
        if qid not in new_ids:
            report["dropped"].append(qid)
            if has_human_decision(prev):
                report["dropped_with_decision"].append(qid)
    return new, report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--questions", type=Path, default=Path("../questions"), help="fresh extract_questions.py output")
    ap.add_argument("--reviewed", type=Path, default=Path("../reviewed"))
    ap.add_argument("--only", required=True, help="merge only documents whose original filename contains this text")
    ap.add_argument("--dry-run", action="store_true", help="report what would change, write nothing")
    ap.add_argument("--allow-dropped", action="store_true",
                    help="write even if a question holding a human decision disappeared")
    args = ap.parse_args()

    paths = sorted(args.questions.glob("DOC-*.json"))
    matched = 0
    status = 0
    for p in paths:
        new = QuestionDocument(**json.loads(p.read_text()))
        if args.only.lower() not in (new.original_filename or "").lower():
            continue
        matched += 1
        target = args.reviewed / p.name
        print(f"[{new.original_filename}] {p.name}")
        if not target.exists():
            print("  no reviewed copy yet -- copying the fresh extraction as is")
            if not args.dry_run:
                args.reviewed.mkdir(parents=True, exist_ok=True)
                shutil.copy2(p, target)
            continue

        old = QuestionDocument(**json.loads(target.read_text()))
        merged, r = merge(new, old)
        print(f"  questions: {len(old.questions)} -> {len(merged.questions)}")
        print(f"  AI review kept: {r['kept_ai']}   to re-review (content changed or new): {len(r['needs_ai'])}")
        print(f"  human decisions carried: {r['human_carried']}")
        for qid, a, b in r["answer_changed"]:
            print(f"    source_answer {qid}: {a or '-'} -> {b or '-'}")
        for qid in r["human_content_changed"]:
            print(f"  ! reviewed earlier but its extracted content changed -- look again: {qid}")
        if r["added"]:
            print(f"  new questions: {', '.join(r['added'])}")
        if r["dropped"]:
            print(f"  ! no longer extracted: {', '.join(r['dropped'])}")
        if r["dropped_with_decision"] and not args.allow_dropped:
            print("  !! questions holding human decisions would be dropped: "
                  f"{', '.join(r['dropped_with_decision'])}\n"
                  "     nothing written for this document (re-run with --allow-dropped to accept)")
            status = 2
            continue
        if args.dry_run:
            print("  (dry run, nothing written)")
            continue
        backup_dir = args.reviewed / "_backups"
        backup_dir.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        shutil.copy2(target, backup_dir / f"{p.stem}.{stamp}.json")
        target.write_text(json.dumps(merged.model_dump(), indent=2, default=str))
        print(f"  written (previous version in {backup_dir.name}/)")

    if not matched:
        print(f"no document in {args.questions} matches --only {args.only!r}")
        return 1
    return status


if __name__ == "__main__":
    sys.exit(main())
