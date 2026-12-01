"""
Answer-correctness + explanation stage -- Layer 5 (jury mode).

For every MCQ in the reviewed QuestionDocuments, several INDEPENDENT
models (the "jury", see providers.py) each answer the question BLIND --
none of them is shown the answer key -- and the votes are compared
with the key:

  confirmed         every juror picked the key                -> agrees
  majority          the key has the most votes, some dissent  -> agrees + concern jury_dissent
  key_likely_wrong  another option has more votes (>= 2)      -> DISAGREES
  contested         no clear winner                           -> DISAGREES + concern jury_split
  proposed          no key in the source; >= 2 jurors agree   -> proposal only
  no_consensus      no key in the source; jurors split        -> nothing proposed
  explained         a human already set verified_answer: that answer is
                    authoritative, so only an explanation is generated

Why blind and why several: a model that is shown the key tends to
agree with it (anchoring), which hides wrong keys; and one model's
disagreement is usually the model's mistake, not the key's (most keys
are right). Independent agreement between different model families is
what separates the two.

Results land in the additive check_* fields on QuestionRecord (plus
check_status / check_votes). source_answer, verified_answer, question
text, options and every ai_* field are never touched -- a disagreement
becomes a flag for the review UI, never an edit to the key.

check_explanation / check_why_others_wrong describe check_suggested_answer
(the jury's answer). They are stored only when that answer is settled
(confirmed / majority / proposed / explained) or is the jury's clear
pick against the key (key_likely_wrong -- then they explain the jury's
pick, which the reviewer can accept or reject). Contested questions get
no explanation until a human decides; after that the input fingerprint
changes and the next run explains the human's answer.

Design points kept from the single-model version
------------------------------------------------
  - Operates IN PLACE on --input (default ../reviewed). Idempotent and
    resumable via check_input_hash; --force redoes everything.
  - A juror reply that can't be parsed is retried once with a bigger
    budget, then dropped. A question with fewer than --min-votes usable
    votes is left unchecked (retried next run) -- silence is never
    recorded as a pass.
  - A juror that runs out of budget / credits is dropped for the rest of
    the run; the run stops cleanly when fewer than --min-votes jurors
    are left. Progress is saved as it goes.
  - MCQ only. fill_in_blank and matching are skipped (counted).

IMPORTANT: don't run this while review_server.py is running (both
rewrite whole document files; the last writer wins).

Keys: GROQ_API_KEY / NVIDIA_API_KEY / MISTRAL_API_KEY in the environment
or in question-bank-pipeline/.env. Jurors without a key are skipped.

Usage:
    python answer_check.py --dry-run                  # what would be checked, no API calls
    python answer_check.py                            # default jury
    python answer_check.py --jurors deepseek-v4-pro,kimi-k3,gpt-oss-120b
    python answer_check.py --only 20,47,56 --file Histology --limit 50
    python answer_check.py --list-jurors
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from groq_router import (  # noqa: E402
    AllModelsExhausted,
    CallResult,
    FatalAPIError,
    GroqRouter,
    RouterError,
    extract_json,
)
from providers import DEFAULT_JURY, JURORS, Juror, load_env, make_router  # noqa: E402
from question_schemas import Option, QuestionDocument, QuestionRecord, QuestionType  # noqa: E402

_COMMON = (
    "You are an expert examiner for a first-year medical school course "
    "(anatomy incl. embryology and neuroanatomy, histology, physiology, "
    "biochemistry). Use standard textbook knowledge (Gray's / Snell / "
    "Moore anatomy, Langman embryology, Junqueira histology, Guyton & "
    "Ganong physiology, Lippincott / Harper biochemistry). The question "
    "text was extracted by OCR, so it may contain typos, run-together "
    "words or stray characters -- read through those where the meaning "
    "is clear. Options like \"both a and b\" or \"all of the above\" are "
    "normal options.\n\n"
)

JUROR_SYSTEM_PROMPT = _COMMON + (
    "Answer the question yourself. Think it through carefully, checking "
    "each option against the facts before choosing.\n\n"
    "Respond with ONLY a JSON object, no markdown fences, in exactly this "
    "shape:\n"
    '{"answer": <option label, or null if no option is correct>, '
    '"confidence": <0.0-1.0>, '
    '"explanation": <1-2 sentences on why that option is right>, '
    '"why_others_wrong": {<label>: <short reason>, ...}, '
    '"concerns": [<short snake_case strings>]}\n\n'
    "'why_others_wrong' covers every option except the one you picked. "
    "Use these concern tags when they apply: garbled_option, stem_truncated, "
    "ambiguous_question, no_correct_option, multiple_correct_options. If "
    "the question is flawed, say so with a concern; still give your best "
    "answer unless truly no option is correct. Keep every string short."
)

EXPLAIN_SYSTEM_PROMPT = _COMMON + (
    "A faculty reviewer has confirmed the correct answer to this question. "
    "Write the explanation students will see.\n\n"
    "Respond with ONLY a JSON object, no markdown fences, in exactly this "
    "shape:\n"
    '{"explanation": <1-2 sentences on why the confirmed answer is right>, '
    '"why_others_wrong": {<label>: <short reason>, ...}, '
    '"doubt": <true only if you are confident the confirmed answer is factually wrong>, '
    '"concerns": [<short snake_case strings>]}\n\n'
    "'why_others_wrong' covers every option except the confirmed one. "
    "Keep every string short and factually precise."
)

# concerns that mean "this question itself is flawed"
_QUESTION_FLAWS = {"garbled_option", "stem_truncated", "ambiguous_question",
                   "no_correct_option", "multiple_correct_options"}


# ---------------------------------------------------------------------------
# Record helpers
# ---------------------------------------------------------------------------


def effective_fields(q: QuestionRecord) -> tuple[str, list[Option], str | None]:
    """Human-corrected fields win over the originals (originals are
    never edited -- see review_server.py)."""
    text = q.verified_question_text or q.question_text
    options = q.verified_options if q.verified_options is not None else q.options
    answer = q.verified_answer or q.source_answer
    return text, options, answer


def input_hash(text: str, options: list[Option], answer: str | None, human: bool = False) -> str:
    payload = json.dumps([text, [[o.label, o.text] for o in options], answer, human], ensure_ascii=False)
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:16]


def skip_reason(q: QuestionRecord) -> str | None:
    """Why this question can't be checked at all (None = eligible)."""
    if q.section_type != QuestionType.MCQ:
        return f"type_{q.section_type.value}"
    text, options, answer = effective_fields(q)
    if len(options) < 2:
        return "fewer_than_2_options"
    if not answer:
        return None  # no key in the source: the jury proposes one
    if answer.strip().lower() not in {o.label.strip().lower() for o in options}:
        return "answer_not_in_options"
    return None


def build_blind_prompt(text: str, options: list[Option]) -> str:
    """The juror prompt. Deliberately contains NO answer key."""
    opts = "\n".join(f"  {o.label}) {o.text}" for o in options)
    return f"Question: {text}\nOptions:\n{opts}"


def build_explain_prompt(text: str, options: list[Option], answer: str) -> str:
    return build_blind_prompt(text, options) + f"\nConfirmed correct answer: {answer}"


def _labels(options: list[Option]) -> dict[str, str]:
    return {o.label.strip().lower(): o.label for o in options}


def _clean_label(raw, labels: dict[str, str]) -> tuple[str | None, bool]:
    """-> (label or None, valid). Accepts 'b', 'B', 'b)', '(b)', 'b.'"""
    if raw in (None, "", "null", "none", "None"):
        return None, True
    s = str(raw).strip().strip("().:").strip().lower()
    if s in labels:
        return labels[s], True
    return None, False


def _why(raw, labels: dict[str, str], exclude: str | None) -> dict[str, str] | None:
    out: dict[str, str] = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            lab, ok = _clean_label(k, labels)
            if ok and lab is not None and lab != exclude and str(v).strip():
                out[lab] = str(v).strip()
    return out or None


def _concerns(raw) -> list[str]:
    out: list[str] = []
    for c in raw or []:
        c = str(c).strip()
        if c and c not in out:
            out.append(c)
    return out


def parse_vote(parsed: dict | None, options: list[Option]) -> dict | None:
    """One juror's reply -> normalized vote, or None if unusable."""
    if not isinstance(parsed, dict) or "answer" not in parsed:
        return None
    labels = _labels(options)
    label, ok = _clean_label(parsed.get("answer"), labels)
    if not ok:
        return None  # named something that isn't an option
    concerns = _concerns(parsed.get("concerns"))
    if label is None and "no_correct_option" not in concerns:
        concerns.append("no_correct_option")
    try:
        conf = float(parsed.get("confidence"))
    except (TypeError, ValueError):
        conf = None
    return {
        "answer": label,
        "confidence": conf,
        "explanation": str(parsed.get("explanation") or "").strip() or None,
        "why": _why(parsed.get("why_others_wrong"), labels, label),
        "concerns": concerns,
    }


def parse_explanation(parsed: dict | None, options: list[Option], answer: str) -> dict | None:
    if not isinstance(parsed, dict):
        return None
    expl = str(parsed.get("explanation") or "").strip()
    if not expl:
        return None
    return {
        "explanation": expl,
        "why": _why(parsed.get("why_others_wrong"), _labels(options), answer),
        "doubt": parsed.get("doubt") is True,
        "concerns": _concerns(parsed.get("concerns")),
    }


# ---------------------------------------------------------------------------
# Vote aggregation (pure -- unit-tested)
# ---------------------------------------------------------------------------

NONE = "<none>"  # bucket for "no option is correct"


def aggregate(votes: dict[str, dict], key: str | None, order: list[str]) -> dict:
    """votes: juror name -> parse_vote() result. order: juror priority
    (the first juror that picked the final answer supplies the
    explanation). Returns the decision that gets written to the record."""
    names = [n for n in order if n in votes] + [n for n in votes if n not in order]
    picks = {n: votes[n]["answer"] for n in names}
    counts = Counter(p if p is not None else NONE for p in picks.values())
    n = len(picks)
    ranked = counts.most_common()
    top, topn = ranked[0]
    tie = len(ranked) > 1 and ranked[1][1] == topn
    concerns: list[str] = []

    def explainer(label):
        for name in names:
            if picks[name] == label and votes[name]["explanation"]:
                return votes[name]
        return None

    if key is None:
        if topn >= 2 and not tie and top != NONE:
            status, agrees, suggested = "proposed", None, top
            concerns.append("no_key_in_source")  # a proposal is never auto-imported
        else:
            status, agrees, suggested = "no_consensus", None, None
            concerns.append("jury_split")
    else:
        kc = counts.get(key, 0)
        others_max = max((c for lab, c in counts.items() if lab != key), default=0)
        if kc == n and n >= 2:
            status, agrees, suggested = "confirmed", True, key
        elif kc >= 2 and kc > others_max:
            status, agrees, suggested = "majority", True, key
            concerns.append("jury_dissent")
        elif top != key and topn >= 2 and not tie:
            status, agrees, suggested = "key_likely_wrong", False, (None if top == NONE else top)
            concerns.append("key_likely_wrong")
            if top == NONE:
                concerns.append("no_correct_option")
        else:
            status, agrees, suggested = "contested", False, None
            concerns.append("jury_split")

    src = explainer(suggested) if suggested is not None and status != "contested" else None

    # A question-flaw concern raised by two or more jurors is kept; any
    # concern from a single juror is kept only when the vote isn't clean.
    raised = Counter(c for v in votes.values() for c in set(v["concerns"]))
    for c, k in sorted(raised.items()):
        if c in concerns:
            continue
        if c == "no_correct_option":
            keep = k >= 2  # a lone "none is right" vote already shows in check_votes
        else:
            keep = k >= 2 or (status != "confirmed" and c in _QUESTION_FLAWS)
        if keep:
            concerns.append(c)

    return {
        "status": status,
        "agrees": agrees,
        "suggested": suggested,
        "explanation": src["explanation"] if src else None,
        "why": src["why"] if src else None,
        "concerns": concerns,
        "votes": picks,
    }


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


# ---------------------------------------------------------------------------
# Calling jurors
# ---------------------------------------------------------------------------


class JurorOut(Exception):
    """This juror can't vote any more this run (budget/credits/key)."""


def ask(router: GroqRouter, juror: Juror, system: str, prompt: str, parse) -> tuple[dict, CallResult] | None:
    """One juror, one question. Retries once with a bigger budget when
    the reply is unusable (typically a reasoning model that spent the
    first budget thinking). Raises JurorOut when the juror is done."""
    for budget in (juror.max_completion, juror.retry_completion):
        try:
            res = router.chat(system, prompt, max_completion_tokens=budget,
                              est_completion_tokens=juror.est_completion, temperature=0.0)
        except AllModelsExhausted as exc:
            raise JurorOut(f"{juror.name}: out of budget ({exc})") from exc
        except FatalAPIError as exc:
            raise JurorOut(f"{juror.name}: {exc}") from exc
        except RouterError as exc:
            print(f"    [{juror.name}] {exc}")
            return None
        out = parse(extract_json(res.text))
        if out is not None:
            return out, res
        print(f"    [{juror.name}: unusable reply from {res.model}, finish={res.finish_reason}, budget={budget}]")
    return None


# ---------------------------------------------------------------------------
# Batch driver
# ---------------------------------------------------------------------------


def tier1_confirms(votes: dict[str, dict], tier1: list[str], key: str | None) -> bool:
    """Cheap path: every tier-1 juror answered (at least 2 of them) and
    every one picked the key, blind. Anything else escalates to tier 2."""
    return (key is not None and len(tier1) >= 2 and all(j in votes for j in tier1)
            and all(votes[j]["answer"] == key for j in tier1))


def run(
    routers: dict[str, GroqRouter],
    input_root: Path,
    *,
    jury: list[str],
    min_votes: int = 2,
    force: bool = False,
    only: set[str] | None = None,
    file_filter: str | None = None,
    limit: int | None = None,
    dry_run: bool = False,
    workers: int | None = None,
) -> dict:
    """Tiered, parallel jury over every eligible MCQ.

    Tier-1 jurors (cheap, renewed daily) vote on every question; when
    they all pick the key the question is confirmed. Otherwise the
    tier-2 jurors (strong, limited credits) vote too and aggregate()
    decides over all votes. Several questions are in flight at once
    because the tier-2 models take 20-160 s per answer."""
    stats: Counter = Counter()
    skipped: Counter = Counter()
    by_status: Counter = Counter()

    # ---- what needs checking
    docs: list[tuple[Path, QuestionDocument]] = []
    pending: list[tuple[int, QuestionRecord, str, list[Option], str | None, bool, str]] = []
    for doc_path in sorted(input_root.glob("DOC-*.json")):
        doc = QuestionDocument(**json.loads(doc_path.read_text()))
        if file_filter and file_filter.lower() not in (doc.original_filename or "").lower():
            continue
        docs.append((doc_path, doc))
        for q in doc.questions:
            if only and q.question_number not in only:
                continue
            reason = skip_reason(q)
            if reason:
                skipped[reason] += 1
                continue
            text, options, answer = effective_fields(q)
            human = bool(q.verified_answer)
            h = input_hash(text, options, answer, human)
            if q.check_reviewed_at and q.check_input_hash == h and q.check_status and not force:
                stats["already_done"] += 1
                continue
            pending.append((len(docs) - 1, q, text, options, answer, human, h))
    if limit is not None:
        pending = pending[:limit]
    stats["to_check"] = len(pending)
    if dry_run or not pending:
        stats["skipped"] = dict(skipped)
        stats["by_status"] = {}
        return dict(stats)

    tier1 = [j for j in jury if j in routers and JURORS[j].tier == 1]
    tier2 = [j for j in jury if j in routers and JURORS[j].tier != 1]
    lock = threading.Lock()
    live = set(routers)
    out_reasons: dict[str, str] = {}
    stop = threading.Event()
    sems = {j: threading.Semaphore(max(1, JURORS[j].concurrency)) for j in routers}
    juror_pool = ThreadPoolExecutor(max_workers=max(2, sum(JURORS[j].concurrency for j in routers) + 2))
    # enough questions in flight to keep every tier-1 juror busy even while
    # some questions wait on the slow tier-2 models
    n_workers = workers or max(2, 2 * max((JURORS[j].concurrency for j in routers), default=1))
    question_pool = ThreadPoolExecutor(max_workers=n_workers)

    def vote(name: str, system: str, prompt: str, parse):
        with sems[name]:
            if name not in live or stop.is_set():
                return None
            try:
                return ask(routers[name], JURORS[name], system, prompt, parse)
            except JurorOut as exc:
                with lock:
                    if name in live:
                        live.discard(name)
                        out_reasons[name] = str(exc)
                        print(f"  [jury] dropping {exc}")
                        if not any(j in live for j in tier1):
                            stop.set()  # no cheap first opinion left: stop, don't burn tier-2 credits
                return None

    def process(item):
        _, q, text, options, answer, human, _ = item
        if stop.is_set():
            return None
        if human:
            # the reviewer's answer is authoritative: explain it with the
            # strongest juror still available
            for name in jury:
                if name not in live:
                    continue
                got = vote(name, EXPLAIN_SYSTEM_PROMPT, build_explain_prompt(text, options, answer),
                           lambda p: parse_explanation(p, options, answer))
                if got:
                    e, _res = got
                    return {
                        "status": "explained", "agrees": not e["doubt"], "suggested": answer,
                        "explanation": e["explanation"], "why": e["why"],
                        "concerns": (["answer_doubted"] if e["doubt"] else []) + e["concerns"],
                        "votes": None, "used": [name], "escalated": False,
                    }
            return "unusable"

        prompt = build_blind_prompt(text, options)
        parse = lambda p: parse_vote(p, options)  # noqa: E731
        votes: dict[str, dict] = {}
        models: dict[str, str] = {}

        def gather(names):
            futs = {n: juror_pool.submit(vote, n, JUROR_SYSTEM_PROMPT, prompt, parse) for n in names if n in live}
            for n, f in futs.items():
                got = f.result()
                if got:
                    votes[n], res = got
                    models[n] = res.model

        gather(tier1)
        t1_live = [j for j in tier1 if j in live]
        failed = [j for j in t1_live if j not in votes]
        if failed and all(v["answer"] == answer for v in votes.values()):
            # A tier-1 juror ERRORED (timeout / gateway error), it didn't
            # disagree. Escalating would spend the slow tier-2 models on a
            # question tier 1 may well settle: retry it in the next pass.
            return "retry"
        escalated = False
        if not tier1_confirms(votes, t1_live, answer) and tier2:
            escalated = True
            gather(tier2)
        if len(votes) < min_votes:
            return "too_few"
        dec = aggregate(votes, answer, jury)
        if escalated and not any(n in votes for n in tier2):
            dec["concerns"].append("tier2_unavailable")
        dec["used"] = [f"{n}={models[n]}" for n in votes]
        dec["escalated"] = escalated
        return dec

    dirty: set[int] = set()
    since_save: Counter = Counter()

    def save(doc_idx: int) -> None:
        path, doc = docs[doc_idx]
        path.write_text(json.dumps(doc.model_dump(), indent=2, default=str))
        dirty.discard(doc_idx)
        since_save[doc_idx] = 0

    futs = {question_pool.submit(process, it): it for it in pending}
    try:
        for fut in as_completed(futs):
            item = futs[fut]
            doc_idx, q, _, _, answer, _, h = item
            dec = fut.result()
            tag = f"[{docs[doc_idx][1].document_id[4:]} {(q.group_label + ' ') if q.group_label else ''}q{q.question_number}]"
            if dec is None:
                stats["not_run"] += 1
                continue
            if dec == "unusable":
                stats["unusable"] += 1
                continue
            if dec == "retry":
                stats["retry_later"] += 1
                continue
            if dec == "too_few":
                stats["too_few_votes"] += 1
                print(f"{tag} too few usable votes -- left unchecked, retried next run")
                continue
            q.check_given_answer = answer
            q.check_agrees = dec["agrees"]
            q.check_suggested_answer = dec["suggested"]
            q.check_explanation = dec["explanation"]
            q.check_why_others_wrong = dec["why"]
            q.check_concerns = dec["concerns"]
            q.check_status = dec["status"]
            q.check_votes = dec["votes"]
            q.check_model_used = "jury:" + ",".join(dec["used"])
            q.check_input_hash = h
            q.check_reviewed_at = now_iso()
            stats["checked"] += 1
            stats["escalated"] += bool(dec["escalated"])
            by_status[dec["status"]] += 1
            vote_str = " ".join(f"{k}={v or '-'}" for k, v in (dec["votes"] or {}).items())
            flag = "" if dec["status"] in ("confirmed", "explained") and not dec["concerns"] else "   <-- needs a look"
            print(f"{tag} key={answer or '-'} {dec['status'].upper()} {vote_str}"
                  f"{' ' + str(dec['concerns']) if dec['concerns'] else ''}{flag}", flush=True)
            dirty.add(doc_idx)
            since_save[doc_idx] += 1
            if since_save[doc_idx] >= 3:
                save(doc_idx)
    except KeyboardInterrupt:
        print("\n[interrupted] saving progress...")
        stop.set()
        raise
    finally:
        budget_stop = stop.is_set()
        stop.set()  # let queued questions return immediately
        question_pool.shutdown(wait=False, cancel_futures=True)
        for i in list(dirty):
            save(i)
        juror_pool.shutdown(wait=False, cancel_futures=True)

    if budget_stop:
        print("\n[stopped] no tier-1 juror is left (out of daily budget). Progress is saved; re-run later.")
        for why in out_reasons.values():
            print(f"  {why}")
        stats["stopped_on_budget"] = 1
    elif out_reasons:
        for why in out_reasons.values():
            print(f"  [jury] {why}")

    stats["skipped"] = dict(skipped)
    stats["by_status"] = dict(by_status)
    return dict(stats)


def build_routers(jury: list[str], max_wait_s: float, verbose: bool = True) -> dict[str, GroqRouter]:
    routers = {}
    for name in jury:
        r = make_router(JURORS[name], max_wait_s=max_wait_s, verbose=verbose)
        if r is None:
            print(f"  [jury] skipping {name}: no {JURORS[name].provider.upper()}_API_KEY")
        else:
            routers[name] = r
    return routers


def main() -> None:
    parser = argparse.ArgumentParser(description="Check answer keys with a blind multi-model jury and write explanations.")
    parser.add_argument("--input", default="../reviewed", type=Path)
    parser.add_argument("--jurors", help="Comma-separated juror names (default: DEFAULT_JURY in providers.py)")
    parser.add_argument("--min-votes", type=int, default=2, help="Usable votes needed to record a verdict (default 2).")
    parser.add_argument("--force", action="store_true", help="Re-check even if already checked.")
    parser.add_argument("--only", help="Comma-separated question numbers, e.g. 20,47,56")
    parser.add_argument("--file", help="Only documents whose original filename contains this text")
    parser.add_argument("--limit", type=int, help="Max questions to check this run.")
    parser.add_argument("--dry-run", action="store_true", help="Count what would be checked; no API calls.")
    parser.add_argument("--max-wait", type=float, default=120.0,
                        help="Longest a juror will sleep for a limit to free up before it is dropped.")
    parser.add_argument("--workers", type=int, help="Questions in flight at once (default: from juror concurrency).")
    parser.add_argument("--passes", type=int, default=3, help="Extra passes for questions a tier-1 juror errored on.")
    parser.add_argument("--list-jurors", action="store_true")
    args = parser.parse_args()

    load_env()
    if args.list_jurors:
        for name, j in JURORS.items():
            print(f"{name:<16} tier {j.tier}  {j.provider:<8} {', '.join(m.name for m in j.models)}"
                  f"{'   (default jury)' if name in DEFAULT_JURY else ''}")
        return

    jury = [s.strip() for s in args.jurors.split(",")] if args.jurors else list(DEFAULT_JURY)
    unknown = [j for j in jury if j not in JURORS]
    if unknown:
        print(f"Unknown juror(s): {unknown}. Known: {list(JURORS)}")
        return

    input_root = args.input.resolve()
    if not input_root.exists():
        print(f"Input directory not found: {input_root}")
        return

    routers = {} if args.dry_run else build_routers(jury, args.max_wait)
    if not args.dry_run and len(routers) < args.min_votes:
        print(f"Only {len(routers)} juror(s) have API keys; need at least --min-votes={args.min_votes}.")
        return

    only = {n.strip() for n in args.only.split(",")} if args.only else None
    stats = run(routers, input_root, jury=jury, min_votes=args.min_votes, force=args.force,
                only=only, file_filter=args.file, limit=args.limit, dry_run=args.dry_run, workers=args.workers)
    # Questions a tier-1 juror errored on are retried in up to --passes
    # extra passes (finished ones are skipped, so a pass is cheap).
    for n in range(args.passes):
        if args.dry_run or stats.get("stopped_on_budget") or not stats.get("retry_later"):
            break
        print(f"\n--- pass {n + 2}: retrying {stats['retry_later']} question(s) a tier-1 juror errored on ---")
        more = run(routers, input_root, jury=jury, min_votes=args.min_votes, only=only,
                   file_filter=args.file, dry_run=False, workers=args.workers)
        for k in ("checked", "escalated", "too_few_votes", "unusable", "not_run"):
            stats[k] = stats.get(k, 0) + more.get(k, 0)
        for k, v in more.get("by_status", {}).items():
            stats["by_status"][k] = stats["by_status"].get(k, 0) + v
        stats["retry_later"] = more.get("retry_later", 0)
        stats["stopped_on_budget"] = more.get("stopped_on_budget")
        if not more.get("checked"):
            break

    print("\n--- Answer check summary ---")
    if args.dry_run:
        print(f"would check: {stats.get('to_check', 0)}")
        print(f"already checked (up to date): {stats.get('already_done', 0)}")
    else:
        print(f"jurors: {', '.join(routers)}")
        for k in ("checked", "escalated", "already_done", "retry_later", "too_few_votes", "unusable", "not_run"):
            print(f"{k}: {stats.get(k, 0)}")
        for k, v in sorted(stats["by_status"].items()):
            print(f"  {k}: {v}")
    if stats["skipped"]:
        print("skipped (can't check): " + ", ".join(f"{k}={v}" for k, v in sorted(stats["skipped"].items())))
    for name, r in routers.items():
        print("\n".join(r.status_lines()))


if __name__ == "__main__":
    main()
