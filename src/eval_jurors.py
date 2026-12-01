"""
Measure the answer-check jurors before trusting them.

Read-only on the question files: it only READS ../reviewed and writes
its own vote cache (cache/eval_votes.json, saved after every vote) and
a report (docs/answer_check_eval.md). Safe to run alongside the review
server. Ctrl+C at any time loses nothing; re-runs reuse cached votes.

Test sets
  1. HARD GOLD (tests/gold/answer_gold.json): hand-adjudicated questions
     where models previously disagreed with the key, incl. real wrong keys.
  2. RANDOM SAMPLE of --sample questions (fixed --seed). Jurors answer
     blind, so ONE vote per question gives two measurements:
       - against the printed key -> false alarms (keys are mostly right)
       - against a CORRUPTED key (another option, chosen with the seed)
         -> catch rate: the jury must not confirm it.
Tier-2 (NVIDIA) jurors spend one-time credits, so they only answer the
gold set plus the first --tier2-sample sampled questions.

The report scores the real TIERED policy used by answer_check.py:
tier-1 jurors vote on everything; only when they don't unanimously pick
the key do the tier-2 jurors vote, and aggregate() decides over all
votes. Every subset of tier-2 jurors is scored from the same cache.

Usage:
    python eval_jurors.py                               # default jury
    python eval_jurors.py --jurors gpt-oss-120b,qwen3.8-27b,kimi-k3.1-pro,step-5
    python eval_jurors.py --sample 60 --tier2-sample 20
    python eval_jurors.py --report-only                 # rescore from the cache, no API calls
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import random
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from answer_check import (  # noqa: E402
    JUROR_SYSTEM_PROMPT,
    JurorOut,
    aggregate,
    ask,
    build_blind_prompt,
    effective_fields,
    parse_vote,
    skip_reason,
    tier1_confirms,
)
from providers import DEFAULT_JURY, JURORS, ROOT, load_env, make_router  # noqa: E402
from question_schemas import QuestionDocument, QuestionRecord  # noqa: E402

CACHE = ROOT / "cache" / "eval_votes.json"
GOLD = ROOT / "tests" / "gold" / "answer_gold.json"
REPORT = ROOT / "docs" / "answer_check_eval.md"


def load_questions(input_root: Path) -> dict[str, QuestionRecord]:
    out = {}
    for p in sorted(input_root.glob("DOC-*.json")):
        for q in QuestionDocument(**json.loads(p.read_text())).questions:
            out[q.question_id] = q
    return out


def pkey(juror: str, q: QuestionRecord) -> str:
    text, options, _ = effective_fields(q)
    h = hashlib.sha1((JUROR_SYSTEM_PROMPT + build_blind_prompt(text, options)).encode()).hexdigest()[:12]
    return f"{juror}|{q.question_id}|{h}"


def collect(jurors, plan: dict[str, list[QuestionRecord]], cache, max_wait):
    """Fill the cache with one blind vote per (juror, question in plan[juror])."""
    lock = threading.Lock()

    def save():
        with lock:
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            tmp = CACHE.with_suffix(".tmp")
            tmp.write_text(json.dumps(cache, indent=1))
            tmp.replace(CACHE)

    routers = {}
    for j in jurors:
        r = make_router(JURORS[j], max_wait_s=max_wait, verbose=True)
        if r is None:
            print(f"  skipping {j}: no {JURORS[j].provider.upper()}_API_KEY")
        else:
            routers[j] = r
    out: set[str] = set()

    def one(j, q):
        if j in out:
            return
        k = pkey(j, q)
        if k in cache:
            return
        text, options, _ = effective_fields(q)
        try:
            got = ask(routers[j], JURORS[j], JUROR_SYSTEM_PROMPT, build_blind_prompt(text, options),
                      lambda p: parse_vote(p, options))
        except JurorOut as exc:
            if j not in out:
                out.add(j)
                print(f"  {j}: stopped -- {exc}")
            return
        if got:
            v, res = got
            with lock:
                cache[k] = {"answer": v["answer"], "confidence": v["confidence"], "model": res.model,
                            "latency_s": round(res.latency_s, 1), "tokens": res.total_tokens,
                            "concerns": v["concerns"], "explanation": v["explanation"]}
            save()
            print(f"  {j}: {q.question_id} -> {v['answer']} ({res.latency_s:.0f}s)", flush=True)
        else:
            print(f"  {j}: {q.question_id} -> no usable reply (retried next run)", flush=True)

    pools = {j: ThreadPoolExecutor(max_workers=max(1, JURORS[j].concurrency)) for j in routers}
    futs = [pools[j].submit(one, j, q) for j in routers for q in plan.get(j, [])]
    try:
        for f in futs:
            f.result()
    finally:
        for p in pools.values():
            p.shutdown(wait=False, cancel_futures=True)
    return list(routers)


def corrupt_key(q: QuestionRecord, seed: int) -> str:
    _, options, answer = effective_fields(q)
    others = [o.label for o in options if o.label != answer]
    return random.Random(f"{seed}-{q.question_id}").choice(others)


def votes_for(combo, q, cache):
    out = {}
    for j in combo:
        v = cache.get(pkey(j, q))
        if v and v.get("answer") != "__unusable__":
            out[j] = {"answer": v["answer"], "explanation": v.get("explanation"), "why": None,
                      "concerns": v.get("concerns") or [], "confidence": v.get("confidence")}
    return out


def decide(tier1, tier2, q, key, cache):
    """The answer_check.py policy on cached votes. Returns (decision,
    escalated) or None when a needed vote is missing from the cache."""
    v1 = votes_for(tier1, q, cache)
    if len(v1) < len(tier1):
        return None
    if tier1_confirms(v1, list(tier1), key):
        return aggregate(v1, key, list(tier2) + list(tier1)), False
    if not tier2:
        return (aggregate(v1, key, list(tier1)) if len(v1) >= 2 else None), True
    v2 = votes_for(tier2, q, cache)
    if len(v2) < len(tier2):
        return None
    return aggregate({**v1, **v2}, key, list(tier2) + list(tier1)), True


def score_combo(combo, gold_qs, gold, sample, cache, seed, tier1=None):
    """Metrics for one jury. combo = all jurors (priority order); tier1 =
    the tier-1 subset (defaults to the JURORS tier of each name)."""
    if tier1 is None:
        tier1 = tuple(j for j in combo if JURORS[j].tier == 1)
    tier2 = tuple(j for j in combo if j not in tier1)
    m = {"gold_n": 0, "gold_right": 0, "gold_flag_wrong_keys": 0, "gold_wrong_keys": 0, "gold_false_confirm": 0,
         "n": 0, "confirm_real": 0, "agree_real": 0, "catch_corrupt": 0, "false_confirm_corrupt": 0,
         "escalated_real": 0, "escalated_corrupt": 0, "missing": 0}
    for q in gold_qs:
        key = effective_fields(q)[2]
        r = decide(tier1, tier2, q, key, cache) if tier1 else None
        if r is None or r[0] is None:
            m["missing"] += 1
            continue
        d, _ = r
        right = gold[q.question_id]
        m["gold_n"] += 1
        final = key if d["agrees"] else d["suggested"]
        m["gold_right"] += final == right
        if key != right:
            m["gold_wrong_keys"] += 1
            m["gold_flag_wrong_keys"] += d["agrees"] is not True
            m["gold_false_confirm"] += d["agrees"] is True
    for q in sample:
        key = effective_fields(q)[2]
        r_real = decide(tier1, tier2, q, key, cache)
        r_bad = decide(tier1, tier2, q, corrupt_key(q, seed), cache)
        if r_real is None or r_bad is None or r_real[0] is None or r_bad[0] is None:
            m["missing"] += 1
            continue
        m["n"] += 1
        (d_real, e_real), (d_bad, e_bad) = r_real, r_bad
        m["confirm_real"] += d_real["status"] == "confirmed"
        m["agree_real"] += d_real["agrees"] is True and not d_real["concerns"]
        m["escalated_real"] += e_real
        m["escalated_corrupt"] += e_bad
        m["catch_corrupt"] += d_bad["agrees"] is not True
        m["false_confirm_corrupt"] += d_bad["agrees"] is True
    return m


def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "-"


def main():
    ap = argparse.ArgumentParser(description="Evaluate answer-check jurors and tiered jury combinations.")
    ap.add_argument("--input", default="../reviewed", type=Path)
    ap.add_argument("--jurors", help="Comma-separated (default: DEFAULT_JURY)")
    ap.add_argument("--sample", type=int, default=60)
    ap.add_argument("--tier2-sample", type=int, default=20,
                    help="How many sampled questions tier-2 (credit-limited) jurors answer, on top of the gold set.")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--max-wait", type=float, default=90.0)
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args()

    load_env()
    jurors = [s.strip() for s in args.jurors.split(",")] if args.jurors else list(DEFAULT_JURY)
    qs = load_questions(args.input.resolve())
    gold = {it["question_id"]: it["correct"] for it in json.loads(GOLD.read_text())["items"]}
    gold_qs = [qs[i] for i in gold if i in qs]
    pool = sorted(i for i, q in qs.items()
                  if skip_reason(q) is None and effective_fields(q)[2] and i not in gold)
    sample = [qs[i] for i in random.Random(args.seed).sample(pool, min(args.sample, len(pool)))]
    cache = json.loads(CACHE.read_text()) if CACHE.exists() else {}

    if not args.report_only:
        plan = {j: gold_qs + (sample if JURORS[j].tier == 1 else sample[: args.tier2_sample]) for j in jurors}
        total = sum(len(v) for v in plan.values())
        print(f"collecting votes: {len(gold_qs)} gold + {len(sample)} sampled questions; "
              f"tier-2 jurors get gold + {args.tier2_sample} ({total} votes max, cached ones skipped)")
        collect(jurors, plan, cache, args.max_wait)

    have = [j for j in jurors if any(k.startswith(j + "|") for k in cache)]
    t1 = [j for j in have if JURORS[j].tier == 1]
    t2 = [j for j in have if JURORS[j].tier != 1]
    n_wrong_gold = sum(1 for q in gold_qs if effective_fields(q)[2] != gold[q.question_id])
    lines = ["# Answer-check jury evaluation", "",
             f"Generated {datetime.now():%Y-%m-%d %H:%M} by `src/eval_jurors.py`. Gold: {len(gold_qs)} hard, "
             f"hand-settled questions ({n_wrong_gold} with a wrong printed key). Sample: {len(sample)} random "
             f"questions (seed {args.seed}); tier-2 jurors answered the first {args.tier2_sample} of them.", ""]

    lines += ["## Each model alone (blind)", "",
              "| juror | tier | hard gold correct | sample: same as printed key | avg latency | avg output tokens |",
              "|---|---|---|---|---|---|"]
    for j in have:
        g = [cache.get(pkey(j, q)) for q in gold_qs]
        s = [cache.get(pkey(j, q)) for q in sample]
        g_ok = sum(1 for q, v in zip(gold_qs, g) if v and v["answer"] == gold[q.question_id])
        g_n = sum(1 for v in g if v)
        s_ok = sum(1 for q, v in zip(sample, s) if v and v["answer"] == effective_fields(q)[2])
        s_n = sum(1 for v in s if v)
        lat = [v["latency_s"] for v in g + s if v and "latency_s" in v]
        tok = [v["tokens"] for v in g + s if v and "tokens" in v]
        lines.append(f"| {j} | {JURORS[j].tier} | {g_ok}/{g_n} ({pct(g_ok, g_n)}) | {s_ok}/{s_n} ({pct(s_ok, s_n)}) | "
                     f"{(sum(lat) / len(lat)) if lat else 0:.0f}s | {(sum(tok) / len(tok)) if tok else 0:.0f} |")

    # tier-1 alone on the FULL sample (free): how often would we escalate?
    if len(t1) >= 2:
        full = [q for q in sample if len(votes_for(t1, q, cache)) == len(t1)]
        esc = sum(1 for q in full if not tier1_confirms(votes_for(t1, q, cache), t1, effective_fields(q)[2]))
        lines += ["", f"Tier 1 ({', '.join(t1)}) does not unanimously confirm the printed key on "
                  f"**{esc}/{len(full)} ({pct(esc, len(full))})** sampled questions -> that share is sent to tier 2."]

    rows = []
    t2_orders = [()]
    for r in range(1, len(t2) + 1):
        t2_orders += list(itertools.combinations(t2, r))
    for sub in t2_orders:
        combo = tuple(sub) + tuple(t1)
        if not t1:
            continue
        rows.append((combo, score_combo(combo, gold_qs, gold, sample, cache, args.seed)))

    def rank(row):
        combo, m = row
        return (m["false_confirm_corrupt"] + m["gold_false_confirm"], -m["gold_right"],
                -(m["agree_real"] / m["n"] if m["n"] else 0), len(combo))
    rows.sort(key=rank)
    lines += ["", "## Tiered juries (best first)", "",
              "Scored on questions where every needed vote is cached (sample questions beyond --tier2-sample "
              "count only when tier 1 alone settles them). Ranking: fewest wrong keys confirmed, then most "
              "hard-gold answers right, then fewest false alarms, then fewer jurors.", "",
              "| tier 2 (+ tier 1) | wrong keys confirmed | corrupted keys caught | hard gold right | real wrong keys flagged | real keys passed clean | scored |",
              "|---|---|---|---|---|---|---|"]
    for combo, m in rows[:20]:
        t2c = [j for j in combo if j not in t1] or ["(none)"]
        lines.append(f"| {', '.join(t2c)} | {m['false_confirm_corrupt'] + m['gold_false_confirm']} | "
                     f"{m['catch_corrupt']}/{m['n']} ({pct(m['catch_corrupt'], m['n'])}) | "
                     f"{m['gold_right']}/{m['gold_n']} | {m['gold_flag_wrong_keys']}/{m['gold_wrong_keys']} | "
                     f"{m['agree_real']}/{m['n']} ({pct(m['agree_real'], m['n'])}) | {m['n']} + {m['gold_n']} gold |")

    if rows:
        best = rows[0][0]
        bt1 = tuple(j for j in best if j in t1)
        bt2 = tuple(j for j in best if j not in t1)
        lines += ["", f"## Sampled questions the best jury did not cleanly confirm", "",
                  "False alarm or real wrong key -- check by hand; add clear ones to tests/gold/answer_gold.json.", "",
                  "| question | key | votes | status |", "|---|---|---|---|"]
        for q in sample:
            key = effective_fields(q)[2]
            r = decide(bt1, bt2, q, key, cache)
            if r is None or r[0] is None:
                continue
            d = r[0]
            if d["status"] != "confirmed" or d["concerns"]:
                lines.append(f"| {q.question_id} | {key} | {' '.join(f'{k}={x or chr(8709)}' for k, x in d['votes'].items())} | {d['status']} |")
        lines += ["", "## Hard gold, per question", "", "| question | key | correct | " + " | ".join(have) + " |",
                  "|---|---|---|" + "---|" * len(have)]
        for q in gold_qs:
            cells = []
            for j in have:
                v = cache.get(pkey(j, q))
                a = v["answer"] if v else "?"
                cells.append(f"**{a}**" if a == gold[q.question_id] else str(a))
            lines.append(f"| {q.question_id} | {effective_fields(q)[2]} | {gold[q.question_id]} | " + " | ".join(cells) + " |")

    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nfull report: {REPORT}")


if __name__ == "__main__":
    main()
