"""
Providers and jurors for the answer-check jury (answer_check.py).

A PROVIDER is an OpenAI-compatible chat endpoint with a free tier.
A JUROR is one independent vote: a provider plus a priority-ordered
list of models. Jurors are deliberately spread over different model
FAMILIES -- models from the same lab tend to make the same mistakes,
so agreement between different families is worth more.

Tiers: tier-1 jurors answer EVERY question; when they all pick the
printed key, the question is confirmed. Otherwise the tier-2 jurors
vote as well and the majority over all votes decides (answer_check.py).

Measured 2026-11-22 (docs/answer_check_eval.md): on 14 hard,
hand-settled questions Mistral Large 4, Step-5 and Kimi K3.1 Pro made
no mistakes, Nemotron Ultra 1, gpt-oss-120b 5, Qwen3.8-27B 9 -- hence
the tiers below and Qwen left out.

Keys come from the environment or from question-bank-pipeline/.env
(load_env() below; never printed):

    GROQ_API_KEY=...       console.groq.com/keys
    NVIDIA_API_KEY=...     build.nvidia.com -> Get API Key  (nvapi-...)
    MISTRAL_API_KEY=...    optional; Mistral's free plan no longer issues
                           API keys, so mistral-large is not in the jury

A juror whose key is missing is skipped with a warning.

Limits (free tiers, 2026-11-22): Groq ~200 questions/day per model
(200K tokens/day); NVIDIA trial has no credit cap, only rate limits
(~40 req/min per account), but its big models answer in 20 s to 3 min
depending on load. The numbers below are only the proactive guard --
a real 429 is always obeyed.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from groq_router import GroqRouter, ModelSpec

ROOT = Path(__file__).resolve().parent.parent

_BIG = 10_000_000  # "no published limit" -- the 429 path is the guard


@dataclass(frozen=True)
class Provider:
    name: str
    chat_url: str
    key_env: str
    token_param: str
    timeout_s: float = 90.0
    stream: bool = False


PROVIDERS: dict[str, Provider] = {
    "groq": Provider("groq", "https://api.groq.com/openai/v1/chat/completions", "GROQ_API_KEY", "max_completion_tokens"),
    # Big reasoning models on NVIDIA can take a while per answer.
    "nvidia": Provider("nvidia", "https://integrate.api.nvidia.com/v1/chat/completions", "NVIDIA_API_KEY", "max_tokens", 300.0, True),
    "mistral": Provider("mistral", "https://api.mistral.ai/v1/chat/completions", "MISTRAL_API_KEY", "max_tokens", 120.0),
}


@dataclass
class Juror:
    name: str            # short id used in check_votes and on the CLI
    provider: str
    models: list[ModelSpec]
    # completion budget per call; reasoning models need room to think
    max_completion: int = 1200
    retry_completion: int = 2400
    est_completion: int = 700
    # 1 = asked about EVERY question (must be cheap / renewable daily);
    # 2 = asked only when tier 1 doesn't unanimously confirm the key
    tier: int = 1
    # how many questions this juror may have in flight at once (slow
    # NVIDIA models answer in 20-160 s, so they need parallel requests)
    concurrency: int = 1


def _nv(model: str, rpm: int = 9, **extra) -> ModelSpec:
    # 40 req/min per NVIDIA account split over up to 4 NVIDIA jurors
    return ModelSpec(model, rpm, _BIG, _BIG, _BIG, extra_params=extra)


def _mi(model: str, **extra) -> ModelSpec:
    return ModelSpec(model, 50, _BIG, 500_000, _BIG, extra_params=extra)


# Every juror the code knows about. DEFAULT_JURY picks which ones vote.
# NVIDIA model ids are the ones THIS account's /v1/models listed on
# 2026-11-22 (the public docs list models the account doesn't have).
JURORS: dict[str, Juror] = {
    # ---- Groq: free, but ~200 questions/day per model (200K tokens/day) ----
    "gpt-oss-120b": Juror(
        "gpt-oss-120b", "groq",
        [ModelSpec("openai/gpt-oss-120b", 30, 1000, 8000, 200_000, extra_params={"reasoning_effort": "medium"})],
        # measured: ~1000 tokens/call total (max 2200). Groq charges the
        # 8K TPM bucket with max_completion up front, so keep it tight;
        # a cut-off reply is retried once with the bigger budget.
        max_completion=2000, retry_completion=4000, est_completion=1000, tier=2, concurrency=2,
    ),
    "qwen3.8-27b": Juror(
        "qwen3.8-27b", "groq",
        [ModelSpec("qwen/qwen3.8-27b", 30, 1000, 8000, 200_000)],
        # measured 2026-11-22: 5/14 on the hard gold set, 72% agreement
        # with printed keys -- too weak to vote; kept only for comparison
        max_completion=2000, retry_completion=4000, est_completion=1000, tier=2, concurrency=1,
    ),
    # ---- NVIDIA trial: no credit cap (rate limits only, ~40 req/min
    #      per account); big models answer in ~20-160 s ----
    "kimi-k3.1-pro": Juror(
        "kimi-k3.1-pro", "nvidia", [_nv("moonshotai/kimi-k3.1-pro")],
        max_completion=8000, retry_completion=16000, est_completion=3000, tier=2, concurrency=3,
    ),
    "mistral-large-4": Juror(
        "mistral-large-4", "nvidia", [_nv("mistralai/mistral-large-4-1t-a52b")],
        # high effort (NVIDIA's default when reasoning_effort is omitted); not in the jury any more
        max_completion=8000, retry_completion=16000, est_completion=3000, tier=2, concurrency=4,
    ),
    # Same model, low reasoning effort. Without reasoning_effort NVIDIA
    # serves Mistral Large 4 at HIGH effort: it often thought for 3+ min
    # and past 16K tokens (finish=length) -- the main cause of the 24 h run.
    "mistral-large-4-low": Juror(
        "mistral-large-4-low", "nvidia", [_nv("mistralai/mistral-large-4-1t-a52b", reasoning_effort="low")],
        max_completion=4000, retry_completion=8000, est_completion=1000, tier=1, concurrency=4,
    ),
    "nemotron-ultra": Juror(
        "nemotron-ultra", "nvidia", [_nv("nvidia/nemotron-3-ultra-550b-a55b")],
        max_completion=8000, retry_completion=16000, est_completion=3000, tier=2, concurrency=3,
    ),
    "step-5": Juror(
        "step-5", "nvidia", [_nv("stepfun-ai/step-5-preview")],
        max_completion=8000, retry_completion=16000, est_completion=3000, tier=1, concurrency=4,
    ),
    "glm-5.3-flash": Juror(
        "glm-5.3-flash", "nvidia", [_nv("z-ai/glm-5.3-flash")],
        max_completion=8000, retry_completion=16000, est_completion=3000, tier=2, concurrency=3,
    ),
    "minimax-m3.1": Juror(
        "minimax-m3.1", "nvidia", [_nv("minimaxai/minimax-m3.1-flash")],
        max_completion=8000, retry_completion=16000, est_completion=3000, tier=2, concurrency=3,
    ),
    # ---- optional: only with a paid Mistral key ----
    "mistral-large": Juror(
        "mistral-large", "mistral", [_mi("mistral-large-latest")],
        max_completion=1500, retry_completion=3000, est_completion=700, tier=2,
    ),
}

# Strongest first within each tier: the first juror that picked the
# final answer supplies the stored explanation. Chosen from
# eval_jurors.py results (docs/answer_check_eval.md).
# mistral-large-4-low replaced mistral-large-4 on 2026-11-24: same answer
# on all 27 questions both answered, 13/14 hard gold, minutes faster.
DEFAULT_JURY: list[str] = ["mistral-large-4-low", "step-5", "kimi-k3.1-pro", "nemotron-ultra", "gpt-oss-120b"]


def load_env(path: Path | None = None) -> list[str]:
    """Read KEY=VALUE lines from .env into os.environ (existing env vars
    win). Returns the names that were loaded. Values are never printed."""
    path = path or ROOT / ".env"
    loaded: list[str] = []
    if not path.exists():
        return loaded
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v
            loaded.append(k)
    return loaded


def make_router(juror: Juror, *, max_wait_s: float = 120.0, verbose: bool = True, **kw) -> GroqRouter | None:
    """Router for one juror, or None if its provider key is missing.
    Each juror gets its own ledger file so jurors can run in parallel
    threads without sharing mutable state."""
    prov = PROVIDERS[juror.provider]
    key = os.environ.get(prov.key_env, "").strip()
    if not key:
        return None
    ledger = ROOT / "cache" / f"{juror.provider}_{juror.name}_usage.json"
    return GroqRouter(
        key,
        models=list(juror.models),
        ledger_path=ledger,
        max_wait_s=max_wait_s,
        verbose=verbose,
        base_url=prov.chat_url,
        provider=f"{juror.provider}:{juror.name}",
        token_param=prov.token_param,
        timeout_s=prov.timeout_s,
        stream=prov.stream,
        **kw,
    )
