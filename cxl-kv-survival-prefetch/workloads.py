"""Deterministic KV block access trace generators (128K..1M context).

Generates realistic, reproducible traces for:
1. `zipf`: Multi-session Zipfian skew over shared prefix + dynamic KV blocks.
2. `rag_burst`: RAG multi-turn bursty retrieval (heavy-tailed Weibull-like bursts).
3. `zero_reuse`: Pure streaming single-turn traffic (0% block reuse).
4. `adversarial`: Zipfian base traffic paired with an adversarial noisy predictor
   (flag passed to estimator/policy to flip hit rate below break-even).
"""

from dataclasses import dataclass
import math
import random


@dataclass(frozen=True)
class TraceEvent:
    step: int
    block_id: int
    session_id: int
    is_shared_prefix: bool
    next_use_step: int  # Only visible to Oracle-Belady-OPT


@dataclass(frozen=True)
class WorkloadConfig:
    name: str
    context_tokens: int     # 131072 (128K) .. 1048576 (1M)
    num_events: int         # Number of KV block accesses simulated
    seed: int = 42
    zipf_alpha: float = 1.15
    burst_prob: float = 0.65
    adversarial_noise: float = 0.0

    @property
    def num_unique_blocks(self) -> int:
        # Scale working set smoothly with context length (1 block ~ 2048 tokens)
        return max(128, self.context_tokens // 1024)


def annotate_next_use(events: list[tuple[int, int, bool]]) -> list[TraceEvent]:
    """Attach exact clairvoyant `next_use_step` for Oracle-Belady-OPT."""
    inf = 10**9
    last_seen: dict[int, int] = {}
    out: list[TraceEvent] = [None] * len(events)  # type: ignore[list-item]
    for i in range(len(events) - 1, -1, -1):
        blk, sid, shared = events[i]
        nxt = last_seen.get(blk, inf)
        last_seen[blk] = i
        out[i] = TraceEvent(
            step=i,
            block_id=blk,
            session_id=sid,
            is_shared_prefix=shared,
            next_use_step=nxt,
        )
    return out


def _zipf_cdf(n: int, alpha: float) -> list[float]:
    weights = [1.0 / ((i + 1) ** alpha) for i in range(n)]
    total = sum(weights)
    cdf = []
    acc = 0.0
    for w in weights:
        acc += w / total
        cdf.append(acc)
    cdf[-1] = 1.0
    return cdf


def _sample_cdf(rng: random.Random, cdf: list[float]) -> int:
    u = rng.random()
    lo, hi = 0, len(cdf) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if cdf[mid] < u:
            lo = mid + 1
        else:
            hi = mid
    return lo


def generate_trace(cfg: WorkloadConfig) -> list[TraceEvent]:
    """Generate a deterministic KV access trace for the given workload config."""
    rng = random.Random(cfg.seed)
    n_blocks = cfg.num_unique_blocks
    raw: list[tuple[int, int, bool]] = []

    if cfg.name == "zipf" or cfg.name == "adversarial":
        # Hot working set proportional to context, with Zipfian skew
        pool = min(n_blocks, max(192, int(cfg.context_tokens // 2048)))
        cdf = _zipf_cdf(pool, cfg.zipf_alpha)
        prefix_cutoff = max(8, pool // 10)
        for i in range(cfg.num_events):
            # 12% chance of sequential prefix scan within a session
            if i > 0 and rng.random() < 0.12:
                blk = (raw[-1][0] + 1) % prefix_cutoff
                raw.append((blk, i // 32, True))
            else:
                blk = _sample_cdf(rng, cdf)
                raw.append((blk, i // 32, blk < prefix_cutoff))

    elif cfg.name == "rag_burst":
        # Multi-turn RAG: bursts of 4-10 turns touching a small hot document cluster,
        # interleaved with long-tail cold document retrievals.
        doc_pool = min(n_blocks, max(256, int(cfg.context_tokens // 1536)))
        n_docs = max(16, doc_pool // 8)
        doc_cdf = _zipf_cdf(n_docs, 1.05)
        active_doc = _sample_cdf(rng, doc_cdf)
        burst_remaining = 0
        for i in range(cfg.num_events):
            if burst_remaining <= 0:
                if rng.random() < cfg.burst_prob:
                    active_doc = _sample_cdf(rng, doc_cdf)
                    burst_remaining = rng.randint(4, 10)
                else:
                    # One-off cold retrieval
                    cold_blk = doc_pool + (i % max(64, n_blocks))
                    raw.append((cold_blk, i // 16, False))
                    continue
            # Within burst, revisit blocks from active_doc with tight temporal locality
            offset = rng.randint(0, 7)
            blk = active_doc * 8 + offset
            raw.append((blk, active_doc, True))
            burst_remaining -= 1

    elif cfg.name == "zero_reuse":
        # Pure streaming single-turn: every block ID is strictly unique
        for i in range(cfg.num_events):
            raw.append((i, i // 16, False))

    else:
        raise ValueError(f"Unknown workload name: {cfg.name}")

    return annotate_next_use(raw)


def standard_context_ladder() -> list[int]:
    """Context lengths from 128K to 1M tokens."""
    return [131072, 262144, 524288, 1048576]
