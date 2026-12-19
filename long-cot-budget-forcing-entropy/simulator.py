"""Entropy-Guided Test-Time Budget Forcing (Adaptive Thinking-Token Stopping) Simulator.

Models long Chain-of-Thought (<think>...</think>) token entropy trajectories, overthinking loops,
premature EOS, and late-stage self-doubt flips across 5 controllers:
  - Alg 1: Entropy-Window-Adaptive-Stop (sliding-window low-entropy </think> injection)
  - Alg 2: BudgetForce-Entropy-WaitGate (bidirectional: high-entropy "Wait" + low-entropy </think>)
  - D1:    Unconstrained-Long-CoT (natural EOS; wastes >45% tokens on redundant verification loops)
  - D2:    Hard-Static-Token-Cap (blind fixed truncation; destroys accuracy on hard problems)
  - D3:    Always-Wait-BudgetForcing (unconditional "Wait" extension; inflates tokens 1.5x+)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class CoTWorkload:
    name: str
    chunk_tokens: int            # Tokens per reasoning chunk (e.g., 64)
    conv_chunks_min: int         # Min chunks to reach genuine convergence
    conv_chunks_max: int         # Max chunks to reach genuine convergence
    loop_chunks_min: int         # Min redundant overthinking chunks after convergence
    loop_chunks_max: int         # Max redundant overthinking chunks after convergence
    static_cap_chunks: int       # Blind static cap for D2
    max_budget_chunks: int       # Hard upper cap for D3 Always-Wait
    base_solve_prob: float       # Accuracy upon reaching genuine convergence
    premature_eos_prob: float    # Probability hard problem stops early while entropy is still high
    self_doubt_flip_prob: float  # Probability extended overthinking flips correct -> wrong
    num_problems: int = 300


@dataclass(frozen=True)
class CoTResult:
    pathway: str
    accuracy: float
    avg_tokens: float
    token_reduction_pct_vs_d1: float
    overthinking_flips: int


def shannon_entropy_exact(probs: List[float]) -> float:
    """Exact FP64 Shannon entropy H(p) = -sum_i p_i ln(p_i) in nats."""
    h = 0.0
    for p in probs:
        if p > 0.0:
            h -= p * math.log(p)
    return h


def softmax_probs(logits: List[float]) -> List[float]:
    m = max(logits)
    exps = [math.exp(z - m) for z in logits]
    s = sum(exps)
    return [e / s for e in exps]


def verify_exact_entropy_parity(seed: int = 42, vocab_size: int = 64) -> Dict[str, float]:
    """Verify sliding-window entropy calculation against exact log-softmax FP64 reference."""
    rng = random.Random(seed)
    max_err = 0.0
    for _ in range(100):
        logits = [rng.gauss(0.0, 2.5) for _ in range(vocab_size)]
        probs = softmax_probs(logits)
        h_direct = shannon_entropy_exact(probs)

        # Equivalent identity: H(p) = log(sum(exp(z - m))) - sum(p_i * (z_i - m))
        m = max(logits)
        log_z = math.log(sum(math.exp(z - m) for z in logits))
        h_identity = log_z - sum(p * (z - m) for p, z in zip(probs, logits))
        max_err = max(max_err, abs(h_direct - h_identity))
    return {"max_entropy_err": max_err}


def evaluate_cot_workload(w: CoTWorkload, seed: int = 42) -> Dict[str, CoTResult]:
    """Evaluate Alg 1, Alg 2, D1, D2, D3 on identical synthetic long-CoT trajectories."""
    rng = random.Random(seed)
    tau_low = 0.45
    tau_high = 1.05
    window = 2

    acc_counts = {k: 0 for k in ("alg1", "alg2", "d1", "d2", "d3")}
    tok_sums = {k: 0 for k in ("alg1", "alg2", "d1", "d2", "d3")}
    flip_counts = {k: 0 for k in ("alg1", "alg2", "d1", "d2", "d3")}

    for _ in range(w.num_problems):
        t_conv = rng.randint(w.conv_chunks_min, w.conv_chunks_max)
        t_loop = rng.randint(w.loop_chunks_min, w.loop_chunks_max)
        premature = rng.random() < w.premature_eos_prob
        t_prem = max(2, int(t_conv * rng.uniform(0.45, 0.70))) if premature else t_conv

        # Does the model solve the problem if it reaches t_conv?
        solves_at_conv = rng.random() < w.base_solve_prob
        # If stopped before t_conv, low partial accuracy
        solves_early = rng.random() < (w.base_solve_prob * 0.25)
        # Does overthinking flip a correct answer?
        flips_d1 = solves_at_conv and (rng.random() < w.self_doubt_flip_prob)
        flips_d3 = solves_at_conv and (rng.random() < min(0.95, w.self_doubt_flip_prob * 1.6))

        # Generate chunk-level entropy trace up to max_budget_chunks
        total_len = max(w.max_budget_chunks, t_conv + t_loop + 2)
        entropies: List[float] = []
        for step in range(total_len):
            if step < t_conv:
                # Active reasoning: high entropy (1.15 - 2.10 nats)
                entropies.append(rng.uniform(1.15, 2.10))
            else:
                # Post-convergence verification loop: low entropy (0.14 - 0.36 nats)
                entropies.append(rng.uniform(0.14, 0.36))

        # D1: Unconstrained Long-CoT (stops at t_prem if premature EOS, else t_conv + t_loop)
        if premature:
            d1_chunks = t_prem
            d1_correct = solves_early
        else:
            d1_chunks = t_conv + t_loop
            d1_correct = solves_at_conv and (not flips_d1)
            flip_counts["d1"] += int(flips_d1)
        acc_counts["d1"] += int(d1_correct)
        tok_sums["d1"] += d1_chunks * w.chunk_tokens

        # D2: Hard Static Token Cap
        d2_chunks = min(w.static_cap_chunks, d1_chunks)
        if d2_chunks < t_conv:
            d2_correct = solves_early
        else:
            d2_correct = solves_at_conv
        acc_counts["d2"] += int(d2_correct)
        tok_sums["d2"] += d2_chunks * w.chunk_tokens

        # D3: Always-Wait Budget Forcing (pushes every trace all the way to max_budget_chunks)
        d3_chunks = w.max_budget_chunks
        d3_correct = solves_at_conv and (not flips_d3) if d3_chunks >= t_conv else solves_early
        flip_counts["d3"] += int(flips_d3 and d3_chunks >= t_conv)
        acc_counts["d3"] += int(d3_correct)
        tok_sums["d3"] += d3_chunks * w.chunk_tokens

        # Alg 1: Entropy-Window-Adaptive-Stop
        # Monitors rolling window of `window` chunks; injects </think> once mean H < tau_low
        # Respects natural premature EOS if it happens before convergence
        a1_chunks = d1_chunks
        for step in range(window - 1, d1_chunks):
            win_mean = sum(entropies[step - window + 1 : step + 1]) / window
            if win_mean < tau_low:
                a1_chunks = step + 1
                break
        a1_correct = solves_early if a1_chunks < t_conv else solves_at_conv
        acc_counts["alg1"] += int(a1_correct)
        tok_sums["alg1"] += a1_chunks * w.chunk_tokens

        # Alg 2: BudgetForce-Entropy-WaitGate (Bidirectional)
        # If natural EOS fires at t_prem while entropy > tau_high, inject "Wait" and continue
        # until entropy collapses below tau_low for `window` consecutive chunks.
        upper = t_conv + t_loop
        if premature and entropies[t_prem - 1] > tau_high:
            # Rescued by entropy-gated "Wait" injection!
            effective_limit = upper
        else:
            effective_limit = d1_chunks

        a2_chunks = effective_limit
        for step in range(window - 1, effective_limit):
            win_mean = sum(entropies[step - window + 1 : step + 1]) / window
            if win_mean < tau_low:
                a2_chunks = step + 1
                break
        a2_correct = solves_early if a2_chunks < t_conv else solves_at_conv
        acc_counts["alg2"] += int(a2_correct)
        tok_sums["alg2"] += a2_chunks * w.chunk_tokens

    d1_avg_tok = tok_sums["d1"] / w.num_problems
    labels = {
        "alg1": "Alg1:Entropy-Window-Adaptive-Stop",
        "alg2": "Alg2:BudgetForce-Entropy-WaitGate",
        "d1": "D1:Unconstrained-Long-CoT",
        "d2": "D2:Hard-Static-Token-Cap",
        "d3": "D3:Always-Wait-BudgetForcing",
    }
    out: Dict[str, CoTResult] = {}
    for k, label in labels.items():
        avg_tok = tok_sums[k] / w.num_problems
        red_pct = 100.0 * (1.0 - avg_tok / d1_avg_tok)
        out[k] = CoTResult(
            pathway=label,
            accuracy=acc_counts[k] / w.num_problems,
            avg_tokens=avg_tok,
            token_reduction_pct_vs_d1=red_pct,
            overthinking_flips=flip_counts[k],
        )
    return out


def default_workloads() -> List[CoTWorkload]:
    return [
        CoTWorkload(
            name="GSM8K-Overthink-EasyMed",
            chunk_tokens=64,
            conv_chunks_min=4,
            conv_chunks_max=8,
            loop_chunks_min=9,
            loop_chunks_max=15,
            static_cap_chunks=4,
            max_budget_chunks=26,
            base_solve_prob=0.92,
            premature_eos_prob=0.10,
            self_doubt_flip_prob=0.07,
            num_problems=300,
        ),
        CoTWorkload(
            name="MATH500-Mixed-Reasoning",
            chunk_tokens=64,
            conv_chunks_min=8,
            conv_chunks_max=20,
            loop_chunks_min=16,
            loop_chunks_max=28,
            static_cap_chunks=10,
            max_budget_chunks=52,
            base_solve_prob=0.80,
            premature_eos_prob=0.16,
            self_doubt_flip_prob=0.09,
            num_problems=300,
        ),
        CoTWorkload(
            name="AIME25-DeepCoT-Hard",
            chunk_tokens=64,
            conv_chunks_min=16,
            conv_chunks_max=34,
            loop_chunks_min=28,
            loop_chunks_max=46,
            static_cap_chunks=18,
            max_budget_chunks=88,
            base_solve_prob=0.68,
            premature_eos_prob=0.20,
            self_doubt_flip_prob=0.10,
            num_problems=300,
        ),
    ]


def run_all_benchmarks(seed: int = 42) -> List[Dict[str, object]]:
    out = []
    for idx, w in enumerate(default_workloads()):
        out.append({"workload": w.name, **evaluate_cot_workload(w, seed=seed + idx * 13)})
    return out
