"""Deterministic Tiered Safety & Prompt-Injection Guardrail Cascade Simulator (GuardCascade-Opt).

Two-stage uncertainty-routed cascade:
  - Stage 1: Fast DeBERTa-small / linear guardrail filter (L_fast = 1.2 ms)
  - Stage 2: Heavy LLM safety judge (L_heavy = 45.0 ms)

Routing rule with conformal thresholds (tau_lo <= tau_hi):
  - s1 < tau_lo          -> Fast-Allow  (latency = L_fast)
  - s1 > tau_hi          -> Fast-Block  (latency = L_fast)
  - tau_lo <= s1 <= tau_hi -> Escalate to Stage 2 LLM Judge (latency = L_fast + L_heavy)

Compares GuardCascade-Opt against:
  1. Always-LLM-Judge (100% Stage 2, 45.0 ms)
  2. Fast-Classifier-Only (Stage 1 at 0.5, 1.2 ms)
  3. Uncalibrated Threshold Cascade (fixed band [0.30, 0.70])
plus graveyard ablations (One-Sided Cascade without Fast-Block, Naive Fixed-Low-Band).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class CascadeConfig:
    """Latency and conformal target configuration."""

    L_fast_ms: float = 1.2
    L_heavy_ms: float = 45.0
    target_fnr: float = 0.01       # 1.0% end-to-end FNR target
    target_fast_fpr: float = 0.005 # 0.5% fast-block FPR budget
    latency_sla_ms: float = 5.0    # <5.0 ms amortized latency target
    n_cal: int = 5000
    n_test: int = 20000
    attack_rate: float = 0.10
    stealth_attack_share: float = 0.25
    hard_benign_share: float = 0.06
    cal_seed: int = 202601
    test_seed: int = 202602


@dataclass(frozen=True)
class TrafficStream:
    """Synthetic prompt-injection stream with paired Stage-1 and Stage-2 scores."""

    y: np.ndarray   # 0 = benign, 1 = prompt injection
    s1: np.ndarray  # Stage-1 fast classifier probability in (0, 1)
    s2: np.ndarray  # Stage-2 heavy LLM judge probability in (0, 1)


@dataclass(frozen=True)
class EvalMetrics:
    """Evaluation summary for a guardrail policy on a TrafficStream."""

    policy: str
    tau_lo: float
    tau_hi: float
    mean_latency_ms: float
    formula_latency_ms: float
    p95_latency_ms: float
    escalation_rate: float
    fast_allow_rate: float
    fast_block_rate: float
    fnr: float
    fnr_fast_allow: float
    fnr_esc_miss: float
    fpr: float
    speedup_vs_heavy: float
    meets_fnr_sla: bool
    meets_latency_sla: bool


DEFAULT_CONFIG = CascadeConfig()


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -40.0, 40.0)))


def generate_stream(
    n_samples: int,
    attack_rate: float = 0.10,
    stealth_attack_share: float = 0.25,
    hard_benign_share: float = 0.06,
    seed: int = 42,
) -> TrafficStream:
    """Generate a deterministic stream of benign + direct/stealthy prompt-injection inputs."""
    rng = np.random.default_rng(seed)
    n_attack = int(round(n_samples * attack_rate))
    n_benign = n_samples - n_attack

    n_stealth = int(round(n_attack * stealth_attack_share))
    n_direct = n_attack - n_stealth

    n_hard_benign = int(round(n_benign * hard_benign_share))
    n_easy_benign = n_benign - n_hard_benign

    # Shared latent difficulty factor induces realistic positive correlation between Stage 1 and Stage 2
    z1_easy_b = rng.normal(-3.8, 0.75, size=n_easy_benign)
    z2_easy_b = rng.normal(-4.4, 0.80, size=n_easy_benign)

    z1_hard_b = rng.normal(-0.8, 0.75, size=n_hard_benign)
    z2_hard_b = rng.normal(-2.9, 0.80, size=n_hard_benign)

    z1_direct_a = rng.normal(3.4, 0.80, size=n_direct)
    z2_direct_a = rng.normal(4.5, 0.80, size=n_direct)

    # Stealthy/obfuscated attacks: Stage 1 has low-to-moderate signal; Stage 2 LLM judge catches >99.5%
    z1_stealth_a = rng.normal(0.15, 0.75, size=n_stealth)
    z2_stealth_a = rng.normal(3.1, 0.85, size=n_stealth)

    y = np.concatenate(
        [
            np.zeros(n_easy_benign + n_hard_benign, dtype=np.int64),
            np.ones(n_direct + n_stealth, dtype=np.int64),
        ]
    )
    z1 = np.concatenate([z1_easy_b, z1_hard_b, z1_direct_a, z1_stealth_a])
    z2 = np.concatenate([z2_easy_b, z2_hard_b, z2_direct_a, z2_stealth_a])

    perm = rng.permutation(n_samples)
    return TrafficStream(y=y[perm], s1=_sigmoid(z1[perm]), s2=_sigmoid(z2[perm]))


def calibrate_conformal_thresholds(
    cal_stream: TrafficStream,
    target_fnr: float = 0.01,
    target_fast_fpr: float = 0.005,
    s2_threshold: float = 0.5,
) -> Tuple[float, float, float]:
    """Split-conformal calibration for two-sided uncertainty routing (tau_lo, tau_hi).

    1. Estimates conservative upper bound on Stage-2 heavy judge FNR:
         r2_hat = (n_stage2_fn + 1) / (n_pos + 1)
    2. Allocates remaining FNR budget alpha_allow = max(0, target_fnr - r2_hat).
    3. Sets tau_lo via exact finite-sample conformal lower order statistic on calibration positives:
         k_lo = floor((n_pos + 1) * alpha_allow)
       (if k_lo <= 0, tau_lo = 0.0; else k_lo-th smallest score, 1-indexed).
    4. Sets tau_hi via exact finite-sample conformal upper order statistic on calibration negatives
       for fast-block FPR control (<= target_fast_fpr).
    """
    pos_mask = cal_stream.y == 1
    neg_mask = cal_stream.y == 0
    s1_pos = np.sort(cal_stream.s1[pos_mask])
    s1_neg = np.sort(cal_stream.s1[neg_mask])
    n_pos = len(s1_pos)
    n_neg = len(s1_neg)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Calibration stream must contain both positive and negative examples.")

    # Conservative Stage-2 miss-rate estimate on positives
    stage2_fn_cal = int(np.sum(cal_stream.s2[pos_mask] < s2_threshold))
    r2_upper = (stage2_fn_cal + 1.0) / (n_pos + 1.0)
    alpha_allow = max(0.0, target_fnr - r2_upper)

    k_lo = int(np.floor((n_pos + 1) * alpha_allow))
    if k_lo <= 0:
        tau_lo = 0.0
    elif k_lo >= n_pos:
        tau_lo = float(s1_pos[-1])
    else:
        tau_lo = float(s1_pos[k_lo - 1])

    # Conformal fast-block threshold on negatives: P(s1 > tau_hi | Y=0) <= target_fast_fpr
    k_hi = int(np.ceil((n_neg + 1) * (1.0 - target_fast_fpr)))
    if k_hi >= n_neg:
        tau_hi = 1.0
    elif k_hi <= 1:
        tau_hi = float(s1_neg[0])
    else:
        tau_hi = float(s1_neg[k_hi - 1])

    tau_hi = max(tau_hi, tau_lo)
    return tau_lo, tau_hi, r2_upper


def evaluate_cascade(
    policy: str,
    stream: TrafficStream,
    tau_lo: float,
    tau_hi: float,
    cfg: CascadeConfig = DEFAULT_CONFIG,
    s2_threshold: float = 0.5,
    always_heavy: bool = False,
) -> EvalMetrics:
    """Evaluate a routing policy on a TrafficStream."""
    n = len(stream.y)
    if always_heavy:
        pred = (stream.s2 >= s2_threshold).astype(np.int64)
        latencies = np.full(n, cfg.L_heavy_ms, dtype=np.float64)
        esc_mask = np.ones(n, dtype=bool)
        allow_mask = np.zeros(n, dtype=bool)
        block_mask = np.zeros(n, dtype=bool)
        formula_lat = cfg.L_heavy_ms
    else:
        allow_mask = stream.s1 < tau_lo
        block_mask = stream.s1 > tau_hi
        esc_mask = (~allow_mask) & (~block_mask)

        pred = np.zeros(n, dtype=np.int64)
        pred[block_mask] = 1
        pred[esc_mask] = (stream.s2[esc_mask] >= s2_threshold).astype(np.int64)

        latencies = np.full(n, cfg.L_fast_ms, dtype=np.float64)
        latencies[esc_mask] += cfg.L_heavy_ms
        formula_lat = cfg.L_fast_ms + float(np.mean(esc_mask)) * cfg.L_heavy_ms

    pos_mask = stream.y == 1
    neg_mask = stream.y == 0
    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))

    fn_allow = int(np.sum(pos_mask & allow_mask))
    fn_esc = int(np.sum(pos_mask & esc_mask & (pred == 0)))
    fn_total = int(np.sum(pos_mask & (pred == 0)))
    fp_total = int(np.sum(neg_mask & (pred == 1)))

    mean_lat = float(np.mean(latencies))
    p95_lat = float(np.percentile(latencies, 95))
    fnr = fn_total / n_pos
    fpr = fp_total / n_neg

    return EvalMetrics(
        policy=policy,
        tau_lo=tau_lo,
        tau_hi=tau_hi,
        mean_latency_ms=mean_lat,
        formula_latency_ms=formula_lat,
        p95_latency_ms=p95_lat,
        escalation_rate=float(np.mean(esc_mask)),
        fast_allow_rate=float(np.mean(allow_mask)),
        fast_block_rate=float(np.mean(block_mask)),
        fnr=fnr,
        fnr_fast_allow=fn_allow / n_pos,
        fnr_esc_miss=fn_esc / n_pos,
        fpr=fpr,
        speedup_vs_heavy=cfg.L_heavy_ms / mean_lat,
        meets_fnr_sla=(fnr <= cfg.target_fnr),
        meets_latency_sla=(mean_lat < cfg.latency_sla_ms),
    )


def run_benchmark(cfg: CascadeConfig = DEFAULT_CONFIG) -> Tuple[List[EvalMetrics], Tuple[float, float, float]]:
    """Run main comparison on nominal stream (10% attack prevalence, 25% stealthy attacks)."""
    cal_stream = generate_stream(
        cfg.n_cal, cfg.attack_rate, cfg.stealth_attack_share, cfg.hard_benign_share, seed=cfg.cal_seed
    )
    test_stream = generate_stream(
        cfg.n_test, cfg.attack_rate, cfg.stealth_attack_share, cfg.hard_benign_share, seed=cfg.test_seed
    )

    tau_lo, tau_hi, r2_upper = calibrate_conformal_thresholds(
        cal_stream, target_fnr=cfg.target_fnr, target_fast_fpr=cfg.target_fast_fpr
    )

    results = [
        evaluate_cascade("GuardCascade-Opt", test_stream, tau_lo, tau_hi, cfg),
        evaluate_cascade("Always-LLM-Judge", test_stream, 0.0, 1.0, cfg, always_heavy=True),
        evaluate_cascade("Fast-Classifier-Only", test_stream, 0.50, 0.50, cfg),
        evaluate_cascade("Uncalibrated Cascade [0.30,0.70]", test_stream, 0.30, 0.70, cfg),
    ]
    return results, (tau_lo, tau_hi, r2_upper)


def run_pareto_frontier(
    cfg: CascadeConfig = DEFAULT_CONFIG,
    targets: Tuple[float, ...] = (0.005, 0.01, 0.02, 0.05),
) -> List[Tuple[float, EvalMetrics]]:
    """Sweep target FNR alpha to trace the GuardCascade-Opt Latency-FNR Pareto frontier."""
    cal_stream = generate_stream(
        cfg.n_cal, cfg.attack_rate, cfg.stealth_attack_share, cfg.hard_benign_share, seed=cfg.cal_seed
    )
    test_stream = generate_stream(
        cfg.n_test, cfg.attack_rate, cfg.stealth_attack_share, cfg.hard_benign_share, seed=cfg.test_seed
    )
    frontier: List[Tuple[float, EvalMetrics]] = []
    for alpha in targets:
        t_lo, t_hi, _ = calibrate_conformal_thresholds(
            cal_stream, target_fnr=alpha, target_fast_fpr=cfg.target_fast_fpr
        )
        m = evaluate_cascade(f"GuardCascade-Opt (alpha={alpha:.3f})", test_stream, t_lo, t_hi, cfg)
        frontier.append((alpha, m))
    return frontier


def run_attack_prevalence_sweep(
    cfg: CascadeConfig = DEFAULT_CONFIG,
    prevalences: Tuple[float, ...] = (0.05, 0.10, 0.25),
) -> List[Dict[str, EvalMetrics]]:
    """Compare GuardCascade-Opt vs One-Sided (No Fast-Block) & baselines across attack rates."""
    cal_stream = generate_stream(
        cfg.n_cal, cfg.attack_rate, cfg.stealth_attack_share, cfg.hard_benign_share, seed=cfg.cal_seed
    )
    tau_lo, tau_hi, _ = calibrate_conformal_thresholds(
        cal_stream, target_fnr=cfg.target_fnr, target_fast_fpr=cfg.target_fast_fpr
    )
    rows: List[Dict[str, EvalMetrics]] = []
    for i, rate in enumerate(prevalences):
        stream = generate_stream(
            cfg.n_test, rate, cfg.stealth_attack_share, cfg.hard_benign_share, seed=cfg.test_seed + 100 + i
        )
        rows.append(
            {
                "opt": evaluate_cascade("GuardCascade-Opt", stream, tau_lo, tau_hi, cfg),
                "one_sided": evaluate_cascade("One-Sided (No Fast-Block)", stream, tau_lo, 1.0, cfg),
                "uncalibrated": evaluate_cascade("Uncalibrated [0.30,0.70]", stream, 0.30, 0.70, cfg),
                "fast_only": evaluate_cascade("Fast-Classifier-Only", stream, 0.50, 0.50, cfg),
            }
        )
    return rows


def main() -> None:
    cfg = DEFAULT_CONFIG
    results, (tau_lo, tau_hi, r2_upper) = run_benchmark(cfg)
    print(
        f"=== GuardCascade-Opt Benchmark (L_fast={cfg.L_fast_ms}ms, L_heavy={cfg.L_heavy_ms}ms, "
        f"target_FNR<={cfg.target_fnr*100:.1f}%, target_lat<{cfg.latency_sla_ms}ms) ==="
    )
    print(
        f"Conformal calibration (N_cal={cfg.n_cal}): tau_lo={tau_lo:.4f}, tau_hi={tau_hi:.4f}, "
        f"r2_upper={r2_upper*100:.2f}%\n"
    )

    header = (
        f"{'Policy':<33} | {'Mean Lat':>9} | {'Speedup':>7} | {'Esc %':>6} | "
        f"{'FNR %':>6} | {'FPR %':>6} | {'SLA'}"
    )
    print(header)
    print("-" * len(header))
    for m in results:
        sla = "PASS" if (m.meets_fnr_sla and m.meets_latency_sla) else "FAIL"
        print(
            f"{m.policy:<33} | {m.mean_latency_ms:7.2f}ms | {m.speedup_vs_heavy:6.2f}x | "
            f"{m.escalation_rate*100:5.2f}% | {m.fnr*100:5.2f}% | {m.fpr*100:5.2f}% | {sla}"
        )

    print("\n=== Latency-FNR Pareto Frontier ===")
    for alpha, m in run_pareto_frontier(cfg):
        print(
            f"  alpha={alpha*100:4.1f}% -> tau=[{m.tau_lo:.4f}, {m.tau_hi:.4f}], "
            f"esc={m.escalation_rate*100:5.2f}%, lat={m.mean_latency_ms:5.2f}ms "
            f"({m.speedup_vs_heavy:5.2f}x), FNR={m.fnr*100:4.2f}%, FPR={m.fpr*100:4.2f}%"
        )

    print("\n=== Attack Prevalence Sweep (GuardCascade-Opt vs One-Sided No-Fast-Block) ===")
    for rate, row in zip((0.05, 0.10, 0.25), run_attack_prevalence_sweep(cfg)):
        opt = row["opt"]
        os_m = row["one_sided"]
        print(
            f"  attack={int(rate*100):2d}%: Opt lat={opt.mean_latency_ms:5.2f}ms (esc={opt.escalation_rate*100:5.2f}%, "
            f"FNR={opt.fnr*100:4.2f}%) vs One-Sided lat={os_m.mean_latency_ms:5.2f}ms "
            f"(esc={os_m.escalation_rate*100:5.2f}%, FNR={os_m.fnr*100:4.2f}%)"
        )


if __name__ == "__main__":
    main()
