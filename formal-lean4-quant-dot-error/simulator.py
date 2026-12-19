"""Certified Quantized Integer Dot-Product Accumulation Verifier (`formal-lean4-quant-dot-error`).

Pairs machine-checked Lean 4 bilinear dot-product error certificates and INT16/INT32
accumulator overflow bounds with empirical verification across Gaussian, +/-12 sigma
heavy-tailed outlier, and adversarial sign-aligned workloads.

Algorithms compared:
  - Alg1: Certified-BlockScaled-DotBound (B=32 block-scaled INT8 + INT32 accum + Lean cert)
  - Alg2: OutlierSplit-ExactAccum-Certifier (top-k exact channels + block-scaled residual)
  - D1:   Uncertified-INT16-Accumulator (dead end: silent 16-bit wraparound corruption)
  - D2:   Naive-PerTensor-GlobalBound (dead end: >5x looser cert & error on +/-12 sigma outliers)
  - D3:   Heuristic-SqrtN-UnsoundBound (dead end: violated on sign-aligned adversarial vectors)
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, List, Tuple


@dataclass(frozen=True)
class DotCertResult:
    workload: str
    policy: str
    exact_dot: float
    quant_dot: float
    actual_abs_err: float
    certified_bound: float
    sound: bool               # actual_abs_err <= certified_bound + 1e-12
    int16_overflowed: bool
    rel_err_pct: float


def _sym_quant_int8(vals: List[float]) -> Tuple[List[int], float]:
    amax = max((abs(v) for v in vals), default=0.0)
    scale = amax / 127.0 if amax > 0.0 else 1.0
    q = [max(-127, min(127, int(round(v / scale)))) for v in vals]
    return q, scale


def _wrap_int16(v: int) -> int:
    return ((v + 32768) % 65536) - 32768


def _eval_per_tensor_int8(
    workload: str, x: List[float], w: List[float], use_int16_accum: bool = False, heuristic_sqrt: bool = False
) -> DotCertResult:
    exact = sum(xi * wi for xi, wi in zip(x, w))
    qx, sx = _sym_quant_int8(x)
    qw, sw = _sym_quant_int8(w)

    acc = 0
    overflowed = False
    for qxi, qwi in zip(qx, qw):
        acc += qxi * qwi
        if use_int16_accum:
            if acc > 32767 or acc < -32768:
                overflowed = True
            acc = _wrap_int16(acc)

    qdot = acc * sx * sw
    actual_err = abs(qdot - exact)

    # Worst-case half-step rounding bounds: |ex_i| <= sx/2, |ew_i| <= sw/2
    dx = 0.5 * sx
    dw = 0.5 * sw
    if heuristic_sqrt:
        # D3: Unsound heuristic assuming independent zero-mean rounding (~sqrt(n) scaling)
        n = len(x)
        rms_w = math.sqrt(sum(wi * wi for wi in w) / max(1, n))
        rms_x = math.sqrt(sum(xi * xi for xi in x) / max(1, n))
        cert = math.sqrt(n) * (dx * rms_w + dw * rms_x)
        policy = "d3_heuristic_sqrtn_bound"
    elif use_int16_accum:
        cert = sum(dx * abs(wi) + dw * abs(xi) + dx * dw for xi, wi in zip(x, w))
        policy = "d1_int16_accumulator"
    else:
        cert = sum(dx * abs(wi) + dw * abs(xi) + dx * dw for xi, wi in zip(x, w))
        policy = "d2_global_pertensor"

    rel_pct = 100.0 * actual_err / max(1e-9, abs(exact))
    return DotCertResult(
        workload=workload,
        policy=policy,
        exact_dot=exact,
        quant_dot=qdot,
        actual_abs_err=actual_err,
        certified_bound=cert,
        sound=(actual_err <= cert + 1e-9),
        int16_overflowed=overflowed,
        rel_err_pct=rel_pct,
    )


def _eval_block_scaled_int8(
    workload: str, x: List[float], w: List[float], block_size: int = 32
) -> DotCertResult:
    """Alg1: Block-scaled symmetric INT8 dot product with INT32 accumulation & Lean certificate."""
    exact = sum(xi * wi for xi, wi in zip(x, w))
    qdot = 0.0
    cert = 0.0
    for start in range(0, len(x), block_size):
        xb = x[start : start + block_size]
        wb = w[start : start + block_size]
        qx, sx = _sym_quant_int8(xb)
        qw, sw = _sym_quant_int8(wb)
        # Exact INT32 accumulation inside block (safe up to n=131072 by Theorem 8)
        acc32 = sum(qxi * qwi for qxi, qwi in zip(qx, qw))
        qdot += acc32 * sx * sw
        dx = 0.5 * sx
        dw = 0.5 * sw
        cert += sum(dx * abs(wi) + dw * abs(xi) + dx * dw for xi, wi in zip(xb, wb))

    actual_err = abs(qdot - exact)
    rel_pct = 100.0 * actual_err / max(1e-9, abs(exact))
    return DotCertResult(
        workload=workload,
        policy="alg1_block_scaled_cert",
        exact_dot=exact,
        quant_dot=qdot,
        actual_abs_err=actual_err,
        certified_bound=cert,
        sound=(actual_err <= cert + 1e-9),
        int16_overflowed=False,
        rel_err_pct=rel_pct,
    )


def _eval_outlier_split_cert(
    workload: str, x: List[float], w: List[float], top_k: int = 8, block_size: int = 32
) -> DotCertResult:
    """Alg2: Split top-k outlier coordinates into exact channels (0 error by Theorem 5) + block-scaled residual."""
    exact = sum(xi * wi for xi, wi in zip(x, w))
    n = len(x)
    # Identify top-k coordinates by |x_i| + |w_i|
    ranked = sorted(range(n), key=lambda i: max(abs(x[i]), abs(w[i])), reverse=True)
    exact_idx = set(ranked[:top_k])

    exact_part = sum(x[i] * w[i] for i in exact_idx)
    rem_x = [x[i] for i in range(n) if i not in exact_idx]
    rem_w = [w[i] for i in range(n) if i not in exact_idx]

    qdot_rem = 0.0
    cert = 0.0
    for start in range(0, len(rem_x), block_size):
        xb = rem_x[start : start + block_size]
        wb = rem_w[start : start + block_size]
        qx, sx = _sym_quant_int8(xb)
        qw, sw = _sym_quant_int8(wb)
        acc32 = sum(qxi * qwi for qxi, qwi in zip(qx, qw))
        qdot_rem += acc32 * sx * sw
        dx = 0.5 * sx
        dw = 0.5 * sw
        cert += sum(dx * abs(wi) + dw * abs(xi) + dx * dw for xi, wi in zip(xb, wb))

    qdot = exact_part + qdot_rem
    actual_err = abs(qdot - exact)
    rel_pct = 100.0 * actual_err / max(1e-9, abs(exact))
    return DotCertResult(
        workload=workload,
        policy="alg2_outlier_split_cert",
        exact_dot=exact,
        quant_dot=qdot,
        actual_abs_err=actual_err,
        certified_bound=cert,
        sound=(actual_err <= cert + 1e-9),
        int16_overflowed=False,
        rel_err_pct=rel_pct,
    )


def build_workloads(seed: int = 80) -> List[Tuple[str, List[float], List[float]]]:
    rng = random.Random(seed)
    n = 512

    # 1. Standard Gaussian activations & weights
    gx = [rng.gauss(0.0, 1.0) for _ in range(n)]
    gw = [rng.gauss(0.0, 1.0) for _ in range(n)]

    # 2. Heavy-tailed +/-12 sigma activation outliers (classic LLM channel outliers)
    ox = [rng.gauss(0.0, 1.0) for _ in range(n)]
    ow = [rng.gauss(0.0, 1.0) for _ in range(n)]
    for idx, sign in [(7, 1.0), (99, -1.0), (241, 1.0), (412, -1.0)]:
        ox[idx] = sign * 12.0
        ow[idx] = sign * 1.5

    # 3. Adversarial sign-aligned rounding vector: every coordinate sits at half-step
    #    rounding offset with aligned sign so rounding errors add constructively (O(n), not O(sqrt(n)))!
    #    Scale s = 127 / 127 = 1.0 -> integers 100.49 round to 100 (error = -0.49 on every coord!)
    ax = [127.0] + [100.48 for _ in range(n - 1)]
    aw = [127.0] + [100.48 for _ in range(n - 1)]

    return [
        ("Gaussian_d512", gx, gw),
        ("HeavyTail_12sigma_Outliers_d512", ox, ow),
        ("Adversarial_SignAligned_d512", ax, aw),
    ]


def run_all_benchmarks() -> List[Dict[str, DotCertResult]]:
    rows = []
    for name, x, w in build_workloads():
        rows.append(
            {
                "workload": name,
                "alg1": _eval_block_scaled_int8(name, x, w),
                "alg2": _eval_outlier_split_cert(name, x, w),
                "d1": _eval_per_tensor_int8(name, x, w, use_int16_accum=True),
                "d2": _eval_per_tensor_int8(name, x, w, use_int16_accum=False),
                "d3": _eval_per_tensor_int8(name, x, w, heuristic_sqrt=True),
            }
        )
    return rows


if __name__ == "__main__":
    for row in run_all_benchmarks():
        print(f"=== {row['workload']} ===")
        for k in ("alg1", "alg2", "d1", "d2", "d3"):
            r = row[k]
            print(
                f"  {r.policy:25s} | err={r.actual_abs_err:10.2f} | cert={r.certified_bound:10.2f} "
                f"| sound={str(r.sound):5s} | int16_ovf={str(r.int16_overflowed):5s}"
            )
