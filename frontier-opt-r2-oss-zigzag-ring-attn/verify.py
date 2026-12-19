"""
Full verification suite for `frontier-opt-r2-oss-zigzag-ring-attn/`
(Zig-Zag Striped Causal Ring Attention extracted from `zhuzilin/ring-flash-attention`).

Checks:
  1. Exact FP64 numerical parity (< 1e-12 max abs error) between Full Causal Attention,
     Contiguous Ring Attention, and Zig-Zag Ring Attention across P in {2, 4, 8, 16}.
  2. Exact causal pair conservation: sum of per-rank pairs == N*(N+1)/2 for both ring schemes.
  3. Exact load balance: Zig-Zag achieves strictly 1.000x max/avg and 1.000x max/min across
     every rank and every off-diagonal step, vs Contiguous approaching 2.0x max/avg (1.984x)
     and (2P-1)x max/min (127.0x) at P=64.
  4. Zero extra ring communication: Zig-Zag sends strictly identical KV tokens per rank as
     Contiguous Ring Attention (`(P - 1) * 2c`).
  5. Step-time speedup scaling across P = 2..64 GPUs: monotonically approaches 2.0x
     (`1.500x` at P=2 -> `1.984x` at P=64).
  6. Determinism across repeated invocations.
  7. Lean 4 pure-core hygiene (ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`, >= 8 theorems).
  8. Lean 4 machine check (`/home/spark/.elan/bin/lean proofs.lean`, exit 0, zero warnings).
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

import numpy as np

from sim import (
    contiguous_ring_attention_fp64,
    full_causal_attention_fp64,
    run_numerical_parity_suite,
    simulate_cluster_scaling,
    zigzag_ring_attention_fp64,
)

ROOT = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


def strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def main() -> int:
    checks = []

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append((name, ok, detail))
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {detail}")

    # 1. Exact FP64 numerical parity (< 1e-12)
    parity = run_numerical_parity_suite(seed=2026)
    max_contig_err = max(row[3] for row in parity)
    max_zigzag_err = max(row[4] for row in parity)
    record(
        "fp64_numerical_parity",
        max_contig_err < 1e-12 and max_zigzag_err < 1e-12,
        f"max_contig_err={max_contig_err:.2e}, max_zigzag_err={max_zigzag_err:.2e} (threshold < 1e-12)",
    )

    # 2. Exact causal pair conservation & zero extra ring communication
    rng = np.random.default_rng(7)
    n, d, p = 256, 32, 8
    q = rng.standard_normal((n, d), dtype=np.float64)
    k = rng.standard_normal((n, d), dtype=np.float64)
    v = rng.standard_normal((n, d), dtype=np.float64)
    ref = full_causal_attention_fp64(q, k, v)
    rc = contiguous_ring_attention_fp64(q, k, v, p, ref_out=ref)
    rz = zigzag_ring_attention_fp64(q, k, v, p, ref_out=ref)
    expected_pairs = (n * (n + 1)) // 2
    ok_conserve = (
        rc.total_causal_pairs == expected_pairs
        and rz.total_causal_pairs == expected_pairs
        and rc.ring_kv_tokens_sent_per_rank == rz.ring_kv_tokens_sent_per_rank
        and len(set(rz.per_rank_causal_pairs)) == 1
    )
    record(
        "causal_pair_conservation_and_zero_extra_comm",
        ok_conserve,
        f"total_pairs={rz.total_causal_pairs}=={expected_pairs}, kv_sent/rank={rz.ring_kv_tokens_sent_per_rank}=={rc.ring_kv_tokens_sent_per_rank}, unique_zigzag_rank_loads={len(set(rz.per_rank_causal_pairs))}",
    )

    # 3. Exact 1.000x load balance vs ~2.0x contiguous imbalance across P=2..64
    scaling = simulate_cluster_scaling()
    all_zigzag_balanced = all(
        abs(r.zigzag_imbalance_max_avg - 1.0) < 1e-12
        and abs(r.zigzag_imbalance_max_min - 1.0) < 1e-12
        for r in scaling
    )
    r64 = scaling[-1]
    record(
        "load_balance_p2_to_p64",
        all_zigzag_balanced
        and r64.contig_imbalance_max_avg > 1.98
        and r64.contig_imbalance_max_min > 126.0,
        f"P=64: contig_max/avg={r64.contig_imbalance_max_avg:.3f}x (max/min={r64.contig_imbalance_max_min:.1f}x, waste={r64.contig_compute_waste_pct:.1f}%) -> zigzag=1.000x",
    )

    # 4. Monotonic step-time speedup approaching 2.0x across P=2..64
    speedups = [r.step_time_speedup for r in scaling]
    monotone = all(speedups[i] < speedups[i + 1] for i in range(len(speedups) - 1))
    record(
        "step_time_speedup_scaling",
        monotone and speedups[0] >= 1.49 and speedups[-1] >= 1.98,
        f"P=2: {speedups[0]:.3f}x -> P=8: {speedups[2]:.3f}x -> P=64: {speedups[-1]:.3f}x ({r64.contig_step_time_ms:.2f}ms -> {r64.zigzag_step_time_ms:.2f}ms)",
    )

    # 5. Determinism
    scaling_b = simulate_cluster_scaling()
    parity_b = run_numerical_parity_suite(seed=2026)
    record("determinism", scaling == scaling_b and parity == parity_b, "identical metrics across repeated runs")

    # 6. Lean 4 pure-core hygiene
    lean_code = strip_lean_comments((ROOT / "proofs.lean").read_text(encoding="utf-8"))
    no_mathlib = re.search(r"\bimport\s+Mathlib\b", lean_code) is None
    no_sorry = re.search(r"\bsorry\b", lean_code) is None
    no_axiom = re.search(r"^\s*axiom\b", lean_code, flags=re.MULTILINE) is None
    thm_count = len(re.findall(r"^\s*theorem\s+\w+", lean_code, flags=re.MULTILINE))
    record(
        "lean4_pure_core_hygiene",
        no_mathlib and no_sorry and no_axiom and thm_count >= 8,
        f"theorems={thm_count}, no_mathlib={no_mathlib}, no_sorry={no_sorry}, no_axiom={no_axiom}",
    )

    # 7. Lean 4 machine verification
    proc = subprocess.run(
        [str(LEAN_BIN), str(ROOT / "proofs.lean")],
        capture_output=True,
        text=True,
        check=False,
    )
    lean_ok = proc.returncode == 0 and proc.stdout.strip() == "" and proc.stderr.strip() == ""
    record(
        "lean4_machine_check",
        lean_ok,
        f"exit={proc.returncode}, warnings/errors={'none' if lean_ok else (proc.stdout + proc.stderr).strip()}",
    )

    passed = sum(1 for _, ok, _ in checks if ok)
    total = len(checks)
    print(f"\nSUMMARY: {passed}/{total} checks PASSED")
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
