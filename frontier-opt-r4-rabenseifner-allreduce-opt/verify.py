"""
Full verification suite for `frontier-opt-r4-rabenseifner-allreduce-opt/`
(Rabenseifner Recursive Halving-Doubling AllReduce vs Ring AllReduce).

Checks:
  1. Exact FP64 reduction parity (< 1e-12 across ALL P ranks) from P = 2 to P = 1024.
  2. Exact bandwidth optimality: Rabenseifner sends strictly `2 * ((P - 1) / P) * M`
     elements per rank (`bw_ratio == 1.000x` vs Ring) across all P = 2..1024.
  3. Exponential latency hop reduction: `2046 -> 20` hops at P = 1024 (`102.3x`,
     eliminating `2026` redundant hops).
  4. Wall-clock speedup on non-blocking fabric: `> 100x` at 64 KB and `> 30x` at 16 MB
     for P = 1024.
  5. Exact crossover message size `M*` on congested fabric (`beta_rab > beta_ring`):
     Rabenseifner strictly wins below `M*`, Ring strictly wins above `M*`.
  6. Naive binary-tree AllReduce suffers `O(log P)` bandwidth blowup (`10x` at P = 1024).
  7. Determinism across repeated runs.
  8. Lean 4 pure-core hygiene (ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`, >= 10 theorems).
  9. Lean 4 machine verification (`/home/spark/.elan/bin/lean proofs.lean`, exit 0, zero warnings).
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

from sim import (
    FabricSpec,
    allreduce_time_us,
    crossover_message_bytes,
    run_full_scale_benchmark,
)

ROOT = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")


def strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def main() -> int:
    checks = []
    spec = FabricSpec()

    def record(name: str, ok: bool, detail: str) -> None:
        checks.append((name, ok, detail))
        status = "PASS" if ok else "FAIL"
        print(f"[{status}] {name}: {detail}")

    rows = run_full_scale_benchmark(seed=2026, spec=spec)

    # 1. Exact FP64 reduction parity (< 1e-12) across P = 2..1024
    max_ring_err = max(r.ring_err for r in rows)
    max_rab_err = max(r.rab_err for r in rows)
    record(
        "fp64_parity_p2_to_p1024",
        max_ring_err < 1e-12 and max_rab_err < 1e-12,
        f"max_ring_err={max_ring_err:.2e}, max_rab_err={max_rab_err:.2e} across P=2..1024 (threshold < 1e-12)",
    )

    # 2. Exact bandwidth optimality (1.000x ratio vs Ring)
    all_bw_opt = all(abs(r.bw_ratio_rab_over_ring - 1.0) < 1e-12 for r in rows)
    record(
        "exact_bandwidth_optimality",
        all_bw_opt,
        "Rabenseifner matches Ring 2*((P-1)/P)*M volume identically (1.000x) across all 10 scales",
    )

    # 3. 1024-GPU latency hop reduction (2046 -> 20 = 102.3x)
    r1024 = rows[-1]
    record(
        "hop_reduction_1024_gpus",
        r1024.world_size == 1024
        and r1024.ring_hops == 2046
        and r1024.rab_hops == 20
        and r1024.hop_reduction_x > 102.0,
        f"P=1024: {r1024.ring_hops} -> {r1024.rab_hops} hops ({r1024.hop_reduction_x:.1f}x reduction, {r1024.ring_hops - r1024.rab_hops} eliminated)",
    )

    # 4. Wall-clock speedup at P = 1024
    record(
        "wall_clock_speedup_1024",
        r1024.speedup_64kb > 100.0 and r1024.speedup_16mb > 30.0,
        f"P=1024: 64KB {r1024.time_64kb_ring_us:.1f}->{r1024.time_64kb_rab_us:.1f}us ({r1024.speedup_64kb:.1f}x), 16MB {r1024.speedup_16mb:.2f}x",
    )

    # 5. Exact crossover message size M* on congested fabric
    m_star = crossover_message_bytes(64, spec)
    t_rab_lo = allreduce_time_us("rabenseifner", 64, m_star * 0.5, spec.alpha_us, spec.congested_rab_bw_gbps)
    t_ring_lo = allreduce_time_us("ring", 64, m_star * 0.5, spec.alpha_us, spec.ring_bw_gbps)
    t_rab_hi = allreduce_time_us("rabenseifner", 64, m_star * 2.0, spec.alpha_us, spec.congested_rab_bw_gbps)
    t_ring_hi = allreduce_time_us("ring", 64, m_star * 2.0, spec.alpha_us, spec.ring_bw_gbps)
    t_rab_eq = allreduce_time_us("rabenseifner", 64, m_star, spec.alpha_us, spec.congested_rab_bw_gbps)
    t_ring_eq = allreduce_time_us("ring", 64, m_star, spec.alpha_us, spec.ring_bw_gbps)
    ok_cross = (t_rab_lo < t_ring_lo) and (t_ring_hi < t_rab_hi) and abs(t_rab_eq - t_ring_eq) < 1e-6
    record(
        "congested_fabric_crossover_m_star",
        ok_cross,
        f"P=64 M*={m_star/(1024*1024):.1f}MB: below M* Rab={t_rab_lo:.1f}<Ring={t_ring_lo:.1f}us; above M* Ring={t_ring_hi:.1f}<Rab={t_rab_hi:.1f}us",
    )

    # 6. Naive binary tree O(log P) bandwidth blowup at P = 1024, 256 MB
    t_tree = allreduce_time_us("naive_tree", 1024, 256 * 1024 * 1024.0, spec.alpha_us, spec.ring_bw_gbps)
    t_rab_256 = allreduce_time_us("rabenseifner", 1024, 256 * 1024 * 1024.0, spec.alpha_us, spec.ring_bw_gbps)
    tree_ratio = t_tree / t_rab_256
    record(
        "naive_tree_bandwidth_blowup",
        tree_ratio > 9.5,
        f"P=1024, 256MB: naive_tree={t_tree:.1f}us vs rabenseifner={t_rab_256:.1f}us ({tree_ratio:.2f}x slower)",
    )

    # 7. Determinism
    rows_b = run_full_scale_benchmark(seed=2026, spec=spec)
    record("determinism", rows == rows_b, "identical outputs across repeated full P=2..1024 runs")

    # 8. Lean 4 pure-core hygiene
    lean_code = strip_lean_comments((ROOT / "proofs.lean").read_text(encoding="utf-8"))
    no_mathlib = re.search(r"\bimport\s+Mathlib\b", lean_code) is None
    no_sorry = re.search(r"\bsorry\b", lean_code) is None
    no_axiom = re.search(r"^\s*axiom\b", lean_code, flags=re.MULTILINE) is None
    thm_count = len(re.findall(r"^\s*theorem\s+\w+", lean_code, flags=re.MULTILINE))
    record(
        "lean4_pure_core_hygiene",
        no_mathlib and no_sorry and no_axiom and thm_count >= 10,
        f"theorems={thm_count}, no_mathlib={no_mathlib}, no_sorry={no_sorry}, no_axiom={no_axiom}",
    )

    # 9. Lean 4 machine verification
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
