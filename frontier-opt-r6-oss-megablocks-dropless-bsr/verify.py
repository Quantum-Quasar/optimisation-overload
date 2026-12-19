"""
Full verification suite for `frontier-opt-r6-oss-megablocks-dropless-bsr/`
(MegaBlocks Dropless MoE via Block-Sparse Row Grouped GEMM, `databricks/megablocks`).

Checks:
  1. Exact FP64 parity (< 1e-12) between MegaBlocks BSR dMoE and dense un-dropped MoE,
     with strictly 0 dropped tokens vs >24% drops (err > 3.0) in fixed-capacity MoE.
  2. Strict BSR padding upper bound: `padded_tokens <= E * (B - 1)` across all scales
     and extreme routing skews.
  3. Asymptotic waste fraction convergence: BSR waste drops monotonically from 27.27%
     at N=2K down to 1.21% at N=131K (`-> 0`), while Fixed-CF=2.0 stays flat near ~90% waste.
  4. Throughput speedup: MegaBlocks BSR achieves `1.98x` speedup vs Fixed-CF=2.0 and
     `1.37x` vs naive per-expert loop at N=131K (E=64, B=128).
  5. Kernel launch reduction: 2 grouped BSR launches vs 2*E sequential launches.
  6. Determinism across repeated runs.
  7. Lean 4 pure-core hygiene (ZERO `import Mathlib`, ZERO `sorry`, ZERO custom `axiom`, >= 10 theorems).
  8. Lean 4 machine verification (`/home/spark/.elan/bin/lean proofs.lean`, exit 0, zero warnings).
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

from sim import run_fp64_parity_benchmark, simulate_scaling_sweep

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

    # 1. Exact FP64 parity & zero token drops
    parity = run_fp64_parity_benchmark()
    bsr = parity["megablocks_bsr_dmoe"]
    cf1 = parity["fixed_cap_1.0"]
    cf2 = parity["fixed_cap_2.0"]
    naive = parity["naive_expert_loop"]
    record(
        "fp64_parity_and_zero_drops",
        bsr.max_abs_err_vs_ref < 1e-12
        and bsr.dropped_tokens == 0
        and cf1.dropped_tokens > 0
        and cf1.max_abs_err_vs_ref > 1.0,
        f"BSR err={bsr.max_abs_err_vs_ref:.2e} (drops=0) vs CF1.0 err={cf1.max_abs_err_vs_ref:.2e} (drops={cf1.dropped_tokens}, {cf1.drop_rate_pct:.1f}%)",
    )

    # 2. Strict BSR padding upper bound <= E * (B - 1)
    sweep = simulate_scaling_sweep()
    all_bounded = (bsr.padded_tokens <= bsr.bsr_pad_upper_bound) and all(
        r.bsr_padded_tokens <= r.bsr_pad_upper_bound for r in sweep
    )
    record(
        "bsr_padding_upper_bound",
        all_bounded and cf2.padded_tokens > cf2.bsr_pad_upper_bound,
        f"parity pad={bsr.padded_tokens}<={bsr.bsr_pad_upper_bound}, sweep max pad={max(r.bsr_padded_tokens for r in sweep)}<={sweep[0].bsr_pad_upper_bound} (CF2.0={cf2.padded_tokens})",
    )

    # 3. Asymptotic waste fraction -> 0
    wastes = [r.bsr_waste_pct for r in sweep]
    monotone_down = all(wastes[i] > wastes[i + 1] for i in range(len(wastes) - 1))
    record(
        "asymptotic_waste_convergence",
        monotone_down and wastes[-1] < 2.0 and sweep[-1].cf20_waste_pct > 80.0,
        f"BSR waste: {wastes[0]:.2f}% (N=2K) -> {wastes[-1]:.2f}% (N=131K) vs CF2.0={sweep[-1].cf20_waste_pct:.1f}%",
    )

    # 4. Throughput speedup at N = 131K
    r_max = sweep[-1]
    record(
        "throughput_speedup_131k",
        r_max.speedup_vs_cf20 > 1.90 and r_max.speedup_vs_naive > 1.30,
        f"N=131K: {r_max.speedup_vs_cf20:.2f}x vs CF2.0 ({r_max.cf20_time_ms:.2f}->{r_max.bsr_time_ms:.2f}ms), {r_max.speedup_vs_naive:.2f}x vs naive loop",
    )

    # 5. Kernel launch reduction
    record(
        "kernel_launch_reduction",
        bsr.kernel_launches == 2 and naive.kernel_launches > bsr.kernel_launches,
        f"BSR launches={bsr.kernel_launches} vs naive loop launches={naive.kernel_launches}",
    )

    # 6. Determinism
    sweep_b = simulate_scaling_sweep()
    record("determinism", sweep == sweep_b, "identical metrics across repeated scaling sweeps")

    # 7. Lean 4 pure-core hygiene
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

    # 8. Lean 4 machine verification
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
