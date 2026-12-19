"""Full verification suite for InfAware-Chinchilla (Wave 30).

Checks:
  1. Lean 4 pure-core hygiene (Init-only, zero sorry/axiom/Mathlib, >=8 theorems)
  2. Lean 4 compilation via /home/spark/.elan/bin/lean proofs.lean
  3. Exact Chinchilla recovery at D_inf = 0
  4. Iso-loss constraint fidelity (|L - L*| < 1e-12) across all policies & demands
  5. KKT optimality residual (< 1e-12) & cross-check against direct scalar minimizer
  6. Strict monotonic reduction of N* and growth of D*/N* as D_inf grows
  7. Exact overtraining break-even serving volume D_inf* parity & regime flip
  8. Universal lifecycle FLOP dominance over Classic Chinchilla, Fixed 100:1, Naive Smallest
  9. Headline savings thresholds at D_inf = 10^14 tokens
 10. Multi-loss sensitivity sweep (L* in {2.10, 2.00, 1.90})
 11. Determinism check

Exits 0 on PASS, 1 on any failure.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
from typing import Callable, List, Tuple

from sim import (
    DEFAULT_L_TARGET,
    DEFAULT_PARAMS,
    SERVING_DEMANDS,
    breakeven_serving_volume,
    cross_check_direct_minimizer,
    lifecycle_compute,
    run_benchmark_sweep,
    solve_classic_chinchilla,
    solve_fixed_ratio,
    solve_infaware_chinchilla,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = pathlib.Path("/home/spark/.elan/bin/lean")
PROOFS_PATH = LAB_DIR / "proofs.lean"


def strip_lean_comments(src: str) -> str:
    """Remove Lean 4 block comments (/- ... -/) and line comments (-- ...)."""
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    no_line = re.sub(r"--[^\n]*", "", no_block)
    return no_line


def check_lean_hygiene() -> str:
    src = PROOFS_PATH.read_text(encoding="utf-8")
    code = strip_lean_comments(src)
    assert not re.search(r"\bimport\s+Mathlib\b", code), "Found forbidden Mathlib import"
    assert not re.search(r"\bsorry\b", code), "Found forbidden sorry"
    assert not re.search(r"\baxiom\b", code), "Found forbidden custom axiom"
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >=8 theorems, found {len(theorems)}"
    return f"{len(theorems)} pure-core Init-only theorems (0 sorry, 0 axiom, 0 Mathlib)"


def check_lean_compile() -> str:
    lean_exe = str(LEAN_BIN) if LEAN_BIN.exists() else "lean"
    proc = subprocess.run(
        [lean_exe, str(PROOFS_PATH)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean compile failed:\n{proc.stdout}\n{proc.stderr}"
    return "compiled with 0 errors"


def check_chinchilla_recovery() -> str:
    opt0 = solve_infaware_chinchilla(DEFAULT_L_TARGET, 0.0, DEFAULT_PARAMS)
    chin0 = solve_classic_chinchilla(DEFAULT_L_TARGET, 0.0, DEFAULT_PARAMS)
    rel_n = abs(opt0.N - chin0.N) / chin0.N
    rel_d = abs(opt0.D - chin0.D) / chin0.D
    rel_c = abs(opt0.C_tot - chin0.C_tot) / chin0.C_tot
    assert max(rel_n, rel_d, rel_c) < 1e-12, f"Mismatch at D_inf=0: {rel_n}, {rel_d}, {rel_c}"
    assert 19.5 <= chin0.ratio_D_over_N <= 21.0, f"Unexpected Chinchilla ratio: {chin0.ratio_D_over_N}"
    return f"N*={opt0.N/1e9:.3f}B, D*/N*={opt0.ratio_D_over_N:.2f}:1 (rel_err={max(rel_n, rel_d):.2e})"


def check_isoloss_fidelity() -> str:
    rows = run_benchmark_sweep(DEFAULT_L_TARGET, SERVING_DEMANDS, DEFAULT_PARAMS)
    max_err = 0.0
    for row in rows:
        for res in row.values():
            err = abs(res.loss_achieved - DEFAULT_L_TARGET)
            max_err = max(max_err, err)
            assert err < 1e-12, f"Iso-loss violation for {res.policy} at D_inf={res.D_inf}: err={err}"
    return f"max |L - L*| = {max_err:.2e} (< 1e-12)"


def check_kkt_and_direct_minimizer() -> str:
    max_kkt = 0.0
    max_rel_n = 0.0
    max_rel_c = 0.0
    for d_inf in SERVING_DEMANDS:
        opt = solve_infaware_chinchilla(DEFAULT_L_TARGET, d_inf, DEFAULT_PARAMS)
        max_kkt = max(max_kkt, abs(opt.kkt_residual))
        assert abs(opt.kkt_residual) < 1e-12, f"KKT residual too large at D_inf={d_inf}: {opt.kkt_residual}"
        if d_inf > 0.0:
            n_dir, c_dir = cross_check_direct_minimizer(DEFAULT_L_TARGET, d_inf, DEFAULT_PARAMS)
            rel_n = abs(opt.N - n_dir) / opt.N
            rel_c = abs(opt.C_tot - c_dir) / opt.C_tot
            max_rel_n = max(max_rel_n, rel_n)
            max_rel_c = max(max_rel_c, rel_c)
            assert rel_n < 1e-5 and rel_c < 1e-10, (
                f"Direct minimizer disagreement at D_inf={d_inf}: rel_n={rel_n}, rel_c={rel_c}"
            )
    return f"max |KKT|={max_kkt:.2e}, max direct-opt rel_N={max_rel_n:.2e}, rel_C={max_rel_c:.2e}"


def check_monotonicity() -> str:
    sols = [solve_infaware_chinchilla(DEFAULT_L_TARGET, d, DEFAULT_PARAMS) for d in SERVING_DEMANDS]
    for prev, curr in zip(sols, sols[1:]):
        assert curr.N < prev.N, f"N* did not strictly decrease: {prev.N} -> {curr.N}"
        assert curr.D > prev.D, f"D* did not strictly increase: {prev.D} -> {curr.D}"
        assert curr.ratio_D_over_N > prev.ratio_D_over_N, (
            f"D*/N* did not strictly increase: {prev.ratio_D_over_N} -> {curr.ratio_D_over_N}"
        )
    return (
        f"N*: {sols[0].N/1e9:.3f}B -> {sols[-1].N/1e9:.3f}B; "
        f"D*/N*: {sols[0].ratio_D_over_N:.1f}:1 -> {sols[-1].ratio_D_over_N:.1f}:1"
    )


def check_breakeven_parity() -> str:
    chin = solve_classic_chinchilla(DEFAULT_L_TARGET, 0.0, DEFAULT_PARAMS)
    f100 = solve_fixed_ratio(DEFAULT_L_TARGET, 0.0, 100.0, DEFAULT_PARAMS)
    d_be = breakeven_serving_volume(chin.N, chin.D, f100.N, f100.D, DEFAULT_PARAMS)

    _, _, c_chin_be = lifecycle_compute(chin.N, chin.D, d_be, DEFAULT_PARAMS)
    _, _, c_100_be = lifecycle_compute(f100.N, f100.D, d_be, DEFAULT_PARAMS)
    rel_err = abs(c_chin_be - c_100_be) / c_chin_be
    assert rel_err < 1e-13, f"Break-even mismatch: rel_err={rel_err}"

    # Below break-even: Fixed 100:1 strictly worse than Chinchilla
    _, _, c_chin_lo = lifecycle_compute(chin.N, chin.D, 0.9 * d_be, DEFAULT_PARAMS)
    _, _, c_100_lo = lifecycle_compute(f100.N, f100.D, 0.9 * d_be, DEFAULT_PARAMS)
    assert c_100_lo > c_chin_lo, "Expected Fixed 100:1 strictly worse below break-even"

    # Above break-even: Fixed 100:1 strictly better than Chinchilla
    _, _, c_chin_hi = lifecycle_compute(chin.N, chin.D, 1.1 * d_be, DEFAULT_PARAMS)
    _, _, c_100_hi = lifecycle_compute(f100.N, f100.D, 1.1 * d_be, DEFAULT_PARAMS)
    assert c_100_hi < c_chin_hi, "Expected Fixed 100:1 strictly better above break-even"

    return f"D_inf*={d_be:.3e} tokens (rel_err={rel_err:.2e}, regime flip verified)"


def check_universal_dominance() -> str:
    rows = run_benchmark_sweep(DEFAULT_L_TARGET, SERVING_DEMANDS, DEFAULT_PARAMS)
    for row in rows:
        opt = row["infaware"]
        for name, res in row.items():
            if name == "infaware":
                continue
            assert opt.C_tot <= res.C_tot * (1.0 + 1e-14), (
                f"InfAware beaten by {name} at D_inf={opt.D_inf}: {opt.C_tot} > {res.C_tot}"
            )
            if opt.D_inf > 0.0:
                assert opt.C_tot < res.C_tot, (
                    f"Expected strict dominance over {name} at D_inf={opt.D_inf}"
                )
    return "dominates all 3 baselines across D_inf in [0, 10^14]"


def check_headline_savings() -> str:
    opt = solve_infaware_chinchilla(DEFAULT_L_TARGET, 1e14, DEFAULT_PARAMS)
    chin = solve_classic_chinchilla(DEFAULT_L_TARGET, 1e14, DEFAULT_PARAMS)
    f100 = solve_fixed_ratio(DEFAULT_L_TARGET, 1e14, 100.0, DEFAULT_PARAMS)
    rows = run_benchmark_sweep(DEFAULT_L_TARGET, [1e14], DEFAULT_PARAMS)
    sm = rows[0]["smallest"]

    sav_ch = (1.0 - opt.C_tot / chin.C_tot) * 100.0
    sav_100 = (1.0 - opt.C_tot / f100.C_tot) * 100.0
    sav_sm = (1.0 - opt.C_tot / sm.C_tot) * 100.0
    assert sav_ch > 70.0, f"Expected >70% savings vs Chinchilla at 10^14, got {sav_ch:.2f}%"
    assert sav_100 > 45.0, f"Expected >45% savings vs Fixed 100:1 at 10^14, got {sav_100:.2f}%"
    assert sav_sm > 95.0, f"Expected >95% savings vs Smallest at 10^14, got {sav_sm:.2f}%"
    return f"at 100T: -{sav_ch:.2f}% vs Chin, -{sav_100:.2f}% vs 100:1, -{sav_sm:.2f}% vs Smallest"


def check_multiloss_sensitivity() -> str:
    parts = []
    for lt in (2.10, 2.00, 1.90):
        opt = solve_infaware_chinchilla(lt, 1e14, DEFAULT_PARAMS)
        chin = solve_classic_chinchilla(lt, 1e14, DEFAULT_PARAMS)
        sav = (1.0 - opt.C_tot / chin.C_tot) * 100.0
        assert opt.N < chin.N and sav > 65.0, f"Sensitivity check failed at L*={lt}"
        parts.append(f"L*={lt:.2f}:-{sav:.1f}%")
    return ", ".join(parts)


def check_determinism() -> str:
    r1 = run_benchmark_sweep(DEFAULT_L_TARGET, SERVING_DEMANDS, DEFAULT_PARAMS)
    r2 = run_benchmark_sweep(DEFAULT_L_TARGET, SERVING_DEMANDS, DEFAULT_PARAMS)
    assert r1 == r2, "Non-deterministic simulator output detected"
    return "bitwise identical across repeated sweeps"


CHECKS: List[Tuple[str, Callable[[], str]]] = [
    ("lean_hygiene", check_lean_hygiene),
    ("lean_compile", check_lean_compile),
    ("chinchilla_recovery", check_chinchilla_recovery),
    ("isoloss_fidelity", check_isoloss_fidelity),
    ("kkt_and_direct_minimizer", check_kkt_and_direct_minimizer),
    ("monotonicity", check_monotonicity),
    ("breakeven_parity", check_breakeven_parity),
    ("universal_dominance", check_universal_dominance),
    ("headline_savings_100T", check_headline_savings),
    ("multiloss_sensitivity", check_multiloss_sensitivity),
    ("determinism", check_determinism),
]


def main() -> int:
    passed = 0
    for idx, (name, fn) in enumerate(CHECKS, 1):
        try:
            detail = fn()
            print(f"[{idx:02d}/{len(CHECKS):02d}] PASS {name}: {detail}")
            passed += 1
        except Exception as exc:
            print(f"[{idx:02d}/{len(CHECKS):02d}] FAIL {name}: {exc}")
            return 1
    print(f"\nALL {passed}/{len(CHECKS)} VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
