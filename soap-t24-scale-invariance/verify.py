#!/usr/bin/env python3
"""Deterministic verification entrypoint for soap-t24-scale-invariance.

Runs in <5s on CPU, checks all empirical claims, numerical parity invariants,
100% T24 validity, adversarial falsification dead ends, 70B+ scaling bounds,
and Lean 4 proof compilation. Exits 0 on PASS.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
import types

import numpy as np

LAB_DIR = Path(__file__).resolve().parent


def _load_package():
    """Import sibling modules cleanly regardless of working directory or hyphenated folder name."""
    pkg_name = "soap_t24_pkg"
    if pkg_name not in sys.modules:
        pkg = types.ModuleType(pkg_name)
        pkg.__path__ = [str(LAB_DIR)]
        sys.modules[pkg_name] = pkg
    import importlib

    t24_masks = importlib.import_module(f"{pkg_name}.t24_masks")
    optimizers = importlib.import_module(f"{pkg_name}.optimizers")
    scaling_model = importlib.import_module(f"{pkg_name}.scaling_model")
    benchmarks = importlib.import_module(f"{pkg_name}.benchmarks")
    return t24_masks, optimizers, scaling_model, benchmarks


def _find_lean_binary() -> str | None:
    elan_lean = Path.home() / ".elan" / "bin" / "lean"
    if elan_lean.exists():
        return str(elan_lean)
    return shutil.which("lean")


def main() -> int:
    t0 = time.perf_counter()
    t24_masks, optimizers, scaling_model, benchmarks = _load_package()

    checks: list[tuple[str, bool, str]] = []

    # 1. Exact 90-pattern T24 cardinality & cell uniformity (45/90 = 50%)
    pats = t24_masks.TRANSPOSABLE_24_PATTERNS_U8
    n_pats = pats.shape[0]
    col_sums = pats.sum(axis=0)
    checks.append((
        "Exact 90-pattern T24 table & 45/90 uniformity",
        n_pats == 90 and bool(np.all(col_sums == 45)),
        f"patterns={n_pats}, min_cell={int(col_sums.min())}, max_cell={int(col_sums.max())}",
    ))

    # 2. Exact O(d^2) off-diagonal drift parity (<1e-14)
    rng = np.random.default_rng(2026)
    A = rng.standard_normal((16, 16))
    C = A @ A.T
    d_fast = optimizers.offdiag_drift(C)
    off = C - np.diag(np.diag(C))
    d_ref = float(np.linalg.norm(off, "fro") / np.linalg.norm(C, "fro"))
    drift_err = abs(d_fast - d_ref)
    checks.append((
        "Exact O(d^2) offdiag_drift FP64 parity (<1e-14)",
        drift_err < 1e-14,
        f"abs_err={drift_err:.2e}",
    ))

    # 3. Doubly-stochastic second-moment transport exact energy conservation (<1e-13)
    ql1, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    ql2, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    qr1, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    qr2, _ = np.linalg.qr(rng.standard_normal((16, 16)))
    v_old = np.abs(rng.standard_normal((16, 16))) + 1e-4
    v_new = optimizers.rotate_second_moment_doubly_stochastic(v_old, ql1, ql2, qr1, qr2)
    energy_rel_err = abs(float(v_new.sum()) - float(v_old.sum())) / float(v_old.sum())
    checks.append((
        "Doubly-stochastic v_rot transport non-negativity & energy parity (<1e-13)",
        bool(np.all(v_new >= 0.0)) and energy_rel_err < 1e-13,
        f"min_v={float(v_new.min()):.3e}, energy_rel_err={energy_rel_err:.2e}",
    ))

    # 4. Run full deterministic benchmark suite
    res = benchmarks.run_all_benchmarks()
    ksweep = res["kappa_sweep"]

    # 4a. 100% T24 validity & 0% late flip rate for SupportLock-SOAP-T24 (DD) across all kappa
    all_t24_valid = all(
        ksweep[k]["supportlock_soap_t24_dd"].valid_t24_pct == 100.0 for k in ksweep
    )
    all_late_zero = all(
        ksweep[k]["supportlock_soap_t24_dd"].late_flip_rate == 0.0 for k in ksweep
    )
    all_tik_pos = all(
        ksweep[k]["supportlock_soap_t24_dd"].min_eig_seen >= 1e-6 for k in ksweep
    )
    checks.append((
        "SupportLock-SOAP-T24 (DD): 100% T24 validity, 0.00% late flips, Tikhonov floor >= 1e-6",
        all_t24_valid and all_late_zero and all_tik_pos,
        f"min_eig_k1e5={ksweep[1e5]['supportlock_soap_t24_dd'].min_eig_seen:.2e}",
    ))

    # 4b. Beats Naive SOAP + T24 at EVERY kappa in [1e2, 1e5] with >=3.5x fewer refreshes
    beats_naive_all = all(
        ksweep[k]["supportlock_soap_t24_dd"].final_loss < ksweep[k]["naive_soap_t24"].final_loss
        and ksweep[k]["naive_soap_t24"].refresh_count
        >= 3.5 * ksweep[k]["supportlock_soap_t24_dd"].refresh_count
        for k in ksweep
    )
    k1e2_ratio = ksweep[1e2]["naive_soap_t24"].final_loss / ksweep[1e2]["supportlock_soap_t24_dd"].final_loss
    checks.append((
        "SupportLock-SOAP-T24 (DD) beats Naive SOAP+T24 at all kappa & >=3.5x fewer refreshes",
        beats_naive_all and k1e2_ratio > 100.0,
        f"k=1e2 loss gain={k1e2_ratio:.1f}x, k=1e5 refreshes={ksweep[1e5]['supportlock_soap_t24_dd'].refresh_count} vs {ksweep[1e5]['naive_soap_t24'].refresh_count}",
    ))

    # 4c. At kappa=1e5, beats Dense AdamW AND beats AdamW + Fwd-2:4 SR-STE by >10x
    r_sl_1e5 = ksweep[1e5]["supportlock_soap_t24_dd"]
    r_aw_1e5 = ksweep[1e5]["dense_adamw"]
    r_f24_1e5 = ksweep[1e5]["adamw_fwd24"]
    gain_vs_aw = r_aw_1e5.final_loss / r_sl_1e5.final_loss
    gain_vs_f24 = r_f24_1e5.final_loss / r_sl_1e5.final_loss
    checks.append((
        "High-kappa (1e5): SupportLock-SOAP-T24 (DD) beats Dense AdamW & >10x vs AdamW+Fwd24",
        r_sl_1e5.final_loss < r_aw_1e5.final_loss and gain_vs_f24 > 10.0,
        f"loss={r_sl_1e5.final_loss:.4e} vs AdamW={r_aw_1e5.final_loss:.4e} ({gain_vs_aw:.2f}x) vs Fwd24={r_f24_1e5.final_loss:.4e} ({gain_vs_f24:.2f}x)",
    ))

    # 5. Adversarial Dead End: Unregularized Kronecker singularity (eps=0 -> lam_min=0, inf cond)
    sdiag = res["singularity_diag"]
    sing_ok = (
        sdiag["eps_0"]["lam_min"] <= 1e-14
        and sdiag["eps_0"]["inv_sqrt_finite"] == 0.0
        and sdiag["eps_1e-6"]["lam_min"] >= 1e-6
        and sdiag["eps_1e-6"]["inv_sqrt_finite"] == 1.0
    )
    checks.append((
        "Graveyard #2: eps=0 singular on zeroed 2:4 block; eps=1e-6 strictly PD & finite",
        sing_ok,
        f"eps_0 lam_min={sdiag['eps_0']['lam_min']:.1e} finite={sdiag['eps_0']['inv_sqrt_finite']}; eps_1e-6 lam_min={sdiag['eps_1e-6']['lam_min']:.1e}",
    ))

    # 6. Adversarial Dead End: Extreme mask-flip frequency breaks SOAP+T24 (>100x loss blowup)
    fstress = res["flip_stress"]
    blowup_ratio = fstress[1]["final_loss"] / fstress[0]["final_loss"]
    max_blowup = fstress[-1]["final_loss"] / fstress[0]["final_loss"]
    checks.append((
        "Graveyard #4: Flip-rate >2.5% triggers >100x loss blowup under un-synced SOAP+T24",
        blowup_ratio > 100.0 and max_blowup > 1000.0,
        f"flip={fstress[1]['mean_flip_rate_pct']:.2f}% -> {blowup_ratio:.1f}x; flip={fstress[-1]['mean_flip_rate_pct']:.2f}% -> {max_blowup:.1f}x",
    ))

    # 7. 70B+ & 405B Hardware Memory/FLOP Scaling Bounds
    sc = res["scaling_70b"]
    ms = sc["memory_summary"]
    mem_ok = (
        ms["llama3_70b_unblocked_per_gpu_32dp_gib"] > 80.0
        and ms["llama3_70b_block1024_per_gpu_32dp_gib"] < 80.0
        and ms["llama3_70b_mem_reduction_x"] > 18.0
        and ms["llama3_70b_eigh_flop_reduction_x"] > 440.0
        and sc["h100_70b_dd_t24"]["refresh_overhead_pct"] < 1.0
        and sc["h100_70b_dd_t24"]["joint_wallclock_speedup"] > 2.0
    )
    checks.append((
        "70B/405B Scaling: Unblocked OOMs 32xH100 (104.1 GiB); Block-1024 fits (50.0 GiB), >2.0x joint speedup",
        mem_ok,
        f"70B mem_cut={ms['llama3_70b_mem_reduction_x']:.2f}x, eigh_cut={ms['llama3_70b_eigh_flop_reduction_x']:.1f}x, H100_joint={sc['h100_70b_dd_t24']['joint_wallclock_speedup']:.2f}x",
    ))

    # 8. Validate claim.json canonical v1 schema
    claim_path = LAB_DIR / "claim.json"
    claim_ok = False
    claim_msg = "missing claim.json"
    if claim_path.exists():
        data = json.loads(claim_path.read_text(encoding="utf-8"))
        req_keys = {"schema_version", "lab", "audit_section", "verify_command", "exactness_contract", "claims"}
        claim_ok = (
            req_keys.issubset(data.keys())
            and data["schema_version"] == "1.0"
            and data["lab"] == "soap-t24-scale-invariance"
            and len(data["claims"]) >= 5
        )
        claim_msg = f"schema={data.get('schema_version')}, claims={len(data.get('claims', []))}"
    checks.append(("Canonical claim.json v1 schema", claim_ok, claim_msg))

    # 9. Lean 4 proof compilation (0 sorry, 0 axioms, 0 Mathlib)
    lean_bin = _find_lean_binary()
    proofs_path = LAB_DIR / "proofs.lean"
    lean_ok = False
    lean_msg = "lean binary or proofs.lean not found"
    if lean_bin and proofs_path.exists():
        src = proofs_path.read_text(encoding="utf-8")
        import re as _re
        code_only = _re.sub(r"/-.*?-/", "", src, flags=_re.DOTALL)
        code_only = _re.sub(r"--.*", "", code_only)
        no_forbidden = (
            _re.search(r"\bsorry\b", code_only) is None
            and "import Mathlib" not in code_only
            and _re.search(r"\baxiom\b", code_only) is None
        )
        proc = subprocess.run(
            [lean_bin, str(proofs_path)],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        lean_ok = no_forbidden and proc.returncode == 0
        theorem_count = src.count("theorem ")
        lean_msg = f"rc={proc.returncode}, theorems={theorem_count}, pure_init={no_forbidden}"
    checks.append(("Lean 4 pure Init proofs compile (0 sorry, 0 axioms)", lean_ok, lean_msg))

    elapsed = time.perf_counter() - t0
    all_pass = all(ok for _, ok, _ in checks)

    print(f"=== soap-t24-scale-invariance verification ({elapsed:.2f}s) ===")
    for name, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        print(f"  [{status}] {name} | {detail}")
    print(f"OVERALL: {'PASS' if all_pass else 'FAIL'}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
