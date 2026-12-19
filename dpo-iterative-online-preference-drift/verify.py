#!/usr/bin/env python3
"""Full deterministic verification suite for dpo-iterative-online-preference-drift (DriftGuard-IterDPO)."""

from __future__ import annotations

from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

import sim  # noqa: E402


def _find_lean() -> str | None:
    p = Path("/home/spark/.elan/bin/lean")
    if p.exists():
        return str(p)
    return shutil.which("lean")


def main() -> int:
    t0 = time.perf_counter()
    checks: list[tuple[str, bool, str]] = []

    # 1. Exact DPO margin identity & logit-shift invariance (<1e-13)
    ids = sim.check_dpo_margin_identities(seed=42)
    id_ok = ids["margin_identity_err"] < 1e-13 and ids["shift_invariance_err"] < 1e-13
    checks.append((
        "Exact DPO margin identity & logit-shift invariance (<1e-13)",
        id_ok,
        f"id_err={ids['margin_identity_err']:.2e}, shift_err={ids['shift_invariance_err']:.2e}",
    ))

    # 2. 8-round benchmark: DriftGuard-IterDPO dominates on TrueR, KL bound, and Disp_yw
    runs = sim.run_8round_benchmark(seed=42)
    dg = runs["driftguard_iter_dpo"]
    off = runs["offline_dpo"]
    unreg = runs["unreg_iter_dpo"]
    lowb = runs["fixed_low_beta_dpo"]

    reward_ok = (
        dg.final_true_reward > off.final_true_reward
        and dg.final_true_reward > lowb.final_true_reward + 0.25
        and dg.final_true_reward > unreg.final_true_reward + 0.80
    )
    checks.append((
        "DriftGuard-IterDPO achieves highest 8-round true oracle reward",
        reward_ok,
        f"DG={dg.final_true_reward:.3f} vs Off={off.final_true_reward:.3f}, LowB={lowb.final_true_reward:.3f}, Unreg={unreg.final_true_reward:.3f}",
    ))

    kl_disp_ok = (
        dg.final_kl < 1.2
        and dg.max_kl < 1.6
        and unreg.final_kl > 3.5
        and lowb.final_kl > 3.5
        and dg.final_disp_yw > 0.0
        and off.final_disp_yw < -3.0
        and unreg.final_disp_yw < -3.0
    )
    checks.append((
        "DriftGuard-IterDPO bounds KL (<1.2 nats) & eliminates negative likelihood displacement",
        kl_disp_ok,
        f"DG KL={dg.final_kl:.3f} (Disp={dg.final_disp_yw:+.3f}) vs Unreg KL={unreg.final_kl:.3f} (Disp={unreg.final_disp_yw:+.3f})",
    ))

    hack_ok = (
        unreg.final_hack_mass_pct > 45.0
        and lowb.final_hack_mass_pct > 30.0
        and dg.final_hack_mass_pct < 15.0
    )
    checks.append((
        "Goodhart reward hacking suppressed (>3x lower hack mass than naive online DPO)",
        hack_ok,
        f"DG={dg.final_hack_mass_pct:.1f}% vs LowB={lowb.final_hack_mass_pct:.1f}% vs Unreg={unreg.final_hack_mass_pct:.1f}%",
    ))

    # 3. Lean 4 pure Init proofs (>=8 theorems, 0 sorry, 0 Mathlib, 0 custom axioms)
    lean_bin = _find_lean()
    proofs_path = LAB_DIR / "proofs.lean"
    lean_ok = False
    lean_msg = "lean or proofs.lean missing"
    if lean_bin and proofs_path.exists():
        src = proofs_path.read_text(encoding="utf-8")
        code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
        code_only = re.sub(r"--.*", "", code_only)
        pure_init = (
            re.search(r"\bsorry\b", code_only) is None
            and "import Mathlib" not in code_only
            and re.search(r"\baxiom\b", code_only) is None
        )
        n_theorems = len(re.findall(r"^\s*theorem\s+", code_only, flags=re.MULTILINE))
        proc = subprocess.run(
            [lean_bin, str(proofs_path)],
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        lean_ok = pure_init and n_theorems >= 8 and proc.returncode == 0
        lean_msg = f"rc={proc.returncode}, theorems={n_theorems}, pure_init={pure_init}"
    checks.append(("Lean 4 pure Init proofs (>=8 theorems, 0 sorry, 0 axioms)", lean_ok, lean_msg))

    # 4. Pytest suite pass
    pt = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(LAB_DIR / "test_driftguard_dpo.py")],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    pt_summary = pt.stdout.strip().splitlines()[-1] if pt.stdout.strip() else pt.stderr.strip()
    checks.append(("Pytest suite passes", pt.returncode == 0, pt_summary))

    elapsed = time.perf_counter() - t0
    all_pass = all(ok for _, ok, _ in checks)

    print(f"=== dpo-iterative-online-preference-drift verification ({elapsed:.2f}s) ===")
    for name, ok, detail in checks:
        print(f"  [{'PASS' if ok else 'FAIL'}] {name} | {detail}")
    print(f"OVERALL: {'PASS' if all_pass else 'FAIL'}")
    return 0 if all_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
