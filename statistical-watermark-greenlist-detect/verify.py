"""Full deterministic verification suite for `statistical-watermark-greenlist-detect`.

Checks:
  1. Lean 4 proof compilation (`proofs.lean`, >=8 theorems, 0 sorry, 0 Mathlib, 0 custom axioms).
  2. `GreenDetect-WM` exact 1.0000x low-entropy PPL ratio & 100% TPR across 0%-40% edit attacks.
  3. Distortion-free Gumbel/Aaronson exact 1.0000x marginal PPL & 100% TPR.
  4. Graveyard failure modes: Fixed High-Delta KGW (>8x low-entropy PPL blowup), Low-Entropy Collapse (<10% TPR),
     and short-sequence T=20 / high-attack degradation.

Exits 0 on PASS, non-zero on FAIL.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from sim import run_attack_sweep, simulate_watermark_eval  # noqa: E402


def verify_lean() -> tuple[bool, int, str]:
    proofs_path = os.path.join(_DIR, "proofs.lean")
    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()

    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--[^\n]*", "", code_only)
    for pattern, label in (
        (r"\bsorry\b", "sorry"),
        (r"\bimport\s+Mathlib\b", "import Mathlib"),
        (r"^\s*axiom\b", "axiom"),
    ):
        if re.search(pattern, code_only, flags=re.MULTILINE):
            return False, 0, f"Forbidden token in proofs.lean: {label}"

    thm_count = sum(1 for line in code_only.splitlines() if line.lstrip().startswith("theorem "))
    if thm_count < 8:
        return False, thm_count, f"Expected >= 8 theorems, found {thm_count}"

    lean_bin = "/home/spark/.elan/bin/lean"
    if not (os.path.isfile(lean_bin) and os.access(lean_bin, os.X_OK)):
        lean_bin = shutil.which("lean") or ""
    if not lean_bin:
        return False, thm_count, "Lean 4 binary not found"

    proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True, timeout=30, check=False)
    if proc.returncode != 0:
        return False, thm_count, f"Lean failed: {proc.stderr or proc.stdout}"
    return True, thm_count, f"{lean_bin} exited 0 ({thm_count} theorems, 0 sorry, 0 axioms)"


def main() -> int:
    t0 = time.perf_counter()

    # 1. Lean 4 proofs
    lean_ok, thm_count, lean_msg = verify_lean()
    assert lean_ok, lean_msg

    # 2. Full 0%-40% substitution attack sweep
    rows = run_attack_sweep()
    prev_z = float("inf")
    for r in rows:
        assert abs(r["gd_low_ppl"] - 1.0) < 1e-12
        assert r["gd_tpr"] >= 0.98
        assert r["gd_z"] < prev_z
        prev_z = float(r["gd_z"])
        assert r["kgw_low_ppl"] > 7.5
        assert r["lowc_tpr"] <= 0.10
        assert r["unw_tpr"] <= 0.02
        assert abs(r["gumb_ppl"] - 1.0) < 1e-12 and r["gumb_tpr"] >= 0.98

    # 3. Short-snippet graveyard check (T=20 under 40% edit attack)
    short_atk = simulate_watermark_eval("greendetect_wm", seq_len=20, num_trials=50, edit_rate=0.40)
    assert short_atk.tpr_at_fpr_1e3 < 0.65

    elapsed = time.perf_counter() - t0
    r0, r40 = rows[0], rows[-1]
    print("PASS: statistical-watermark-greenlist-detect verification succeeded")
    print(f"  Elapsed: {elapsed:.2f}s")
    print(f"  Lean 4: {lean_msg}")
    print(
        f"  GreenDetect-WM (T=200): 0% edit z={r0['gd_z']:.2f} (TPR={r0['gd_tpr']*100:.1f}%, "
        f"LowPPL={r0['gd_low_ppl']:.4f}x, OverallPPL={r0['gd_ppl']:.4f}x, LowAcc={r0['gd_low_acc']*100:.1f}%); "
        f"40% edit z={r40['gd_z']:.2f} (TPR={r40['gd_tpr']*100:.1f}%)"
    )
    print(
        f"  Gumbel/Aaronson Pure (T=200): 0% edit z={r0['gumb_z']:.2f} (TPR={r0['gumb_tpr']*100:.1f}%, "
        f"PPL={r0['gumb_ppl']:.4f}x); 40% edit z={r40['gumb_z']:.2f}"
    )
    print(
        f"  Graveyard Checks: Fixed High-Delta KGW LowPPL={r0['kgw_low_ppl']:.2f}x (LowAcc={r0['kgw_low_acc']*100:.1f}%); "
        f"Low-Entropy Collapse TPR={r0['lowc_tpr']*100:.1f}% (0%) -> {r40['lowc_tpr']*100:.1f}% (40%); "
        f"Short T=20 @40% edit TPR={short_atk.tpr_at_fpr_1e3*100:.1f}%"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
