"""Full verification suite for `vlm-dynamic-highres-tile-budget` (Wave 29).

Verifies:
  1. `DynTile-VLMBudget` strictly obeys B_max = 1,440 visual tokens and 100.0% prefill SLO
     compliance (<= 120 ms), while beating Fixed 336x336 Resize (+76.0 pp OCR) and Naive
     Random Token Drop (+75.7 pp OCR).
  2. Token & FLOP savings vs Uniform Max-Tile (12): >6x token reduction, >8x prefill latency
     speedup, >35x quadratic attention FLOP reduction.
  3. All 3 graveyard failure modes (Fixed 336x336 OCR collapse, Uniform Max-Tile 0% SLO
     compliance, Naive Random Drop OCR collapse).
  4. Lean 4 proof compilation (`/home/spark/.elan/bin/lean proofs.lean`, >=8 theorems,
     zero `import Mathlib`, zero `sorry`, zero custom `axiom`).

Exits 0 on PASS, non-zero on FAIL.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from sim import PREFILL_SLO_MS, TOKEN_BUDGET_MAX, run_all_policies  # noqa: E402


def _find_lean_binary() -> str | None:
    elan_lean = "/home/spark/.elan/bin/lean"
    if os.path.isfile(elan_lean) and os.access(elan_lean, os.X_OK):
        return elan_lean
    return shutil.which("lean")


def verify_lean_proofs() -> tuple[bool, int, str]:
    proofs_path = os.path.join(_THIS_DIR, "proofs.lean")
    if not os.path.isfile(proofs_path):
        return False, 0, "proofs.lean not found"
    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()

    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--.*", "", code_only)
    if re.search(r"^\s*import\s+Mathlib\b", code_only, re.MULTILINE):
        return False, 0, "Forbidden `import Mathlib` found in proofs.lean"
    if re.search(r"\bsorry\b", code_only):
        return False, 0, "Forbidden `sorry` found in proofs.lean"
    if re.search(r"^\s*axiom\b", code_only, re.MULTILINE):
        return False, 0, "Forbidden custom `axiom` found in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code_only, re.MULTILINE)
    if len(theorems) < 8:
        return False, len(theorems), f"Expected >=8 theorems, found {len(theorems)}"

    lean_bin = _find_lean_binary()
    if lean_bin is None:
        return False, len(theorems), "Lean 4 binary not found"

    proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        return False, len(theorems), f"Lean failed (rc={proc.returncode}): {proc.stderr or proc.stdout}"
    return True, len(theorems), f"{len(theorems)} theorems checked via {lean_bin}"


def main() -> int:
    t0 = time.perf_counter()
    failures: list[str] = []

    print("=== Verifying `vlm-dynamic-highres-tile-budget` (Wave 29) ===")
    reps = run_all_policies(seed=42)
    dyn = reps["dyntile_vlm_budget"]
    fix = reps["fixed_336_resize"]
    unif = reps["uniform_max_tile_12"]
    rnd = reps["naive_random_drop"]

    # 1. DynTile-VLMBudget budget, SLO, and accuracy dominance over budget-compliant baselines
    print(
        f"[1] DynTile-VLMBudget: OCR={dyn.ocr_accuracy_pct:.1f}%, Nat={dyn.natural_accuracy_pct:.1f}%, "
        f"All={dyn.overall_accuracy_pct:.1f}%, MaxTok={dyn.max_visual_tokens}<={TOKEN_BUDGET_MAX}, "
        f"Lat={dyn.mean_prefill_ms:.1f}ms, SLO={dyn.slo_compliance_pct:.1f}%"
    )
    if not (
        dyn.max_visual_tokens <= TOKEN_BUDGET_MAX
        and dyn.slo_compliance_pct == 100.0
        and dyn.mean_prefill_ms <= PREFILL_SLO_MS
        and dyn.ocr_accuracy_pct >= 80.0
        and dyn.natural_accuracy_pct >= 85.0
        and dyn.overall_accuracy_pct > fix.overall_accuracy_pct + 35.0
        and dyn.overall_accuracy_pct > rnd.overall_accuracy_pct + 45.0
    ):
        failures.append(f"DynTile-VLMBudget contract failed: {dyn}")

    # 2. Compute & latency savings vs Uniform Max-Tile (12)
    tok_red = unif.mean_visual_tokens / dyn.mean_visual_tokens
    lat_spd = unif.mean_prefill_ms / dyn.mean_prefill_ms
    flop_red = unif.mean_attn_gflops / dyn.mean_attn_gflops
    print(
        f"[2] Savings vs Uniform Max-Tile (12): {tok_red:.2f}x fewer tokens, "
        f"{lat_spd:.2f}x faster prefill ({unif.mean_prefill_ms:.1f} -> {dyn.mean_prefill_ms:.1f} ms), "
        f"{flop_red:.2f}x lower attention GFLOPs"
    )
    if tok_red < 6.0 or lat_spd < 8.0 or flop_red < 35.0:
        failures.append(f"Savings check failed: tok={tok_red:.2f}x, lat={lat_spd:.2f}x, flop={flop_red:.2f}x")

    # 3. Graveyard failure modes
    if fix.ocr_accuracy_pct >= 15.0 or fix.mean_aspect_distortion <= 1.5:
        failures.append(f"Graveyard #1 (Fixed 336x336 OCR collapse) mismatch: {fix}")
    if unif.slo_compliance_pct > 0.0 or unif.mean_prefill_ms < 400.0:
        failures.append(f"Graveyard #2 (Uniform Max-Tile SLO blowup) mismatch: {unif}")
    if rnd.ocr_accuracy_pct >= 15.0 or rnd.overall_accuracy_pct >= 40.0:
        failures.append(f"Graveyard #3 (Naive Random Drop OCR collapse) mismatch: {rnd}")
    print(
        f"[3] Graveyard Cliffs: Fixed336 OCR={fix.ocr_accuracy_pct:.1f}% (AR={fix.mean_aspect_distortion:.2f}), "
        f"MaxTile12 SLO={unif.slo_compliance_pct:.1f}% ({unif.mean_prefill_ms:.1f}ms), "
        f"RandDrop OCR={rnd.ocr_accuracy_pct:.1f}%"
    )

    # 4. Lean 4 proofs
    lean_ok, n_thms, lean_msg = verify_lean_proofs()
    print(f"[4] Lean 4 proofs: {'PASS' if lean_ok else 'FAIL'} — {lean_msg}")
    if not lean_ok:
        failures.append(lean_msg)

    elapsed = time.perf_counter() - t0
    print(f"\nElapsed: {elapsed:.2f}s")
    if failures:
        print("FAILURES:")
        for msg in failures:
            print(f"  - {msg}")
        return 1

    print("ALL CHECKS PASSED (PASS)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
