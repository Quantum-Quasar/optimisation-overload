#!/usr/bin/env python3
"""
Standalone verification script for Round 13 Compounded Super-Kernel:
SGLang Compressed-FSM Jump-Forward + Medusa Optimal Tree DP + EAGLE-3 Tree-Attention Verification.

Exits 0 iff ALL mathematical, numerical, algorithmic, and Lean 4 formal-proof checks pass.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys

from sim import run_benchmark


def strip_lean_comments(src: str) -> str:
    """Removes Lean 4 block comments /- ... -/ and line comments -- ..."""
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    no_line = re.sub(r"--[^\n]*", "", no_block)
    return no_line


def verify_lean_proofs(lean_path: str) -> int:
    with open(lean_path, "r", encoding="utf-8") as f:
        raw = f.read()
    clean = strip_lean_comments(raw)

    for forbidden in ("import Mathlib", "sorry", "axiom "):
        assert forbidden not in clean, f"Forbidden token {forbidden!r} found in {lean_path}"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", clean, flags=re.MULTILINE)
    assert len(theorems) >= 14, f"Expected >= 14 theorems in proofs.lean, found {len(theorems)}"

    lean_bin = "/home/spark/.elan/bin/lean"
    proc = subprocess.run([lean_bin, lean_path], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def main() -> int:
    here = os.path.dirname(os.path.abspath(__file__))
    lean_path = os.path.join(here, "proofs.lean")

    num_theorems = verify_lean_proofs(lean_path)
    print(f"[PASS] Lean 4 proofs compiled cleanly ({num_theorems} theorems, Init-only, 0 sorry, 0 axioms)")

    res = run_benchmark()

    # 1. Medusa Optimal Tree DP strict dominance
    assert res["el_optimal_medusa"] > res["el_fixed_branch"] > res["el_linear_chain"], (
        f"Expected Optimal Medusa DP > Fixed-Branch > Linear Chain, got "
        f"{res['el_optimal_medusa']:.4f}, {res['el_fixed_branch']:.4f}, {res['el_linear_chain']:.4f}"
    )
    print(
        f"[PASS] Medusa Optimal Tree DP strict dominance: "
        f"E[L]={res['el_optimal_medusa']:.4f} > Fixed={res['el_fixed_branch']:.4f} > Chain={res['el_linear_chain']:.4f}"
    )

    # 2. EAGLE-3 single-pass tree-attention exact parity (< 1e-12) & broken-mask leakage confirmation
    assert res["eagle3_parity_max_err"] < 1e-12, (
        f"EAGLE-3 parity error too high: {res['eagle3_parity_max_err']:.3e}"
    )
    assert res["broken_causal_mask_err"] > 0.1, (
        f"Expected broken causal mask to show sibling leakage > 0.1, got {res['broken_causal_mask_err']:.3e}"
    )
    print(
        f"[PASS] EAGLE-3 single-pass parity max err = {res['eagle3_parity_max_err']:.3e} (< 1e-12); "
        f"broken causal mask sibling leak = {res['broken_causal_mask_err']:.3e}"
    )

    # 3. Speculative rejection sampling exact distribution invariance
    assert res["rejection_sampling_max_tv"] < 1e-14, (
        f"Rejection sampling TV distance non-zero: {res['rejection_sampling_max_tv']:.3e}"
    )
    print(f"[PASS] Speculative rejection sampling exact lossless TV distance = {res['rejection_sampling_max_tv']:.3e}")

    # 4. 100% lossless exact token equivalence & zero schema violations
    tot = res["totals"]
    assert tot["all_exact_match"] is True, "Output token mismatch detected across decoders!"
    assert tot["schema_violations"] == 0, f"Schema violations detected: {tot['schema_violations']}"
    print("[PASS] 100% bit-exact lossless output equivalence & 0 schema/JSON violations across all 4 decoders")

    # 5. Strict ablation ordering & > 3.5x compounded speedup
    for t in res["tasks"]:
        assert t["base_passes"] > t["fsm_passes"] > t["compound_passes"], (
            f"Ablation order failed (Base > FSM > Compound) on {t['task']}"
        )
        assert t["base_passes"] > t["tree_passes"] > t["compound_passes"], (
            f"Ablation order failed (Base > Tree > Compound) on {t['task']}"
        )
        assert t["speedup_compound"] > 3.5, (
            f"Compounded speedup <= 3.5x on {t['task']}: {t['speedup_compound']:.2f}x"
        )

    assert res["overall_speedup_compound"] > 3.5, (
        f"Overall compounded speedup <= 3.5x: {res['overall_speedup_compound']:.2f}x"
    )
    print(
        f"[PASS] Strict ablation ordering verified: "
        f"Base ({tot['base_passes']}) > Tree ({tot['tree_passes']}) & FSM ({tot['fsm_passes']}) > Compound ({tot['compound_passes']}) "
        f"-> {res['overall_speedup_compound']:.2f}x forward-pass collapse!"
    )
    print("ALL VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
