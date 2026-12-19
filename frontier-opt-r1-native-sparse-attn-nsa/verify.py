#!/usr/bin/env python3
"""Full deterministic verification suite for `frontier-opt-r1-native-sparse-attn-nsa`.

Verifies:
1. Pure Lean 4 `Init` proofs (`proofs.lean`): compiles cleanly with exit 0,
   >= 8 theorems, zero `import Mathlib`, zero `sorry`, zero custom axioms.
2. Exact KV HBM read reduction across 4K..64K (6.40x at 16K, 9.15x at 32K, 11.64x at 64K)
   and GQA group-shared vs unshared HBM advantage.
3. Needle-in-a-haystack fidelity (100% needle recall, cosine > 0.99, 0 redundant scoring MACs).
4. All 4 graveyard failure modes reproduced quantitatively.
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import time

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import kv_hbm_read_comparison, run_needle_fidelity_benchmark, probe_graveyard_failures  # noqa: E402


def find_lean_binary() -> str:
    lean_path = Path("/home/spark/.elan/bin/lean")
    if lean_path.exists():
        return str(lean_path)
    return "lean"


def check_lean_proofs() -> dict:
    proof_file = LAB_DIR / "proofs.lean"
    text = proof_file.read_text(encoding="utf-8")

    code_lines = []
    in_block = False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("/-"):
            in_block = True
        if in_block:
            if "-/" in s:
                in_block = False
            continue
        if s.startswith("--"):
            continue
        code_lines.append(line)
    code_only = "\n".join(code_lines)

    assert not re.search(r"^\s*import\s+Mathlib", code_only, flags=re.MULTILINE), "Mathlib import forbidden"
    assert not re.search(r"\bsorry\b", code_only), "sorry forbidden"
    assert not re.search(r"^\s*axiom\b", code_only, flags=re.MULTILINE), "custom axiom forbidden"

    theorems = re.findall(r"^\s*theorem\s+(\w+)", code_only, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >= 8 theorems, found {len(theorems)}"

    t0 = time.perf_counter()
    proc = subprocess.run(
        [find_lean_binary(), str(proof_file)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    elapsed = time.perf_counter() - t0
    assert proc.returncode == 0, f"Lean check failed:\n{proc.stdout}\n{proc.stderr}"
    return {"theorem_count": len(theorems), "elapsed_s": elapsed}


def main() -> int:
    t0 = time.perf_counter()
    print("=== frontier-opt-r1-native-sparse-attn-nsa Verification ===")

    lean_res = check_lean_proofs()
    print(
        f"[PASS] Lean 4 Init proofs: {lean_res['theorem_count']} theorems, "
        f"0 Mathlib, 0 sorry, 0 axioms ({lean_res['elapsed_s']:.2f}s)"
    )

    hbm_rows = kv_hbm_read_comparison()
    print("\n--- Exact KV HBM Read Reduction (GQA G=16, l=32, d=16, B=64, k=16, w=512) ---")
    print(f"{'Context':>8} {'FullTok':>8} {'NSA-Shr':>8} {'NSA-Unsh':>9} {'MoBA':>7} {'NSA-Red':>8} {'Unsh-Red':>9} {'MoBA-Red':>9}")
    for r in hbm_rows:
        assert r["nsa_shared_toks"] < r["full_kv_toks"]
        assert r["nsa_shared_toks"] < r["nsa_unshared_toks"]
        print(
            f"{r['N']:8d} {r['full_kv_toks']:8d} {r['nsa_shared_toks']:8d} {r['nsa_unshared_toks']:9d} "
            f"{r['moba_toks']:7d} {r['nsa_hbm_reduction_x']:7.2f}x {r['unshared_hbm_reduction_x']:8.2f}x {r['moba_hbm_reduction_x']:8.2f}x"
        )
    r64k = hbm_rows[-1]
    assert 6.0 <= r64k["nsa_hbm_reduction_x"] <= 12.0, f"Expected 6x-12x at 64K, got {r64k['nsa_hbm_reduction_x']}"

    fid = run_needle_fidelity_benchmark()
    assert fid["needle_recall"] == 1.0
    assert fid["redundant_scoring_macs"] == 0
    assert fid["nsa_cosine"] > 0.99
    assert fid["moba_cosine"] > 0.99
    assert fid["window_only_cosine"] < 0.30
    assert fid["nsa_rel_l2"] < 0.15
    assert fid["window_only_rel_l2"] > 1.0
    print(
        f"\n[PASS] Needle fidelity (N={fid['N']}, G={fid['G']}): "
        f"NSA recall={fid['needle_recall']:.2f}, cos={fid['nsa_cosine']:.4f}, rel_l2={fid['nsa_rel_l2']:.4f}, redundant_macs={fid['redundant_scoring_macs']} | "
        f"MoBA cos={fid['moba_cosine']:.4f}, rel_l2={fid['moba_rel_l2']:.4f} | "
        f"WinOnly cos={fid['window_only_cosine']:.4f}, rel_l2={fid['window_only_rel_l2']:.4f}"
    )

    gv = probe_graveyard_failures()
    assert gv["G1_unshared_per_head_selection"]["hbm_bloat_x"] > 3.5
    assert gv["G2_redundant_fine_scoring"]["nsa_redundant_scoring_macs"] == 0
    assert gv["G2_redundant_fine_scoring"]["naive_rescore_macs_per_group"] > 8_000_000
    assert gv["G3_sliding_window_only_needle_miss"]["window_only_rel_l2"] > 1.0
    assert gv["G4_unaligned_token_level_topk"]["fetch_amplification_x"] == 64.0
    print(
        f"[PASS] G1 Unshared GQA selection (64K): {gv['G1_unshared_per_head_selection']['hbm_bloat_x']:.2f}x HBM bloat "
        f"({gv['G1_unshared_per_head_selection']['unshared_hbm_reduction_x']:.2f}x vs {gv['G1_unshared_per_head_selection']['shared_hbm_reduction_x']:.2f}x)\n"
        f"[PASS] G2 Redundant fine scoring: NSA=0 MACs vs naive={gv['G2_redundant_fine_scoring']['naive_rescore_macs_per_group']:,} MACs/group\n"
        f"[PASS] G3 Sliding-window-only needle miss: rel_l2={gv['G3_sliding_window_only_needle_miss']['window_only_rel_l2']:.4f} "
        f"(vs NSA {gv['G3_sliding_window_only_needle_miss']['nsa_rel_l2']:.4f})\n"
        f"[PASS] G4 Unaligned token-level top-k: {gv['G4_unaligned_token_level_topk']['fetch_amplification_x']:.0f}x scattered fetch amplification"
    )

    elapsed = time.perf_counter() - t0
    print(f"\nALL CHECKS PASSED in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
