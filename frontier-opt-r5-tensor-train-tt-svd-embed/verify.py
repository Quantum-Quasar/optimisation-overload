"""Full verification suite for Oseledets TT-SVD & Optimal Core-Order TT-Matvec.

Checks:
1. Pure Lean 4 `Init` proof compilation (`proofs.lean`) with zero Mathlib, zero sorry, zero custom axioms, >= 10 theorems.
2. Exact full-rank reconstruction (< 1e-12), TT-matvec parity (< 1e-12), LTR vs RTL parity (< 1e-12), and TT-embedding lookup parity (< 1e-12).
3. Oseledets' Pythagorean Frobenius truncation bound across ranks r = 2, 4, 8.
4. Parameter & FLOP compression on 1024x1024, 4096x4096, and LLM 65536x4096 tables.
5. All 4 graveyard failure modes reproduced quantitatively.
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

import sim

LEAN_BIN = "/home/spark/.elan/bin/lean"
LAB_DIR = pathlib.Path(__file__).resolve().parent


def check_lean_proofs() -> int:
    lean_file = LAB_DIR / "proofs.lean"
    src = re.sub(r"/-.*?-/", "", lean_file.read_text(encoding="utf-8"), flags=re.S)
    assert not re.search(r"(?m)^\s*import\s+Mathlib", src), "Forbidden Mathlib import found!"
    assert not re.search(r"(?m)^[^/-]*\bsorry\b", src), "Forbidden sorry found!"
    assert not re.search(r"(?m)^\s*axiom\b", src), "Forbidden custom axiom found!"
    theorems = re.findall(r"(?m)^\s*theorem\s+(\w+)", src)
    assert len(theorems) >= 10, f"Expected >= 10 theorems, found {len(theorems)}"

    res = subprocess.run([LEAN_BIN, str(lean_file)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Lean compilation failed:\n{res.stdout}\n{res.stderr}"
    assert res.stderr.strip() == "", f"Lean stderr not empty:\n{res.stderr}"
    return len(theorems)


def main() -> int:
    n_thm = check_lean_proofs()
    print(f"[PASS] Lean 4 pure Init proofs compiled cleanly ({n_thm} theorems, 0 warnings)")

    ex = sim.run_exactness_and_oseledets_check()
    assert ex["full_recon_frob_err"] < 1e-12
    assert ex["full_matvec_max_err"] < 1e-12
    assert ex["ltr_vs_rtl_max_err"] < 1e-12
    assert ex["embedding_lookup_max_err"] < 1e-12
    assert ex["full_sum_eps_sq"] == 0.0
    for rc in ex["rank_checks"]:
        assert rc["bound_holds"], f"Oseledets bound failed at rank={rc['rank']}"
        assert rc["matvec_consistency_err"] < 1e-12
    print(
        f"[PASS] Exactness (<1e-12) & Oseledets bound verified: "
        f"recon={ex['full_recon_frob_err']:.2e}, matvec={ex['full_matvec_max_err']:.2e}, "
        f"emb={ex['embedding_lookup_max_err']:.2e}"
    )

    b = sim.run_compression_and_speed_benchmark()
    m1 = b["matrix_1024"]
    m4 = b["matrix_4096"]
    llm = b["llm_embed_65536x4096"]
    assert m1["param_compression_x"] > 1000.0
    assert m1["flop_compression_x"] > 4.5
    assert m4["param_compression_x"] > 14563.0
    assert m4["flop_compression_x"] > 14.2
    assert m4["exact_parity_max_err"] < 1e-12
    assert llm["r16_compression_x"] > 3855.0
    assert llm["r32_compression_x"] > 992.0
    print(
        f"[PASS] Compression & speed verified: "
        f"4096x4096 params={m4['param_compression_x']:.1f}x, MACs={m4['flop_compression_x']:.2f}x, "
        f"wall={m4['wall_speedup_x']:.2f}x | LLM 65536x4096 r=16={llm['r16_compression_x']:.1f}x"
    )

    g = sim.probe_graveyard_failures()
    assert g["G1_naive_materialize_before_matvec"]["wasted_flop_ratio_x"] > 14.0
    assert g["G2_rank1_overtruncation_accuracy_collapse"]["rel_frob_err"] > 0.90
    assert g["G3_full_rank_tt_unstructured_bloat"]["param_bloat_x"] > 2.0
    assert g["G4_suboptimal_contraction_order_blowup"]["order_mac_blowup_x"] == 10.0
    assert g["G4_suboptimal_contraction_order_blowup"]["rtl_vs_ltr_max_err"] < 1e-12
    print(
        f"[PASS] Graveyard probes verified: G1={g['G1_naive_materialize_before_matvec']['wasted_flop_ratio_x']:.2f}x MAC waste, "
        f"G2={g['G2_rank1_overtruncation_accuracy_collapse']['rel_frob_err']*100:.1f}% err, "
        f"G3={g['G3_full_rank_tt_unstructured_bloat']['param_bloat_x']:.2f}x bloat, "
        f"G4={g['G4_suboptimal_contraction_order_blowup']['order_mac_blowup_x']:.1f}x order blowup"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
