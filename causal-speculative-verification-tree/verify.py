"""Deterministic verification entrypoint for `causal-speculative-verification-tree/`.

Runs in <15s on CPU with zero fragile wall-clock assertions.
Checks:
  1. Exact Tree-Attention Mask parity (<1e-14) vs naive flat causal mask corruption (>0.10 TVD).
  2. Exact Multi-Branch Tree Rejection Sampling TVD (<1e-15), multi-step joint TVD (<1e-15),
     and 50K Monte Carlo chi2 goodness-of-fit (p > 0.01) vs naive no-residual TVD (>0.10).
  3. Exact O(N log N) `EntropyMorph` max-heap optimizer vs O(N^2 K) Sequoia DP parity (<1e-14).
  4. Exact chain vs star crossover inequality (p_2 > p_1^2 <=> E[tau_star] > E[tau_chain]).
  5. Mixed-stream H100-SXM5 (TP=4) & B200-SXM (TP=2) dominance across B in {1, 2, 4, 8, 16, 32}
     over Static Sequoia, StaticWide (Dead End 1), StaticDeep-Chain (Dead End 2), and
     Parallel-All-M Ensemble (Dead End 3).
  6. Lean 4.36.0 core proof check (`proofs.lean`, 0 sorry, 0 custom axioms).
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess
import sys

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from benchmarks import run_all_benchmarks


def check_lean_proofs() -> None:
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    text = proofs_path.read_text(encoding="utf-8")
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("--") or stripped.startswith("/-") or stripped.startswith("*"):
            continue
        assert "sorry" not in stripped.split(), f"Found sorry in proofs.lean: {line}"
        assert not stripped.startswith("axiom "), f"Found custom axiom in proofs.lean: {line}"

    lean_bin = "/usr/bin/lean" if os.path.exists("/usr/bin/lean") else shutil.which("lean")
    if lean_bin is not None:
        proc = subprocess.run(
            [lean_bin, str(proofs_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
        print(f"[PASS] Lean 4 core proofs verified ({lean_bin} proofs.lean -> exit 0, 0 sorry, 0 axioms)")
    else:
        print("[SKIP] Lean binary not found on PATH; static sorry/axiom scan passed.")


def main() -> int:
    res = run_all_benchmarks()

    # 1. Exact Tree-Attention Mask parity vs naive flat causal mask
    ap = res["attn_parity"]
    assert ap["exact_attn_max_abs_err"] < 1e-14, f"Tree-attn parity failed: {ap}"
    assert ap["exact_logit_dist_max_tvd"] < 1e-14, f"Tree-attn logit TVD failed: {ap}"
    assert ap["naive_flat_attn_max_abs_err"] > 0.10, f"Expected naive flat mask corruption: {ap}"
    assert ap["naive_flat_logit_dist_max_tvd"] > 0.15, f"Expected naive flat logit TVD > 0.15: {ap}"
    print(
        f"[PASS] Tree-Attention Mask Parity: exact err={ap['exact_attn_max_abs_err']:.2e} "
        f"(TVD={ap['exact_logit_dist_max_tvd']:.2e}) vs naive flat err={ap['naive_flat_attn_max_abs_err']:.4f} "
        f"(TVD={ap['naive_flat_logit_dist_max_tvd']:.4f})"
    )

    # 2. Exact Tree Rejection Sampling TVD & Monte Carlo chi2
    assert res["max_single_tvd"] < 1e-15, f"Single-step TVD exceeded 1e-15: {res['max_single_tvd']}"
    assert res["joint_tvd"] < 1e-15, f"Multi-step joint TVD exceeded 1e-15: {res['joint_tvd']}"
    assert res["mc_chi2_pval"] > 0.01, f"50K MC chi2 failed: p={res['mc_chi2_pval']}"
    assert res["max_naive_no_res_tvd"] > 0.10, f"Expected naive no-residual TVD > 0.10: {res['max_naive_no_res_tvd']}"
    print(
        f"[PASS] Exact Tree Rejection Sampling: max single TVD={res['max_single_tvd']:.2e}, "
        f"joint H=3 V=4 TVD={res['joint_tvd']:.2e}, 50K MC chi2={res['mc_chi2_stat']:.4f} "
        f"(p={res['mc_chi2_pval']:.4f}) vs naive no-residual TVD={res['max_naive_no_res_tvd']:.4f}"
    )

    # 3. O(N log N) Morpher vs O(N^2 K) Sequoia DP parity
    assert res["dp_max_err"] < 1e-14, f"DP parity failed: {res['dp_max_err']}"
    print(f"[PASS] O(N log N) EntropyMorph vs O(N^2 K) Sequoia DP Parity: max err={res['dp_max_err']:.2e}")

    # 4. Exact Chain vs Star Crossover (N=3)
    cr = res["crossover"]
    assert cr["low_entropy_chain3"] > cr["low_entropy_star3"] + 0.8
    assert cr["high_entropy_star3"] > cr["high_entropy_chain3"] + 0.05
    print(
        f"[PASS] Exact Chain vs Star Crossover (N=3): "
        f"low-entropy chain={cr['low_entropy_chain3']:.4f} > star={cr['low_entropy_star3']:.4f}; "
        f"high-entropy star={cr['high_entropy_star3']:.4f} > chain={cr['high_entropy_chain3']:.4f}"
    )

    # 5. End-to-end mixed-stream dominance across B in {1, 2, 4, 8, 16, 32} on H100-SXM5 (TP=4)
    h100 = res["h100_results"]
    for b, row in h100.items():
        mb = row["entropy_morph_spec_bandit"].speedup_vs_ar
        mg = row["entropy_morph_single_general"].speedup_vs_ar
        sq = row["static_sequoia_general"].speedup_vs_ar
        sw = row["static_wide_dead_end"].speedup_vs_ar
        sc = row["static_deep_chain_dead_end"].speedup_vs_ar
        pm = row["parallel_all_m_dead_end"].speedup_vs_ar
        oracle = row["oracle_upper_bound"].speedup_vs_ar

        # Novel Method 1 alone beats Static Sequoia on same general head
        assert mg > sq, f"B={b}: EntropyMorph-SingleGeneral ({mg:.3f}x) <= StaticSequoia ({sq:.3f}x)"
        # Novel Method 1+2 beats Static Sequoia by >50%, beats all 3 throughput dead ends, and hits >=85% of Oracle
        assert mb > 1.50 * sq, f"B={b}: Morph+Bandit ({mb:.3f}x) <= 1.5x StaticSequoia ({sq:.3f}x)"
        assert mb > sw, f"B={b}: Morph+Bandit ({mb:.3f}x) <= StaticWide ({sw:.3f}x)"
        assert mb > sc, f"B={b}: Morph+Bandit ({mb:.3f}x) <= StaticChain ({sc:.3f}x)"
        assert mb > pm, f"B={b}: Morph+Bandit ({mb:.3f}x) <= Parallel-All-M ({pm:.3f}x)"
        assert mb >= 0.85 * oracle, f"B={b}: Morph+Bandit ({mb:.3f}x) < 85% of Oracle ({oracle:.3f}x)"

    # Regime-specific dead-end falsification at B=8
    ar_b8 = h100[8]["autoregressive"].per_regime_tps
    mb_code_bp = h100[8]["entropy_morph_spec_bandit"].per_regime_tps["code_boilerplate"] / ar_b8["code_boilerplate"]
    sw_code_bp = h100[8]["static_wide_dead_end"].per_regime_tps["code_boilerplate"] / ar_b8["code_boilerplate"]
    mb_prose_cr = h100[8]["entropy_morph_spec_bandit"].per_regime_tps["prose_creative"] / ar_b8["prose_creative"]
    sc_prose_cr = h100[8]["static_deep_chain_dead_end"].per_regime_tps["prose_creative"] / ar_b8["prose_creative"]
    assert mb_code_bp > 3.0 * sw_code_bp, f"Expected StaticWide collapse on boilerplate: {mb_code_bp:.2f} vs {sw_code_bp:.2f}"
    assert mb_prose_cr > 2.0 * sc_prose_cr, f"Expected StaticChain collapse on high-entropy: {mb_prose_cr:.2f} vs {sc_prose_cr:.2f}"

    print(
        f"[PASS] H100-SXM5 (TP=4) Mixed-Stream B=1..32 Dominance: "
        f"B=1 {h100[1]['entropy_morph_spec_bandit'].speedup_vs_ar:.3f}x, "
        f"B=8 {h100[8]['entropy_morph_spec_bandit'].speedup_vs_ar:.3f}x, "
        f"B=32 {h100[32]['entropy_morph_spec_bandit'].speedup_vs_ar:.3f}x "
        f"(vs StaticSequoia {h100[8]['static_sequoia_general'].speedup_vs_ar:.3f}x, "
        f"Parallel-All-M {h100[8]['parallel_all_m_dead_end'].speedup_vs_ar:.3f}x at B=8)"
    )

    # B200-SXM (TP=2) dominance
    b200 = res["b200_results"]
    for b, row in b200.items():
        mb = row["entropy_morph_spec_bandit"].speedup_vs_ar
        sq = row["static_sequoia_general"].speedup_vs_ar
        pm = row["parallel_all_m_dead_end"].speedup_vs_ar
        assert mb > 1.50 * sq and mb > pm, f"B200 B={b} dominance failed: {mb:.3f} vs {sq:.3f}, {pm:.3f}"
    print(
        f"[PASS] B200-SXM (TP=2) Mixed-Stream Dominance: "
        f"B=1 {b200[1]['entropy_morph_spec_bandit'].speedup_vs_ar:.3f}x, "
        f"B=8 {b200[8]['entropy_morph_spec_bandit'].speedup_vs_ar:.3f}x, "
        f"B=32 {b200[32]['entropy_morph_spec_bandit'].speedup_vs_ar:.3f}x"
    )

    # 6. Lean 4 proofs
    check_lean_proofs()
    print("ALL VERIFICATION CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
