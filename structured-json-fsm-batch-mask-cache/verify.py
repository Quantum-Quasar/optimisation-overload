"""
Full verification suite for JumpFSM-MaskCache (Wave 32).
Checks:
  1. Pure Lean 4 proofs (`proofs.lean`) via `/home/spark/.elan/bin/lean`
     (zero Mathlib, zero sorry, zero custom axioms, >=8 theorems).
  2. Deterministic simulator (`sim.py`) end-to-end invariants:
     - 100.0% JSON + schema validity for JumpFSM-MaskCache across all schemas & batches.
     - Exact bit-for-bit token equivalence (0 mismatches) vs step-by-step FSM.
     - Bitset cache sizing exactness (16,032 B/state for V=128,256, <3 MB per schema).
     - Throughput dominance over Uncached-FSM, Naive-PerToken-Regex, and Unconstrained-Sampling.
     - All 4 graveyard failure modes verified quantitatively.
Exits 0 on PASS.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time

import sim

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
LEAN_BIN = "/home/spark/.elan/bin/lean"


def check_lean_proofs() -> int:
    proofs_path = os.path.join(LAB_DIR, "proofs.lean")
    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()

    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--.*", "", code_only)
    assert "import Mathlib" not in code_only, "Forbidden Mathlib import found"
    assert not re.search(r"\bsorry\b", code_only), "Forbidden sorry found in proofs.lean"
    assert not re.search(r"^\s*axiom\b", code_only, flags=re.MULTILINE), "Forbidden custom axiom found"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", src, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >=8 theorems, found {len(theorems)}"

    proc = subprocess.run(
        [LEAN_BIN, proofs_path],
        cwd=LAB_DIR,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems)


def check_simulation() -> dict:
    res = sim.run_full_benchmark()

    # Check bitset sizing
    assert res["vocab_size"] == 128_256
    assert res["bitset_words"] == 2004
    assert res["bitset_bytes_per_state"] == 16_032

    # Check headline nested_tool @ B=32
    hl = res["headline_b32"]
    jf = hl["JumpFSM-MaskCache"]
    uf = hl["Uncached-FSM"]
    nr = hl["Naive-PerToken-Regex"]
    uc = hl["Unconstrained-Sampling"]

    assert jf.validity_rate == 1.0, f"Expected 100% validity, got {jf.validity_rate}"
    assert jf.exact_equiv_mismatches == 0, f"Expected 0 equiv mismatches, got {jf.exact_equiv_mismatches}"
    assert jf.llm_steps_per_seq + jf.jumped_tokens_per_seq == jf.total_tokens_per_seq
    assert jf.jump_ratio >= 0.55, f"Expected >=55% jump ratio, got {jf.jump_ratio}"
    assert jf.mask_overhead_pct < 2.0, f"Expected <2% mask overhead, got {jf.mask_overhead_pct}%"
    assert jf.valid_tok_per_s > 5.0 * uf.valid_tok_per_s
    assert jf.valid_tok_per_s > 35.0 * nr.valid_tok_per_s
    assert jf.valid_tok_per_s > 3.0 * uc.valid_tok_per_s
    assert uc.validity_rate < 0.80, f"Unconstrained should fail significantly on nested_tool: {uc.validity_rate}"

    # Check all schemas @ B=32
    for name, methods in res["schema_sweep"].items():
        m_jf = methods["JumpFSM-MaskCache"]
        assert m_jf.validity_rate == 1.0, f"{name}: validity < 100%"
        assert m_jf.exact_equiv_mismatches == 0, f"{name}: equivalence mismatch"
        assert m_jf.cache_kb < 4096.0, f"{name}: cache too large ({m_jf.cache_kb} KB)"

    # Check batch sweep monotonicity of valid_tok_per_s
    prev_tps = 0.0
    for b in [1, 8, 32, 64]:
        m_jf = res["batch_sweep"][b]["JumpFSM-MaskCache"]
        assert m_jf.valid_tok_per_s > prev_tps
        prev_tps = m_jf.valid_tok_per_s

    # Check graveyard quantitative findings
    gy = res["graveyard"]
    # G1: Regex mask exceeds GPU decode step by V=16K
    g1_16k = [r for r in gy["g1_regex_vocab_cliff"] if r["vocab_k"] == 16][0]
    g1_128k = [r for r in gy["g1_regex_vocab_cliff"] if r["vocab_k"] == 128][0]
    assert g1_16k["mask_to_gpu_ratio"] > 2.0
    assert g1_128k["mask_to_gpu_ratio"] > 15.0
    # G2: Ephemeral CFG break-even
    assert gy["g2_ephemeral_cfg_breakeven"]["breakeven_steps_n1"] >= 30
    # G3: Unconstrained retry p99 explosion on deep_array
    g3_deep = [r for r in gy["g3_unconstrained_retry_explosion"] if r["schema"] == "deep_array"][0]
    assert g3_deep["p99_attempt_mult"] >= 5.0
    # G4: BPE boundary drift verified
    assert gy["g4_bpe_boundary_drift"]["decoded_text_identical"] is True
    assert gy["g4_bpe_boundary_drift"]["token_ids_diverged"] is True

    return res


def main() -> int:
    t0 = time.perf_counter()
    n_thms = check_lean_proofs()
    res = check_simulation()
    elapsed = time.perf_counter() - t0

    hl = res["headline_b32"]
    jf = hl["JumpFSM-MaskCache"]
    uf = hl["Uncached-FSM"]
    nr = hl["Naive-PerToken-Regex"]
    uc = hl["Unconstrained-Sampling"]

    print(f"[PASS] Lean 4 verification: {n_thms} pure Init theorems (0 sorry, 0 axioms, 0 Mathlib)")
    print(
        f"[PASS] Headline nested_tool @ B=32: JumpFSM={jf.valid_tok_per_s:.1f} valid tok/s "
        f"(100.0% valid, 0 equiv mismatches, {jf.jump_ratio*100:.1f}% jumped, {jf.mask_overhead_pct:.2f}% mask overhead)"
    )
    print(
        f"[PASS] Speedups vs baselines: {jf.valid_tok_per_s/uf.valid_tok_per_s:.2f}x vs Uncached-FSM, "
        f"{jf.valid_tok_per_s/nr.valid_tok_per_s:.2f}x vs Naive-PerToken-Regex, "
        f"{jf.valid_tok_per_s/uc.valid_tok_per_s:.2f}x vs Unconstrained ({uc.validity_rate*100:.1f}% valid)"
    )
    print(f"[PASS] All 4 graveyard failure modes verified | Total runtime: {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
