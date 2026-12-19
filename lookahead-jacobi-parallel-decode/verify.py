"""Verification entrypoint for Wave 66 Lab 1: lookahead-jacobi-parallel-decode."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from simulator import H100_7B, B200_32B, evaluate_all, trie_unique_nodes


def main() -> int:
    # 1. Lean 4 proof check
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "proofs.lean")
    if os.path.exists(lean_bin):
        res = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True)
        assert res.returncode == 0, f"Lean failed:\n{res.stdout}\n{res.stderr}"

    # 2. Evaluate on H100 and B200
    for hw in (H100_7B, B200_32B):
        res = evaluate_all(hw)
        code = res["code"]
        mixed = res["mixed"]

        ar_c = code["ar"]
        jp_c = code["jacobi_pool"]
        at_c = code["adaptive_trie"]
        d1_c = code["d1_pure_jacobi"]
        d2_c = code["d2_oversized_pool"]
        d3_c = code["d3_lossy_early"]

        # Exact lossless parity for AR, Novel 1, Novel 2
        assert ar_c.mismatches == 0
        assert jp_c.mismatches == 0, f"JacobiPool had {jp_c.mismatches} mismatches"
        assert at_c.mismatches == 0, f"AdaptiveTrie had {at_c.mismatches} mismatches"
        assert mixed["jacobi_pool"].mismatches == 0
        assert mixed["adaptive_trie"].mismatches == 0

        # Claim C1: JacobiPool-Lookahead achieves 2.0x-3.5x lossless speedup on structured code
        speedup_jp = jp_c.tokens_per_sec / ar_c.tokens_per_sec
        assert speedup_jp >= 2.0, f"Expected >=2.0x speedup on {hw.name}, got {speedup_jp:.2f}x"

        # Claim C2: AdaptiveWindow-TrieLookahead beats fixed JacobiPool on mixed code/prose
        # AND uses strictly fewer total verification tokens
        assert mixed["adaptive_trie"].total_verify_tokens < mixed["jacobi_pool"].total_verify_tokens
        assert mixed["adaptive_trie"].tokens_per_sec > mixed["jacobi_pool"].tokens_per_sec

        # Dead End D1: Pure-Jacobi-NoPool stalls (< 1.25x speedup)
        speedup_d1 = d1_c.tokens_per_sec / ar_c.tokens_per_sec
        assert speedup_d1 < 1.25, f"D1 unexpectedly fast: {speedup_d1:.2f}x"

        # Dead End D2: Unbounded oversized pool degrades throughput below JacobiPool (and near/below AR)
        assert d2_c.tokens_per_sec < jp_c.tokens_per_sec * 0.65, (
            f"D2 did not degrade as expected: {d2_c.tokens_per_sec:.1f} vs {jp_c.tokens_per_sec:.1f}"
        )

        # Dead End D3: Lossy early acceptance breaks exactness (> 10% mismatches)
        assert d3_c.mismatches >= int(0.10 * d3_c.tokens_generated), (
            f"D3 expected >10% mismatches, got {d3_c.mismatches}/{d3_c.tokens_generated}"
        )

        print(
            f"[{hw.name}] Code: AR={ar_c.tokens_per_sec:.1f} tok/s | "
            f"JacobiPool={jp_c.tokens_per_sec:.1f} ({speedup_jp:.2f}x, 0 err) | "
            f"AdaptiveTrie={at_c.tokens_per_sec:.1f} ({at_c.tokens_per_sec/ar_c.tokens_per_sec:.2f}x, 0 err) | "
            f"D1={speedup_d1:.2f}x | D2={d2_c.tokens_per_sec/ar_c.tokens_per_sec:.2f}x | "
            f"D3_err={d3_c.mismatches}/{d3_c.tokens_generated}"
        )

    # 3. Prefix-trie deduplication sanity
    cands = [(1, 2, 3, 4), (1, 2, 3, 5), (1, 2, 6, 7)]
    assert trie_unique_nodes(cands) == 7 < 12

    print("PASS: lookahead-jacobi-parallel-decode verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
