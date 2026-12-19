"""Deterministic verification entrypoint for `batched-beam-search-trie-prune/`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from simulator import BatchedBeamTrieSim


def main() -> int:
    sim = BatchedBeamTrieSim(
        batch_size=16,
        beam_width=8,
        max_steps=22,
        memory_bound_blocks=1600,
        seed=42,
    )

    m_dense, ref_out = sim.run_policy("Naive-DenseCopy-BeamSearch", reference_outputs=None)
    m_trie, _ = sim.run_policy("LivePrefixTrie-KVDedup", reference_outputs=ref_out)
    m_bnb, _ = sim.run_policy("Exact-BnB-Trie-BeamPrune", reference_outputs=ref_out)
    m_heur, _ = sim.run_policy("Heuristic-ScoreGap-Prune", reference_outputs=ref_out)
    m_nobnb, _ = sim.run_policy("FullExpand-TrieOnly-NoBnB", reference_outputs=ref_out)

    all_metrics = (m_bnb, m_trie, m_dense, m_heur, m_nobnb)
    for m in all_metrics:
        assert m.kv_conservation_ok, f"{m.policy}: KV conservation violated"

    # Exactness parity for both novel algorithms (0 top-B mismatches, <1e-12 score diff)
    assert m_trie.exact_top_b_mismatches == 0, f"Trie mismatches: {m_trie.exact_top_b_mismatches}"
    assert m_trie.max_score_abs_diff < 1e-12
    assert m_bnb.exact_top_b_mismatches == 0, f"BnB mismatches: {m_bnb.exact_top_b_mismatches}"
    assert m_bnb.max_score_abs_diff < 1e-12

    # Memory bound & deduplication gains
    assert m_trie.within_memory_bound, f"Trie exceeded memory bound: {m_trie.peak_kv_blocks}"
    assert m_bnb.within_memory_bound, f"BnB exceeded memory bound: {m_bnb.peak_kv_blocks}"
    assert not m_dense.within_memory_bound, "DenseCopy expected to exceed bounded KV budget"

    kv_reduction = m_dense.peak_kv_blocks / m_bnb.peak_kv_blocks
    exp_reduction = m_dense.total_node_expansions / m_bnb.total_node_expansions
    assert kv_reduction > 4.0, f"Expected >4.0x peak KV reduction, got {kv_reduction:.2f}x"
    assert exp_reduction > 1.4, f"Expected >1.4x expansion reduction via BnB, got {exp_reduction:.2f}x"
    assert m_bnb.total_node_expansions < m_nobnb.total_node_expansions

    # Falsify Heuristic-ScoreGap-Prune on exactness
    assert m_heur.exact_top_b_mismatches >= 50, (
        f"Expected Heuristic-ScoreGap-Prune to fail exactness (>=50 mismatches), got {m_heur.exact_top_b_mismatches}"
    )

    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = Path(__file__).resolve().parent / "proofs.lean"
    if Path(lean_bin).exists() and proofs_path.exists():
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Lean 4 proof check failed:\n{proc.stdout}\n{proc.stderr}"

    print("=== batched-beam-search-trie-prune VERIFY PASS ===")
    for m in all_metrics:
        print(
            f"{m.policy:28s} | peak_KV={m.peak_kv_blocks:4d} | mem_ok={str(m.within_memory_bound):5s} "
            f"| expansions={m.total_node_expansions:4d} | pruned={m.pruned_candidates:4d} "
            f"| mismatches={m.exact_top_b_mismatches:3d} | max_diff={m.max_score_abs_diff:.1e}"
        )
    print(f"Peak KV memory reduction (BnB-Trie vs DenseCopy): {kv_reduction:.2f}x")
    print(f"Node expansion reduction (BnB-Trie vs FullExpand): {exp_reduction:.2f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
