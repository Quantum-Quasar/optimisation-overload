"""Full verification suite for frontier-opt-r6-oss-eagle3-tree-verify.

Verifies:
1. Pure Lean 4 Init proofs (`proofs.lean` compiles with >=10 theorems, 0 Mathlib, 0 sorry, 0 axioms).
2. Single-pass tree-attention mask equivalence (<1e-12 error vs independent per-path attention)
   and sibling KV leakage witness for naive lower-triangular causal masking (>0.5 error).
3. Lossless rejection-sampling exact target distribution parity (TVD < 0.015 over 30,000 draws)
   vs lossy thresholded graveyard sampler (TVD > 0.10).
4. EAGLE-3 dynamic confidence-pruned tree accepted tokens/pass strictly dominates linear
   speculative decoding, static balanced trees, and autoregressive decoding (4.06x vs AR).
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

from sim import (
    Path,
    build_tree_attention_mask,
    run_decoding_benchmark,
    verify_exact_distribution_parity,
    verify_tree_attention_equivalence,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent
LEAN_BIN = "/home/spark/.elan/bin/lean"


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def verify_lean_proofs() -> int:
    lean_file = LAB_DIR / "proofs.lean"
    code_only = _strip_lean_comments(lean_file.read_text(encoding="utf-8"))

    if re.search(r"^\s*import\s+Mathlib", code_only, re.MULTILINE):
        raise AssertionError("proofs.lean must not import Mathlib")
    if re.search(r"\bsorry\b", code_only):
        raise AssertionError("proofs.lean must not contain sorry")
    if re.search(r"^\s*axiom\b", code_only, re.MULTILINE):
        raise AssertionError("proofs.lean must not declare custom axioms")

    theorems = re.findall(r"^\s*theorem\s+(\w+)", code_only, re.MULTILINE)
    if len(theorems) < 10:
        raise AssertionError(f"Expected >=10 theorems in proofs.lean, found {len(theorems)}")

    res = subprocess.run(
        [LEAN_BIN, str(lean_file)],
        cwd=str(LAB_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise AssertionError(f"Lean 4 verification failed:\n{res.stdout}\n{res.stderr}")
    return len(theorems)


def verify_mask_invariants() -> tuple[float, float]:
    sample_paths: list[Path] = [(0,), (1,), (0, 0), (0, 1), (1, 0), (1, 1), (0, 0, 0), (1, 0, 1)]
    nodes, mask, pos_ids = build_tree_attention_mask(sample_paths)
    # Reflexive, root-visible, sibling-isolated
    n = len(nodes)
    for i in range(n):
        assert mask[i, i] == 1, "Tree mask must be reflexive"
        assert mask[i, 0] == 1, "Every node must attend to root"
        assert pos_ids[i] == len(nodes[i])
    idx_0 = nodes.index((0,))
    idx_1 = nodes.index((1,))
    assert mask[idx_0, idx_1] == 0 and mask[idx_1, idx_0] == 0, "Siblings must be isolated"

    err_tree, err_naive = verify_tree_attention_equivalence(sample_paths)
    assert err_tree < 1e-12, f"Single-pass tree attention error too large: {err_tree}"
    assert err_naive > 0.5, f"Expected large sibling leakage for naive causal mask, got {err_naive}"
    return err_tree, err_naive


def main() -> int:
    n_theorems = verify_lean_proofs()
    err_tree, err_naive = verify_mask_invariants()

    parity = verify_exact_distribution_parity(num_samples=30000)
    assert parity["tvd_lossless"] < 0.015, f"Lossless TVD too high: {parity['tvd_lossless']}"
    assert parity["tvd_lossy_graveyard"] > 0.10, "Lossy graveyard should fail TVD parity"

    bm = run_decoding_benchmark(num_passes=400)
    ar = bm["autoregressive"]
    lin = bm["linear_speculative_L6"]
    stat = bm["static_balanced_tree_3x3"]
    e3 = bm["eagle3_dynamic_tree_K63"]

    assert 3.5 <= e3.mean_accepted_tokens <= 5.5, f"Expected 3.5-5.5x, got {e3.mean_accepted_tokens}"
    assert e3.mean_accepted_tokens > stat.mean_accepted_tokens > lin.mean_accepted_tokens > ar.mean_accepted_tokens

    print(
        f"PASS: Lean 4 ({n_theorems} theorems, 0 sorry, 0 Mathlib) | "
        f"TreeMask err={err_tree:.2e} (naive={err_naive:.3f}) | "
        f"TVD lossless={parity['tvd_lossless']:.4f} vs lossy={parity['tvd_lossy_graveyard']:.4f} | "
        f"E[acc]: EAGLE-3={e3.mean_accepted_tokens:.2f}x > static={stat.mean_accepted_tokens:.2f}x "
        f"> linear={lin.mean_accepted_tokens:.2f}x > AR={ar.mean_accepted_tokens:.2f}x"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
