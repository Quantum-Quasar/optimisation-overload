"""
Full deterministic verification suite for frontier-opt-r7-bpe-heap-linkedlist-tokenize.
Checks:
  1. Lean 4 pure-Init proofs compile cleanly (0 sorry, 0 Mathlib, 0 custom axioms, >=10 theorems).
  2. 100% bit-exact token-ID parity between naive BPE and O(N log N) Heap + DLL BPE across N=100..20,000.
  3. Wall-clock speedup > 50x at N=4,000 and operation collapse > 4,000x at N=20,000.
  4. Quantitative graveyard failure modes (missing rank guard + rightmost tie-break corruption).
"""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys
import time

from sim import (
    BpeVocab,
    bpe_encode_buggy_no_rank_guard,
    bpe_encode_buggy_right_tiebreak,
    bpe_encode_heap,
    bpe_encode_naive_rescan,
    print_report,
    run_benchmark_suite,
    train_bpe_vocab,
)

ROOT = pathlib.Path(__file__).resolve().parent
LEAN_BIN = "/home/spark/.elan/bin/lean"


def verify_lean() -> int:
    proof_path = ROOT / "proofs.lean"
    src = proof_path.read_text(encoding="utf-8")

    assert "import Mathlib" not in src, "Forbidden Mathlib import found!"
    stripped = re.sub(r"/-.*?-/", "", src, flags=re.S)
    stripped = re.sub(r"--.*", "", stripped)
    assert not re.search(r"\bsorry\b", stripped), "Forbidden `sorry` found in proofs.lean!"
    assert not re.search(r"\baxiom\b", stripped), "Forbidden custom `axiom` found in proofs.lean!"

    public_theorems = re.findall(r"^theorem\s+\w+", stripped, flags=re.M)
    assert len(public_theorems) >= 10, f"Expected >=10 public theorems, found {len(public_theorems)}"

    proc = subprocess.run(
        [LEAN_BIN, str(proof_path)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        print("Lean verification FAILED:\n", proc.stdout, proc.stderr, file=sys.stderr)
        sys.exit(1)
    return len(public_theorems)


def verify_graveyard_bugs() -> None:
    A, B, C, D = ord("a"), ord("b"), ord("c"), ord("d")
    BC, AB, BCD, ABC = 256, 257, 258, 259
    custom = BpeVocab(
        merge_ranks={(B, C): 0, (A, B): 1, (BC, D): 2, (A, BC): 5},
        merge_token={(B, C): BC, (A, B): AB, (BC, D): BCD, (A, BC): ABC},
        num_merges=4,
    )
    exact, _, _ = bpe_encode_naive_rescan(b"abcd", custom)
    assert bpe_encode_heap(b"abcd", custom)[0] == exact
    assert bpe_encode_buggy_no_rank_guard(b"abcd", custom) != exact

    AA = 256
    run_vocab = BpeVocab(merge_ranks={(A, A): 0}, merge_token={(A, A): AA}, num_merges=1)
    exact_run, _, _ = bpe_encode_naive_rescan(b"aaa", run_vocab)
    assert bpe_encode_heap(b"aaa", run_vocab)[0] == exact_run
    assert bpe_encode_buggy_right_tiebreak(b"aaa", run_vocab) != exact_run


def main() -> None:
    t0 = time.perf_counter()
    n_theorems = verify_lean()

    vocab = train_bpe_vocab()
    rows = run_benchmark_suite(vocab)
    print_report(rows)
    verify_graveyard_bugs()

    by_n = {r.N: r for r in rows}
    assert all(r.parity_exact for r in rows), "Bit-exact parity check failed!"
    assert by_n[4000].wall_speedup is not None and by_n[4000].wall_speedup > 50.0
    assert by_n[20000].op_collapse > 4000.0

    elapsed = time.perf_counter() - t0
    print(
        f"\n[PASS] frontier-opt-r7-bpe-heap-linkedlist-tokenize verified in {elapsed:.2f}s | "
        f"100% bit-exact parity (N=100..20,000) | N=4K wall={by_n[4000].wall_speedup:.1f}x | "
        f"N=20K op collapse={by_n[20000].op_collapse:,.1f}x ({by_n[20000].heap_ms:.2f}ms) | "
        f"Lean 4 Init PASS ({n_theorems} public theorems, 0 sorry)"
    )


if __name__ == "__main__":
    main()
