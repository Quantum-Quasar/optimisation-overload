"""Verification script for Lab 4: structured-json-schema-jump-decode."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_benchmark


def main() -> int:
    res = run_benchmark(seed=42)
    trie = res["Lookahead-PrefixTrie-JumpSpec"]
    dfa = res["Coalesced-DFA-JumpForward-BatchedKV"]
    tbt = res["TokenByToken-LogitMask-Only"]
    skip_kv = res["Naive-SkipKV-JumpForward"]
    char_naive = res["CharNaive-Unaligned-Jump"]

    # 1. Exact token conservation for all decoders
    for name, m in res.items():
        assert m.total_forward_passes + m.zero_flop_jumped_tokens == m.total_tokens, (
            f"Token conservation violated for {name}"
        )

    # 2. Novel decoders achieve 100% exact parity (0 KV corruptions, 0 BPE mismatches)
    for m in (trie, dfa):
        assert m.exact_output_parity
        assert m.kv_corrupted_outputs == 0
        assert m.bpe_boundary_mismatches == 0

    # 3. Speedup gates
    assert trie.speedup_vs_token_by_token >= 5.0
    assert dfa.speedup_vs_token_by_token >= 3.1
    assert trie.jump_fraction_pct >= 80.0
    assert dfa.jump_fraction_pct >= 68.0

    # 4. Falsified dead-ends fail their exactness/efficiency gates
    assert tbt.zero_flop_jumped_tokens == 0 and tbt.total_forward_passes == tbt.total_tokens
    assert skip_kv.kv_corrupted_outputs == 60 and not skip_kv.exact_output_parity
    assert char_naive.bpe_boundary_mismatches > 200 and not char_naive.exact_output_parity

    # 5. Lean 4 proof check if available
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"

    print(
        f"PASS: PrefixTrie={trie.speedup_vs_token_by_token:.2f}x ({trie.total_forward_passes}/{trie.total_tokens} fwd, "
        f"{trie.jump_fraction_pct:.1f}% jumped, exact=True) | "
        f"DFA={dfa.speedup_vs_token_by_token:.2f}x ({dfa.total_forward_passes} fwd, exact=True) | "
        f"SkipKV corrupt={skip_kv.kv_corrupted_outputs}/60 | CharNaive BPE mis={char_naive.bpe_boundary_mismatches}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
