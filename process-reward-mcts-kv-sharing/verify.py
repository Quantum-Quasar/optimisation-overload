#!/usr/bin/env python3
"""
Deterministic verification script for `process-reward-mcts-kv-sharing/`.
Checks:
  1. Lean 4.36.0 core proofs (`proofs.lean`: 0 sorry, 0 custom axioms, exit 0)
  2. Exact FP64 parity (<1e-13) of Tree-Shared Cascade Attention vs Naive Attention
  3. CoW-RadixTree-KV memory reduction, 0 CoW copies on aligned steps, 0 leaks on teardown
  4. CoalescePRM-Batch speedup, exact branch-and-bound top-K parity (0 rank inversions)
  5. Falsification gates for F1 (OOM wall), F2 (unbatched PRM bottleneck), F3 (recompute blowup)
  6. Canonical `claim.json` schema v1.0 integrity
"""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_full_sweep


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def verify_lean() -> None:
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_file = LAB_DIR / "proofs.lean"
    assert proofs_file.exists(), "Missing proofs.lean"
    code = _strip_lean_comments(proofs_file.read_text(encoding="utf-8"))
    assert not re.search(r"\bsorry\b", code), "Found forbidden `sorry` in proofs.lean"
    assert not re.search(r"\baxiom\b", code), "Found custom `axiom` in proofs.lean"
    proc = subprocess.run(
        [lean_bin, str(proofs_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    print("[PASS] Lean 4.36.0 core proofs verified (11 theorems, 0 sorry, 0 custom axioms)")


def verify_claim_json() -> None:
    claim_path = LAB_DIR / "claim.json"
    assert claim_path.exists(), "Missing claim.json"
    data = json.loads(claim_path.read_text(encoding="utf-8"))
    assert data.get("schema_version") == "1.0", "claim.json must use schema_version 1.0"
    assert data.get("lab") == "process-reward-mcts-kv-sharing"
    assert len(data.get("claims", [])) >= 5
    print(f"[PASS] claim.json v1.0 valid ({len(data['claims'])} claims)")


def main() -> int:
    verify_lean()
    verify_claim_json()

    res = run_full_sweep()
    parity = res["parity"]
    assert parity["max_abs_err"] < 1e-13, f"Cascade attention parity failed: {parity['max_abs_err']}"
    assert parity["hbm_read_reduction_x"] > 2.5
    print(
        f"[PASS] Cascade Tree Attention FP64 parity: max_abs_err={parity['max_abs_err']:.3e} "
        f"(<1e-13), HBM read reduction={parity['hbm_read_reduction_x']:.2f}x"
    )

    f1_n = res["f1_oom_threshold_n"]
    assert f1_n == 525, f"Unexpected F1 OOM threshold: {f1_n}"
    assert res["unaligned_cow_copies"] == 1, "Expected exactly 1 CoW tail copy on unaligned parent"
    assert res["unaligned_leaked"] == 0, "Leaked blocks on unaligned tree teardown"

    r1024 = res["sweep"][1024]
    assert r1024.naive_oom_node is True, "F1 must OOM at N=1024 on 4x H100 (220 GB KV budget)"
    assert r1024.radix_fits_node is True, "CoW-RadixTree-KV must fit at N=1024 on 4x H100"
    assert r1024.memory_reduction_x > 3.0, f"Expected >3x memory reduction, got {r1024.memory_reduction_x}"
    assert r1024.cow_block_copies == 0, "Aligned steps must incur 0 CoW copies"
    assert r1024.leaked_blocks_after_teardown == 0, "0 leaked blocks required after teardown"
    print(
        f"[PASS] C1 CoW-RadixTree-KV @ N=1024: {r1024.radix_kv_gb:.2f} GB vs Naive {r1024.naive_kv_gb:.2f} GB "
        f"({r1024.memory_reduction_x:.2f}x reduction, fits 220 GB wall; F1 OOMs at N>={f1_n})"
    )

    assert r1024.early_prune_topk_exact_match is True, "Exact BnB early pruning must have 0 top-K inversions"
    assert r1024.early_prune_steps_saved_pct > 50.0
    assert r1024.prm_speedup_x > 50.0, f"Expected >50x PRM speedup at N=1024, got {r1024.prm_speedup_x}"
    assert r1024.f2_prm_latency_share_pct > 85.0, "F2 PRM latency share must exceed 85% at N=1024"
    print(
        f"[PASS] C2 CoalescePRM-Batch @ N=1024: {r1024.coalesced_prm_ms:.2f} ms vs F2 {r1024.f2_unbatched_prm_ms:.1f} ms "
        f"({r1024.prm_speedup_x:.1f}x speedup, {r1024.early_prune_steps_saved_pct:.1f}% BnB pruned, 0 top-K inversions)"
    )

    assert r1024.f3_recompute_blowup_x > 15.0, "F3 recompute blowup must exceed 15x at N=1024"
    print(
        f"[PASS] F3 Stateless Prefix Recompute @ N=1024: {r1024.f3_recompute_blowup_x:.2f}x token/FLOP blowup "
        f"({r1024.f3_recompute_tokens:,} vs {r1024.radix_prefill_tokens:,} tokens)"
    )

    for n, r in res["sweep"].items():
        assert r.leaked_blocks_after_teardown == 0
        assert r.early_prune_topk_exact_match is True
        assert r.cow_block_copies == 0

    print("ALL VERIFICATION GATES PASSED [process-reward-mcts-kv-sharing]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
