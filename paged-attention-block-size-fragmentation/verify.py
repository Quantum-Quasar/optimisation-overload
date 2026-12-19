#!/usr/bin/env python3
"""Full deterministic verification suite for `paged-attention-block-size-fragmentation`.

Verifies:
1. Pure Lean 4 `Init` proofs (`proofs.lean`): compiles cleanly with exit 0,
   >= 8 theorems, zero `import Mathlib`, zero `sorry`, zero custom axioms.
2. Bimodal, log-normal, and short-chat sweeps in `sim.py`:
   - Exact internal fragmentation bound `max_frag_tokens <= B_blk - 1` for every B_blk
   - Page-table entries strictly monotonically decreasing in B_blk
   - Strict interior optimum `B_blk*` strictly beats Contiguous, Tiny (B=4), and Huge (B=128)
3. All 4 graveyard failure modes reproduced quantitatively.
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

from sim import run_sweep, probe_graveyard_failures, BLOCK_SIZES  # noqa: E402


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

    theorems = re.findall(r"^\s*(?:private\s+)?theorem\s+(\w+)", code_only, flags=re.MULTILINE)
    public_theorems = re.findall(r"^\s*theorem\s+(\w+)", code_only, flags=re.MULTILINE)
    assert len(public_theorems) >= 8, f"Expected >= 8 public theorems, found {len(public_theorems)}"

    t0 = time.perf_counter()
    proc = subprocess.run(
        [find_lean_binary(), str(proof_file)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    elapsed = time.perf_counter() - t0
    assert proc.returncode == 0, f"Lean check failed:\n{proc.stdout}\n{proc.stderr}"
    return {"public_theorem_count": len(public_theorems), "elapsed_s": elapsed}


def main() -> int:
    t0 = time.perf_counter()
    print("=== paged-attention-block-size-fragmentation Verification ===")

    lean_res = check_lean_proofs()
    print(
        f"[PASS] Lean 4 Init proofs: {lean_res['public_theorem_count']} public theorems, "
        f"0 Mathlib, 0 sorry, 0 axioms ({lean_res['elapsed_s']:.2f}s)"
    )

    for dist in ["bimodal", "lognormal", "short_chat"]:
        res = run_sweep(dist)
        print(f"\n--- Distribution: {dist} (mean_len={res['mean_len']:.1f}) | Optimal B_blk* = {res['optimal_b_blk']} ---")
        print(f"{'Scheme':>11} {'Frag%':>7} {'MeanFrag':>9} {'Blks/Seq':>9} {'CoalEff':>8} {'MaxBatch':>9} {'Step(us)':>10} {'Tok/s':>10}")
        prev_blocks = float("inf")
        for r in res["paged"]:
            assert r["max_frag_tokens"] <= r["b_blk"] - 1, f"Frag exceeded B-1 for {r['scheme']}"
            assert r["mean_blocks_per_seq"] < prev_blocks, "Page-table entries must decrease with B_blk"
            prev_blocks = r["mean_blocks_per_seq"]

        assert 4 < res["optimal_b_blk"] < 128, f"Expected interior optimum for {dist}, got {res['optimal_b_blk']}"
        assert res["speedup_vs_contiguous"] > 3.5
        assert res["speedup_vs_tiny_b4"] > 1.4
        assert res["speedup_vs_huge_b128"] > 1.02

        for r in [res["contiguous"]] + res["paged"]:
            print(
                f"{r['scheme']:>11} {r['frag_pct']:6.2f}% {r['mean_frag_tokens']:9.1f} "
                f"{r['mean_blocks_per_seq']:9.2f} {r['coalescing_eff']:8.3f} "
                f"{r['max_concurrent_seqs']:9.1f} {r['step_latency_us']:10.1f} {r['throughput_tok_s']:10.1f}"
            )

    gv = probe_graveyard_failures()
    assert gv["G1_contiguous_prealloc_waste"]["frag_pct"] > 85.0
    assert gv["G1_contiguous_prealloc_waste"]["throughput_speedup_opt_vs_contig"] > 3.6
    assert gv["G2_tiny_pages_b4_coalescing_cliff"]["b4_coalescing_eff"] == 0.5
    assert gv["G2_tiny_pages_b4_coalescing_cliff"]["throughput_loss_pct"] > 30.0
    assert gv["G3_huge_pages_b128_short_chat_frag"]["b128_frag_pct"] > 55.0
    assert gv["G3_huge_pages_b128_short_chat_frag"]["throughput_loss_pct"] > 30.0
    assert gv["G4_huge_pages_b128_bimodal_regression"]["throughput_loss_pct"] > 2.0

    print(
        f"\n[PASS] G1 Contiguous waste (bimodal): {gv['G1_contiguous_prealloc_waste']['frag_pct']:.2f}% frag, "
        f"{gv['G1_contiguous_prealloc_waste']['batch_capacity_loss_x']:.2f}x batch loss, "
        f"{gv['G1_contiguous_prealloc_waste']['throughput_speedup_opt_vs_contig']:.2f}x slower than OptPage\n"
        f"[PASS] G2 Tiny pages B=4 (bimodal): coal_eff={gv['G2_tiny_pages_b4_coalescing_cliff']['b4_coalescing_eff']:.2f}, "
        f"-{gv['G2_tiny_pages_b4_coalescing_cliff']['throughput_loss_pct']:.2f}% throughput loss\n"
        f"[PASS] G3 Huge pages B=128 (short_chat): {gv['G3_huge_pages_b128_short_chat_frag']['b128_frag_pct']:.2f}% frag, "
        f"-{gv['G3_huge_pages_b128_short_chat_frag']['throughput_loss_pct']:.2f}% throughput loss\n"
        f"[PASS] G4 Huge pages B=128 (bimodal): {gv['G4_huge_pages_b128_bimodal_regression']['b128_frag_pct']:.2f}% frag, "
        f"-{gv['G4_huge_pages_b128_bimodal_regression']['throughput_loss_pct']:.2f}% throughput loss"
    )

    elapsed = time.perf_counter() - t0
    print(f"\nALL CHECKS PASSED in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
