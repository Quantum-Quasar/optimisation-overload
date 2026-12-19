#!/usr/bin/env python3
"""Deterministic verification suite for chunked-prefill-stall-free-scheduler."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from sim import (  # noqa: E402
    DEFAULT_HW,
    run_benchmark_suite,
    run_chunk_budget_sweep,
)


def find_lean() -> str | None:
    cand = Path("/home/spark/.elan/bin/lean")
    if cand.exists():
        return str(cand)
    return shutil.which("lean")


def main() -> int:
    t0 = time.perf_counter()
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        status = "PASS" if cond else "FAIL"
        print(f"[{status}] {msg}")
        if not cond:
            failures.append(msg)

    # 1. Run canonical serving benchmark suite
    res = run_benchmark_suite(seed=42)
    pf = res["prefill_first"]
    df = res["decode_first"]
    tc = res["tiny_chunk_c32"]
    cb = res["token_budget_chunk_pf"]
    ob = res["oversized_budget_b2048"]

    # Check 1: Strict ITL tail latency bound vs Prefill-First (vLLM legacy)
    itl_reduction = pf.p99_itl_ms / cb.p99_itl_ms
    check(
        cb.p99_itl_ms < 20.0 and cb.max_itl_ms < 20.0 and pf.p99_itl_ms > 500.0 and itl_reduction > 40.0,
        (
            f"ITL tail bound: TokenBudget-ChunkPF P99={cb.p99_itl_ms:.2f}ms (max={cb.max_itl_ms:.2f}ms < 20ms SLO) "
            f"vs Prefill-First P99={pf.p99_itl_ms:.2f}ms ({itl_reduction:.1f}x reduction)"
        ),
    )

    # Check 2: TTFT & throughput dominance vs Decode-First (Orca)
    ttft_vs_df = df.mean_ttft_ms / cb.mean_ttft_ms
    tput_vs_df = cb.throughput_tok_s / df.throughput_tok_s
    check(
        ttft_vs_df > 35.0 and tput_vs_df > 4.5 and cb.mean_mfu_pct > 65.0 and df.mean_mfu_pct < 20.0,
        (
            f"vs Decode-First (Orca): TTFT {cb.mean_ttft_ms:.2f}ms vs {df.mean_ttft_ms:.2f}ms ({ttft_vs_df:.1f}x faster), "
            f"tput {cb.throughput_tok_s:.1f} vs {df.throughput_tok_s:.1f} tok/s ({tput_vs_df:.2f}x), "
            f"MFU {cb.mean_mfu_pct:.1f}% vs {df.mean_mfu_pct:.1f}%"
        ),
    )

    # Check 3: KV reread & throughput dominance vs Naive Tiny-Chunk (C=32)
    reread_ratio = tc.total_kv_reread_tokens / cb.total_kv_reread_tokens
    tput_vs_tc = cb.throughput_tok_s / tc.throughput_tok_s
    ttft_vs_tc = tc.mean_ttft_ms / cb.mean_ttft_ms
    check(
        reread_ratio > 14.0 and tput_vs_tc > 6.0 and ttft_vs_tc > 50.0,
        (
            f"vs Naive Tiny-Chunk C=32: KV rereads {cb.total_kv_reread_tokens} vs {tc.total_kv_reread_tokens} "
            f"({reread_ratio:.2f}x fewer), tput {tput_vs_tc:.2f}x higher, TTFT {ttft_vs_tc:.1f}x faster"
        ),
    )

    # Check 4: Piggyback decode free-ride matches/exceeds Prefill-First throughput
    check(
        cb.throughput_tok_s >= pf.throughput_tok_s and cb.mean_mfu_pct >= pf.mean_mfu_pct,
        (
            f"Piggyback decode efficiency: TokenBudget-ChunkPF tput={cb.throughput_tok_s:.1f} tok/s "
            f"(MFU={cb.mean_mfu_pct:.1f}%) >= Prefill-First {pf.throughput_tok_s:.1f} tok/s ({pf.mean_mfu_pct:.1f}%)"
        ),
    )

    # Check 5: Oversized budget B_max=2048 graveyard check (diminishing tput, 3.7x ITL inflation)
    itl_blowup = ob.p99_itl_ms / cb.p99_itl_ms
    tput_gain_pct = 100.0 * (ob.throughput_tok_s - cb.throughput_tok_s) / cb.throughput_tok_s
    check(
        ob.p99_itl_ms > 40.0 and itl_blowup > 3.5 and tput_gain_pct < 1.5,
        (
            f"Graveyard [Oversized B_max=2048]: P99 ITL={ob.p99_itl_ms:.2f}ms ({itl_blowup:.2f}x worse than B=512) "
            f"for only +{tput_gain_pct:.2f}% throughput gain"
        ),
    )

    # Check 6: Budget sweep monotonicity (KV rereads strictly decrease, P99 ITL strictly increases with B_max)
    sweep = run_chunk_budget_sweep(seed=42)
    reread_dec = all(sweep[i + 1].total_kv_reread_tokens < sweep[i].total_kv_reread_tokens for i in range(len(sweep) - 1))
    itl_inc = all(sweep[i + 1].p99_itl_ms >= sweep[i].p99_itl_ms for i in range(len(sweep) - 1))
    check(
        reread_dec and itl_inc,
        f"Budget sweep Pareto monotonicity across B_max in [64..2048] (ridge={DEFAULT_HW.ridge_tokens} tok): reread_dec={reread_dec}, itl_inc={itl_inc}",
    )

    # Check 7: Lean 4 pure Init proofs (>= 8 theorems, 0 sorry, 0 Mathlib, 0 custom axioms)
    lean_bin = find_lean()
    proofs_path = HERE / "proofs.lean"
    check(lean_bin is not None and proofs_path.exists(), f"Lean 4 binary & proofs.lean present ({lean_bin})")
    if lean_bin and proofs_path.exists():
        raw = proofs_path.read_text()
        txt = re.sub(r"/-.*?-/", "", raw, flags=re.S)
        txt = re.sub(r"--.*", "", txt)
        has_sorry = bool(re.search(r"\bsorry\b", txt))
        has_mathlib = bool(re.search(r"\bimport\s+Mathlib\b", txt))
        has_axiom = bool(re.search(r"\baxiom\b", txt))
        thm_count = len(re.findall(r"\btheorem\s+", txt))
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, timeout=60)
        check(
            proc.returncode == 0 and not has_sorry and not has_mathlib and not has_axiom and thm_count >= 8,
            f"Lean 4 proofs ({thm_count} theorems): rc={proc.returncode}, sorry={has_sorry}, mathlib={has_mathlib}, axiom={has_axiom}",
        )

    elapsed = time.perf_counter() - t0
    check(elapsed < 20.0, f"Runtime budget <20s satisfied ({elapsed:.2f}s)")
    print(f"\nElapsed: {elapsed:.2f}s | Failures: {len(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
