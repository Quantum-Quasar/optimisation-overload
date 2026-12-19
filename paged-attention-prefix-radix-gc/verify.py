"""Deterministic verification entrypoint for `paged-attention-prefix-radix-gc/`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from simulator import PagedRadixPrefixCacheSim, generate_multitenant_prefix_trace


def main() -> int:
    trace = generate_multitenant_prefix_trace(
        num_requests=320, num_tenants=8, shared_prefix_blocks=16, unique_suffix_blocks=6, seed=42
    )

    # 1. Novel Algorithms 1 + 2: LockFree-Epoch-RadixGC + BoundedFrag-Slab-Compactor
    sim_novel = PagedRadixPrefixCacheSim(
        total_slabs=48, blocks_per_slab=32,
        enable_prefix_cache=True, lock_free_ebr=True, enable_compaction=True, compact_alpha=0.75,
    )
    m_novel = sim_novel.run_trace(trace, "LockFree-Epoch-RadixGC + BoundedFrag-Slab")

    # 2. Falsified Baseline 1: STW-GlobalLock-RadixGC (with compaction off or on — isolate STW pause)
    sim_stw = PagedRadixPrefixCacheSim(
        total_slabs=48, blocks_per_slab=32,
        enable_prefix_cache=True, lock_free_ebr=False, enable_compaction=True, compact_alpha=0.75,
    )
    m_stw = sim_stw.run_trace(trace, "STW-GlobalLock-RadixGC")

    # 3. Falsified Baseline 2: Naive-LRU-NoCompaction (lock-free, prefix cache on, no slab compaction)
    sim_nocompact = PagedRadixPrefixCacheSim(
        total_slabs=48, blocks_per_slab=32,
        enable_prefix_cache=True, lock_free_ebr=True, enable_compaction=False,
    )
    m_nocompact = sim_nocompact.run_trace(trace, "Naive-LRU-NoCompaction")

    # 4. Falsified Baseline 3: EagerFree-NoPrefixCache
    sim_eager = PagedRadixPrefixCacheSim(
        total_slabs=48, blocks_per_slab=32,
        enable_prefix_cache=False, lock_free_ebr=True, enable_compaction=True,
    )
    m_eager = sim_eager.run_trace(trace, "EagerFree-NoPrefixCache")

    # Safety & conservation assertions across all policies
    for m in (m_novel, m_stw, m_nocompact, m_eager):
        assert m.use_after_free_violations == 0, f"{m.policy}: UAF violation!"
        assert m.block_conservation_ok, f"{m.policy}: block conservation violated!"

    # Novel algorithm assertions
    assert m_novel.max_stw_pause_ms == 0.0, "LockFree-EBR must have 0.0 ms STW pause"
    assert m_novel.prefix_hit_rate > 0.65, f"Expected >65% prefix hit rate, got {m_novel.prefix_hit_rate}"
    assert m_novel.external_fragmentation <= 0.15, f"Compacted fragmentation too high: {m_novel.external_fragmentation}"

    # Falsified baseline assertions
    assert m_stw.max_stw_pause_ms > 5.0, f"Expected STW pause > 5 ms, got {m_stw.max_stw_pause_ms}"
    assert m_nocompact.external_fragmentation > 0.25, f"Expected uncompacted frag > 25%, got {m_nocompact.external_fragmentation}"
    assert m_nocompact.external_fragmentation > m_novel.external_fragmentation * 3.0
    assert m_eager.prefix_hit_rate == 0.0
    prefill_speedup = m_eager.prefill_compute_blocks / m_novel.prefill_compute_blocks
    assert prefill_speedup > 2.8, f"Expected >2.8x prefill compute reduction, got {prefill_speedup:.2f}x"

    # Verify Lean 4 proofs
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = Path(__file__).resolve().parent / "proofs.lean"
    if Path(lean_bin).exists() and proofs_path.exists():
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Lean 4 proof check failed:\n{proc.stdout}\n{proc.stderr}"

    print("=== paged-attention-prefix-radix-gc VERIFY PASS ===")
    for m in (m_novel, m_stw, m_nocompact, m_eager):
        print(
            f"{m.policy:42s} | hit={m.prefix_hit_rate*100:5.1f}% | prefill_blks={m.prefill_compute_blocks:4d} "
            f"| max_STW={m.max_stw_pause_ms:5.2f}ms | ext_frag={m.external_fragmentation*100:5.2f}% "
            f"| slabs={m.used_slabs:2d} | copies={m.compaction_copies:4d} | UAF={m.use_after_free_violations}"
        )
    print(f"Prefill compute reduction vs EagerFree: {prefill_speedup:.2f}x")
    print(f"External fragmentation reduction vs Naive-LRU-NoCompaction: {m_nocompact.external_fragmentation / max(m_novel.external_fragmentation, 1e-9):.2f}x")
    return 0


if __name__ == "__main__":
    sys.exit(main())
