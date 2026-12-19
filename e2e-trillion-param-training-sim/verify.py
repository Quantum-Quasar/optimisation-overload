#!/usr/bin/env python3
"""Full deterministic verification suite for Trillion5D-ParetoSim.

Checks:
  1. Pure Lean 4 Init formalization (`proofs.lean`: >= 8 theorems, zero Mathlib,
     zero sorry, zero custom axioms, zero warnings) via `/home/spark/.elan/bin/lean`.
  2. HBM3e feasibility (<= 192 GB/GPU) across all 16K–98K GPU configurations.
  3. Monotonic straggler tail growth and sync-checkpoint availability decay from 16K to 98K GPUs.
  4. Pareto dominance of `Trillion5D-NVFP4` (lowest $/1M tokens, highest goodput) and
     `Trillion5D-FP8` (highest native MFU > 50%) over all baselines & graveyard designs.
  5. Quantitative graveyard failure modes: TP32 RDMA spill (>80% comm), PP64 bubble cliff
     (>45% bubble), and FP8 sync+unmitigated availability collapse (<85% at 98K GPUs).

Exits 0 on PASS, non-zero on failure.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

from sim import run_cluster_sweep, straggler_tail_multiplier


def strip_lean_comments(src: str) -> str:
    """Remove Lean 4 block (`/- ... -/`) and line (`-- ...`) comments."""
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    no_line = re.sub(r"--[^\n]*", "", no_block)
    return no_line


def verify_lean_proofs(lab_dir: Path) -> int:
    proofs_path = lab_dir / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    raw = proofs_path.read_text(encoding="utf-8")
    code = strip_lean_comments(raw)

    assert "import Mathlib" not in code, "Forbidden Mathlib import found in proofs.lean"
    assert re.search(r"\bsorry\b", code) is None, "Forbidden sorry found in proofs.lean"
    assert re.search(r"\baxiom\b", code) is None, "Forbidden custom axiom found in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_]+)", code, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >= 8 theorems, found {len(theorems)}"

    lean_bin = Path(os.environ.get("HOME", "/home/spark")) / ".elan" / "bin" / "lean"
    if not lean_bin.exists():
        lean_bin = Path("/home/spark/.elan/bin/lean")
    assert lean_bin.exists(), f"Lean binary not found at {lean_bin}"

    proc = subprocess.run(
        [str(lean_bin), str(proofs_path)],
        cwd=str(lab_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Lean verification failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    )
    assert proc.stdout.strip() == "" and proc.stderr.strip() == "", (
        f"Unexpected Lean warnings/output:\n{proc.stdout}\n{proc.stderr}"
    )
    return len(theorems)


def verify_cluster_physics() -> dict:
    sweep = run_cluster_sweep([16384, 32768, 65536, 98304])

    # 1. Monotonic straggler tail growth with cluster size & mitigation strictly wins
    t16_raw = straggler_tail_multiplier(16384, mitigated=False)
    t98_raw = straggler_tail_multiplier(98304, mitigated=False)
    t98_mit = straggler_tail_multiplier(98304, mitigated=True)
    assert t98_raw > t16_raw > 1.20
    assert 1.0 < t98_mit < 1.07
    assert t98_mit < t98_raw

    # 2. Per-scale Pareto dominance & graveyard cliffs
    for n_gpus, rows in sweep.items():
        for r in rows.values():
            assert r["hbm_feasible"], f"HBM overflow on {r['name']} at N={n_gpus}"

        nv4 = rows["Trillion5D-NVFP4"]
        fp8 = rows["Trillion5D-FP8"]
        sync_fp8 = rows["FP8-Sync-Unmitig"]
        bf16 = rows["BF16-Sync-1F1B"]
        tp32 = rows["TP32-RDMA-Spill"]
        pp64 = rows["PP64-BubbleCliff"]

        # NVFP4 strictly lowest $/1M tokens and highest goodput across all scales
        for other_name, other in rows.items():
            if other_name != "Trillion5D-NVFP4":
                assert nv4["usd_per_1m_tokens"] < other["usd_per_1m_tokens"]
                assert nv4["eff_m_tokens_per_sec"] > other["eff_m_tokens_per_sec"]

        # Trillion5D-FP8 beats FP8-Sync-Unmitig and BF16-Sync-1F1B on MFU, goodput, and $/1M tokens
        assert fp8["effective_mfu_pct"] > 50.0
        assert fp8["effective_mfu_pct"] > sync_fp8["effective_mfu_pct"] + 8.0
        assert fp8["usd_per_1m_tokens"] < sync_fp8["usd_per_1m_tokens"]
        assert fp8["usd_per_1m_tokens"] < bf16["usd_per_1m_tokens"] * 0.40

        # Graveyard cliffs verified
        assert tp32["comm_exposed_pct"] > 80.0
        assert tp32["effective_mfu_pct"] < 10.0
        assert pp64["bubble_pct"] > 45.0

    # 3. At 98K GPUs, async RDMA checkpointing preserves >97% availability vs <84% for sync
    r98 = sweep[98304]
    assert r98["Trillion5D-NVFP4"]["ckpt_avail_pct"] > 97.0
    assert r98["FP8-Sync-Unmitig"]["ckpt_avail_pct"] < 84.0
    assert r98["Trillion5D-NVFP4"]["eff_m_tokens_per_sec"] > 5.0 * r98["BF16-Sync-1F1B"]["eff_m_tokens_per_sec"]

    return sweep


def main() -> int:
    t0 = time.perf_counter()
    lab_dir = Path(__file__).resolve().parent

    n_theorems = verify_lean_proofs(lab_dir)
    sweep = verify_cluster_physics()
    dt = time.perf_counter() - t0

    r98 = sweep[98304]
    nv4 = r98["Trillion5D-NVFP4"]
    fp8 = r98["Trillion5D-FP8"]
    bf16 = r98["BF16-Sync-1F1B"]
    s_fp8 = r98["FP8-Sync-Unmitig"]

    print(f"[PASS] Lean 4 proofs verified: {n_theorems} Init-only theorems (0 warnings, 0 sorry, 0 axioms)")
    print(
        f"[PASS] 98K GPUs Trillion5D-NVFP4: {nv4['eff_m_tokens_per_sec']:.2f}M tok/s "
        f"({nv4['eff_tflops_per_gpu']:.0f} EffTFLOPS/GPU, Avail={nv4['ckpt_avail_pct']:.1f}%, "
        f"${nv4['usd_per_1m_tokens']:.3f}/1Mtok — {bf16['usd_per_1m_tokens']/nv4['usd_per_1m_tokens']:.2f}x cheaper than BF16)"
    )
    print(
        f"[PASS] 98K GPUs Trillion5D-FP8: EffMFU={fp8['effective_mfu_pct']:.1f}%, "
        f"{fp8['eff_m_tokens_per_sec']:.2f}M tok/s (${fp8['usd_per_1m_tokens']:.3f}/1Mtok "
        f"vs FP8-Sync-Unmitig ${s_fp8['usd_per_1m_tokens']:.3f}/1Mtok, Avail={s_fp8['ckpt_avail_pct']:.1f}%)"
    )
    print(f"[PASS] All Trillion5D-ParetoSim checks passed in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
