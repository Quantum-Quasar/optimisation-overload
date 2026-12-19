"""Verification script for Wave 59 Lab 5: speculative-kv-tree-pruning-budget."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import TreeBudgetConfig, allocate_lagrange_tree_widths, build_sessions, run_benchmark


def main() -> int:
    cfg = TreeBudgetConfig()
    res = run_benchmark(seed=42, cfg=cfg)
    lag = res["Lagrange-Budget-TreePruner"]
    hys = res["PressureAware-Hysteresis-WidthCap"]
    stat = res["Static-FullTree-NoBudgetGuard"]
    cut = res["Hard-Cutoff-SpecDisable-75pct"]
    ar = res["NoSpec-AR-Baseline"]

    # 1. Budget invariant unit check
    sessions = build_sessions(cfg, seed=42)
    for free in (48, 200, 1000, 2000):
        ws = allocate_lagrange_tree_widths(sessions, free, cfg.max_tree_width)
        assert sum(ws) <= free
        assert all(1 <= w <= cfg.max_tree_width for w in ws)

    # 2. Novel algorithms guarantee 0 KV OOM and 0 preemptions while maximizing goodput
    assert lag.oom_events == 0 and lag.preemptions_total == 0
    assert hys.oom_events == 0 and hys.preemptions_total == 0
    assert lag.goodput_tok_per_s > ar.goodput_tok_per_s * 1.75
    assert hys.goodput_tok_per_s > ar.goodput_tok_per_s * 1.60
    assert lag.goodput_tok_per_s > stat.goodput_tok_per_s * 1.35
    assert hys.goodput_tok_per_s > stat.goodput_tok_per_s * 1.25

    # 3. Falsified baselines exhibit documented failure modes
    assert stat.oom_events >= 100 and stat.p99_step_ms > lag.p99_step_ms * 3.0
    assert cut.goodput_tok_per_s <= ar.goodput_tok_per_s * 1.01

    # 4. Machine-checked Lean 4 proofs
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"

    print(
        f"PASS: Lagrange={lag.goodput_tok_per_s:.1f} tok/s ({lag.speedup_vs_ar_x:.2f}x AR, OOM={lag.oom_events}, p99={lag.p99_step_ms:.1f}ms) | "
        f"Hysteresis={hys.goodput_tok_per_s:.1f} tok/s ({hys.speedup_vs_ar_x:.2f}x AR, OOM={hys.oom_events}) | "
        f"StaticFull={stat.goodput_tok_per_s:.1f} tok/s (OOM={stat.oom_events}, p99={stat.p99_step_ms:.1f}ms) | "
        f"HardCutoff={cut.goodput_tok_per_s:.1f} tok/s | AR={ar.goodput_tok_per_s:.1f} tok/s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
