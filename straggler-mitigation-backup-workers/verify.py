"""Deterministic verification entrypoint for `straggler-mitigation-backup-workers/`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from simulator import run_benchmark_suite


def main() -> int:
    res = run_benchmark_suite(seed=42)
    f1 = res["f1_strict_sync"]
    c1 = res["c1_adaptive_backup"]
    c2 = res["c2_taildrop"]
    conv = res["convergence"]

    # 1. Exact K-of-N unbiasedness (< 1e-13)
    assert conv["exact_k_of_n_bias_l2"] < 1e-13, f"Bias check failed: {conv['exact_k_of_n_bias_l2']}"

    # 2. Convergence parity vs F2 stale divergence
    assert conv["final_loss_backup"] < 1e-2
    assert conv["final_loss_sync"] < 1e-2
    assert conv["final_loss_stale_f2"] > 1e10  # F2 diverges catastrophically

    # 3. Massive p99.9 latency reduction & effective throughput gains on 64K GPUs
    tput_gain_c1 = c1["effective_throughput_ratio"] / f1["effective_throughput_ratio"]
    tput_gain_c2 = c2["effective_throughput_ratio"] / f1["effective_throughput_ratio"]
    p999_cut_c1 = f1["p999_step_ms"] / c1["p999_step_ms"]
    p999_cut_c2 = f1["p999_step_ms"] / c2["p999_step_ms"]

    assert tput_gain_c1 > 11.0, f"Expected >11x throughput gain for C1, got {tput_gain_c1:.2f}x"
    assert tput_gain_c2 > 10.5, f"Expected >10.5x throughput gain for C2, got {tput_gain_c2:.2f}x"
    assert p999_cut_c1 > 12.0
    assert p999_cut_c2 > 11.5
    assert c2["mean_kept_fraction"] > 0.995

    # 4. Lean 4 verification
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    if Path(lean_bin).exists():
        proc = subprocess.run(
            [lean_bin, str(ROOT / "proofs.lean")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}"

    print("PASS: straggler-mitigation-backup-workers")
    print(f"  C1 Adaptive-K-of-N (1.5%): p99.9={c1['p999_step_ms']:.2f} ms ({p999_cut_c1:.2f}x cut), eff_tput={c1['effective_throughput_ratio']:.4f} ({tput_gain_c1:.2f}x vs F1)")
    print(f"  C2 TailDrop (12% margin):  p99.9={c2['p999_step_ms']:.2f} ms ({p999_cut_c2:.2f}x cut), kept={c2['mean_kept_fraction']*100:.2f}%, eff_tput={c2['effective_throughput_ratio']:.4f} ({tput_gain_c2:.2f}x vs F1)")
    print(f"  F1 Strict-Sync-64K:        p99.9={f1['p999_step_ms']:.2f} ms, eff_tput={f1['effective_throughput_ratio']:.4f}")
    print(f"  F2 Unbounded-Async-Stale:  final_loss={conv['final_loss_stale_f2']:.3e} (vs {conv['final_loss_backup']:.3e} backup)")
    print(f"  Exact K-of-N Bias L2:      {conv['exact_k_of_n_bias_l2']:.3e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
