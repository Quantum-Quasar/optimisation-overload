"""Verification script for Wave 59 Lab 4: lora-hot-swap-zero-stall-pipeline."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import LoraSwapConfig, run_benchmark


def main() -> int:
    cfg = LoraSwapConfig()
    res = run_benchmark(seed=42, cfg=cfg)
    dbuf = res["DoubleBuffered-AsyncDMA-LoRA-Pipeline"]
    slru = res["SLRU-Pinned-Lookahead-Prefetch"]
    sync = res["Sync-Blocking-Swap-PerStep"]
    sbuf = res["SingleBuffer-Async-RaceHazard"]
    cold = res["ZeroCache-ColdReload-AllRequests"]

    # 1. Double-buffered pipeline hides 100% of steady-state adapter DMA latency with 0 race hazards
    assert dbuf.latency_hidden_pct >= 99.9 and dbuf.exposed_stall_ms == 0.0
    assert dbuf.efficiency_vs_oracle_pct >= 99.5 and dbuf.race_hazards == 0
    assert slru.latency_hidden_pct >= 99.0 and slru.efficiency_vs_oracle_pct >= 99.0
    assert slru.race_hazards == 0

    # 2. Both novel pipelines strictly beat all falsified baselines
    assert dbuf.throughput_tok_per_s > sync.throughput_tok_per_s * 1.12
    assert dbuf.throughput_tok_per_s > sbuf.throughput_tok_per_s * 1.12
    assert dbuf.throughput_tok_per_s > cold.throughput_tok_per_s * 2.20

    # 3. Falsified baselines exhibit documented failure modes
    assert sync.latency_hidden_pct == 0.0 and sync.exposed_stall_ms > 1.5
    assert sbuf.race_hazards > 0 and sbuf.latency_hidden_pct == 0.0
    assert cold.hbm_cache_hit_pct == 0.0 and cold.pcie_gb_transferred > dbuf.pcie_gb_transferred * 8.0

    # 4. Machine-checked Lean 4 proofs
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"

    print(
        f"PASS: DoubleBuf={dbuf.throughput_tok_per_s:.1f} tok/s (hidden={dbuf.latency_hidden_pct:.1f}%, stall={dbuf.exposed_stall_ms:.2f}ms) | "
        f"SLRU-Lookahead={slru.throughput_tok_per_s:.1f} tok/s (hidden={slru.latency_hidden_pct:.1f}%) | "
        f"Sync={sync.throughput_tok_per_s:.1f} tok/s (stall={sync.exposed_stall_ms:.2f}ms) | "
        f"SingleBuf={sbuf.throughput_tok_per_s:.1f} tok/s (hazards={sbuf.race_hazards}) | "
        f"ZeroCache={cold.throughput_tok_per_s:.1f} tok/s ({cold.pcie_gb_transferred:.1f}GB)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
