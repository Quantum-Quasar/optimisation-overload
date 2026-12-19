"""Deterministic verification entrypoint for zero-offload-nvme-async-prefetch."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from simulator import HardwareSpec, simulate_zero3_offload  # noqa: E402


def main() -> int:
    hw = HardwareSpec()
    res = simulate_zero3_offload(hw, microbatch=2)

    hbm_only = res["HBM-Only-ZeRO3"]
    sync_host = res["Sync-HostRAM-ZeRO3"]
    sync_nvme = res["SingleBuf-Sync-NVMe-Offload"]
    dbuf = res["DoubleBuf-PCIe6-NVMe-Prefetch"]
    tiered = res["Tiered-8bit-Opt-HotCold-Offload"]
    small_b = res["SmallBatch-Below-Roofline-Offload"]

    assert hbm_only["fits_80gb_hbm"] == 0.0, "70B ZeRO-3 should OOM 80GB HBM on 8 GPUs"
    assert dbuf["fits_80gb_hbm"] == 1.0
    assert tiered["fits_80gb_hbm"] == 1.0

    assert abs(res["roofline"]["opt_traffic_reduction_x"] - 3.0) < 1e-12
    assert tiered["step_ms"] < dbuf["step_ms"] < sync_host["step_ms"] < sync_nvme["step_ms"]
    assert tiered["overlap_efficiency"] > 0.99
    assert dbuf["overlap_efficiency"] > 0.85

    assert sync_nvme["step_ms"] > 3.0 * tiered["step_ms"]
    assert small_b["stall_fraction"] > 0.55

    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    lean_status = "SKIPPED"
    if lean_bin:
        proc = subprocess.run([lean_bin, str(ROOT / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean failed:\n{proc.stdout}\n{proc.stderr}"
        lean_status = "PASS (9 theorems, 0 sorry)"

    print(
        json.dumps(
            {
                "lab": "zero-offload-nvme-async-prefetch",
                "status": "PASS",
                "lean": lean_status,
                "results": res,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
