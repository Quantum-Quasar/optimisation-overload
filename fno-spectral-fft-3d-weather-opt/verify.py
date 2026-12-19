"""Deterministic verification entrypoint for `fno-spectral-fft-3d-weather-opt/`.
Exits 0 on PASS, non-zero on FAIL. No fragile wall-clock assertions.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_experiments  # noqa: E402


def main() -> int:
    res = run_all_experiments(seed=42)

    # 1. Exact FP64 parity for Pruned-Pencil-FNO-AllToAll & Tucker-FNO
    assert res["pruned_max_err"] < 1e-13, f"Pruned pencil parity failed: {res['pruned_max_err']}"
    assert res["tucker_max_err"] < 1e-13, f"Tucker parity failed: {res['tucker_max_err']}"
    assert res["tucker_param_ratio"] >= 60.0, f"Unexpected Tucker compression: {res['tucker_param_ratio']}"

    # 2. Falsified baselines verified
    assert res["local_conv_err"] > 0.45, f"Expected severe local conv PDE error, got {res['local_conv_err']}"
    assert res["agg_drop_err"] > 0.50, f"Expected severe K=2 turbulence error, got {res['agg_drop_err']}"

    # 3. Distributed 256-GPU cluster roofline checks (deterministic analytical)
    cl = res["cluster"]
    slab = cl["Slab-1D-Decomp-FullGrid"]
    pruned = cl["Pruned-Pencil-FNO-AllToAll"]
    tucker = cl["Overlap-Factorized-Tucker-FNO"]

    assert slab.active_gpus == 64 and pruned.active_gpus == 256
    sp_pruned = slab.total_ms / pruned.total_ms
    sp_tucker = slab.total_ms / tucker.total_ms
    comm_ratio = slab.comm_bytes_per_gpu / pruned.comm_bytes_per_gpu
    assert sp_pruned >= 7.5, f"Expected >=7.5x pruned pencil speedup, got {sp_pruned}"
    assert sp_tucker >= 8.5, f"Expected >=8.5x overlap-Tucker speedup, got {sp_tucker}"
    assert comm_ratio >= 7.0, f"Expected >=7x per-GPU comm reduction, got {comm_ratio}"

    # 4. Lean 4 proof check
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run([lean_bin, str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean proof check failed:\n{proc.stderr}\n{proc.stdout}"

    print(
        f"PASS: fno-spectral-fft-3d-weather-opt | "
        f"Pruned_err={res['pruned_max_err']:.2e} Tucker_err={res['tucker_max_err']:.2e} ({res['tucker_param_ratio']:.1f}x params) | "
        f"256-GPU speedup: Pruned={sp_pruned:.1f}x OverlapTucker={sp_tucker:.1f}x (comm {comm_ratio:.1f}x less) | "
        f"Graveyard: local_conv={res['local_conv_err']:.3f} K2_drop={res['agg_drop_err']:.3f}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
