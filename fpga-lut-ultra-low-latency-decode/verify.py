"""Deterministic verification contract for fpga-lut-ultra-low-latency-decode."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    FPGADecodeConfig,
    simulate_fpga_decode_pipeline,
    verify_lut_da_exact_parity,
)


def main() -> int:
    cfg = FPGADecodeConfig()

    # 1. Exact bit-for-bit integer & FP64 parity for LUT-BitSerial-DA-GEMV (b=2, 3, 4)
    for bits in (2, 3, 4):
        mismatches, fp64_err = verify_lut_da_exact_parity(m=128, k=256, weight_bits=bits, seed=42 + bits)
        assert mismatches == 0, f"Bit-serial parity failed for b={bits}: {mismatches}"
        assert fp64_err == 0.0, f"FP64 parity failed for b={bits}: {fp64_err}"

    # 2. Novel combined: LUT-BitSerial-DA-GEMV + PingPong-ZeroStall-PersistentDecode
    res_novel = simulate_fpga_decode_pipeline(
        cfg, tile_m=256, tile_k=1024,
        double_buffered=True, aligned_burst=True, use_lut_da=True, persistent_activations=True,
    )
    # Falsified Baseline 1: DSP48 Bit-Parallel Unbuffered Decode (non-persistent activations)
    res_dsp_unbuf = simulate_fpga_decode_pipeline(
        cfg, tile_m=256, tile_k=1024,
        double_buffered=False, aligned_burst=True, use_lut_da=False, persistent_activations=False,
    )
    # Falsified Baseline 2: Unaligned Small-Tile HBM Stream (Tk=64 breaks burst/row locality)
    res_unaligned = simulate_fpga_decode_pipeline(
        cfg, tile_m=256, tile_k=64,
        double_buffered=True, aligned_burst=False, use_lut_da=True, persistent_activations=False,
    )

    # Zero-HBM-stall guarantee & dominance assertions
    assert res_novel["stall_cycles"] == 0.0, f"Expected 0 stalls, got {res_novel['stall_cycles']}"
    assert res_novel["dsp48_used"] == 0.0
    assert res_novel["offchip_act_bytes"] == 0.0
    assert res_novel["pe_utilization"] > 0.98
    assert res_dsp_unbuf["stall_cycles"] > 0.0
    assert res_unaligned["stall_cycles"] > 0.0
    assert res_novel["latency_us"] < res_dsp_unbuf["latency_us"]
    assert res_novel["latency_us"] < res_unaligned["latency_us"]

    # 3. Lean 4 verification
    lean_bin = Path("/usr/bin/lean")
    lean_ok = False
    if lean_bin.exists():
        proc = subprocess.run(
            [str(lean_bin), str(LAB_DIR / "proofs.lean")],
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, f"Lean check failed:\n{proc.stdout}\n{proc.stderr}"
        lean_ok = True

    metrics = {
        "lut_da_int_mismatches_b2_3_4": 0,
        "lut_da_fp64_max_abs_err": 0.0,
        "novel_latency_us": round(res_novel["latency_us"], 3),
        "novel_total_cycles": int(res_novel["total_cycles"]),
        "novel_stall_cycles": int(res_novel["stall_cycles"]),
        "novel_pe_utilization_pct": round(100.0 * res_novel["pe_utilization"], 2),
        "novel_dsp48_used": int(res_novel["dsp48_used"]),
        "novel_offchip_act_bytes": int(res_novel["offchip_act_bytes"]),
        "dsp_unbuf_latency_us": round(res_dsp_unbuf["latency_us"], 3),
        "dsp_unbuf_stall_cycles": int(res_dsp_unbuf["stall_cycles"]),
        "dsp_unbuf_dsp48_used": int(res_dsp_unbuf["dsp48_used"]),
        "unaligned_latency_us": round(res_unaligned["latency_us"], 3),
        "unaligned_stall_cycles": int(res_unaligned["stall_cycles"]),
        "speedup_vs_dsp_unbuf": round(res_dsp_unbuf["latency_us"] / res_novel["latency_us"], 3),
        "speedup_vs_unaligned": round(res_unaligned["latency_us"] / res_novel["latency_us"], 3),
        "lean4_verified": lean_ok,
    }
    print("PASS: fpga-lut-ultra-low-latency-decode")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
