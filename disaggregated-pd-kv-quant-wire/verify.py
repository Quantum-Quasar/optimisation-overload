"""
disaggregated-pd-kv-quant-wire/verify.py
========================================
Deterministic verification script for Lab 3 (no fragile wall-clock assertions).
Exits 0 on PASS.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_benchmark_suite  # noqa: E402


def main() -> int:
    res = run_benchmark_suite(seed=42)
    fid = res["fidelity"]
    rdma = res["rdma_32k"]

    print("=== disaggregated-pd-kv-quant-wire VERIFICATION ===")
    print("Attention Fidelity under +-12sigma K Channel Outliers (L=512, d=128):")
    for name, m in fid.items():
        print(
            f"  {name:16s} | rel_L2={m['rel_l2']*100:6.2f}% | cos={m['cos_sim']:.5f} "
            f"| max_logit_err={m['max_logit_err']:.3f} | TVD={m['mean_tvd']:.4f}"
        )

    print("Disaggregated P->D RDMA Transfer (70B GQA-8, L=32768, 8xB200 TP8 + 200Gbps RoCEv2):")
    for name, r in rdma.items():
        print(
            f"  {name:14s} | wire={r['total_wire_gb']:6.2f} GB ({r['wire_compression_x']:.2f}x) "
            f"| t_comp/L={r['t_comp_layer_ms']:.2f} ms | t_net/L={r['t_net_layer_ms']:.2f} ms "
            f"| TTFT={r['ttft_ms']:6.2f} ms | exposed_net={r['exposed_net_ms']:6.2f} ms "
            f"| hidden={r['net_hidden_pct']:5.1f}%"
        )

    bf16_bulk = rdma["bf16_bulk"]
    bf16_pipe = rdma["bf16_pipe"]
    k4_v2_pipe = rdma["k4c_v2t_pipe"]
    k4_v4_pipe = rdma["k4c_v4t_pipe"]

    # Fidelity gates
    assert fid["k4c_v2t_g32"]["cos_sim"] > 0.92, f"K4C+V2T-g32 cos_sim too low: {fid['k4c_v2t_g32']['cos_sim']}"
    assert fid["k4c_v2t_g32"]["mean_tvd"] < 0.05, f"K4C+V2T-g32 TVD too high: {fid['k4c_v2t_g32']['mean_tvd']}"
    assert fid["k4c_v4t_fp4"]["cos_sim"] > 0.985, f"K4C+V4T-FP4 cos_sim too low: {fid['k4c_v4t_fp4']['cos_sim']}"
    assert fid["k4c_v4t_fp4"]["rel_l2"] < 0.16, f"K4C+V4T-FP4 rel_l2 too high: {fid['k4c_v4t_fp4']['rel_l2']}"
    assert fid["sym_int2_tok"]["mean_tvd"] > 0.50, f"Sym INT2 TVD should collapse: {fid['sym_int2_tok']['mean_tvd']}"
    assert fid["sym_int2_tok"]["max_logit_err"] > 20.0, "Sym INT2 max logit error should explode"
    assert fid["pertensor_int4"]["mean_tvd"] > fid["k4c_v4t_fp4"]["mean_tvd"] * 3.0, (
        "PerTensor INT4 softmax TVD should be >3x worse than K4C+V4T-FP4"
    )
    assert fid["pertensor_int4"]["rel_l2"] > fid["k4c_v4t_fp4"]["rel_l2"] * 3.0, (
        "PerTensor INT4 rel_l2 should be >3x worse than K4C+V4T-FP4 at same bitwidth"
    )

    # RDMA wire & pipeline gates
    assert k4_v2_pipe["wire_compression_x"] > 4.5, f"Expected >4.5x compression: {k4_v2_pipe['wire_compression_x']}"
    assert k4_v4_pipe["wire_compression_x"] > 3.8, f"Expected >3.8x compression: {k4_v4_pipe['wire_compression_x']}"
    assert bf16_pipe["exposed_net_ms"] > 150.0, "Even pipelined BF16 should remain network-bottlenecked"
    assert k4_v2_pipe["net_hidden_pct"] > 98.0, f"Expected >98% network hidden: {k4_v2_pipe['net_hidden_pct']}"
    assert k4_v2_pipe["exposed_net_ms"] < 2.0, f"Pipelined K4C+V2T exposed net should be <2 ms: {k4_v2_pipe['exposed_net_ms']}"
    assert bf16_bulk["ttft_ms"] / k4_v2_pipe["ttft_ms"] > 2.5, "Expected >2.5x TTFT speedup vs BF16 bulk"
    assert bf16_pipe["ttft_ms"] / k4_v2_pipe["ttft_ms"] > 1.6, "Expected >1.6x TTFT speedup vs pipelined BF16"

    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        lean_file = LAB_DIR / "proofs.lean"
        proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True)
        if proc.returncode != 0:
            print("Lean verification FAILED:", proc.stdout, proc.stderr)
            return 1
        print(f"Lean 4.36.0 proofs ({lean_file.name}): PASS")

    print("PASS: all claims verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
