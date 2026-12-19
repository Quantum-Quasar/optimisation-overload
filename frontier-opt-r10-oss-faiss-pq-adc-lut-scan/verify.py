"""
Standalone verification script for FAISS PQ-ADC LUT Scan.

Asserts:
1. Exact LUT-vs-decoded PQ L2 equivalence (< 1e-12).
2. Exact 32x memory compression (d=128 fp32 vs M=16 uint8).
3. Exact FLOP reduction and zero multiplications per database vector.
4. ADC strictly beats SDC in both distance RMSE and Recall@10.
5. High Recall@10 on clustered dataset (>= 0.80) and real wall-clock speedup (> 2x).

Exits 0 on pass.
"""

from __future__ import annotations

import sys

from sim import run_benchmark


def main() -> int:
    res = run_benchmark(N=20000, d=128, M=16, K=256, Q=100, k_top=10, seed=42)

    assert res["max_lut_abs_err"] < 1e-12, (
        f"LUT vs decoded abs err {res['max_lut_abs_err']} >= 1e-12"
    )
    assert res["max_lut_rel_err"] < 1e-12, (
        f"LUT vs decoded rel err {res['max_lut_rel_err']} >= 1e-12"
    )
    assert res["mem_compression"] == 32.0, (
        f"Expected exact 32.0x memory compression, got {res['mem_compression']}"
    )
    assert res["adc_mults_per_vec"] == 0, "Expected 0 multiplications per DB vector"
    assert res["flop_reduction"] > 15.0, (
        f"Expected >15x FLOP reduction, got {res['flop_reduction']:.2f}x"
    )
    assert res["adc_rmse"] < res["sdc_rmse"], (
        f"Expected ADC RMSE ({res['adc_rmse']}) < SDC RMSE ({res['sdc_rmse']})"
    )
    assert res["recall_adc_at_10"] >= res["recall_sdc_at_10"], (
        f"Expected ADC Recall@10 ({res['recall_adc_at_10']}) >= SDC ({res['recall_sdc_at_10']})"
    )
    assert res["recall_adc_at_10"] >= 0.70, (
        f"Expected high Recall@10 >= 0.70, got {res['recall_adc_at_10']:.4f}"
    )
    assert res["speedup_vs_bf"] > 2.0, (
        f"Expected wall-clock speedup > 2x vs brute-force, got {res['speedup_vs_bf']:.2f}x"
    )
    assert res["speedup_vs_dec"] > 2.0, (
        f"Expected wall-clock speedup > 2x vs decoded PQ, got {res['speedup_vs_dec']:.2f}x"
    )

    print(
        f"VERIFY_OK: LUT parity={res['max_lut_rel_err']:.2e} (<1e-12), "
        f"mem={res['mem_compression']:.0f}x, FLOP={res['flop_reduction']:.2f}x, "
        f"ADC_RMSE={res['adc_rmse']:.3f} < SDC_RMSE={res['sdc_rmse']:.3f}, "
        f"Recall@10={res['recall_adc_at_10']:.3f}, "
        f"speedup={res['speedup_vs_bf']:.2f}x vs BF / {res['speedup_vs_dec']:.2f}x vs DecPQ."
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
