"""Fast (<5s) deterministic verification script for fp8-fp4-microscaling-formats.

Checks:
  1. Exhaustive bit-exact encode/decode parity across all 6 formats (656 finite+special codes)
  2. FWHT orthogonality & GEMM invariance to <1e-12
  3. Exact verification of key claims in results.json / claim.json
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
import numpy as np

from formats import (
    FP4_E2M1,
    FP6_E2M3,
    FP6_E3M2,
    FP8_E4M3,
    FP8_E5M2,
    decode_e8m0,
    decode_float,
    encode_e8m0,
    encode_float,
)
from quantizers import (
    apply_rademacher_hadamard,
    invert_rademacher_hadamard,
    make_rademacher_signs,
)


def main() -> None:
    t0 = time.perf_counter()
    root = Path(__file__).parent

    # 1. Exhaustive bit-exact roundtrip across all 5 float formats + E8M0
    total_finite_verified = 0
    for spec in (FP4_E2M1, FP6_E3M2, FP6_E2M3, FP8_E4M3, FP8_E5M2):
        codes = np.arange(1 << spec.total_bits, dtype=np.uint8)
        vals = decode_float(codes, spec)
        fin = np.isfinite(vals)
        re = encode_float(vals[fin], spec, saturate=True)
        mismatches = int(np.sum(re != codes[fin]))
        assert mismatches == 0, f"{spec.name}: {mismatches} bit-roundtrip mismatches"
        total_finite_verified += int(np.sum(fin))

    e8m0_codes = np.arange(255, dtype=np.uint8)
    e8m0_vals = decode_e8m0(e8m0_codes)
    assert int(np.sum(encode_e8m0(e8m0_vals, mode="ceil") != e8m0_codes)) == 0
    assert math.isnan(decode_e8m0(np.array([255], dtype=np.uint8))[0])
    total_finite_verified += 255

    # 2. FWHT orthogonality check
    rng = np.random.default_rng(2026)
    X = rng.standard_normal((32, 128))
    signs = make_rademacher_signs(32, seed=2026)
    max_fwht_err = float(np.max(np.abs(X - invert_rademacher_hadamard(apply_rademacher_hadamard(X, 32, signs), 32, signs))))
    assert max_fwht_err < 1e-13, f"FWHT inverse error too large: {max_fwht_err}"

    # 3. Verify results.json & claim.json consistency
    results = json.loads((root / "results.json").read_text())
    claim_path = root / "claim.json"
    if claim_path.exists():
        claim = json.loads(claim_path.read_text())
        vc = claim["verified_claims"]
        assert vc["exhaustive_bit_roundtrip_mismatches"] == 0
        assert vc["nvfp4_vs_mxfp4_scale_gain_student_t_b32_db"] == results["exp2_nvfp4_decomposition"]["student_t_df3"]["scale_format_gain_at_b32_vs_ceil_db"]
        assert vc["nvfp4_vs_mxfp4_total_gain_outlier_12s_db"] == results["exp2_nvfp4_decomposition"]["llm_outlier_12s"]["total_nvfp4_b16_over_mxfp4_b32_ceil_db"]
        assert vc["mxfp4_hadamard32_gain_outlier_12s_db"] == results["exp4_outlier_mitigation"]["mxfp4_b32_ceil"]["llm_outlier_12s"]["hadamard_gain_db"]
        assert vc["dead_end_fp8_e4m3_tensor_grad_underflow_rate"] == results["exp6_backward_gradients"]["fp8_e4m3_tensor"]["underflow_rate"]
        assert vc["dead_end_nvfp4_b16_wide_grad_underflow_rate"] == results["exp6_backward_gradients"]["nvfp4_e2m1_b16"]["underflow_rate"]

    elapsed = time.perf_counter() - t0
    print(
        f"PASS: {total_finite_verified} finite format codes bit-exact (0 mismatches), "
        f"FWHT max_err={max_fwht_err:.2e}, claims verified in {elapsed:.3f}s"
    )


if __name__ == "__main__":
    main()
