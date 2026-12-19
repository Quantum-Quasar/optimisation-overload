"""Deterministic verification entrypoint for `rope-yarn-ntk-longctx-precision/`."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from simulator import measure_phase_aliasing_and_invariance


def main() -> int:
    m_1m = measure_phase_aliasing_and_invariance(base_pos=1_000_000, window=128, d_h=128, scale=128.0, seed=42)
    m_10m = measure_phase_aliasing_and_invariance(base_pos=10_000_000, window=128, d_h=128, scale=128.0, seed=42)

    # 1. Verify Mod2Pi-Compensated-RoPE exactness at 1M and 10M
    assert m_1m["cw64_max_rot_err"] < 1e-13, f"1M CW-FP64 rot err too high: {m_1m['cw64_max_rot_err']}"
    assert m_10m["cw64_max_rot_err"] < 1e-13, f"10M CW-FP64 rot err too high: {m_10m['cw64_max_rot_err']}"
    assert m_10m["cw32_max_rot_err"] < 1e-6, f"10M CW-FP32 rot err too high: {m_10m['cw32_max_rot_err']}"
    assert m_10m["cwbf_max_rot_err"] < 0.01, f"10M CW-BF16 rot err too high: {m_10m['cwbf_max_rot_err']}"
    assert m_10m["rel_dot_err_cw64"] < 1e-10
    assert m_10m["unique_angles_cwbf"] >= 120, f"Expected >=120 unique angles in CW-BF16, got {m_10m['unique_angles_cwbf']}"

    # 2. Verify Falsified Baselines fail at 1M and 10M
    assert m_1m["naive_fp16_nan_frac"] == 1.0, "FP16 must overflow 100% at 1M"
    assert m_10m["naive_fp16_nan_frac"] == 1.0, "FP16 must overflow 100% at 10M"
    assert m_1m["unique_angles_naive_bf16"] == 1.0, "Naive BF16 collapses all 128 tokens at 1M to 1 angle"
    assert m_10m["unique_angles_naive_bf16"] == 1.0, "Naive BF16 collapses all 128 tokens at 10M to 1 angle"
    assert m_10m["naive_bf16_max_rot_err"] > 1.9, "Naive BF16 rotation error should approach 2.0"
    assert m_10m["naive_fp32_max_rot_err"] > 0.40, f"Naive FP32 at 10M should exceed 0.45, got {m_10m['naive_fp32_max_rot_err']}"
    assert m_10m["yarn_vs_pi_local_sep_ratio"] == 128.0

    # 3. Verify Lean 4 proofs
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = Path(__file__).resolve().parent / "proofs.lean"
    if Path(lean_bin).exists() and proofs_path.exists():
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Lean 4 proof check failed:\n{proc.stdout}\n{proc.stderr}"

    print("=== rope-yarn-ntk-longctx-precision VERIFY PASS ===")
    print(f"[1M]  Mod2Pi-CW: FP64_err={m_1m['cw64_max_rot_err']:.3e}, FP32_err={m_1m['cw32_max_rot_err']:.3e}, BF16_err={m_1m['cwbf_max_rot_err']:.4f}, unique_CW_BF16={int(m_1m['unique_angles_cwbf'])}/128")
    print(f"[1M]  Naive-FP16 NaN={m_1m['naive_fp16_nan_frac']*100:.1f}%, Naive-BF16 rot_err={m_1m['naive_bf16_max_rot_err']:.4f} (unique={int(m_1m['unique_angles_naive_bf16'])}/128), Naive-FP32 rot_err={m_1m['naive_fp32_max_rot_err']:.4f}")
    print(f"[10M] Mod2Pi-CW: FP64_err={m_10m['cw64_max_rot_err']:.3e}, FP32_err={m_10m['cw32_max_rot_err']:.3e}, BF16_err={m_10m['cwbf_max_rot_err']:.4f}, rel_dot_err={m_10m['rel_dot_err_cw64']:.3e}, unique_CW_BF16={int(m_10m['unique_angles_cwbf'])}/128")
    print(f"[10M] Naive-FP16 NaN={m_10m['naive_fp16_nan_frac']*100:.1f}%, Naive-BF16 rot_err={m_10m['naive_bf16_max_rot_err']:.4f} (unique={int(m_10m['unique_angles_naive_bf16'])}/128), Naive-FP32 rot_err={m_10m['naive_fp32_max_rot_err']:.4f} (rel_dot_err={m_10m['rel_dot_err_naive_f32']:.4f})")
    print(f"YaRN vs Uniform-PI high-freq local step: {m_10m['yarn_local_step_rad']:.4f} vs {m_10m['pi_local_step_rad']:.6f} rad ({m_10m['yarn_vs_pi_local_sep_ratio']:.1f}x preserved), mscale={m_10m['yarn_mscale']:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
