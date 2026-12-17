"""Pathway B: Lookup-Free Bitshift Trellis-Coded Quantization (QTIP-style).

Evaluates exact Viterbi encoding + lookup-free bitshift decoding across:
  - State bits L in {4, 6, 8}
  - Bit rates K in {2, 3, 4}
  - Decoders: 3INST (Irwin-Hall n=4), CUBIC (Irwin-Hall + cubic tail), LUT_GAUSS (Phi^-1 bound)
Measures K_eff, MSE, gap to Shannon, offline Viterbi encoding cost, and decode instructions/weight.
"""
from __future__ import annotations

import subprocess
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from scipy import optimize

from pathway_a_rate_distortion import effective_bits, shannon_distortion
from tcq_bindings import (
    MODE_3INST,
    MODE_CUBIC,
    MODE_LUT_GAUSS,
    MODE_NAMES,
    decode_lookup_free,
    viterbi_encode,
)


def tune_tcq_scale(
    w_cal: np.ndarray,
    L: int,
    K: int,
    mode: int,
    seed: int = 12345,
) -> float:
    """Optimize codebook scale factor on a small calibration slice to minimize MSE."""
    def obj(s: float) -> float:
        _, _, rec = viterbi_encode(w_cal, L=L, K=K, mode=mode, seed=seed, scale=s)
        return float(np.mean((w_cal - rec) ** 2))

    res = optimize.minimize_scalar(obj, bounds=(0.75, 1.15), method="bounded", options={"xatol": 5e-3})
    return float(res.x)


def run_decode_microbenchmark() -> Dict[str, float]:
    bench_bin = Path(__file__).resolve().parent / "bench_decode"
    out = subprocess.check_output([str(bench_bin)], text=True)
    metrics: Dict[str, float] = {}
    for line in out.strip().splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            metrics[k.strip()] = float(v.strip())
    return metrics


def run_pathway_b(
    B: int = 256,
    T: int = 256,
    seed: int = 42,
    codebook_seed: int = 12345,
) -> Dict:
    rng = np.random.default_rng(seed)
    # 256 blocks x 256 weights = 65,536 i.i.d. N(0,1) weights
    w = rng.standard_normal((B, T)).astype(np.float32)
    w_cal = w[:16]  # 4,096 weights for scale tuning

    rows: List[Dict] = []

    for K in [2, 3, 4]:
        for L in [4, 6, 8]:
            for mode in [MODE_3INST, MODE_CUBIC, MODE_LUT_GAUSS]:
                # Tune scale on calibration subset
                opt_scale = tune_tcq_scale(w_cal, L=L, K=K, mode=mode, seed=codebook_seed)

                # Timed full Viterbi encoding
                t0 = time.perf_counter()
                init_states, symbols, recon = viterbi_encode(
                    w, L=L, K=K, mode=mode, seed=codebook_seed, scale=opt_scale
                )
                t1 = time.perf_counter()
                encode_sec = t1 - t0

                # Verify exact lookup-free decode roundtrip
                t2 = time.perf_counter()
                recon_dec = decode_lookup_free(
                    init_states, symbols, L=L, K=K, mode=mode, seed=codebook_seed, scale=opt_scale
                )
                t3 = time.perf_counter()
                decode_sec = t3 - t2
                max_roundtrip_err = float(np.max(np.abs(recon - recon_dec)))
                assert max_roundtrip_err < 1e-6, f"Roundtrip mismatch: {max_roundtrip_err}"

                mse = float(np.mean((w.astype(np.float64) - recon.astype(np.float64)) ** 2))
                k_eff = effective_bits(mse)
                bpw_with_state = K + L / float(T)
                total_w = B * T
                enc_mweights_s = (total_w / 1e6) / encode_sec
                # Projected offline encoding time for a single 4096x4096 layer (16.777M weights) on 1 CPU core
                layer_4096_sec = (4096 * 4096 / 1e6) / enc_mweights_s

                rows.append({
                    "K": K,
                    "L": L,
                    "mode": mode,
                    "mode_name": MODE_NAMES[mode],
                    "bpw_nominal": float(K),
                    "bpw_effective_stream": round(bpw_with_state, 4),
                    "opt_scale": round(opt_scale, 4),
                    "mse": mse,
                    "k_eff": k_eff,
                    "gap_bits_nominal": K - k_eff,
                    "gap_bits_stream": bpw_with_state - k_eff,
                    "mse_ratio_vs_shannon": mse / shannon_distortion(K),
                    "viterbi_ops_per_weight": 1 << (L + K),
                    "encode_mweights_per_s": round(enc_mweights_s, 3),
                    "encode_4096x4096_1core_s": round(layer_4096_sec, 2),
                    "decode_mweights_per_s_py": round((total_w / 1e6) / decode_sec, 1),
                    "roundtrip_max_err": max_roundtrip_err,
                })

    decode_bench = run_decode_microbenchmark()
    return {
        "B": B,
        "T": T,
        "n_weights": B * T,
        "decode_microbenchmark": decode_bench,
        "instruction_counts": {
            "3INST_gpu_sass": 4,       # IMAD, DP4A, I2F, FMUL (+1 BFE if counting bitfield extract = 5)
            "3INST_x86_scalar": 14,    # Measured from objdump -d on kernel_decode_3inst_single (0 memory loads)
            "CUBIC_gpu_sass": 7,       # IMAD, LOP3/SHF, IMAD, DP4A, I2F, FMUL, FFMA (+1 BFE = 8)
            "LUT_GAUSS_memory_loads": 1,  # Requires L1/SMEM table lookup of 2^(L+K) floats
        },
        "results": rows,
    }


if __name__ == "__main__":
    out = run_pathway_b()
    print(
        f"{'K':>2} | {'L':>2} | {'Mode':<10} | {'BPW':>5} | {'MSE':>9} | {'K_eff':>6} | "
        f"{'Gap':>5} | {'MSE/Sh':>6} | {'Enc(MW/s)':>9} | {'4096^2(s)':>9}"
    )
    print("-" * 92)
    short_mode = {MODE_3INST: "3INST", MODE_CUBIC: "CUBIC", MODE_LUT_GAUSS: "LUT_GAUSS"}
    for r in out["results"]:
        print(
            f"{r['K']:>2} | {r['L']:>2} | {short_mode[r['mode']]:<10} | {r['bpw_effective_stream']:>5.3f} | "
            f"{r['mse']:>9.6f} | {r['k_eff']:>6.3f} | {r['gap_bits_nominal']:>5.3f} | "
            f"{r['mse_ratio_vs_shannon']:>6.2f}x | {r['encode_mweights_per_s']:>9.3f} | "
            f"{r['encode_4096x4096_1core_s']:>9.2f}"
        )
    print("\nDecode microbenchmark (C++ packed 2-bit stream, 1 core):", out["decode_microbenchmark"])
