"""Benchmark suite runner for vector-quant-codebook-decode."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from hardware_model import (
    ALL_TARGETS,
    AVX512_CPU,
    B200_SXM,
    H100_SXM5,
    HardwareTarget,
    KernelLatency,
    codebook_table_bytes,
    evaluate_decode_kernel,
    find_batch_crossover,
    fits_sram_residency,
)
from quantizers import (
    AccuracyMetrics,
    evaluate_quantizer_accuracy,
    generate_outlier_weight_matrix,
)

METHODS: tuple[str, ...] = (
    "fp16_dense",
    "w4a16_int4",
    "tmac_lut",
    "aqlm_2x16",
    "e8p_sram_vecq_nofallback",
    "e8p_sram_vecq",
)

BATCH_SIZES: tuple[int, ...] = (1, 2, 4, 8, 16, 32, 48, 64, 96, 128, 256)
BITWIDTHS: tuple[int, ...] = (8, 10, 12, 14, 16)


@dataclass(frozen=True)
class BitwidthResidencyRow:
    """Codebook table footprint and L1d/SMEM residency for a given index bitwidth b_c."""

    bitwidth: int
    single_cb_bytes: int
    dual_cb_bytes: int
    fits_l1d_32kb_single: bool
    fits_l1d_32kb_dual: bool
    fits_smem_64kb_single: bool
    fits_smem_64kb_dual: bool


def run_bitwidth_residency_sweep(group_dim: int = 8) -> list[BitwidthResidencyRow]:
    """Sweep index bitwidth b_c in {8, 10, 12, 14, 16} for d_g=8 FP16 codebooks."""
    rows: list[BitwidthResidencyRow] = []
    for bc in BITWIDTHS:
        s_bytes = codebook_table_bytes(bc, group_dim=group_dim, num_codebooks=1, elem_bytes=2)
        d_bytes = codebook_table_bytes(bc, group_dim=group_dim, num_codebooks=2, elem_bytes=2)
        rows.append(
            BitwidthResidencyRow(
                bitwidth=bc,
                single_cb_bytes=s_bytes,
                dual_cb_bytes=d_bytes,
                fits_l1d_32kb_single=fits_sram_residency(bc, 32768, group_dim, 1, 2),
                fits_l1d_32kb_dual=fits_sram_residency(bc, 32768, group_dim, 2, 2),
                fits_smem_64kb_single=fits_sram_residency(bc, 65536, group_dim, 1, 2),
                fits_smem_64kb_dual=fits_sram_residency(bc, 65536, group_dim, 2, 2),
            )
        )
    return rows


def run_roofline_sweep(
    targets: tuple[HardwareTarget, ...] = ALL_TARGETS,
    batch_sizes: tuple[int, ...] = BATCH_SIZES,
) -> tuple[dict[str, dict[int, dict[str, KernelLatency]]], dict[str, int]]:
    """Evaluate all decode kernels across hardware targets and batch sizes."""
    grid: dict[str, dict[int, dict[str, KernelLatency]]] = {}
    crossovers: dict[str, int] = {}
    for target in targets:
        grid[target.name] = {}
        for b in batch_sizes:
            grid[target.name][b] = {
                m: evaluate_decode_kernel(m, target, b) for m in METHODS
            }
        crossovers[target.name] = find_batch_crossover(target)
    return grid, crossovers


def run_accuracy_and_outlier_suite(seed: int = 42) -> dict[str, dict[str, AccuracyMetrics]]:
    """Evaluate quantization accuracy & exact lookup parity on Gaussian vs +-12 sigma outlier weights."""
    rng = np.random.default_rng(seed)
    x_vec = rng.standard_normal(256).astype(np.float64)

    w_clean = generate_outlier_weight_matrix(rows=256, cols=256, outlier_sigma=0.0, outlier_frac=0.0, seed=seed)
    w_outlier = generate_outlier_weight_matrix(rows=256, cols=256, outlier_sigma=12.0, outlier_frac=0.005, seed=seed + 10)

    out: dict[str, dict[str, AccuracyMetrics]] = {"gaussian_clean": {}, "outlier_12sigma": {}}
    for m in ("w4a16_int4", "unrotated_vq", "e8p_sram_vecq"):
        out["gaussian_clean"][m] = evaluate_quantizer_accuracy(w_clean, x_vec, m, seed=seed)
        out["outlier_12sigma"][m] = evaluate_quantizer_accuracy(w_outlier, x_vec, m, seed=seed)
    return out


def run_benchmark_suite(seed: int = 42) -> dict[str, object]:
    """Run complete deterministic benchmark suite."""
    residency = run_bitwidth_residency_sweep()
    roofline, crossovers = run_roofline_sweep()
    accuracy = run_accuracy_and_outlier_suite(seed=seed)
    return {
        "residency": residency,
        "roofline": roofline,
        "crossovers": crossovers,
        "accuracy": accuracy,
        "targets": (H100_SXM5.name, B200_SXM.name, AVX512_CPU.name),
    }
