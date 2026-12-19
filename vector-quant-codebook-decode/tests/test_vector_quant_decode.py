"""Pytest suite for vector-quant-codebook-decode."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

LAB_DIR = Path(__file__).resolve().parent.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from hardware_model import (  # noqa: E402
    ALL_TARGETS,
    AVX512_CPU,
    B200_SXM,
    H100_SXM5,
    codebook_table_bytes,
    evaluate_decode_kernel,
    find_batch_crossover,
    fits_sram_residency,
)
from quantizers import (  # noqa: E402
    apply_rht,
    evaluate_quantizer_accuracy,
    generate_outlier_weight_matrix,
    invert_rht,
    make_rht_signs,
    quantize_residual_vq,
)
from simulator import run_benchmark_suite  # noqa: E402


def test_codebook_exponential_size_and_residency_bounds() -> None:
    for bc in (8, 10, 12, 14):
        assert codebook_table_bytes(bc + 1, 8, 1, 2) == 2 * codebook_table_bytes(bc, 8, 1, 2)
    # 8-bit dual codebook = 8 KB fits 32 KB L1d and 64 KB SMEM
    assert codebook_table_bytes(8, 8, 2, 2) == 8192
    assert fits_sram_residency(8, 32768, 8, 2, 2)
    assert fits_sram_residency(8, 65536, 8, 2, 2)
    # 12-bit breaks 32 KB L1d (single=64 KB) and 64 KB SMEM (dual=128 KB)
    assert not fits_sram_residency(12, 32768, 8, 1, 2)
    assert not fits_sram_residency(12, 65536, 8, 2, 2)
    # 16-bit dual codebook = 2048 KB (32x SMEM, 64x L1d)
    assert codebook_table_bytes(16, 8, 2, 2) == 2097152


def test_hadamard_rht_exact_orthogonality() -> None:
    rng = np.random.default_rng(7)
    x = rng.standard_normal((8, 128))
    signs = make_rht_signs(128, seed=7)
    y = apply_rht(x, signs)
    x_rec = invert_rht(y, signs)
    assert np.max(np.abs(x_rec - x)) < 1e-13
    # Norm preservation
    assert np.max(np.abs(np.linalg.norm(y, axis=-1) - np.linalg.norm(x, axis=-1))) < 1e-12


@pytest.mark.parametrize("use_hadamard", [False, True])
def test_exact_codebook_lookup_gemv_parity(use_hadamard: bool) -> None:
    w = generate_outlier_weight_matrix(rows=64, cols=128, outlier_sigma=12.0, seed=11)
    rng = np.random.default_rng(11)
    x = rng.standard_normal(128)
    comp = quantize_residual_vq(w, use_hadamard=use_hadamard, seed=11)
    y_dense = comp.dequantize_dense() @ x
    y_lookup = comp.decode_gemv_lookup(x)
    assert comp.codebook_bytes_fp16 == 8192
    assert float(np.max(np.abs(y_dense - y_lookup))) < 1e-12


def test_hadamard_crushes_12sigma_outlier_distortion() -> None:
    w = generate_outlier_weight_matrix(rows=256, cols=256, outlier_sigma=12.0, outlier_frac=0.01, seed=42)
    rng = np.random.default_rng(42)
    x = rng.standard_normal(256)
    e8p = evaluate_quantizer_accuracy(w, x, "e8p_sram_vecq", seed=42)
    unrot = evaluate_quantizer_accuracy(w, x, "unrotated_vq", seed=42)
    assert e8p.lookup_parity_max_abs_err < 1e-12
    assert unrot.lookup_parity_max_abs_err < 1e-12
    assert unrot.weight_mse / e8p.weight_mse > 2.0
    assert e8p.gemv_cosine_sim > unrot.gemv_cosine_sim + 0.04


@pytest.mark.parametrize("target", ALL_TARGETS)
def test_e8p_hybrid_dominates_across_batch_sizes(target) -> None:
    bstar = find_batch_crossover(target)
    assert bstar >= 2
    for b in (1, 4, 16, 64, 256):
        hyb = evaluate_decode_kernel("e8p_sram_vecq", target, b)
        vq_nf = evaluate_decode_kernel("e8p_sram_vecq_nofallback", target, b)
        w4 = evaluate_decode_kernel("w4a16_int4", target, b)
        assert hyb.total_time_us <= vq_nf.total_time_us + 1e-9
        assert hyb.total_time_us <= w4.total_time_us + 1e-9
        if b < bstar:
            assert not hyb.used_fallback
            assert hyb.total_time_us < w4.total_time_us
        else:
            assert hyb.used_fallback


def test_graveyard_aqlm_2x16_thrashing() -> None:
    for target in (H100_SXM5, B200_SXM, AVX512_CPU):
        aqlm = evaluate_decode_kernel("aqlm_2x16", target, 1)
        fp16 = evaluate_decode_kernel("fp16_dense", target, 1)
        e8p = evaluate_decode_kernel("e8p_sram_vecq", target, 1)
        assert not aqlm.sram_resident
        assert aqlm.total_time_us > fp16.total_time_us * 2.5
        assert aqlm.total_time_us > e8p.total_time_us * 9.0


def test_full_suite_claim_json_and_lean4_proofs() -> None:
    res = run_benchmark_suite(seed=42)
    assert len(res["crossovers"]) == 3

    claim = json.loads((LAB_DIR / "claim.json").read_text())
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "vector-quant-codebook-decode"
    assert len([c for c in claim["claims"] if c["verdict"] == "NOT_PROMISING"]) >= 3

    lean_bin = Path.home() / ".elan" / "bin" / "lean"
    lean_cmd = str(lean_bin) if lean_bin.exists() else shutil.which("lean")
    assert lean_cmd is not None
    proofs_path = LAB_DIR / "proofs.lean"
    raw = proofs_path.read_text()
    txt = re.sub(r"/-.*?-/", "", raw, flags=re.S)
    txt = re.sub(r"--.*", "", txt)
    assert not re.search(r"\bsorry\b", txt)
    assert not re.search(r"\bimport\s+Mathlib\b", txt)
    assert not re.search(r"\baxiom\b", txt)
    assert len(re.findall(r"\btheorem\s+", txt)) >= 6
    proc = subprocess.run([lean_cmd, str(proofs_path)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, proc.stderr + proc.stdout
