"""Pytest suite for Shrivastava-Li Asymmetric LSH (ALSH) MIPS + Multi-Table SimHash."""

from __future__ import annotations

import pathlib
import re
import subprocess

import numpy as np

from sim import (
    l2_alsh_pad,
    make_heterogeneous_norm_mips_dataset,
    run_mips_benchmark,
    sign_alsh_pad_keys,
    sign_alsh_pad_queries,
    verify_alsh_padding_identities,
)

LAB_DIR = pathlib.Path(__file__).resolve().parent


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def test_sign_alsh_exact_inner_product_preservation() -> None:
    """<P_sign(k), Q_sign(q)> == scale * <k, q> to machine precision (<1e-13)."""
    K, Q = make_heterogeneous_norm_mips_dataset(n_keys=512, d=32, n_queries=16, seed=7)
    ids = verify_alsh_padding_identities(K, Q, m=3, U=0.83)
    assert ids["ip_preservation_max_err"] < 1e-13
    assert ids["norm_formula_max_err"] < 1e-13


def test_sign_alsh_exponential_norm_equalization_in_m() -> None:
    """Increasing padding depth m = 1..4 monotonically collapses key norm CV toward 0."""
    K, Q = make_heterogeneous_norm_mips_dataset(n_keys=1024, d=32, n_queries=8, seed=11)
    cvs = [verify_alsh_padding_identities(K, Q, m=m, U=0.83)["alsh_norm_cv"] for m in (1, 2, 3, 4)]
    for prev, curr in zip(cvs, cvs[1:]):
        assert curr < prev, f"Expected norm CV to decrease with m, got {cvs}"
    assert cvs[-1] < 0.002


def test_l2_alsh_telescoping_distance_identity() -> None:
    """L2-ALSH squared distance matches 1 + m/4 - 2*scale*<k,q> + ||Ks||^(2^(m+1)) to <1e-13."""
    K, Q = make_heterogeneous_norm_mips_dataset(n_keys=256, d=32, n_queries=8, seed=13)
    m, U = 3, 0.83
    P_l2, Q_l2, scale = l2_alsh_pad(K, Q, m=m, U=U)
    Ks_sq = np.sum((K * scale) ** 2, axis=1)
    q0 = Q[0] / np.linalg.norm(Q[0])
    dists = np.sum((P_l2 - Q_l2[0]) ** 2, axis=1)
    expected = 1.0 + (m / 4.0) - 2.0 * scale * (K @ q0) + (Ks_sq ** (2 ** m))
    assert float(np.max(np.abs(dists - expected))) < 1e-13


def test_naive_cosine_lsh_fails_on_heterogeneous_norm_mips() -> None:
    """Naive Cosine LSH collapses on MIPS with high-norm winners and low-norm distractors."""
    res = run_mips_benchmark(n_keys=8192, d=64, n_queries=40, top_k=10, seed=42)
    assert res["cosine_row"].recall_at_10 < 0.15


def test_sign_alsh_high_recall_at_sublinear_scan() -> None:
    """Sign-ALSH SimHash achieves >95% Recall@10 while scanning <10% of keys."""
    res = run_mips_benchmark(n_keys=8192, d=64, n_queries=40, top_k=10, seed=42)
    r_mid = res["alsh_rows"][1]  # b=9, L=24
    r_hi = res["alsh_rows"][2]   # b=10, L=48
    assert r_mid.recall_at_10 > 0.95
    assert r_mid.scan_fraction_pct < 10.0
    assert r_hi.recall_at_10 >= 0.99
    assert r_hi.scan_fraction_pct < 6.0


def test_multitable_amplification_increases_recall() -> None:
    """Increasing L tables at fixed b=9 strictly improves Recall@10."""
    K, Q = make_heterogeneous_norm_mips_dataset(n_keys=2048, d=32, n_queries=20, seed=19)
    P, _ = sign_alsh_pad_keys(K, m=3, U=0.83)
    Qp = sign_alsh_pad_queries(Q, m=3)
    exact_top_k = np.argpartition(Q @ K.T, -10, axis=1)[:, -10:]
    from sim import _evaluate_method

    r4 = _evaluate_method("ALSH", K, Q, P, Qp, exact_top_k, n_bits=9, n_tables=4, seed=5)
    r16 = _evaluate_method("ALSH", K, Q, P, Qp, exact_top_k, n_bits=9, n_tables=16, seed=5)
    assert r16.recall_at_10 > r4.recall_at_10


def test_deterministic_reproducibility() -> None:
    """Repeated runs with the same seed return identical Recall@10 and scan fractions."""
    r1 = run_mips_benchmark(n_keys=1024, d=32, n_queries=10, seed=77)
    r2 = run_mips_benchmark(n_keys=1024, d=32, n_queries=10, seed=77)
    assert r1["alsh_rows"][1].recall_at_10 == r2["alsh_rows"][1].recall_at_10
    assert r1["alsh_rows"][1].scan_fraction_pct == r2["alsh_rows"][1].scan_fraction_pct


def test_lean4_proofs_compile_clean_pure_init() -> None:
    """proofs.lean compiles with pure Lean 4 Init only (>=10 theorems, 0 sorry, 0 axioms, 0 Mathlib)."""
    lean_file = LAB_DIR / "proofs.lean"
    code = _strip_lean_comments(lean_file.read_text(encoding="utf-8"))
    assert "import Mathlib" not in code
    assert re.search(r"\bsorry\b", code) is None
    assert re.search(r"\baxiom\b", code) is None
    theorems = re.findall(r"^\s*theorem\s+\w+", code, flags=re.MULTILINE)
    assert len(theorems) >= 10, f"Expected >=10 theorems, found {len(theorems)}"

    proc = subprocess.run(
        ["/home/spark/.elan/bin/lean", str(lean_file)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"Lean 4 failed:\n{proc.stdout}\n{proc.stderr}"
