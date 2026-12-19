"""Thorough pytest suite for BitDet-FPReduce (deterministic-fp-reduction-reproducibility)."""

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

import sim


def test_bitdet_exact_permutation_invariance():
    vec = sim.make_ill_conditioned_vector(4096, seed=123)
    base = sim.reduce_bitdet_superacc(vec)
    base_bits = int(np.float32(base).view(np.uint32))
    rng = np.random.default_rng(7)
    for _ in range(20):
        perm = vec[rng.permutation(vec.size)]
        out = sim.reduce_bitdet_superacc(perm)
        assert int(np.float32(out).view(np.uint32)) == base_bits


def test_bitdet_fp64_accuracy_under_cancellation():
    for k in (1024, 4096, 16384):
        vec = sim.make_ill_conditioned_vector(k, seed=42 + k)
        ref = float(np.sum(vec.astype(np.float64)))
        out = float(sim.reduce_bitdet_superacc(vec))
        assert abs(out - ref) < 1e-6


def test_atomic_add_nondeterminism_and_ulp_drift():
    vec = sim.make_ill_conditioned_vector(4096, seed=55)
    outs = [sim.reduce_atomic_nondet_fp32(vec, np.random.default_rng(i)) for i in range(16)]
    bits = {int(np.float32(v).view(np.uint32)) for v in outs}
    assert len(bits) > 1
    max_ulp = max(sim.ulp_distance_fp32(outs[0], v) for v in outs)
    assert max_ulp > 1000


def test_batch_invariance_and_low_overhead():
    rows = sim.run_reduction_benchmarks(batch_sizes=(1, 8, 32), lengths=(1024, 4096), num_schedules=8)
    for r in rows:
        if r.method == "bitdet_fpreduce":
            assert r.bitwise_mismatch_rate == 0.0
            assert r.max_ulp_spread == 0
            assert not r.batch_invariance_mismatch
            assert r.overhead_vs_atomic <= 1.15


def test_rlvr_greedy_logit_flip_elimination():
    rlvr = sim.run_rlvr_logit_flip_stress(num_trials=20, k=4096, seed=77)
    assert rlvr["bitdet_logit_flip_rate"] == 0.0
    assert rlvr["atomic_logit_flip_rate"] > 0.5


def test_graveyard_int32_overflow_and_dynamic_splitk():
    diag = sim.run_graveyard_diagnostics()
    assert diag["int32_overflow_abs_err"] > 4000.0
    assert diag["dyn_splitk_mismatch"] == 1.0
    assert diag["dyn_splitk_b1_vs_b32_ulp"] > 0
    assert diag["serial_vs_bitdet_span_ratio_k16384"] > 1000.0


def test_ulp_distance_properties():
    a = np.float32(1.0)
    b = np.nextafter(a, np.float32(2.0))
    assert sim.ulp_distance_fp32(a, a) == 0
    assert sim.ulp_distance_fp32(a, b) == 1
    assert sim.ulp_distance_fp32(b, a) == 1


def test_deterministic_reproducibility():
    r1 = sim.run_rlvr_logit_flip_stress(num_trials=10, k=1024, seed=9)
    r2 = sim.run_rlvr_logit_flip_stress(num_trials=10, k=1024, seed=9)
    assert r1 == r2
