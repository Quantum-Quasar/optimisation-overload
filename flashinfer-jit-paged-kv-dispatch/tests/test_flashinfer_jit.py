import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from simulator import evaluate_dispatch, heterogeneous_batch

def test_a1_and_a2_dominate_static():
    d1, d2, a1, a2 = evaluate_dispatch(heterogeneous_batch())
    assert a2.effective_latency_us < a1.effective_latency_us < d2.effective_latency_us < d1.effective_latency_us

def test_speedup_thresholds():
    _, _, a1, a2 = evaluate_dispatch(heterogeneous_batch())
    assert a1.speedup_vs_static >= 10.0
    assert a2.speedup_vs_static >= 15.0

def test_work_conservation():
    batch = heterogeneous_batch()
    d1, _, a1, a2 = evaluate_dispatch(batch)
    assert abs(d1.num_ctas * d1.mean_cta_work_tokens - sum(batch)) < 1e-6
    assert abs(a1.num_ctas * a1.mean_cta_work_tokens - sum(batch)) < 1e-6
    assert abs(a2.num_ctas * a2.mean_cta_work_tokens - sum(batch)) < 1e-6

def test_dead_end_d1_severe_imbalance():
    d1, _, a1, _ = evaluate_dispatch(heterogeneous_batch())
    assert d1.imbalance_ratio > a1.imbalance_ratio

def test_single_wave_occupancy():
    _, _, _, a2 = evaluate_dispatch(heterogeneous_batch(), num_sms=132)
    assert a2.num_ctas <= 140

def test_determinism():
    b = heterogeneous_batch()
    assert evaluate_dispatch(b) == evaluate_dispatch(b)
