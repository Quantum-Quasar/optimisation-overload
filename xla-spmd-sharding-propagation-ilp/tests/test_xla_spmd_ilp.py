import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from simulator import MeshSpec, build_transformer_block, reshard_cost_mb, run_all, run_budgeted_memory_ilp

def test_reshard_self_zero():
    assert reshard_cost_mb("S1", "S1", 256.0, 8) == 0.0
    assert reshard_cost_mb("R", "S1", 256.0, 8) == 0.0

def test_reshard_allgather_positive():
    assert reshard_cost_mb("S1", "R", 80.0, 8) == 70.0

def test_a1_beats_greedy_and_replicated():
    d1, d2, a1, _ = run_all()
    assert a1.total_latency_us < d2.total_latency_us
    assert a1.total_comm_mb < d2.total_comm_mb
    assert a1.speedup_vs_replicated >= 5.0

def test_a2_respects_memory_cap():
    mesh = MeshSpec()
    nodes = build_transformer_block()
    d1, _, _, _ = run_all()
    a2 = run_budgeted_memory_ilp(nodes, mesh, d1.total_latency_us, mem_cap_mb=150.0)
    assert a2.peak_mem_mb <= 150.0

def test_dead_end_d2_excessive_reshards():
    _, d2, a1, _ = run_all()
    assert d2.reshard_events > a1.reshard_events

def test_determinism():
    assert run_all() == run_all()
