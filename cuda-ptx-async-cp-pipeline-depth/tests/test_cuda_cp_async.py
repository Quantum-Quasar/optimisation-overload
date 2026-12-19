import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from simulator import SmSpec, evaluate_stages, run_all

def test_smem_overflow_infeasible():
    res = evaluate_stages(SmSpec(), 8, "overflow", 500)
    assert res.active_ctas == 0

def test_a1_beats_sync_and_overdeep():
    d1, d2, a1, _ = run_all()
    assert a1.effective_cycles_per_tile < d1.effective_cycles_per_tile
    assert a1.effective_cycles_per_tile < d2.effective_cycles_per_tile

def test_a1_zero_register_spill():
    _, _, a1, _ = run_all()
    assert a1.spill_penalty_cycles == 0

def test_d2_triggers_register_spill():
    _, d2, _, _ = run_all()
    assert d2.spill_penalty_cycles > 0

def test_a2_little_law_beats_sync():
    d1, _, _, a2 = run_all()
    assert a2.speedup_vs_sync >= 1.5

def test_determinism():
    assert run_all() == run_all()
