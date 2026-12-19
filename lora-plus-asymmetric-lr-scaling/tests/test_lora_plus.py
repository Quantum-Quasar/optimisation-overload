"""Unit and parity tests for lora-plus-asymmetric-lr-scaling."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simulator import LoraConfig, run_full_benchmark, run_lora_method


def test_deterministic_reproducibility():
    cfg = LoraConfig(widths=(64, 128), steps=40)
    r1 = run_full_benchmark(cfg)
    r2 = run_full_benchmark(cfg)
    assert r1["algo1"][128].final_loss == r2["algo1"][128].final_loss
    assert r1["algo2"][128].final_loss == r2["algo2"][128].final_loss


def test_mup_asymmetric_beats_symmetric_across_widths():
    cfg = LoraConfig()
    res = run_full_benchmark(cfg)
    for w in cfg.widths:
        assert res["algo1"][w].final_loss < res["f1"][w].final_loss
        assert res["algo1"][w].steps_to_target <= res["f1"][w].steps_to_target


def test_spectral_dora_mup_converges_all_widths():
    cfg = LoraConfig()
    res = run_full_benchmark(cfg)
    for w in cfg.widths:
        m = res["algo2"][w]
        assert m.converged
        assert not m.diverged
        assert m.final_loss < cfg.target_loss


def test_inverted_ratio_stalls():
    cfg = LoraConfig(widths=(256,))
    f2 = run_lora_method("Inverted", 256, cfg, "inverted_ratio")
    a1 = run_lora_method("MuP", 256, cfg, "mup_asym_lora_plus")
    assert f2.final_loss > a1.final_loss * 4.0
    assert f2.ratio_lambda < 1.0


def test_unbounded_ratio_diverges():
    cfg = LoraConfig(widths=(512,))
    f3 = run_lora_method("Unbounded", 512, cfg, "unbounded_ratio")
    assert f3.diverged or f3.final_loss > f3.initial_loss


def test_zero_extra_memory_invariant():
    cfg = LoraConfig(widths=(128,))
    a1 = run_lora_method("MuP", 128, cfg, "mup_asym_lora_plus")
    a2 = run_lora_method("DoRA", 128, cfg, "spectral_dora_mup")
    assert a1.extra_memory_bytes == 0
    assert a2.extra_memory_bytes == 0
