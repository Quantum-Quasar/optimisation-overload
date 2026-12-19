"""Unit and parity tests for neuromorphic-event-snn-sparse."""

import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(LAB_DIR))

from simulator import (
    SNNLayerConfig,
    compute_dense_int4_ann_baseline,
    generate_sparse_spike_train,
    generate_synaptic_weights,
    run_dense_timestepped_lif,
    run_event_driven_lazy_decay_lif,
    run_quantized_membrane_lif,
)


def test_event_driven_exact_parity_with_dense():
    cfg = SNNLayerConfig(n_in=128, n_out=128, timesteps=8)
    w = generate_synaptic_weights(cfg.n_in, cfg.n_out, seed=7)
    s = generate_sparse_spike_train(cfg.timesteps, cfg.n_in, firing_rate=0.05, seed=11)
    sd, vd, _ = run_dense_timestepped_lif(s, w, cfg)
    se, ve, _ = run_event_driven_lazy_decay_lif(s, w, cfg)
    assert np.array_equal(sd, se)
    assert np.max(np.abs(vd - ve)) < 1e-12


def test_zero_spike_input_zero_work():
    cfg = SNNLayerConfig(n_in=64, n_out=64, timesteps=8)
    w = generate_synaptic_weights(cfg.n_in, cfg.n_out, seed=3)
    s = np.zeros((cfg.timesteps, cfg.n_in), dtype=np.int8)
    se, ve, st = run_event_driven_lazy_decay_lif(s, w, cfg)
    assert st["synaptic_ops"] == 0.0
    assert st["decay_ops"] == 0.0
    assert np.all(se == 0)
    assert np.all(ve == 0.0)


def test_sparse_regime_beats_dense_snn_and_int4_ann():
    cfg = SNNLayerConfig()
    w = generate_synaptic_weights(cfg.n_in, cfg.n_out, seed=101)
    s = generate_sparse_spike_train(cfg.timesteps, cfg.n_in, firing_rate=0.04, seed=42)
    _, _, st_d = run_dense_timestepped_lif(s, w, cfg)
    _, _, st_e = run_event_driven_lazy_decay_lif(s, w, cfg)
    ann = compute_dense_int4_ann_baseline(cfg)
    assert st_e["energy_pj"] < st_d["energy_pj"]
    assert st_e["energy_pj"] < ann["energy_pj"]


def test_int6_threshold_aligned_beats_naive_int4():
    cfg = SNNLayerConfig()
    w = generate_synaptic_weights(cfg.n_in, cfg.n_out, seed=101)
    s = generate_sparse_spike_train(cfg.timesteps, cfg.n_in, firing_rate=0.04, seed=42)
    sd, _, _ = run_dense_timestepped_lif(s, w, cfg)
    s6, _, st6 = run_quantized_membrane_lif(s, w, cfg, bits=6, threshold_aligned=True)
    s4, _, _ = run_quantized_membrane_lif(s, w, cfg, bits=4, threshold_aligned=False)
    assert np.mean(s6 != sd) < np.mean(s4 != sd)
    assert st6["sram_reduction_vs_fp32"] > 5.0


def test_high_firing_rate_regime_inversion():
    cfg = SNNLayerConfig()
    w = generate_synaptic_weights(cfg.n_in, cfg.n_out, seed=101)
    s_hi = generate_sparse_spike_train(cfg.timesteps, cfg.n_in, firing_rate=0.35, seed=99)
    _, _, st_hi = run_event_driven_lazy_decay_lif(s_hi, w, cfg)
    ann = compute_dense_int4_ann_baseline(cfg)
    assert st_hi["energy_pj"] > ann["energy_pj"]
