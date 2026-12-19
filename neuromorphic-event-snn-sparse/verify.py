"""Deterministic verification contract for neuromorphic-event-snn-sparse."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
import numpy as np

LAB_DIR = Path(__file__).resolve().parent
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


def main() -> int:
    cfg = SNNLayerConfig()
    weights = generate_synaptic_weights(cfg.n_in, cfg.n_out, seed=101)
    ann_int4 = compute_dense_int4_ann_baseline(cfg)

    # 1. Sparse operating regime (rho = 0.04 < rho_crossover = 0.0875)
    spikes_sparse = generate_sparse_spike_train(cfg.timesteps, cfg.n_in, firing_rate=0.04, seed=42)
    s_dense, v_dense, st_dense = run_dense_timestepped_lif(spikes_sparse, weights, cfg)
    s_event, v_event, st_event = run_event_driven_lazy_decay_lif(spikes_sparse, weights, cfg)

    spike_mismatches = int(np.sum(s_dense != s_event))
    v_max_abs_err = float(np.max(np.abs(v_dense - v_event)))
    assert spike_mismatches == 0, f"Spike mismatches: {spike_mismatches}"
    assert v_max_abs_err < 1e-12, f"Membrane FP64 parity error: {v_max_abs_err}"

    assert st_event["energy_pj"] < st_dense["energy_pj"]
    assert st_event["energy_pj"] < ann_int4["energy_pj"]

    # 2. Membrane quantization: Novel INT6 Threshold-Aligned vs Falsified Naive INT4
    s_int6, _, st_int6 = run_quantized_membrane_lif(
        spikes_sparse, weights, cfg, bits=6, threshold_aligned=True
    )
    s_int4, _, st_int4 = run_quantized_membrane_lif(
        spikes_sparse, weights, cfg, bits=4, threshold_aligned=False
    )
    int6_hamming_err = float(np.mean(s_int6 != s_dense))
    int4_hamming_err = float(np.mean(s_int4 != s_dense))
    assert int6_hamming_err < 0.035, f"INT6 Hamming err too high: {int6_hamming_err}"
    assert int4_hamming_err > int6_hamming_err * 2.0, (
        f"Naive INT4 did not degrade sufficiently: {int4_hamming_err} vs {int6_hamming_err}"
    )

    # 3. Falsified regime inversion: High firing rate rho = 0.35 > rho_crossover
    spikes_high = generate_sparse_spike_train(cfg.timesteps, cfg.n_in, firing_rate=0.35, seed=99)
    _, _, st_event_high = run_event_driven_lazy_decay_lif(spikes_high, weights, cfg)
    assert st_event_high["energy_pj"] > ann_int4["energy_pj"] * 3.0

    # 4. Lean 4 verification
    lean_bin = Path("/usr/bin/lean")
    lean_ok = False
    if lean_bin.exists():
        proc = subprocess.run(
            [str(lean_bin), str(LAB_DIR / "proofs.lean")],
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, f"Lean check failed:\n{proc.stdout}\n{proc.stderr}"
        lean_ok = True

    metrics = {
        "event_spike_mismatches": spike_mismatches,
        "event_v_max_abs_err": v_max_abs_err,
        "rho_sparse": 0.04,
        "rho_crossover_exact": round(ann_int4["rho_crossover_exact"], 4),
        "dense_snn_energy_pj": round(st_dense["energy_pj"], 2),
        "event_snn_energy_pj": round(st_event["energy_pj"], 2),
        "dense_int4_ann_energy_pj": round(ann_int4["energy_pj"], 2),
        "event_vs_dense_snn_energy_x": round(st_dense["energy_pj"] / st_event["energy_pj"], 2),
        "event_vs_int4_ann_energy_x": round(ann_int4["energy_pj"] / st_event["energy_pj"], 2),
        "event_synaptic_ops_reduction_x": round(st_dense["synaptic_ops"] / st_event["synaptic_ops"], 2),
        "int6_hamming_err_pct": round(100.0 * int6_hamming_err, 3),
        "int6_spike_fidelity_pct": round(100.0 * (1.0 - int6_hamming_err), 3),
        "int4_naive_hamming_err_pct": round(100.0 * int4_hamming_err, 3),
        "int6_sram_reduction_vs_fp32_x": round(st_int6["sram_reduction_vs_fp32"], 2),
        "high_rate_rho": 0.35,
        "high_rate_snn_energy_pj": round(st_event_high["energy_pj"], 2),
        "high_rate_snn_vs_int4_penalty_x": round(st_event_high["energy_pj"] / ann_int4["energy_pj"], 2),
        "lean4_verified": lean_ok,
    }
    print("PASS: neuromorphic-event-snn-sparse")
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
