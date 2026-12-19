"""Verification entrypoint for multi-agent-debate-kv-broadcast."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import (  # noqa: E402
    DebateConfig,
    compute_debate_costs,
    dense_attention_reference,
    multicast_kv_attention,
    simulate_consensus_early_stopping,
)


def main() -> int:
    rng = np.random.default_rng(2026)

    # 1. Exact FP64 parity test for SharedPrefixMulticastKV attention
    A, P, S, d = 16, 256, 32, 64
    q = rng.standard_normal((A, d))
    k_shared = rng.standard_normal((P, d))
    v_shared = rng.standard_normal((P, d))
    k_priv = rng.standard_normal((A, S, d))
    v_priv = rng.standard_normal((A, S, d))

    ref = dense_attention_reference(q, k_shared, v_shared, k_priv, v_priv)
    mc = multicast_kv_attention(q, k_shared, v_shared, k_priv, v_priv)
    attn_max_abs_err = float(np.max(np.abs(ref - mc)))
    assert attn_max_abs_err < 1e-13, f"Attention parity failed: {attn_max_abs_err}"

    # 2. Consensus early-stopping simulation (Algo 2 vs F2 Uncalibrated Majority)
    sim = simulate_consensus_early_stopping(num_queries=2000, num_agents=16, num_rounds=4, seed=42)
    assert sim["algo2_vs_full_parity"] >= 0.95, f"Algo 2 parity too low: {sim['algo2_vs_full_parity']}"
    assert sim["algo2_accuracy"] > sim["f2_accuracy"] + 0.05, "Algo 2 should beat F2 accuracy"
    assert sim["f2_error_inflation"] >= 0.08, f"F2 error inflation too small: {sim['f2_error_inflation']}"

    # 3. Token & KV HBM cost accounting
    cfg = DebateConfig(num_agents=16, num_rounds=4, prompt_len=4096, persona_len=64, gen_per_agent=128)
    avg_last_agents = min(cfg.num_agents, max(1.0, sim["algo2_avg_evals"] / max(1.0, sim["algo2_avg_rounds"])))
    costs = compute_debate_costs(cfg, avg_stop_round=sim["algo2_avg_rounds"], avg_active_agents_last_round=avg_last_agents)
    assert costs["algo1_vs_f1_token_reduction_x"] >= 10.0, f"Algo 1 token reduction < 10x: {costs}"
    assert costs["algo2_vs_f1_token_reduction_x"] >= 20.0, f"Algo 2 token reduction < 20x: {costs}"
    assert costs["algo1_vs_f1_kv_reduction_x"] >= 10.0, f"Algo 1 KV reduction < 10x: {costs}"

    # 4. Lean 4 proof check (if lean is installed)
    lean_bin = Path("/usr/bin/lean")
    lean_status = "SKIPPED"
    if lean_bin.exists():
        res = subprocess.run([str(lean_bin), str(LAB_DIR / "proofs.lean")], capture_output=True, text=True)
        assert res.returncode == 0, f"Lean 4 proof failed:\n{res.stderr}\n{res.stdout}"
        lean_status = "PASS"

    summary = {
        "status": "PASS",
        "attn_max_abs_err": attn_max_abs_err,
        "lean4_status": lean_status,
        **costs,
        **sim,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
