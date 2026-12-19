"""Unit and parity tests for `ai-capex-tco-depreciation-frontier/`."""

from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from simulator import (
    DC_IT_MW,
    GENERATIONS,
    evaluate_policy_schedule,
    resale_value_usd,
    run_full_benchmark,
    solve_power_envelope_replacement_dp,
)


def test_rubin_perf_per_mw_exceeds_h100_by_4_25x():
    h100_tps = GENERATIONS[0].hall_tok_per_sec(DC_IT_MW)
    rubin_tps = GENERATIONS[2].hall_tok_per_sec(DC_IT_MW)
    assert abs(rubin_tps / h100_tps - 4.25) < 1e-9


def test_resale_value_monotonically_decays():
    gen = GENERATIONS[0]
    v0 = resale_value_usd(gen, 0)
    v24 = resale_value_usd(gen, 24)
    v72 = resale_value_usd(gen, 72)
    assert gen.hall_capex(DC_IT_MW) > v0 > v24 > v72 > 0.0


def test_algo1_dp_beats_every_naive_baseline():
    res = run_full_benchmark()
    assert res.algo1_tco_per_btok_usd < res.f1_hold6yr_tco_per_btok_usd
    assert res.algo1_tco_per_btok_usd < res.f2_churn12mo_tco_per_btok_usd
    assert res.algo1_savings_vs_f1_pct >= 25.0
    assert res.algo1_savings_vs_f2_pct >= 25.0


def test_algo2_cascade_strictly_beats_algo1_resale():
    a1, _ = solve_power_envelope_replacement_dp(DC_IT_MW, cascade_secondary_tier=False)
    a2, _ = solve_power_envelope_replacement_dp(DC_IT_MW, cascade_secondary_tier=True)
    assert a2["tco_per_billion_tokens_usd"] < a1["tco_per_billion_tokens_usd"]


def test_f1_hold6yr_loses_token_throughput_vs_refresh():
    f1 = evaluate_policy_schedule({}, DC_IT_MW)
    a1, _ = solve_power_envelope_replacement_dp(DC_IT_MW)
    assert a1["total_billion_tokens"] > 2.0 * f1["total_billion_tokens"]
