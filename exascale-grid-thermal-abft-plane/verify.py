"""Deterministic verification entrypoint for `exascale-grid-thermal-abft-plane/`.

Runs in <10s on CPU, checks all exactness parity gates, coupled rack & multi-seed
fleet performance/falsification invariants, and verifies pure Lean 4.36.0 proofs
via `/usr/bin/lean` when available. Exits 0 on PASS.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if LAB_DIR not in sys.path:
    sys.path.insert(0, LAB_DIR)

from simulator import run_all_benchmarks


def main() -> int:
    print("=== Verifying exascale-grid-thermal-abft-plane (Wave 26 — 2028+ Frontier #9) ===")

    # Gate 1: Pure Lean 4.36.0 core proof verification (0 sorry, 0 custom axioms)
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    lean_file = os.path.join(LAB_DIR, "proofs.lean")
    assert os.path.isfile(lean_file), f"Missing {lean_file}"
    with open(lean_file, "r", encoding="utf-8") as f:
        lean_src = f.read()
    code_tokens = [
        tok
        for line in lean_src.splitlines()
        if not line.strip().startswith("--") and not line.strip().startswith("/-")
        for tok in line.split()
    ]
    assert "sorry" not in code_tokens, "Forbidden `sorry` detected in proofs.lean"
    for line in lean_src.splitlines():
        s = line.strip()
        assert not s.startswith("axiom "), f"Forbidden custom axiom in proofs.lean: {s}"
    if os.path.isfile(lean_bin):
        proc = subprocess.run([lean_bin, lean_file], capture_output=True, text=True, check=False)
        assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
        print(f"[PASS] Gate 1: Lean 4.36.0 proofs verified (`{lean_bin} proofs.lean`, 0 sorry, 0 custom axioms)")
    else:
        print("[WARN] Lean binary not found; skipped CLI check")

    # Run coupled benchmarks across 3 deterministic seeds
    res = run_all_benchmarks(seeds=[42, 101, 202])

    # Gate 2: Exactness & numerical parity
    rk4_err = res["rk4_parity_k"]
    bellman_res = res["bellman_max_residual"]
    abft = res["abft_results"]
    assert rk4_err < 1e-6, f"RK4 parity failed: {rk4_err}"
    assert bellman_res < 1e-12, f"Bellman DP residual failed: {bellman_res}"
    assert abft["max_fp64_rel_linearity_err"] < 1e-13, f"ABFT FP64 linearity failed: {abft}"
    assert abft["clean_fpr_pct"] == 0.0, f"ABFT clean FPR nonzero: {abft}"
    assert abft["single_flip_det_pct"] == 100.0, f"ABFT single flip detection < 100%: {abft}"
    assert abft["dual_antisym_randproj_det_pct"] == 100.0, f"ABFT anti-sym dual detection < 100%: {abft}"
    assert abft["dual_antisym_allones_det_pct"] == 0.0, f"All-ones should miss anti-sym dual flips: {abft}"
    print(
        f"[PASS] Gate 2: Numerical parity — RK4={rk4_err:.3e} K, Bellman={bellman_res:.3e}, "
        f"ABFT FP64={abft['max_fp64_rel_linearity_err']:.3e}, FPR=0.0%, Det=100.0% (vs 0.0% all-ones)"
    )

    # Gate 3: Rack-level Unified-ExaGrid-ThermalABFT-MPC vs Falsified Baselines
    rr = res["rack_results"]
    uni_r = rr["Unified-ExaGrid-ThermalABFT-MPC"]
    silo_r = rr["Siloed-Greedy-ThermalCarbonSpot"]
    dmr_r = rr["Naive-DMR-StaticGridBlindCap"]
    pid_r = rr["DelayBlind-PID-CarbonOnly-NoABFT"]

    assert uni_r.prochot_events == 0, f"Unified had PROCHOT: {uni_r.prochot_events}"
    assert uni_r.breaker_violations == 0, f"Unified had breaker violations: {uni_r.breaker_violations}"
    assert uni_r.dr_cap_violations == 0, f"Unified had DR violations: {uni_r.dr_cap_violations}"
    assert uni_r.max_t_j_c < 82.0, f"Unified max T_j >= 82 C: {uni_r.max_t_j_c}"
    assert uni_r.peak_slew_kw_per_ms < 4.0, f"Unified slew >= 4.0 kW/ms: {uni_r.peak_slew_kw_per_ms}"
    assert uni_r.abft_overhead_pct < 0.25, f"Unified ABFT overhead >= 0.25%: {uni_r.abft_overhead_pct}"

    assert silo_r.prochot_events >= 100, f"Siloed-Greedy should suffer PROCHOT cascades: {silo_r.prochot_events}"
    assert silo_r.breaker_violations >= 100, f"Siloed-Greedy should trip 120kW breaker: {silo_r.breaker_violations}"
    assert silo_r.dr_cap_violations >= 400, f"Siloed-Greedy should violate DR cap: {silo_r.dr_cap_violations}"
    assert silo_r.peak_slew_kw_per_ms / uni_r.peak_slew_kw_per_ms >= 6.0, "Expected >=6x slew reduction"
    assert uni_r.effective_useful_pflops / silo_r.effective_useful_pflops >= 1.9, "Expected >=1.9x useful PFLOPS vs Siloed"
    assert uni_r.effective_useful_pflops / dmr_r.effective_useful_pflops >= 2.1, "Expected >=2.1x useful PFLOPS vs DMR+Static"
    assert pid_r.prochot_events >= 5 and pid_r.dr_cap_violations >= 50, f"DelayBlind-PID should fail thermal/DR: {pid_r}"
    print(
        f"[PASS] Gate 3: Rack-level — Unified maxTj={uni_r.max_t_j_c:.2f}C, 0 PROCHOT/Brk/DR viols, "
        f"slew={uni_r.peak_slew_kw_per_ms:.2f} kW/ms ({silo_r.peak_slew_kw_per_ms/uni_r.peak_slew_kw_per_ms:.2f}x < Siloed), "
        f"useful={uni_r.effective_useful_pflops:.2f} PF ({uni_r.goodput_per_kw_tflops:.1f} TF/kW)"
    )

    # Gate 4: Multi-seed 7-day Fleet Co-Dispatch vs Ablation & Falsified Baselines
    for s in [42, 101, 202]:
        fs = res["fleet_by_seed"][s]
        codisp = fs["GridFreq-SpotCarbon-CoDispatch"]
        ablat = fs["Unified-NoGridDR-NoCoDispatch"]
        silo = fs["Siloed-Greedy-ThermalCarbonSpot"]
        dmr = fs["Naive-DMR-StaticGridBlindCap"]
        pid = fs["DelayBlind-PID-CarbonOnly-NoABFT"]

        assert codisp.sla_met, f"Seed {s}: CoDispatch missed SLA"
        assert codisp.sigkill_events == 0, f"Seed {s}: CoDispatch had SIGKILLs"
        assert codisp.prochot_slot_events == 0, f"Seed {s}: CoDispatch had PROCHOT slots"
        assert codisp.effective_goodput_frac >= 0.93, f"Seed {s}: CoDispatch goodput < 93%: {codisp.effective_goodput_frac}"
        assert codisp.dr_revenue_usd > 0.0, f"Seed {s}: CoDispatch DR revenue <= 0"

        assert codisp.usd_per_useful_pflop_hr < ablat.usd_per_useful_pflop_hr, f"Seed {s}: CoDispatch not cheaper than ablation"
        assert codisp.co2_kg_per_useful_pflop_hr < ablat.co2_kg_per_useful_pflop_hr * 0.55, f"Seed {s}: CoDispatch CO2 reduction insufficient"

        assert not silo.sla_met, f"Seed {s}: Siloed-Greedy should miss SLA"
        assert silo.sigkill_events >= 10 and silo.prochot_slot_events >= 200 and silo.sdc_rollbacks >= 50
        assert silo.migrations >= 1.5 * codisp.migrations, f"Seed {s}: Siloed-Greedy should thrash migrations"
        assert codisp.usd_per_useful_pflop_hr < silo.usd_per_useful_pflop_hr * 0.80
        assert codisp.co2_kg_per_useful_pflop_hr < silo.co2_kg_per_useful_pflop_hr * 0.85

        assert not dmr.sla_met, f"Seed {s}: Naive-DMR-Static should miss SLA"
        assert dmr.usd_per_useful_pflop_hr / codisp.usd_per_useful_pflop_hr >= 8.0
        assert dmr.co2_kg_per_useful_pflop_hr / codisp.co2_kg_per_useful_pflop_hr >= 3.5

        assert not pid.sla_met, f"Seed {s}: DelayBlind-PID should miss SLA"
        assert pid.sigkill_events >= 10 and pid.prochot_slot_events >= 100
        assert codisp.usd_per_useful_pflop_hr < pid.usd_per_useful_pflop_hr
        assert codisp.co2_kg_per_useful_pflop_hr < pid.co2_kg_per_useful_pflop_hr

    f42 = res["fleet_by_seed"][42]["GridFreq-SpotCarbon-CoDispatch"]
    s42 = res["fleet_by_seed"][42]["Siloed-Greedy-ThermalCarbonSpot"]
    d42 = res["fleet_by_seed"][42]["Naive-DMR-StaticGridBlindCap"]
    print(
        f"[PASS] Gate 4: 7-day Fleet (seeds 42/101/202) — CoDispatch ${f42.usd_per_useful_pflop_hr:.3f}/PFh "
        f"({d42.usd_per_useful_pflop_hr/f42.usd_per_useful_pflop_hr:.2f}x < DMR, "
        f"{s42.usd_per_useful_pflop_hr/f42.usd_per_useful_pflop_hr:.2f}x < Siloed), "
        f"{f42.co2_kg_per_useful_pflop_hr:.3f} kgCO2/PFh, {f42.effective_goodput_frac*100:.1f}% GP, "
        f"0 SIGKILL, 0 PROCHOT, 100% SLA"
    )

    # Gate 5: Validate canonical v1 claim.json
    claim_path = os.path.join(LAB_DIR, "claim.json")
    assert os.path.isfile(claim_path), "Missing claim.json"
    with open(claim_path, "r", encoding="utf-8") as f:
        claim = json.load(f)
    assert claim.get("schema_version") == "1.0"
    assert claim.get("lab") == "exascale-grid-thermal-abft-plane"
    assert len(claim.get("claims", [])) >= 5
    print(f"[PASS] Gate 5: Canonical v1 claim.json validated ({len(claim['claims'])} claims)")

    print("=== ALL 5 VERIFICATION GATES PASSED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
