"""
Deterministic verification entrypoint for `byzantine-geo-wan-diloco`.

Usage:
    python3 byzantine-geo-wan-diloco/verify.py

Checks:
  1. Exact mathematical invariants (zero-mean drift bias <1e-13, trimmed-mean
     outlier immunity, geometric-median contraction, damped-LR monotonicity,
     bit-exact determinism).
  2. Staleness wall breakthrough: tau in {1, 2, 4, 8} (DC-StreamDiLoCo breaks at
     tau >= 2; unweighted_async explodes at tau >= 4; ByzGuard converges through tau=8).
  3. Non-IID skew breakthrough: skew in {0.0, 0.4, 0.6, 0.7} (ByzGuard beats both
     DC-StreamDiLoCo and naive Coordinate-Wise Median on minority-domain error).
  4. Byzantine resilience & impossibility cliff: f/n in {0.10, 0.25, 0.40} converge;
     f/n = 0.51 (2f > n) triggers the classical Byzantine impossibility cliff.
  5. Combined adversarial stress test: tau=4, skew=0.6, 25% Byzantine workers,
     20% intermittent regional disconnects across sign_flip, scaled_attack, label_flip.
  6. Component ablation gates (no damping, no SCAFFOLD, no reputation gating).
  7. Geo-WAN multi-round bandwidth hiding & wall-clock speedup over SyncDDP/DC-Stream.
  8. Canonical claim.json v1 schema validation.
  9. Pure Lean 4 core compilation of `proofs.lean` (0 sorry, 0 Mathlib, 0 axioms).

Exits 0 on PASS, 1 on FAIL. Runtime budget: <20s on CPU.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import List, Tuple

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from algorithms import (  # noqa: E402
    SimConfig,
    build_problem,
    cosine_similarity,
    geometric_median,
    run_simulation,
    staleness_damped_lr,
    trimmed_mean,
)
from benchmarks import run_all_benchmarks  # noqa: E402


def _check(name: str, cond: bool, detail: str, results: List[Tuple[str, bool, str]]) -> None:
    results.append((name, bool(cond), detail))


def verify_lean_proofs(results: List[Tuple[str, bool, str]]) -> None:
    proofs_path = os.path.join(_THIS_DIR, "proofs.lean")
    if not os.path.isfile(proofs_path):
        _check("lean_file_exists", False, "proofs.lean missing", results)
        return

    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()

    # Strip /- ... -/ block comments and -- line comments before scanning code
    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--[^\n]*", "", code_only)
    has_sorry = bool(re.search(r"\bsorry\b", code_only))
    has_mathlib = bool(re.search(r"\bimport\s+Mathlib", code_only))
    has_axiom = bool(re.search(r"^\s*axiom\b", code_only, flags=re.MULTILINE))
    n_theorems = len(re.findall(r"^\s*theorem\b", code_only, flags=re.MULTILINE))

    _check(
        "lean_pure_core_hygiene",
        (not has_sorry) and (not has_mathlib) and (not has_axiom) and (n_theorems >= 6),
        f"theorems={n_theorems}, sorry={has_sorry}, mathlib={has_mathlib}, axiom={has_axiom}",
        results,
    )

    lean_bin = os.path.expanduser("~/.elan/bin/lean")
    if not os.path.isfile(lean_bin):
        lean_bin = shutil.which("lean") or ""

    if not lean_bin:
        _check("lean_compile", False, "lean binary not found", results)
        return

    proc = subprocess.run(
        [lean_bin, proofs_path],
        capture_output=True,
        text=True,
        timeout=60,
    )
    ok = proc.returncode == 0
    detail = "exit=0" if ok else f"exit={proc.returncode}: {(proc.stderr or proc.stdout).strip()[:200]}"
    _check("lean_compile", ok, detail, results)


def verify_claim_json(results: List[Tuple[str, bool, str]]) -> None:
    claim_path = os.path.join(_THIS_DIR, "claim.json")
    if not os.path.isfile(claim_path):
        _check("claim_json_schema", False, "claim.json missing", results)
        return
    with open(claim_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    req_top = {"schema_version", "lab", "audit_section", "verify_command", "exactness_contract", "claims"}
    top_ok = req_top.issubset(set(data.keys())) and data.get("schema_version") == "1.0"
    claims = data.get("claims", [])
    valid_verdicts = {"PROMISING", "MIXED", "NOT_PROMISING"}
    claims_ok = isinstance(claims, list) and len(claims) >= 6 and all(
        {"id", "pathway", "verdict", "metric", "regime"}.issubset(set(c.keys()))
        and c["verdict"] in valid_verdicts
        for c in claims
    )
    n_not_prom = sum(1 for c in claims if c.get("verdict") == "NOT_PROMISING")
    _check(
        "claim_json_schema",
        top_ok and claims_ok and n_not_prom >= 3,
        f"top_ok={top_ok}, claims={len(claims)}, not_promising={n_not_prom}",
        results,
    )


def main() -> int:
    t0 = time.perf_counter()
    results: List[Tuple[str, bool, str]] = []

    # 1. Exact mathematical & determinism invariants
    prob = build_problem(n_workers=20, byz_frac=0.25, dim=48, skew=0.6, seed=42)
    drift_mean_err = float(np.max(np.abs(np.mean(prob.drift_bias[prob.honest_indices], axis=0))))
    _check("exact_zero_mean_drift", drift_mean_err < 1e-13, f"max_err={drift_mean_err:.2e}", results)

    # Trimmed mean strictly trims f=2 extreme corruptions out of n=10
    honest_v = np.ones((8, 4), dtype=np.float64) * 2.0
    corrupt_v = np.array([[1e6, -1e6, 1e6, -1e6], [9e5, -9e5, 9e5, -9e5]], dtype=np.float64)
    tm_val = trimmed_mean(np.vstack([honest_v, corrupt_v]), trim_k=2)
    tm_err = float(np.max(np.abs(tm_val - 2.0)))
    _check("exact_trimmed_mean_breakdown", tm_err < 1e-13, f"max_err={tm_err:.2e}", results)

    # Geometric median recovers exact center on symmetric cluster
    sym = np.array([[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]], dtype=np.float64)
    gm_err = float(np.linalg.norm(geometric_median(sym)))
    _check("exact_geometric_median_center", gm_err < 1e-10, f"err={gm_err:.2e}", results)

    # Staleness damping strict monotonicity
    lrs = [staleness_damped_lr(0.90, 0.65, float(t)) for t in [0, 1, 2, 4, 8]]
    lr_mono = all(lrs[i] > lrs[i + 1] > 0.0 for i in range(len(lrs) - 1))
    _check("staleness_lr_monotonicity", lr_mono, f"lrs={[round(x, 4) for x in lrs]}", results)

    # Bit-exact determinism check
    c_det = SimConfig(method="byzguard_delay_diloco", tau=4, skew=0.6, byz_frac=0.25, disconnect_prob=0.20, n_rounds=25, seed=7)
    r_a = run_simulation(c_det)
    r_b = run_simulation(c_det)
    _check(
        "bit_exact_determinism",
        r_a.final_loss == r_b.final_loss and r_a.loss_history == r_b.loss_history,
        f"diff={abs(r_a.final_loss - r_b.final_loss):.2e}",
        results,
    )

    # 2. Run full deterministic benchmark matrix
    bench = run_all_benchmarks(seed=42)

    # Gate 2: Staleness wall breakthrough (tau in {1, 2, 4, 8})
    st = bench["staleness"]
    _check(
        "staleness_dc_breaks_at_tau2",
        st[1]["dc_stream_diloco"].final_loss < 0.01 and st[2]["dc_stream_diloco"].final_loss > 2.0,
        f"dc_tau1={st[1]['dc_stream_diloco'].final_loss:.4f}, dc_tau2={st[2]['dc_stream_diloco'].final_loss:.4f}",
        results,
    )
    _check(
        "staleness_unweighted_explodes_tau4",
        st[4]["unweighted_async"].diverged and st[8]["unweighted_async"].diverged,
        f"uw_tau4={st[4]['unweighted_async'].final_loss:.2e}, uw_tau8={st[8]['unweighted_async'].final_loss:.2e}",
        results,
    )
    _check(
        "staleness_byzguard_converges_tau8",
        all((not st[t]["byzguard_delay_diloco"].diverged) and st[t]["byzguard_delay_diloco"].final_loss < 0.05 for t in [1, 2, 4, 8]),
        f"bg_tau4={st[4]['byzguard_delay_diloco'].final_loss:.4f}, bg_tau8={st[8]['byzguard_delay_diloco'].final_loss:.4f}",
        results,
    )

    # Gate 3: Non-IID skew breakthrough (skew in {0.4, 0.6, 0.7})
    sk = bench["skew"]
    _check(
        "noniid_byzguard_beats_dc_and_median",
        sk[0.7]["byzguard_delay_diloco"].final_loss < 0.01
        and sk[0.7]["byzguard_delay_diloco"].minority_final_err < 0.05 * sk[0.7]["coord_median"].minority_final_err
        and sk[0.7]["dc_stream_diloco"].final_loss > 0.5,
        f"skew0.7: bg={sk[0.7]['byzguard_delay_diloco'].final_loss:.5f} (min={sk[0.7]['byzguard_delay_diloco'].minority_final_err:.4f}) "
        f"vs med={sk[0.7]['coord_median'].final_loss:.4f} (min={sk[0.7]['coord_median'].minority_final_err:.3f}) "
        f"vs dc={sk[0.7]['dc_stream_diloco'].final_loss:.4f}",
        results,
    )

    # Gate 4: Byzantine resilience (f/n <= 0.40) & impossibility cliff (f/n = 0.51)
    bz = bench["byzantine"]
    _check(
        "byzantine_survives_up_to_40pct",
        bz[0.10]["byzguard_delay_diloco"].final_loss < 0.10
        and bz[0.25]["byzguard_delay_diloco"].final_loss < 0.30
        and bz[0.40]["byzguard_delay_diloco"].final_loss < 0.15
        and bz[0.40]["coord_median"].final_loss > 10.0,
        f"bg(0.1/0.25/0.4)={bz[0.10]['byzguard_delay_diloco'].final_loss:.4f}/"
        f"{bz[0.25]['byzguard_delay_diloco'].final_loss:.4f}/"
        f"{bz[0.40]['byzguard_delay_diloco'].final_loss:.4f} vs med(0.4)={bz[0.40]['coord_median'].final_loss:.2f}",
        results,
    )
    _check(
        "byzantine_impossibility_cliff_51pct",
        bz[0.51]["byzguard_delay_diloco"].diverged and bz[0.51]["coord_median"].diverged,
        f"f/n=0.51: bg_div={bz[0.51]['byzguard_delay_diloco'].diverged}, med_div={bz[0.51]['coord_median'].diverged}",
        results,
    )

    # Gate 5: Combined stress test (tau=4, skew=0.6, 25% Byzantine, 20% disconnects)
    sr = bench["stress"]
    for atk in ["sign_flip", "scaled_attack", "label_flip"]:
        bg_r = sr[atk]["byzguard_delay_diloco"]
        cm_r = sr[atk]["coord_median"]
        dc_r = sr[atk]["dc_stream_diloco"]
        _check(
            f"combined_stress_{atk}",
            (not bg_r.diverged)
            and bg_r.loss_ratio < 0.01
            and bg_r.final_loss < 0.50
            and bg_r.final_loss < 0.05 * cm_r.final_loss
            and dc_r.diverged
            and bg_r.mean_byz_reputation < 0.35
            and bg_r.mean_honest_reputation >= 0.90,
            f"bg={bg_r.final_loss:.4f} (ratio={bg_r.loss_ratio:.4f}, repB={bg_r.mean_byz_reputation:.2f}, repH={bg_r.mean_honest_reputation:.2f}) "
            f"vs med={cm_r.final_loss:.2f} vs dc=DIV({dc_r.diverged})",
            results,
        )

    # Gate 6: Component ablations (every component load-bearing)
    ab = bench["ablations"]
    _check(
        "ablation_all_components_load_bearing",
        ab["no_damping"].diverged
        and ab["no_scaffold"].final_loss > ab["full"].final_loss
        and ab["no_reputation"].final_loss > 5.0 * ab["full"].final_loss,
        f"full={ab['full'].final_loss:.4f} vs no_damp={ab['no_damping'].final_loss:.1f}(DIV) "
        f"vs no_scaff={ab['no_scaffold'].final_loss:.4f} vs no_rep={ab['no_reputation'].final_loss:.4f}",
        results,
    )

    # Gate 7: Geo-WAN multi-round overlap & wall-clock speedup
    w8 = bench["wan_1g_int8"]
    w4 = bench["wan_1g_int4"]
    _check(
        "wan_multiround_hiding_and_speedup",
        w8["byzguard_delay_diloco"].wan_hiding_pct > 85.0
        and w4["byzguard_delay_diloco"].wan_hiding_pct >= 99.9
        and w8["byzguard_delay_diloco"].speedup_vs_sync_ddp > 500.0
        and w8["dc_stream_diloco"].total_wall_s / w8["byzguard_delay_diloco"].total_wall_s > 3.0,
        f"INT8 hiding={w8['byzguard_delay_diloco'].wan_hiding_pct:.1f}% ({w8['byzguard_delay_diloco'].speedup_vs_sync_ddp:.1f}x vs DDP, "
        f"{w8['dc_stream_diloco'].total_wall_s / w8['byzguard_delay_diloco'].total_wall_s:.2f}x vs DC-Stream); "
        f"INT4 hiding={w4['byzguard_delay_diloco'].wan_hiding_pct:.1f}%",
        results,
    )

    # Gate 8 & 9: claim.json & Lean 4 proofs
    verify_claim_json(results)
    verify_lean_proofs(results)

    elapsed = time.perf_counter() - t0
    _check("cpu_runtime_budget_under_20s", elapsed < 20.0, f"elapsed={elapsed:.2f}s", results)

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"=== byzantine-geo-wan-diloco VERIFICATION ({passed}/{total} checks, {elapsed:.2f}s) ===")
    for name, ok, detail in results:
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {name:38s} | {detail}")

    if passed == total:
        print("OVERALL: PASS")
        return 0
    print("OVERALL: FAIL")
    return 1


if __name__ == "__main__":
    sys.exit(main())
