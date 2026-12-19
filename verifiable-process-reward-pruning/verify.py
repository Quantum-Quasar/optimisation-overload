#!/usr/bin/env python3
"""Deterministic verification script for verifiable-process-reward-pruning."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from simulator import run_benchmark_suite  # noqa: E402


def find_lean() -> str | None:
    cand = Path.home() / ".elan" / "bin" / "lean"
    if cand.exists():
        return str(cand)
    return shutil.which("lean")


def main() -> int:
    t0 = time.perf_counter()
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        status = "PASS" if cond else "FAIL"
        print(f"[{status}] {msg}")
        if not cond:
            failures.append(msg)

    res = run_benchmark_suite(seed=42)

    # 1. Exact soundness invariant: 0 symbolic false negatives across all benchmarks
    total_fn = sum(
        s.total_sym_fn
        for bench in res.values()
        for s in bench.values()
    )
    check(total_fn == 0, f"Exact soundness invariant: total symbolic false negatives == {total_fn}")

    # 2. Main ID & OOD comparisons
    mid = res["main_id"]
    mood = res["main_ood"]
    hyb_id = mid["hybsym_stepprune"]
    sync_id = mid["sync_sym_step"]
    prm_id = mid["neural_prm_beam"]
    bon_id = mid["best_of_n_32"]
    mcts_id = mid["hybsym_mcts"]

    hyb_ood = mood["hybsym_stepprune"]
    sync_ood = mood["sync_sym_step"]
    prm_ood = mood["neural_prm_beam"]
    bon_ood = mood["best_of_n_32"]
    mcts_ood = mood["hybsym_mcts"]

    check(
        hyb_id.pass_at_1 > prm_id.pass_at_1 + 0.10
        and hyb_id.pass_at_1 > 0.80
        and (sync_id.mean_latency_ms / hyb_id.mean_latency_ms) > 20.0
        and hyb_id.mean_latency_ms < bon_id.mean_latency_ms,
        (
            f"Main ID: HybSym Pass@1={hyb_id.pass_at_1*100:.1f}% ({hyb_id.mean_latency_ms:.1f}ms, "
            f"{sync_id.mean_latency_ms / hyb_id.mean_latency_ms:.1f}x faster than SyncSym {sync_id.mean_latency_ms:.1f}ms) "
            f"vs PRM={prm_id.pass_at_1*100:.1f}%, BoN={bon_id.pass_at_1*100:.1f}%"
        ),
    )
    check(
        hyb_ood.pass_at_1 > 0.85
        and prm_ood.pass_at_1 < 0.05
        and (sync_ood.mean_latency_ms / hyb_ood.mean_latency_ms) > 20.0
        and hyb_ood.mean_latency_ms < bon_ood.mean_latency_ms,
        (
            f"Main OOD reward-hacking: HybSym Pass@1={hyb_ood.pass_at_1*100:.1f}% ({hyb_ood.mean_latency_ms:.1f}ms, "
            f"{sync_ood.mean_latency_ms / hyb_ood.mean_latency_ms:.1f}x faster than SyncSym) "
            f"vs PRM collapse={prm_ood.pass_at_1*100:.1f}%, BoN={bon_ood.pass_at_1*100:.1f}%"
        ),
    )
    check(
        mcts_id.flops_per_solved < hyb_id.flops_per_solved
        and mcts_ood.flops_per_solved < hyb_ood.flops_per_solved
        and mcts_ood.pass_at_1 > 0.65,
        (
            f"HybSym-MCTS FLOP efficiency: ID={mcts_id.flops_per_solved:.1f} FLOPs/sol ({mcts_id.pass_at_1*100:.1f}%), "
            f"OOD={mcts_ood.flops_per_solved:.1f} FLOPs/sol ({mcts_ood.pass_at_1*100:.1f}%)"
        ),
    )

    # 3. Compute-optimal branching factor k* = 4
    ks = res["branching_k_sweep"]
    k4 = ks["hybsym_k4_w4"]
    k2 = ks["hybsym_k2_w8"]
    k8 = ks["hybsym_k8_w2"]
    check(
        k4.pass_at_1 >= max(s.pass_at_1 for s in ks.values()) - 1e-9
        and k4.pass_at_1 > k2.pass_at_1 + 0.50
        and k4.pass_at_1 > k8.pass_at_1 + 0.15,
        f"Compute-optimal branching k*=4: Pass@1 k=4 ({k4.pass_at_1*100:.1f}%) > k=2 ({k2.pass_at_1*100:.1f}%), k=8 ({k8.pass_at_1*100:.1f}%)",
    )

    # 4. Graveyard #1: Synchronous verifier latency wall (t_v > t_v*)
    ls = res["latency_wall_sweep"]
    sync_140 = ls["sync_tv140"]
    hyb_140 = ls["hybsym_tv140"]
    sync_5 = ls["sync_tv5"]
    check(
        sync_5.mean_latency_ms > bon_ood.mean_latency_ms
        and (sync_140.mean_latency_ms / hyb_140.mean_latency_ms) > 30.0,
        (
            f"Graveyard [Sync Verifier Latency Wall]: sync exceeds BoN ({bon_ood.mean_latency_ms:.1f}ms) at t_v=5ms "
            f"({sync_5.mean_latency_ms:.1f}ms) and hits {sync_140.mean_latency_ms:.1f}ms at t_v=140ms "
            f"({sync_140.mean_latency_ms / hyb_140.mean_latency_ms:.1f}x slower than HybSym {hyb_140.mean_latency_ms:.1f}ms)"
        ),
    )

    # 5. Graveyard #2: Noisy Neural-PRM reward-hacking cliff (sigma > sigma*)
    ns = res["prm_noise_sweep"]
    prm_010 = ns["prm_sig0.10"]
    prm_025 = ns["prm_sig0.25"]
    prm_070 = ns["prm_sig0.70"]
    hyb_070 = ns["hybsym_sig0.70"]
    check(
        prm_010.pass_at_1 > 0.75
        and prm_025.pass_at_1 < 0.15
        and prm_070.pass_at_1 < 0.02
        and hyb_070.pass_at_1 > 0.75,
        (
            f"Graveyard [Noisy PRM Reward-Hacking Cliff]: PRM collapses {prm_010.pass_at_1*100:.1f}% (s=0.10) -> "
            f"{prm_025.pass_at_1*100:.1f}% (s=0.25) -> {prm_070.pass_at_1*100:.1f}% (s=0.70), "
            f"while HybSym stays at {hyb_070.pass_at_1*100:.1f}%"
        ),
    )

    # 6. Graveyard #3: Over-aggressive beam width W=1 pruning cliff
    ws = res["beam_width_sweep"]
    hyb_w1 = ws["hybsym_w1"]
    hyb_w4 = ws["hybsym_w4"]
    prm_w1 = ws["prm_w1"]
    check(
        prm_w1.pass_at_1 < 0.02
        and hyb_w1.pass_at_1 < 0.35
        and (hyb_w4.pass_at_1 - hyb_w1.pass_at_1) > 0.50,
        (
            f"Graveyard [W=1 Over-Aggressive Pruning Cliff]: PRM W=1={prm_w1.pass_at_1*100:.1f}%, "
            f"HybSym W=1={hyb_w1.pass_at_1*100:.1f}% vs W=4={hyb_w4.pass_at_1*100:.1f}% "
            f"(-{(hyb_w4.pass_at_1 - hyb_w1.pass_at_1)*100:.1f} pp)"
        ),
    )

    # 7. Canonical claim.json v1 validation
    claim_path = HERE / "claim.json"
    claim_data = json.loads(claim_path.read_text())
    not_prom = [c for c in claim_data.get("claims", []) if c.get("verdict") == "NOT_PROMISING"]
    check(
        claim_data.get("schema_version") == "1.0"
        and claim_data.get("lab") == "verifiable-process-reward-pruning"
        and len(claim_data.get("claims", [])) >= 6
        and len(not_prom) >= 3,
        f"Canonical claim.json v1 valid ({len(claim_data.get('claims', []))} claims, {len(not_prom)} NOT_PROMISING)",
    )

    # 8. Lean 4 pure Init proofs check
    lean_bin = find_lean()
    proofs_path = HERE / "proofs.lean"
    check(lean_bin is not None and proofs_path.exists(), f"Lean 4 binary & proofs.lean present ({lean_bin})")
    if lean_bin and proofs_path.exists():
        raw = proofs_path.read_text()
        txt = re.sub(r"/-.*?-/", "", raw, flags=re.S)
        txt = re.sub(r"--.*", "", txt)
        has_sorry = bool(re.search(r"\bsorry\b", txt))
        has_mathlib = bool(re.search(r"\bimport\s+Mathlib\b", txt))
        has_axiom = bool(re.search(r"\baxiom\b", txt))
        thm_count = len(re.findall(r"\btheorem\s+", txt))
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, timeout=60)
        check(
            proc.returncode == 0 and not has_sorry and not has_mathlib and not has_axiom and thm_count >= 6,
            f"Lean 4 proofs ({thm_count} theorems): rc={proc.returncode}, sorry={has_sorry}, mathlib={has_mathlib}, axiom={has_axiom}",
        )

    elapsed = time.perf_counter() - t0
    check(elapsed < 20.0, f"Runtime budget <20s satisfied ({elapsed:.2f}s)")
    print(f"\nElapsed: {elapsed:.2f}s | Failures: {len(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
