"""Deterministic verification entrypoint for `hardware-sidechannel-kv-timing/`.

Exits 0 on PASS, non-zero on FAIL. Zero wall-clock assertions.
Checks:
  1. Pure Lean 4.36.0 core proofs (`proofs.lean`, 0 sorry, 0 custom axioms, >= 12 theorems).
  2. Novel Algorithm 1 (`DeadlinePaced-ReclaimPrefixShield`): exact zero timing leakage
     (MI = 0.0 bits, ROC-AUC = 0.5000) while preserving 3.0769x GPU prefill QPS vs F1.
  3. Novel Algorithm 2 (`ObliviousBatch-SpecDecode-Pacer`): drives spec-decode draft-length
     MI from 2.1697 bits/step to 0.0000 bits/step (0.00% underflow at W=24, eta=0.15)
     while retaining 85.00% of spec-decode throughput (2.1985x vs F1 AR).
  4. Falsification of F1 (disabling optimizations), F2 (32.0x compute / 96.875% FLOP waste
     under global L_max padding), and F3 (uncalibrated jitter collapse to AUC > 0.99 at N=64).
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_all_benchmarks  # noqa: E402


def _strip_lean_comments(text: str) -> str:
    text = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    text = re.sub(r"--[^\n]*", "", text)
    return text


def check_lean_proofs() -> tuple[int, int]:
    lean_file = LAB_DIR / "proofs.lean"
    assert lean_file.exists(), "Missing proofs.lean"
    code = _strip_lean_comments(lean_file.read_text(encoding="utf-8"))

    assert re.search(r"\bsorry\b", code) is None, "Found `sorry` in proofs.lean"
    assert re.search(r"^\s*axiom\b", code, re.MULTILINE) is None, "Found custom `axiom` in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+[A-Za-z0-9_]+", code, re.MULTILINE)
    assert len(theorems) >= 12, f"Expected >= 12 theorems, found {len(theorems)}"

    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    assert os.path.exists(lean_bin), f"Lean binary not found at {lean_bin}"
    proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return len(theorems), 0


def main() -> int:
    n_theorems, n_sorry = check_lean_proofs()
    res = run_all_benchmarks(seed=20261218)

    # Gate 1: Unprotected prefix cache leaks fully; Algo 1 achieves exact zero leakage + >3x QPS vs F1
    assert res["unprot_prefix_mi_bits"] > 2.30
    assert res["unprot_prefix_auc"] == 1.0
    assert res["algo1_prefix_mi_bits"] == 0.0
    assert res["algo1_prefix_auc"] == 0.5
    assert res["algo1_gpu_qps_speedup_vs_f1_x"] > 3.07
    assert res["algo1_reclaimed_us_at_75pct_hit"] == 13824.0

    # Gate 2: K-bucket privacy-latency Pareto monotonicity
    assert res["pareto_k1_mi_bits"] < res["pareto_k2_mi_bits"] < res["pareto_k4_mi_bits"]
    assert res["pareto_k1_avg_pad_frac"] > res["pareto_k2_avg_pad_frac"] > res["pareto_k4_avg_pad_frac"]

    # Gate 3: Algo 2 (`ObliviousBatch-SpecDecode-Pacer`) zero leakage + 85% throughput retention
    assert res["unprot_spec_mi_bits"] > 2.10
    assert res["algo2_spec_mi_bits"] == 0.0
    assert res["algo2_underflow_prob"] == 0.0
    assert res["algo2_spec_speedup_vs_f1_x"] > 2.19
    assert res["algo2_throughput_retention_pct"] >= 84.99
    assert res["naive_worst_case_pace_speedup_vs_f1_x"] < 1.0

    # Gate 4: Falsification of F2 (32x compute inflation, 96.875% waste) and F3 (jitter collapse at N=64)
    assert res["f2_short_l256_compute_inflation_x"] == 32.0
    assert res["f2_short_l256_wasted_flop_pct"] == 96.875
    assert res["f3_jitter_auc_n1"] < 0.70
    assert res["f3_jitter_auc_n64"] > 0.99

    # Gate 5: Verify claim.json schema
    claim_path = LAB_DIR / "claim.json"
    assert claim_path.exists(), "Missing claim.json"
    claim = json.loads(claim_path.read_text(encoding="utf-8"))
    assert claim["schema_version"] == "1.0"
    assert claim["lab"] == "hardware-sidechannel-kv-timing"
    assert len(claim["claims"]) >= 5

    print("PASS: hardware-sidechannel-kv-timing")
    print(f"  Lean 4.36.0 theorems verified : {n_theorems} (sorry={n_sorry})")
    print(f"  Prefix KV-Hit (Unprot vs A1)  : MI={res['unprot_prefix_mi_bits']:.4f} -> {res['algo1_prefix_mi_bits']:.4f} bits, AUC={res['unprot_prefix_auc']:.4f} -> {res['algo1_prefix_auc']:.4f}")
    print(f"  Algo 1 GPU QPS vs F1 (75% hit): {res['algo1_gpu_qps_speedup_vs_f1_x']:.4f}x ({res['algo1_reclaimed_us_at_75pct_hit']:.0f} us reclaimed/req)")
    print(f"  Spec-Decode (Unprot vs A2)    : MI={res['unprot_spec_mi_bits']:.4f} -> {res['algo2_spec_mi_bits']:.4f} bits/step, speedup={res['algo2_spec_speedup_vs_f1_x']:.4f}x vs F1 ({res['algo2_throughput_retention_pct']:.2f}% retention)")
    print(f"  F2 Global L_max=8192 (L=256)  : {res['f2_short_l256_compute_inflation_x']:.1f}x compute blowup ({res['f2_short_l256_wasted_flop_pct']:.3f}% FLOPs wasted)")
    print(f"  F3 Uncalibrated Jitter Attack : ROC-AUC={res['f3_jitter_auc_n1']:.4f} (N=1) -> {res['f3_jitter_auc_n64']:.4f} (N=64 averaging collapse)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
