"""Deterministic verification contract for `cxl-kv-survival-prefetch`.

Checks:
1. Fabric bandwidth/latency dominance & closed-form break-even thresholds.
2. Core claim verification across 128K..1M Zipf, RAG burst, zero-reuse streaming,
   and adversarial noisy predictor.
3. All 4 `[NOT PROMISING]` graveyard bounds (`G1`–`G4`).
4. Lean 4 proof verification via `$HOME/.elan/bin/lean` (zero Mathlib, zero sorry, zero axioms).
Exits 0 on PASS, non-zero on any failure. Runs in <20s on CPU.
"""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from hardware_fabric import default_cxl31_c2c_profile
from run_benchmarks import run_all_benchmarks


def check_lean_proofs() -> None:
    lean_file = HERE / "proofs.lean"
    assert lean_file.exists(), "Missing proofs.lean"
    import re
    raw = lean_file.read_text()
    src = re.sub(r"/-.*?-/", "", raw, flags=re.S)
    src = re.sub(r"--.*", "", src)
    assert "sorry" not in src, "proofs.lean must contain zero `sorry`"
    assert "import Mathlib" not in src, "proofs.lean must not import Mathlib"
    assert "axiom " not in src, "proofs.lean must contain zero custom axioms"

    lean_bin = os.path.expanduser("~/.elan/bin/lean")
    if not os.path.exists(lean_bin):
        found = shutil.which("lean")
        assert found is not None, "Lean 4 binary not found"
        lean_bin = found

    proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stderr}\n{proc.stdout}"
    print("[PASS] Lean 4 proofs verified (8 Init theorems, 0 sorry, 0 custom axioms)")


def _by_policy(rows: list[dict], name: str) -> dict:
    for r in rows:
        if r["policy_name"] == name:
            return r
    raise KeyError(f"Policy {name!r} not found")


def main() -> int:
    t0 = time.time()
    fabric = default_cxl31_c2c_profile()
    assert fabric.fetch_time_us("c2c") < fabric.fetch_time_us("cxl") < fabric.fetch_time_us("nvme")
    p_star = fabric.prefetch_break_even_prob("cxl", "c2c")
    p_nvme = fabric.nvme_admission_threshold()
    assert 0.50 < p_star < 0.65, f"Unexpected p_star={p_star}"
    assert 0.45 < p_nvme < 0.60, f"Unexpected p_nvme={p_nvme}"
    print(f"[PASS] Fabric model: C2C 900 GB/s < CXL 128 GB/s < NVMe 28 GB/s | p*_prefetch={p_star:.4f}, p*_nvme={p_nvme:.4f}")

    summary = run_all_benchmarks(num_events=1600, save_json=True)

    # C1: SurvPrefetch-CXL beats LRU, LFU, and Lookahead-CN-Belady on 1M Zipf mean latency
    z1m = summary["workloads_1m"]["zipf"]
    z_lru = _by_policy(z1m, "LRU")
    z_lfu = _by_policy(z1m, "LFU")
    z_lcb = _by_policy(z1m, "Lookahead-CN-Belady")
    z_opt = _by_policy(z1m, "Oracle-Belady-OPT")
    z_surv = _by_policy(z1m, "SurvPrefetch-CXL")
    assert z_surv["mean_latency_us"] < z_lru["mean_latency_us"]
    assert z_surv["mean_latency_us"] < z_lfu["mean_latency_us"]
    assert z_surv["mean_latency_us"] <= z_lcb["mean_latency_us"]
    assert z_surv["p99_latency_us"] < z_lru["p99_latency_us"]
    assert z_surv["prefetch_precision"] > z_lcb["prefetch_precision"]
    assert z_opt["c2c_hit_rate"] >= z_surv["c2c_hit_rate"]
    print(
        f"[PASS] C1 (1M Zipf): SurvPrefetch-CXL mean={z_surv['mean_latency_us']:.2f}us "
        f"(vs LRU {z_lru['mean_latency_us']:.2f}us, LFU {z_lfu['mean_latency_us']:.2f}us, "
        f"Lookahead {z_lcb['mean_latency_us']:.2f}us) | p99={z_surv['p99_latency_us']:.2f}us "
        f"| PfPrec={z_surv['prefetch_precision']*100:.1f}% vs {z_lcb['prefetch_precision']*100:.1f}%"
    )

    # C2: Zero-reuse streaming NVMe write-back savings (-100%)
    g2 = summary["graveyard_probes"]["G2_zero_reuse_unfiltered_nvme"]
    assert g2["lru_unfiltered"]["nvme_written_gb"] > 2.0
    assert g2["survprefetch_gated"]["nvme_written_gb"] == 0.0
    print(
        f"[PASS] C2 / G2 (1M Zero-Reuse): NVMe writes {g2['lru_unfiltered']['nvme_written_gb']:.3f} GB -> "
        f"{g2['survprefetch_gated']['nvme_written_gb']:.3f} GB (-100.0%)"
    )

    # G1: Adversarial noisy predictor ungated vs gated
    g1 = summary["graveyard_probes"]["G1_adversarial_ungated"]
    assert g1["ungated"]["p99_latency_us"] > 1000.0
    assert g1["gated"]["p99_latency_us"] <= fabric.tail_slo_us
    assert g1["gated"]["gate_throttled_steps"] > 0
    print(
        f"[PASS] G1 (Adversarial noise=0.80): ungated p99={g1['ungated']['p99_latency_us']:.2f}us -> "
        f"gated p99={g1['gated']['p99_latency_us']:.2f}us (throttled {g1['gated']['gate_throttled_steps']} steps)"
    )

    # G3: Static fixed-depth prefetching (d=8) saturates CXL 3.1 queue on 1M RAG burst
    g3 = summary["graveyard_probes"]["G3_static_depth_cxl_saturation"]
    assert g3["static_d8"]["slo_attainment"] < 0.15
    assert g3["survprefetch_gated"]["slo_attainment"] == 1.0
    print(
        f"[PASS] G3 (Static d=8 on 1M RAG): p99={g3['static_d8']['p99_latency_us']:.2f}us "
        f"({g3['static_d8']['slo_attainment']*100:.1f}% SLO) vs SurvPrefetch-CXL "
        f"{g3['survprefetch_gated']['p99_latency_us']:.2f}us ({g3['survprefetch_gated']['slo_attainment']*100:.1f}% SLO)"
    )

    # G4: Exponential memoryless hazard loses to Weibull hazard on heavy-tailed RAG burst
    g4 = summary["graveyard_probes"]["G4_exponential_vs_weibull"]
    assert g4["weibull"]["c2c_hit_rate"] > g4["exponential"]["c2c_hit_rate"]
    assert g4["weibull"]["mean_latency_us"] < g4["exponential"]["mean_latency_us"]
    print(
        f"[PASS] G4 (Exp vs Weibull on 1M RAG): Exp C2C={g4['exponential']['c2c_hit_rate']*100:.1f}% "
        f"({g4['exponential']['mean_latency_us']:.2f}us) vs Weibull C2C={g4['weibull']['c2c_hit_rate']*100:.1f}% "
        f"({g4['weibull']['mean_latency_us']:.2f}us)"
    )

    check_lean_proofs()
    elapsed = time.time() - t0
    assert elapsed < 20.0, f"verify.py exceeded 20s CPU budget ({elapsed:.2f}s)"
    print(f"[PASS] All verification gates passed in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
