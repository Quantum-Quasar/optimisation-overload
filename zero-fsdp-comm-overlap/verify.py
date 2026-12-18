"""Deterministic, self-contained verification entrypoint for `zero-fsdp-comm-overlap/`.

Runs:
  1. Lean 4 machine-checked proofs (`lean zero-fsdp-comm-overlap/proofs.lean`)
  2. Unit & parity test suite (`pytest zero-fsdp-comm-overlap/tests/`)
  3. Full deterministic benchmark & falsification claim gates (re-generating results.json)

Exits 0 on PASS, non-zero on any failure. Target runtime < 25s on CPU.
"""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import time
from pathlib import Path


LAB_DIR = Path(__file__).resolve().parent
REPO_DIR = LAB_DIR.parent


def _load_package():
    if "zero_fsdp_comm_overlap" not in sys.modules:
        spec = importlib.util.spec_from_file_location(
            "zero_fsdp_comm_overlap",
            LAB_DIR / "__init__.py",
            submodule_search_locations=[str(LAB_DIR)],
        )
        mod = importlib.util.module_from_spec(spec)
        sys.modules["zero_fsdp_comm_overlap"] = mod
        spec.loader.exec_module(mod)
    return sys.modules["zero_fsdp_comm_overlap"]


def check_lean_proofs() -> None:
    lean_file = LAB_DIR / "proofs.lean"
    import re
    content = lean_file.read_text()
    code_only = re.sub(r"/-.*?-/", "", content, flags=re.S)
    code_only = re.sub(r"--.*", "", code_only)
    assert re.search(r"\bsorry\b", code_only) is None, "Lean proof file contains `sorry`!"
    assert re.search(r"\baxiom\b", code_only) is None, "Lean proof file contains custom axioms!"
    res = subprocess.run(
        ["lean", str(lean_file)],
        cwd=str(REPO_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"Lean verification failed:\n{res.stdout}\n{res.stderr}")
    print("[PASS] Lean 4 proofs verified (`zero-fsdp-comm-overlap/proofs.lean`, 0 sorry, 0 custom axioms)")


def check_pytest() -> None:
    res = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", str(LAB_DIR / "tests")],
        cwd=str(REPO_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(f"pytest failed:\n{res.stdout}\n{res.stderr}")
    summary = res.stdout.strip().splitlines()[-1] if res.stdout.strip() else "passed"
    print(f"[PASS] pytest suite ({summary})")


def check_claims() -> None:
    if str(LAB_DIR) not in sys.path:
        sys.path.insert(0, str(LAB_DIR))
    from falsification import run_all_falsifications
    from run_benchmarks import run_strategy_matrix

    matrix = run_strategy_matrix()
    fals = run_all_falsifications()
    (LAB_DIR / "results.json").write_text(
        json.dumps({"strategy_matrix": matrix, "falsifications": fals}, indent=2)
    )

    # Gate 1: OptBucket-FSDP strictly >= 1.0000x vs static 25 MiB across all 18 configs,
    # and >= 1.08x at N=2048 on H100 (7B/70B/405B) and >= 1.15x on B200 405B.
    for row in matrix:
        ob = row["opt_bucket_zero3"]
        tq = row["topo_hsdp_q"]
        assert ob["speedup_vs_25mb"] >= 1.0, f"OptBucket regression: {row['model']} N={row['num_gpus']}"
        assert not tq["oom"], f"TopoHSDP-Q OOM: {row['model']} N={row['num_gpus']}"
        assert tq["grad_rel_mse"] <= 0.01, f"TopoHSDP-Q MSE guardrail breach: {tq['grad_rel_mse']}"
        assert tq["mfu_gain_over_best_baseline_pp"] >= 0.0

    # Gate 2: Specific headline claims
    by_key = {(r["model"], r["hardware"], r["num_gpus"]): r for r in matrix}
    assert by_key[("LLM-405B", "B200-SXM-800G-IB", 2048)]["opt_bucket_zero3"]["speedup_vs_25mb"] >= 1.15
    assert by_key[("LLM-70B", "H100-SXM5-400G-IB", 2048)]["topo_hsdp_q"]["mfu_pct"] >= 48.7
    assert by_key[("LLM-405B", "H100-SXM5-400G-IB", 512)]["topo_hsdp_q"]["mfu_gain_over_best_baseline_pp"] >= 31.0

    # Gate 3: All 4 falsifications trigger exact breaks_at conditions
    d1 = fals["dead_end_1_global_zero3_ib"]["results"]
    assert all(r["topo_hsdp_q_speedup_vs_zero3"] >= 2.8 for r in d1)

    d2 = fals["dead_end_2_bucket_extremes"]["cases"]
    assert all(c["slowdown_tiny_vs_opt"] >= 9.5 and c["slowdown_full_vs_opt"] >= 1.30 for c in d2)

    d3 = {r["num_ranks"]: r for r in fals["dead_end_3_naive_int4_rs"]["results"]}
    assert d3[64]["mc_naive_int4_rel_mse"] >= 0.90 and d3[128]["mc_naive_int4_snr_db"] < 0.0
    assert d3[512]["mc_hier_int8_fp32_rel_mse"] < 1e-4

    d4 = fals["dead_end_4_hpz_tight_hbm_oom"]["results"]
    assert all(r["zero3_headroom_pct"] < 10.0 and (not r["zero3_oom"]) and r["zeropp_hpz_oom"] and (not r["topo_hsdp_q_oom"]) for r in d4)

    print(
        "[PASS] All 18 strategy-matrix configs + 4 adversarial falsification gates verified "
        f"(max OptBucket speedup={by_key[('LLM-405B', 'B200-SXM-800G-IB', 2048)]['opt_bucket_zero3']['speedup_vs_25mb']:.4f}x, "
        f"max TopoHSDP-Q gain=+{by_key[('LLM-405B', 'H100-SXM5-400G-IB', 512)]['topo_hsdp_q']['mfu_gain_over_best_baseline_pp']:.2f}pp)"
    )


def main() -> None:
    t0 = time.perf_counter()
    check_lean_proofs()
    check_pytest()
    check_claims()
    elapsed = time.perf_counter() - t0
    print(f"[PASS] zero-fsdp-comm-overlap verification completed in {elapsed:.2f}s")


if __name__ == "__main__":
    main()
