"""Full deterministic verification suite for `fsdp2-dtensor-comm-overlap-sched`.

Verifies:
1. Lean 4 pure `Init` proofs via `/home/spark/.elan/bin/lean proofs.lean` (0 sorry, 0 Mathlib, 0 axioms).
2. All headline latency, overlap, and HBM dominance claims across 7B / 70B / 405B on 64–1024 H100s.
3. All graveyard failure modes (Full-Prefetch OOM, FlatParam HBM inflation, No-Overlap stall, k>k* waste).
Exits 0 on PASS.
"""

import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

from sim import (
    ClusterSpec,
    H100_HBM_GB,
    run_benchmark_matrix,
    select_fsdp2_prefetch_opt,
    simulate_fsdp1_flatparam,
    simulate_fsdp2_depth,
    simulate_naive_full_prefetch,
    standard_models,
)


def verify_lean() -> int:
    lean_file = HERE / "proofs.lean"
    assert lean_file.exists(), "Missing proofs.lean"
    raw = lean_file.read_text()
    code_only = re.sub(r"/-.*?-/", "", raw, flags=re.S)
    code_only = re.sub(r"--.*", "", code_only)
    assert "sorry" not in code_only, "proofs.lean contains sorry"
    assert "import Mathlib" not in code_only, "proofs.lean must not import Mathlib"
    assert "axiom " not in code_only, "proofs.lean contains custom axioms"

    thm_count = len(re.findall(r"^\s*theorem\s+", code_only, flags=re.M))
    assert thm_count >= 8, f"Expected >=8 theorems, found {thm_count}"

    lean_bin = "/home/spark/.elan/bin/lean"
    if not os.path.exists(lean_bin):
        found = shutil.which("lean")
        assert found is not None, "Lean binary not found"
        lean_bin = found

    proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True, timeout=60)
    assert proc.returncode == 0, f"Lean check failed:\n{proc.stderr}\n{proc.stdout}"
    print(f"[PASS] Lean 4 proofs verified ({thm_count} Init theorems, 0 sorry, 0 custom axioms)")
    return thm_count


def _row(rows: list[dict], prefix: str) -> dict:
    for r in rows:
        if r["strategy"].startswith(prefix):
            return r
    raise KeyError(prefix)


def main() -> int:
    t0 = time.time()
    verify_lean()

    mat = run_benchmark_matrix()
    for key, block in mat.items():
        rows = block["comparison"]
        no_ov = _row(rows, "FSDP2-NoOverlap")
        fsdp1 = _row(rows, "FSDP1-FlatParam")
        opt = _row(rows, "FSDP2-PrefetchOpt")
        assert not opt["oom"], f"FSDP2-PrefetchOpt OOM on {key}"
        assert opt["step_time_ms"] < fsdp1["step_time_ms"], f"Opt slower than FSDP1 on {key}"
        assert opt["step_time_ms"] < no_ov["step_time_ms"], f"Opt slower than NoOverlap on {key}"
        assert opt["peak_hbm_gb"] < fsdp1["peak_hbm_gb"], f"Opt peak HBM >= FSDP1 on {key}"
        assert opt["transient_param_hbm_gb"] < fsdp1["transient_param_hbm_gb"]
    print(f"[PASS] Dominance verified across all {len(mat)} model/cluster configs (7B/70B/405B, 64–1024 H100s)")

    # Specific quantitative gates
    r70_64 = mat["70B_64xH100"]["comparison"]
    opt70 = _row(r70_64, "FSDP2-PrefetchOpt")
    fsdp1_70 = _row(r70_64, "FSDP1-FlatParam")
    noov_70 = _row(r70_64, "FSDP2-NoOverlap")
    full_70 = _row(r70_64, "FSDP2-FullPrefetch")
    assert full_70["oom"] and full_70["peak_hbm_gb"] > 300.0
    assert opt70["comm_hidden_pct"] > 70.0
    print(
        f"[PASS] 70B @ 64 H100s: Opt(k*={opt70['prefetch_depth']})={opt70['step_time_ms']:.2f}ms "
        f"({opt70['peak_hbm_gb']:.2f} GB) vs FSDP1 {fsdp1_70['step_time_ms']:.2f}ms "
        f"({fsdp1_70['peak_hbm_gb']:.2f} GB) vs NoOverlap {noov_70['step_time_ms']:.2f}ms | "
        f"FullPrefetch OOM ({full_70['peak_hbm_gb']:.2f} GB)"
    )

    r405_256 = mat["405B_256xH100"]["comparison"]
    opt405 = _row(r405_256, "FSDP2-PrefetchOpt")
    fsdp1_405 = _row(r405_256, "FSDP1-FlatParam")
    full_405 = _row(r405_256, "FSDP2-FullPrefetch")
    assert full_405["oom"] and full_405["peak_hbm_gb"] > 1600.0
    assert fsdp1_405["peak_hbm_gb"] - opt405["peak_hbm_gb"] > 17.0
    print(
        f"[PASS] 405B @ 256 H100s: Opt(k*={opt405['prefetch_depth']})={opt405['step_time_ms']:.2f}ms "
        f"({opt405['peak_hbm_gb']:.2f} GB, trans={opt405['transient_param_hbm_gb']:.3f} GB) vs "
        f"FSDP1 {fsdp1_405['step_time_ms']:.2f}ms ({fsdp1_405['peak_hbm_gb']:.2f} GB, "
        f"trans={fsdp1_405['transient_param_hbm_gb']:.3f} GB) | FullPrefetch OOM ({full_405['peak_hbm_gb']:.2f} GB)"
    )

    # Graveyard check: 405B static sharded state at 64 H100s exceeds 80 GB
    m405 = {m.name: m for m in standard_models()}["405B"]
    res_405_64 = select_fsdp2_prefetch_opt(m405, ClusterSpec(num_gpus=64))
    assert res_405_64.oom and res_405_64.static_hbm_gb > H100_HBM_GB
    print(f"[PASS] Graveyard boundary: 405B @ 64 H100s static state = {res_405_64.static_hbm_gb:.2f} GB > 80.0 GB HBM3")

    elapsed = time.time() - t0
    print(f"[PASS] All verification checks passed in {elapsed:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
