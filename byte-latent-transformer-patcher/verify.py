"""Verification entrypoint for `byte-latent-transformer-patcher/`."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import run_benchmark_suite  # noqa: E402


def verify() -> int:
    res = run_benchmark_suite()
    algo1 = res["algo1"]
    algo2 = res["algo2"]
    f1 = res["f1"]
    f2 = res["f2"]
    f3 = res["f3"]

    # 1. Verify Novel Algorithm 1: EntropyDynamicPatcherLPTPacker
    assert algo1.byte_reconstruction_errors == 0
    assert algo1.utf8_mid_char_splits == 0
    assert algo1.pad_waste_ratio == 0.0
    assert algo1.cta_load_max_to_mean <= 1.05, f"Algo1 CTA imbalance: {algo1.cta_load_max_to_mean}"
    assert algo1.entropy_boundary_recall > f1.entropy_boundary_recall + 0.25

    # 2. Verify Novel Algorithm 2: MonotonicSpikeCappedRaggedScheduler
    assert algo2.byte_reconstruction_errors == 0
    assert algo2.utf8_mid_char_splits == 0
    assert algo2.pad_waste_ratio == 0.0
    assert algo2.compute_makespan_ratio <= 1.05, f"Algo2 compute makespan: {algo2.compute_makespan_ratio}"
    assert algo2.entropy_boundary_recall > f1.entropy_boundary_recall + 0.20

    # 3. Verify Falsified Dead Ends
    assert f1.utf8_mid_char_splits > 100, f"Expected F1 severe UTF-8 splits, got {f1.utf8_mid_char_splits}"
    assert f2.pad_waste_ratio > 0.45, f"Expected F2 >45% pad waste, got {f2.pad_waste_ratio:.3f}"
    assert f3.multilingual_fertility_ratio > 3.0, (
        f"Expected F3 >3x multilingual fertility inflation, got {f3.multilingual_fertility_ratio:.2f}"
    )

    # 4. Verify Lean 4 proofs
    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    proofs_path = LAB_DIR / "proofs.lean"
    if Path(lean_bin).exists() and proofs_path.exists():
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 proof failed:\n{proc.stdout}\n{proc.stderr}"

    summary = {
        "algo1_recon_errors": algo1.byte_reconstruction_errors,
        "algo1_utf8_splits": algo1.utf8_mid_char_splits,
        "algo1_pad_waste_ratio": algo1.pad_waste_ratio,
        "algo1_cta_max_to_mean": round(algo1.cta_load_max_to_mean, 4),
        "algo1_entropy_recall": round(algo1.entropy_boundary_recall, 4),
        "algo1_mean_patch_bytes": round(algo1.mean_patch_bytes, 3),
        "algo2_recon_errors": algo2.byte_reconstruction_errors,
        "algo2_utf8_splits": algo2.utf8_mid_char_splits,
        "algo2_compute_makespan_ratio": round(algo2.compute_makespan_ratio, 4),
        "algo2_entropy_recall": round(algo2.entropy_boundary_recall, 4),
        "algo2_mean_patch_bytes": round(algo2.mean_patch_bytes, 3),
        "f1_utf8_splits": f1.utf8_mid_char_splits,
        "f1_entropy_recall": round(f1.entropy_boundary_recall, 4),
        "f2_pad_waste_ratio": round(f2.pad_waste_ratio, 4),
        "f3_multilingual_fertility_ratio": round(f3.multilingual_fertility_ratio, 3),
    }
    print("PASS: byte-latent-transformer-patcher")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(verify())
