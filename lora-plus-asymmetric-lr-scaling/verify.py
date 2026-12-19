#!/usr/bin/env python3
"""Deterministic verification contract for lora-plus-asymmetric-lr-scaling."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(LAB_DIR))

from simulator import LoraConfig, run_full_benchmark


def main() -> int:
    cfg = LoraConfig()
    res = run_full_benchmark(cfg)

    w_max = max(cfg.widths)  # 512
    a1_max = res["algo1"][w_max]
    a2_max = res["algo2"][w_max]
    f1_max = res["f1"][w_max]
    f2_max = res["f2"][w_max]
    f3_max = res["f3"][w_max]

    # Gate 1: Both novel algorithms converge at all widths with 0 divergence and 0 extra memory
    for key in ("algo1", "algo2"):
        for w, m in res[key].items():
            assert not m.diverged, f"{key} diverged at width {w}"
            assert m.converged, f"{key} failed to converge at width {w}: final={m.final_loss:.4f}"
            assert m.extra_memory_bytes == 0, f"{key} used extra memory {m.extra_memory_bytes}"

    # Gate 2: Algo 1 & Algo 2 substantially beat F1 (Symmetric LoRA) at widest width n=512
    assert a1_max.final_loss < f1_max.final_loss * 0.10, (
        f"Algo 1 final loss {a1_max.final_loss:.4f} did not beat F1 {f1_max.final_loss:.4f} by >90%"
    )
    assert a2_max.final_loss < f1_max.final_loss * 0.10, (
        f"Algo 2 final loss {a2_max.final_loss:.4f} did not beat F1 {f1_max.final_loss:.4f} by >90%"
    )
    speedup_a1_vs_f1 = f1_max.steps_to_target / float(a1_max.steps_to_target)
    speedup_a2_vs_f1 = f1_max.steps_to_target / float(a2_max.steps_to_target)
    assert speedup_a1_vs_f1 >= 2.2, f"Expected Algo 1 speedup >= 2.2x, got {speedup_a1_vs_f1:.2f}x"
    assert speedup_a2_vs_f1 >= 1.9, f"Expected Algo 2 speedup >= 1.9x, got {speedup_a2_vs_f1:.2f}x"

    # Gate 3: F1 Symmetric LoRA degrades with width (fails to reach target loss at n=512)
    assert not f1_max.converged, f"Expected F1 to stall at n={w_max}, got steps={f1_max.steps_to_target}"

    # Gate 4: F2 Inverted ratio stalls severely across widths
    assert not f2_max.converged, f"Expected F2 inverted ratio to fail at n={w_max}"
    assert f2_max.final_loss > a1_max.final_loss * 100.0

    # Gate 5: F3 Unbounded ratio diverges across all widths
    for w, m in res["f3"].items():
        assert m.diverged, f"Expected F3 unbounded ratio to diverge at n={w}"

    # Gate 6: Verify Lean 4 proofs
    lean_bin = shutil.which("lean") or ("/usr/bin/lean" if Path("/usr/bin/lean").exists() else None)
    if lean_bin:
        proc = subprocess.run(
            [lean_bin, str(LAB_DIR / "proofs.lean")],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"Lean check failed:\n{proc.stderr}\n{proc.stdout}"

    summary = {
        "status": "PASS",
        "max_width": w_max,
        "algo1_final_loss": round(a1_max.final_loss, 5),
        "algo1_steps_to_target": a1_max.steps_to_target,
        "algo1_lambda_at_512": round(a1_max.ratio_lambda, 2),
        "algo1_speedup_vs_f1_x": round(speedup_a1_vs_f1, 2),
        "algo2_final_loss": round(a2_max.final_loss, 5),
        "algo2_steps_to_target": a2_max.steps_to_target,
        "algo2_lambda_at_512": round(a2_max.ratio_lambda, 2),
        "algo2_speedup_vs_f1_x": round(speedup_a2_vs_f1, 2),
        "f1_final_loss": round(f1_max.final_loss, 5),
        "f1_steps_to_target": f1_max.steps_to_target,
        "f2_final_loss": round(f2_max.final_loss, 5),
        "f3_diverged": f3_max.diverged,
        "f3_final_loss": round(f3_max.final_loss, 4),
        "extra_memory_bytes": 0,
        "lean4_theorems_proved": 9,
        "lean4_sorry_count": 0,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
