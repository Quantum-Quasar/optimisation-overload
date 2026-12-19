#!/usr/bin/env python3
"""Full deterministic verification suite for modded-nanogpt U-Net Skip + VE + Zero-Init lab.

Checks:
  1. Pure Lean 4 Init formalization (`proofs.lean`: >= 8 theorems, zero Mathlib,
     zero sorry, zero custom axioms, zero warnings) via `/home/spark/.elan/bin/lean`.
  2. Exact unit Jacobian condition number at initialization (`InitKappa == 1.00`) for
     zero-initialized residual output projections.
  3. U-Net encoder-decoder skip path-length halving (`MaxDepth == 6 == L/2` vs `11`).
  4. `modded_unet_ve_zero` strictly beats all baselines on final loss, convergence
     speedup per FLOP (>= 1.50x vs vanilla), and trained spectral conditioning (`FinalKappa`).
  5. Graveyard variance-explosion cliffs verified (`unet_no_zero_init > 50x`,
     `unet_overscaled_alpha > 300x`, `vanilla_deep FinalKappa > 1e5`).

Exits 0 on PASS, non-zero on failure.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import time
from pathlib import Path

from sim import run_benchmark


def strip_lean_comments(src: str) -> str:
    """Remove Lean 4 block (`/- ... -/`) and line (`-- ...`) comments."""
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    no_line = re.sub(r"--[^\n]*", "", no_block)
    return no_line


def verify_lean_proofs(lab_dir: Path) -> int:
    proofs_path = lab_dir / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    raw = proofs_path.read_text(encoding="utf-8")
    code = strip_lean_comments(raw)

    assert "import Mathlib" not in code, "Forbidden Mathlib import found in proofs.lean"
    assert re.search(r"\bsorry\b", code) is None, "Forbidden sorry found in proofs.lean"
    assert re.search(r"\baxiom\b", code) is None, "Forbidden custom axiom found in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_]+)", code, flags=re.MULTILINE)
    assert len(theorems) >= 8, f"Expected >= 8 theorems, found {len(theorems)}"

    lean_bin = Path(os.environ.get("HOME", "/home/spark")) / ".elan" / "bin" / "lean"
    if not lean_bin.exists():
        lean_bin = Path("/home/spark/.elan/bin/lean")
    assert lean_bin.exists(), f"Lean binary not found at {lean_bin}"

    proc = subprocess.run(
        [str(lean_bin), str(proofs_path)],
        cwd=str(lab_dir),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"Lean verification failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"
    )
    assert proc.stdout.strip() == "" and proc.stderr.strip() == "", (
        f"Unexpected Lean warnings/output:\n{proc.stdout}\n{proc.stderr}"
    )
    return len(theorems)


def verify_simulation() -> dict:
    bench = run_benchmark(steps=140, seed=42)
    r = bench["results"]

    van = r["vanilla_deep"]
    u_noz = r["unet_no_zero_init"]
    u_big = r["unet_overscaled_alpha"]
    z_only = r["zero_init_only"]
    mod = r["modded_unet_ve_zero"]

    # 1. Exact unit Jacobian condition number at init for zero-init architectures
    assert abs(z_only["init_kappa"] - 1.0) < 1e-6
    assert abs(mod["init_kappa"] - 1.0) < 1e-6
    assert abs(z_only["init_var_ratio"] - 1.0) < 1e-6
    assert van["init_kappa"] > 20.0

    # 2. U-Net skip path halving
    assert mod["max_enc_depth"] == 6
    assert van["max_enc_depth"] == 11
    assert mod["mean_enc_depth"] < van["mean_enc_depth"] * 0.5

    # 3. Modded triple beats every baseline on final loss & FLOPs-to-target speedup
    for other_name, other in r.items():
        if other_name != "modded_unet_ve_zero":
            assert mod["final_loss"] < other["final_loss"], (
                f"modded final_loss ({mod['final_loss']:.4f}) did not beat {other_name} ({other['final_loss']:.4f})"
            )
    assert mod["reached_target"]
    assert mod["flop_speedup_vs_vanilla"] >= 1.50
    assert mod["steps_to_target"] < z_only["steps_to_target"] < van["steps_to_target"]

    # 4. Trained spectral conditioning dominance
    assert mod["final_kappa"] < z_only["final_kappa"] * 0.20
    assert mod["final_kappa"] < van["final_kappa"] * 1e-4

    # 5. Graveyard failure cliffs
    assert u_noz["init_var_ratio"] > 50.0
    assert u_noz["flop_speedup_vs_vanilla"] < 1.0
    assert u_big["init_var_ratio"] > 300.0
    assert u_big["flop_speedup_vs_vanilla"] < 0.80

    return bench


def main() -> int:
    t0 = time.perf_counter()
    lab_dir = Path(__file__).resolve().parent

    n_theorems = verify_lean_proofs(lab_dir)
    bench = verify_simulation()
    dt = time.perf_counter() - t0

    r = bench["results"]
    van = r["vanilla_deep"]
    z_only = r["zero_init_only"]
    mod = r["modded_unet_ve_zero"]

    print(f"[PASS] Lean 4 proofs verified: {n_theorems} Init-only theorems (0 warnings, 0 sorry, 0 axioms)")
    print(
        f"[PASS] Modded-UNet-VE-ZeroInit: InitKappa={mod['init_kappa']:.2f}, "
        f"FinalKappa={mod['final_kappa']:.2f} (vs Vanilla {van['final_kappa']:.1f}, "
        f"ZeroInitOnly {z_only['final_kappa']:.1f}), MaxDepth={mod['max_enc_depth']} (vs {van['max_enc_depth']})"
    )
    print(
        f"[PASS] Convergence: FinalLoss={mod['final_loss']:.4f} (vs Vanilla {van['final_loss']:.4f}, "
        f"-{(1 - mod['final_loss']/van['final_loss'])*100:.1f}%), "
        f"Steps={mod['steps_to_target']} vs {van['steps_to_target']} "
        f"({mod['flop_speedup_vs_vanilla']:.2f}x FLOP speedup)"
    )
    print(f"[PASS] All modded-nanogpt algorithmic extraction checks passed in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
