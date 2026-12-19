"""Deterministic verification suite for Joint Activation-Weight Salience Migration (JointSalience-AWQ).

Checks:
  1. Exact FP64 diagonal equivalence ||(X diag(s)^-1)(diag(s) W) - X W||_inf < 1e-11
  2. W4A8 ID & OOD superiority of JointSalience-AWQ over RTN, SmoothQuant (alpha=0.5), and Uncalibrated AWQ
  3. W8A8 ID & OOD superiority of JointSalience-AWQ over RTN, SmoothQuant (alpha=0.5), and Uncalibrated AWQ
  4. Static clamping calibration-shift robustness (prevents OOD catastrophic collapse even without online guard)
  5. Strict scale clamp bounds [1.0, 6.0] for W4A8 and [1.0, 24.0] for W8A8
  6. Graveyard failure thresholds (unclamped alpha=1.0 4-bit collapse, uncalibrated AWQ OOD cliff, RTN outlier floor)
  7. Pure Lean 4 Init proof verification (/home/spark/.elan/bin/lean proofs.lean: 0 sorry, 0 Mathlib, 0 axioms, >=8 theorems)
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import time

import sim

LAB_DIR = Path(__file__).resolve().parent
PROOFS_FILE = LAB_DIR / "proofs.lean"
LEAN_BIN = Path("/home/spark/.elan/bin/lean")


def check(name: str, condition: bool, detail: str) -> bool:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}: {detail}")
    return condition


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def verify_lean_proofs() -> list[bool]:
    src = PROOFS_FILE.read_text(encoding="utf-8")
    code = _strip_lean_comments(src)
    has_mathlib = bool(re.search(r"^\s*import\s+Mathlib", code, re.MULTILINE))
    has_sorry = bool(re.search(r"\bsorry\b", code))
    has_axiom = bool(re.search(r"^\s*axiom\b", code, re.MULTILINE))
    theorem_names = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, re.MULTILINE)

    proc = subprocess.run(
        [str(LEAN_BIN), str(PROOFS_FILE)],
        capture_output=True,
        text=True,
        check=False,
    )
    lean_ok = proc.returncode == 0 and not proc.stderr.strip() and not proc.stdout.strip()

    return [
        check("lean_no_mathlib", not has_mathlib, "zero Mathlib imports"),
        check("lean_no_sorry", not has_sorry, "zero sorry tokens"),
        check("lean_no_axioms", not has_axiom, "zero custom axioms"),
        check(
            "lean_theorem_count",
            len(theorem_names) >= 8,
            f"{len(theorem_names)} formal theorems (>= 8 required)",
        ),
        check(
            "lean_typecheck",
            lean_ok,
            f"exit={proc.returncode}, stdout/stderr clean"
            if lean_ok
            else f"exit={proc.returncode}, err={proc.stderr.strip() or proc.stdout.strip()}",
        ),
    ]


def main() -> int:
    t0 = time.perf_counter()
    outcomes: list[bool] = []

    # 1. Exact FP64 diagonal equivalence
    diag_err = sim.verify_fp64_diagonal_equivalence(seed=42)
    outcomes.append(
        check(
            "fp64_diagonal_equivalence",
            diag_err < 1e-11,
            f"max_abs_err={diag_err:.3e} (< 1e-11)",
        )
    )

    # 2. Run deterministic benchmark suite
    res = sim.run_benchmark_suite(seed=42)

    # W4A8 ID checks
    w4_id = res["W4A8_ID"]
    outcomes.append(
        check(
            "w4a8_id_beats_all_baselines",
            w4_id["joint_salience_awq"].sqnr_db > w4_id["smoothquant_a05"].sqnr_db + 1.5
            and w4_id["joint_salience_awq"].sqnr_db > w4_id["uncalibrated_awq"].sqnr_db + 1.5
            and w4_id["joint_salience_awq"].sqnr_db > w4_id["rtn"].sqnr_db + 5.0,
            f"Joint={w4_id['joint_salience_awq'].sqnr_db:.2f} dB vs "
            f"SQ0.5={w4_id['smoothquant_a05'].sqnr_db:.2f} dB, "
            f"AWQ={w4_id['uncalibrated_awq'].sqnr_db:.2f} dB, "
            f"RTN={w4_id['rtn'].sqnr_db:.2f} dB",
        )
    )

    # W4A8 OOD checks
    w4_ood = res["W4A8_OOD"]
    outcomes.append(
        check(
            "w4a8_ood_beats_all_baselines",
            w4_ood["joint_salience_awq"].sqnr_db > w4_ood["smoothquant_a05"].sqnr_db + 14.0
            and w4_ood["joint_salience_awq"].sqnr_db > w4_ood["uncalibrated_awq"].sqnr_db + 14.0
            and w4_ood["joint_salience_awq"].sqnr_db > w4_ood["rtn"].sqnr_db + 4.0,
            f"Joint={w4_ood['joint_salience_awq'].sqnr_db:.2f} dB vs "
            f"SQ0.5={w4_ood['smoothquant_a05'].sqnr_db:.2f} dB, "
            f"AWQ={w4_ood['uncalibrated_awq'].sqnr_db:.2f} dB, "
            f"RTN={w4_ood['rtn'].sqnr_db:.2f} dB",
        )
    )
    outcomes.append(
        check(
            "w4a8_static_clamp_prevents_ood_cliff",
            w4_ood["joint_salience_static"].mse < w4_ood["smoothquant_a05"].mse / 10.0
            and w4_ood["joint_salience_static"].mse < w4_ood["uncalibrated_awq"].mse / 10.0,
            f"StaticClamp MSE={w4_ood['joint_salience_static'].mse:.4f} vs "
            f"SQ0.5={w4_ood['smoothquant_a05'].mse:.4f}, AWQ={w4_ood['uncalibrated_awq'].mse:.4f}",
        )
    )

    # W8A8 ID checks
    w8_id = res["W8A8_ID"]
    outcomes.append(
        check(
            "w8a8_id_beats_all_baselines",
            w8_id["joint_salience_awq"].sqnr_db > w8_id["smoothquant_a05"].sqnr_db + 1.5
            and w8_id["joint_salience_awq"].sqnr_db > w8_id["uncalibrated_awq"].sqnr_db + 0.4
            and w8_id["joint_salience_awq"].sqnr_db > w8_id["rtn"].sqnr_db + 13.0,
            f"Joint={w8_id['joint_salience_awq'].sqnr_db:.2f} dB vs "
            f"SQ0.5={w8_id['smoothquant_a05'].sqnr_db:.2f} dB, "
            f"AWQ={w8_id['uncalibrated_awq'].sqnr_db:.2f} dB, "
            f"RTN={w8_id['rtn'].sqnr_db:.2f} dB",
        )
    )

    # W8A8 OOD checks
    w8_ood = res["W8A8_OOD"]
    outcomes.append(
        check(
            "w8a8_ood_beats_all_baselines",
            w8_ood["joint_salience_awq"].sqnr_db > w8_ood["smoothquant_a05"].sqnr_db + 20.0
            and w8_ood["joint_salience_awq"].sqnr_db > w8_ood["uncalibrated_awq"].sqnr_db + 20.0
            and w8_ood["joint_salience_awq"].sqnr_db > w8_ood["rtn"].sqnr_db + 12.0,
            f"Joint={w8_ood['joint_salience_awq'].sqnr_db:.2f} dB vs "
            f"SQ0.5={w8_ood['smoothquant_a05'].sqnr_db:.2f} dB, "
            f"AWQ={w8_ood['uncalibrated_awq'].sqnr_db:.2f} dB, "
            f"RTN={w8_ood['rtn'].sqnr_db:.2f} dB",
        )
    )

    # Scale clamp bounds
    outcomes.append(
        check(
            "scale_clamp_bounds_enforced",
            w4_id["joint_salience_awq"].scale_min >= 1.0
            and w4_id["joint_salience_awq"].scale_max <= 6.0
            and w4_ood["joint_salience_awq"].scale_min >= 1.0
            and w4_ood["joint_salience_awq"].scale_max <= 6.0
            and w8_id["joint_salience_awq"].scale_min >= 1.0
            and w8_id["joint_salience_awq"].scale_max <= 24.0
            and w8_ood["joint_salience_awq"].scale_min >= 1.0
            and w8_ood["joint_salience_awq"].scale_max <= 24.0,
            f"W4A8_OOD s=[{w4_ood['joint_salience_awq'].scale_min:.2f}, {w4_ood['joint_salience_awq'].scale_max:.2f}], "
            f"W8A8_OOD s=[{w8_ood['joint_salience_awq'].scale_min:.2f}, {w8_ood['joint_salience_awq'].scale_max:.2f}]",
        )
    )

    # Graveyard failure checks
    outcomes.append(
        check(
            "graveyard_unclamped_a10_w4_collapse",
            w4_id["smoothquant_a10_unclamped"].sqnr_db < w4_id["rtn"].sqnr_db
            and w4_ood["smoothquant_a10_unclamped"].sqnr_db < 1.0,
            f"W4A8_ID SQNR={w4_id['smoothquant_a10_unclamped'].sqnr_db:.2f} dB (< RTN {w4_id['rtn'].sqnr_db:.2f} dB), "
            f"W4A8_OOD SQNR={w4_ood['smoothquant_a10_unclamped'].sqnr_db:.2f} dB",
        )
    )
    outcomes.append(
        check(
            "graveyard_uncalibrated_awq_ood_cliff",
            w4_ood["uncalibrated_awq"].scale_min < 0.5
            and w4_ood["uncalibrated_awq"].sqnr_db < 10.0,
            f"s_min={w4_ood['uncalibrated_awq'].scale_min:.2f} (< 0.5), "
            f"W4A8_OOD SQNR={w4_ood['uncalibrated_awq'].sqnr_db:.2f} dB (< 10 dB)",
        )
    )

    # Lean 4 verification
    outcomes.extend(verify_lean_proofs())

    elapsed = time.perf_counter() - t0
    passed = sum(1 for x in outcomes if x)
    total = len(outcomes)
    print(f"\nSUMMARY: {passed}/{total} checks PASSED in {elapsed:.2f}s")
    return 0 if all(outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
