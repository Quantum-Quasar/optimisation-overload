"""Deterministic verification entrypoint for `grpo-advantage-clip-length-bias/`.

Checks:
  1. Exact analytical diagnostics: zero-sum conservation (0.0), wrong-response length-bias ratio
     (10.0x Standard GRPO -> 1.0x DebiasGRPO-Norm), group-std difficulty bias (2.0656x -> 1.0x),
     and Clip-Higher +40% exploration expansion.
  2. RL policy-gradient benchmark (180 steps, G=16, mu=4): DebiasGRPO-Norm beats Standard GRPO,
     Naive Seq-Mean GRPO, and Unclipped REINFORCE on Pass@1 while cutting wrong-response length
     by >3.5x vs sequence-mean baselines and preserving higher entropy than Standard GRPO.
  3. Pure Lean 4 core proofs (`proofs.lean`, 10 theorems, 0 sorry, 0 custom axioms).

Exits 0 on PASS.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import run_full_benchmark


def check_lean_proofs() -> tuple[bool, str]:
    proofs_path = LAB_DIR / "proofs.lean"
    assert proofs_path.exists(), f"Missing {proofs_path}"
    text = proofs_path.read_text(encoding="utf-8")

    code_only = re.sub(r"/-.*?-/", "", text, flags=re.DOTALL)
    code_only = re.sub(r"--.*", "", code_only)
    if re.search(r"\bsorry\b", code_only):
        return False, "proofs.lean contains `sorry`"
    if re.search(r"^\s*axiom\b", code_only, flags=re.MULTILINE):
        return False, "proofs.lean contains custom `axiom`"
    if "import Mathlib" in code_only:
        return False, "proofs.lean imports Mathlib"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_]+)", code_only, flags=re.MULTILINE)
    if len(theorems) < 8:
        return False, f"Expected >= 8 theorems, found {len(theorems)}"

    elan_lean = Path("/home/spark/.elan/bin/lean")
    lean_bin = str(elan_lean) if elan_lean.exists() else shutil.which("lean")
    if lean_bin is None:
        return False, "lean binary not found"

    proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        return False, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    return True, f"PASS ({len(theorems)} theorems verified, 0 sorry, 0 axioms)"


def main() -> int:
    t0 = time.perf_counter()
    print("=== Verifying grpo-advantage-clip-length-bias ===")

    res = run_full_benchmark(seed=2026)
    diag = res["diagnostics"]
    rl = res["rl_results"]

    # 1. Analytical diagnostics
    assert diag["zero_sum_conservation_err"] < 1e-14
    assert diag["grpo_wrong_short_vs_long_grad_ratio"] == 10.0
    assert diag["debias_wrong_short_vs_long_grad_ratio"] == 1.0
    assert diag["grpo_std_difficulty_amp_g16"] > 2.06
    assert diag["debias_std_difficulty_amp_g16"] == 1.0
    assert diag["clip_higher_margin_expansion_pct"] == 40.0
    print(
        f"[PASS] Analytical diagnostics: zero-sum err={diag['zero_sum_conservation_err']:.1e}, "
        f"wrong-len bias {diag['grpo_wrong_short_vs_long_grad_ratio']:.1f}x->{diag['debias_wrong_short_vs_long_grad_ratio']:.1f}x, "
        f"std-div amp {diag['grpo_std_difficulty_amp_g16']:.4f}x->1.0x"
    )

    # 2. RL policy-gradient comparisons
    deb = rl["debias_grpo_norm"]
    std = rl["standard_grpo"]
    seq = rl["naive_seq_mean_grpo"]
    unc = rl["unclipped_reinforce"]

    assert deb["overall_pass1_pct"] > std["overall_pass1_pct"] + 5.0
    assert deb["overall_pass1_pct"] > seq["overall_pass1_pct"] + 5.0
    assert deb["overall_pass1_pct"] > unc["overall_pass1_pct"] + 4.0
    assert deb["mean_wrong_len"] < std["mean_wrong_len"] / 3.5
    assert deb["mean_wrong_len"] < seq["mean_wrong_len"] / 3.5
    assert std["hard_long_wrong_share_pct"] > 80.0
    assert deb["hard_long_wrong_share_pct"] < 20.0
    assert deb["final_entropy"] > std["final_entropy"]
    assert unc["max_rho_seen"] > deb["max_rho_seen"]
    print(
        f"[PASS] RL benchmark (180 steps): DebiasGRPO-Norm Pass@1={deb['overall_pass1_pct']:.2f}% "
        f"(vs Std GRPO {std['overall_pass1_pct']:.2f}%, Naive Seq-Mean {seq['overall_pass1_pct']:.2f}%, "
        f"Unclipped {unc['overall_pass1_pct']:.2f}%); WrongLen {std['mean_wrong_len']:.1f}->{deb['mean_wrong_len']:.1f} tok"
    )

    # 3. Lean 4 proofs
    ok, msg = check_lean_proofs()
    assert ok, msg
    print(f"[PASS] Lean 4 proofs: {msg}")

    dt = time.perf_counter() - t0
    print(f"\nALL CHECKS PASSED in {dt:.2f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
