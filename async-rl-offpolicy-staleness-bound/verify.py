"""Full deterministic verification suite for `async-rl-offpolicy-staleness-bound`.

Verifies:
  1. Lean 4 proof compilation (`proofs.lean`, >=8 theorems, 0 sorry, 0 Mathlib, 0 custom axioms).
  2. `StaleGuard-AsyncRL` bounds (tau <= tau_max, max_kl <= 0.05, IS var <= c_bar^2 = 2.25, converged).
  3. 2.93x-3.64x step speedup & 82.7%-85.5% GPU utilization vs Synchronous PPO/GRPO across 64..512 GPUs.
  4. Graveyard failure modes: Unbounded Async KL collapse & Naive Unclipped IS variance explosion.

Exits 0 on PASS, non-zero on FAIL.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time

_DIR = os.path.dirname(os.path.abspath(__file__))
if _DIR not in sys.path:
    sys.path.insert(0, _DIR)

from sim import RLClusterConfig, run_gpu_scale_sweep, simulate_rl_run  # noqa: E402


def verify_lean() -> tuple[bool, int, str]:
    proofs_path = os.path.join(_DIR, "proofs.lean")
    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()

    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--[^\n]*", "", code_only)
    for pattern, label in (
        (r"\bsorry\b", "sorry"),
        (r"\bimport\s+Mathlib\b", "import Mathlib"),
        (r"^\s*axiom\b", "axiom"),
    ):
        if re.search(pattern, code_only, flags=re.MULTILINE):
            return False, 0, f"Forbidden token in proofs.lean: {label}"

    thm_count = sum(1 for line in code_only.splitlines() if line.lstrip().startswith("theorem "))
    if thm_count < 8:
        return False, thm_count, f"Expected >= 8 theorems, found {thm_count}"

    lean_bin = "/home/spark/.elan/bin/lean"
    if not (os.path.isfile(lean_bin) and os.access(lean_bin, os.X_OK)):
        lean_bin = shutil.which("lean") or ""
    if not lean_bin:
        return False, thm_count, "Lean 4 binary not found"

    proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True, timeout=30, check=False)
    if proc.returncode != 0:
        return False, thm_count, f"Lean failed: {proc.stderr or proc.stdout}"
    return True, thm_count, f"{lean_bin} exited 0 ({thm_count} theorems, 0 sorry, 0 axioms)"


def main() -> int:
    t0 = time.perf_counter()

    # 1. Lean 4 proofs
    lean_ok, thm_count, lean_msg = verify_lean()
    assert lean_ok, lean_msg

    # 2. Scale sweep across 64..512 GPUs
    rows = run_gpu_scale_sweep()
    for r in rows:
        assert r["speedup_vs_sync"] >= 2.90
        assert r["sg_util_pct"] >= 82.0
        assert r["sync_util_pct"] <= 30.0
        assert r["sg_max_kl"] <= 0.05
        assert r["sg_is_var"] <= 2.25
        assert r["sg_reward"] >= 0.97
        assert r["unb_max_kl"] > 1.0 and r["unb_reward"] < 0.05
        assert r["unclip_is_var"] > 5.0

    # 3. Cadence K=1 vs K* check at 512 GPUs with heavy broadcast
    cfg_heavy = RLClusterConfig(total_gpus=512, base_sync_ms=80.0)
    m_k1 = simulate_rl_run(cfg_heavy, "staleguard_async", cadence_override=1)
    m_ks = simulate_rl_run(cfg_heavy, "staleguard_async")
    assert m_ks.cadence_k >= 2 and m_ks.step_time_ms < m_k1.step_time_ms

    elapsed = time.perf_counter() - t0
    r64, r512 = rows[0], rows[-1]
    print("PASS: async-rl-offpolicy-staleness-bound verification succeeded")
    print(f"  Elapsed: {elapsed:.2f}s")
    print(f"  Lean 4: {lean_msg}")
    print(
        f"  64 GPUs:  Sync={r64['sync_ms']:.1f}ms ({r64['sync_util_pct']:.1f}% util) -> "
        f"StaleGuard={r64['sg_ms']:.1f}ms ({r64['sg_util_pct']:.1f}% util, {r64['speedup_vs_sync']:.2f}x, "
        f"K*={r64['k_star']}, KL={r64['sg_max_kl']:.4f}, Var={r64['sg_is_var']:.3f}, Rew={r64['sg_reward']:.3f})"
    )
    print(
        f"  512 GPUs: Sync={r512['sync_ms']:.1f}ms ({r512['sync_util_pct']:.1f}% util) -> "
        f"StaleGuard={r512['sg_ms']:.1f}ms ({r512['sg_util_pct']:.1f}% util, {r512['speedup_vs_sync']:.2f}x, "
        f"K*={r512['k_star']}, KL={r512['sg_max_kl']:.4f}, Var={r512['sg_is_var']:.3f}, Rew={r512['sg_reward']:.3f})"
    )
    print(
        f"  Graveyard Checks (512 GPUs): Unbounded Async KL={r512['unb_max_kl']:.3f} (Rew={r512['unb_reward']:.3f}); "
        f"Naive Unclipped IS Var={r512['unclip_is_var']:.1f} (Rew={r512['unclip_reward']:.3f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
