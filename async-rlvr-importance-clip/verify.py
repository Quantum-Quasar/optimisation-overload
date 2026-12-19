"""Deterministic verification entrypoint for `async-rlvr-importance-clip`.

Runs all quantitative checks across staleness, CoT variance, reward noise,
draft-sync cadence, over-clipping ablation, and Lean 4 proofs. Exits 0 on PASS.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from benchmarks import run_all_benchmarks  # noqa: E402
from theory import (  # noqa: E402
    clipped_is_popoviciu_bound,
    unclipped_ess_norm_theory,
    unclipped_is_variance,
)


def _check(cond: bool, msg: str, failures: list[str]) -> None:
    status = "PASS" if cond else "FAIL"
    print(f"  [{status}] {msg}")
    if not cond:
        failures.append(msg)


def _find_lean() -> str | None:
    candidate = os.path.expanduser("~/.elan/bin/lean")
    if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
        return candidate
    for path_dir in os.environ.get("PATH", "").split(os.pathsep):
        p = os.path.join(path_dir, "lean")
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def main() -> int:
    t0 = time.perf_counter()
    failures: list[str] = []
    print("=== Verifying async-rlvr-importance-clip ===")

    data = run_all_benchmarks()
    st = data["staleness"]

    # C1: ClipIS-AsyncRLVR eliminates tau in {4, 6, 8} collapse
    for tau in (4, 6, 8):
        ci = st[tau]["clipis_async_rlvr"]
        ub = st[tau]["unbounded_async"]
        ui = st[tau]["unclipped_is_async"]
        sg = st[tau]["staleguard_streamrl"]
        s0 = st[tau]["sync_grpo"]
        _check(
            not ci.collapsed and ci.final_pass_at_1 >= 0.88,
            f"C1 tau={tau}: ClipIS Pass@1={ci.final_pass_at_1:.3f} >= 0.88 (no collapse)",
            failures,
        )
        _check(
            ci.mean_ess_norm >= 0.70 and ci.mean_is_variance < 0.35,
            f"C1 tau={tau}: ClipIS ESS={ci.mean_ess_norm:.3f} >= 0.70, IS_Var={ci.mean_is_variance:.3f} < 0.35",
            failures,
        )
        _check(
            ci.ttt_s is not None and sg.ttt_s is not None and ci.ttt_s < sg.ttt_s,
            f"C1 tau={tau}: ClipIS TTT={ci.ttt_s:.1f}s faster than StaleGuard={sg.ttt_s:.1f}s",
            failures,
        )
        _check(
            ci.ttt_s is not None and s0.ttt_s is not None and (s0.ttt_s / ci.ttt_s) >= 2.0,
            f"C1 tau={tau}: ClipIS speedup vs Sync GRPO = {s0.ttt_s / ci.ttt_s:.2f}x >= 2.0x",
            failures,
        )
        # G1 & G2: Unbounded and Unclipped IS collapse at tau >= 4
        _check(
            ub.collapsed and ub.final_pass_at_1 <= 0.08,
            f"G2 tau={tau}: Unbounded Async collapses Pass@1={ub.final_pass_at_1:.3f} <= 0.08",
            failures,
        )
        _check(
            ui.collapsed and ui.mean_is_variance > 5.0 and ui.mean_ess_norm < 0.25,
            f"G1 tau={tau}: Unclipped IS collapses Var={ui.mean_is_variance:.2f} > 5.0, ESS={ui.mean_ess_norm:.3f}",
            failures,
        )

    # C2: CoT length variance sweep
    cv = data["cot_variance"]
    sp_heavy = cv[1.35]["sync_grpo"].ttt_s / cv[1.35]["clipis_async_rlvr"].ttt_s
    sp_light = cv[3.50]["sync_grpo"].ttt_s / cv[3.50]["clipis_async_rlvr"].ttt_s
    _check(
        sp_heavy > sp_light and sp_heavy >= 2.7,
        f"C2 CoT variance: heavy-tail speedup {sp_heavy:.2f}x > light-tail {sp_light:.2f}x",
        failures,
    )

    # C3: Reward-model noise sweep
    rn = data["reward_noise"]
    _check(
        rn[0.15]["clipis_async_rlvr"].final_pass_at_1 >= 0.82
        and rn[0.15]["clipis_async_rlvr"].final_pass_at_1 > rn[0.15]["staleguard_streamrl"].final_pass_at_1,
        f"C3 Noise eta=0.15: ClipIS={rn[0.15]['clipis_async_rlvr'].final_pass_at_1:.3f} > StaleGuard={rn[0.15]['staleguard_streamrl'].final_pass_at_1:.3f}",
        failures,
    )
    _check(
        rn[0.25]["clipis_async_rlvr"].ttt_s is None,
        f"C3 Noise breaks_at eta=0.25: ClipIS misses 0.80 target (Pass@1={rn[0.25]['clipis_async_rlvr'].final_pass_at_1:.3f})",
        failures,
    )

    # G3: Draft sync cadence sweep
    ds_map = {r["sync_interval"]: r for r in data["draft_sync"]}
    _check(
        ds_map[2]["net_rollout_speedup"] >= 1.70 and ds_map[8]["net_rollout_speedup"] < 1.05,
        f"G3 Draft sync: k=2 speedup={ds_map[2]['net_rollout_speedup']:.2f}x vs k=8={ds_map[8]['net_rollout_speedup']:.2f}x",
        failures,
    )

    # G4: Over-clipping ablation
    oc_map = {r["eps_hi"]: r for r in data["overclip"]}
    _check(
        oc_map[0.02]["ttt_s"] is None and oc_map[0.28]["steps_to_target"] < oc_map[0.05]["steps_to_target"],
        f"G4 Over-clip: eps_hi=0.02 fails target (Pass@1={oc_map[0.02]['final_pass_at_1']:.3f}), "
        f"eps_hi=0.05 takes {oc_map[0.05]['steps_to_target']} vs 0.28={oc_map[0.28]['steps_to_target']} steps",
        failures,
    )

    # Analytical theory sanity checks
    pop_b = clipped_is_popoviciu_bound(0.80, 1.28)
    unclip_v6 = unclipped_is_variance(6.0, 0.24)
    ess6 = unclipped_ess_norm_theory(6.0, 0.24)
    _check(
        abs(pop_b - 0.0576) < 1e-12 and unclip_v6 > 16.0 and ess6 < 0.06,
        f"Theory parity: Popoviciu={pop_b:.4f}, Var_unclipped(tau=6)={unclip_v6:.2f}, ESS={ess6:.4f}",
        failures,
    )

    # Lean 4 proof check
    lean_bin = _find_lean()
    proofs_file = LAB_DIR / "proofs.lean"
    if lean_bin is None:
        _check(False, "Lean 4 binary not found ($HOME/.elan/bin/lean or PATH)", failures)
    else:
        lean_src = proofs_file.read_text(encoding="utf-8")
        import re as _re
        code_only = _re.sub(r"/-.*?-/", "", lean_src, flags=_re.S)
        code_only = _re.sub(r"--.*", "", code_only)
        no_sorry = "sorry" not in code_only
        no_mathlib = "import Mathlib" not in code_only
        no_axiom = _re.search(r"^\s*axiom\b", code_only, flags=_re.M) is None
        res = subprocess.run([lean_bin, str(proofs_file)], capture_output=True, text=True, timeout=15)
        _check(
            res.returncode == 0 and no_sorry and no_mathlib and no_axiom,
            f"Lean 4 proofs.lean verified (rc={res.returncode}, zero sorry/Mathlib/axiom)",
            failures,
        )
        if res.returncode != 0:
            print(res.stdout, res.stderr)

    elapsed = time.perf_counter() - t0
    _check(elapsed < 20.0, f"Runtime budget: {elapsed:.2f}s < 20.0s", failures)

    if failures:
        print(f"\nFAIL: {len(failures)} check(s) failed.")
        return 1
    print(f"\nPASS: All checks verified in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
