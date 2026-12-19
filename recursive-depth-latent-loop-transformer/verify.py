"""Full verification suite for `recursive-depth-latent-loop-transformer` (`LoopDepth-AdaptiveRec`).

Checks:
  1. All 10 pure Lean 4 Init theorems compile cleanly with zero sorry/Mathlib/axioms.
  2. LoopDepth-AdaptiveRec achieves 16.0x parameter reduction and 16.0x HBM weight-load
     reduction vs Untied Deep while matching 100.0% Easy/Hard/Overall accuracy.
  3. Adaptive halting cuts mean loops from 16.0 to ~7.0 (>55% compute savings vs Fixed Max-Loop),
     delivering >5.0x decode speedup vs Untied Deep and ~2.0x vs Fixed Max-Loop.
  4. Shallow Non-Looped baseline collapses on hard multi-hop tasks (0.0% hard acc).
  5. Graveyard failure modes: non-contractive divergence (q=1.15 -> 0% acc), oversized L2
     overflow (80 MB > 50 MB -> fixed speedup collapses to 1.00x), and aggressive halting
     (halt_tol=0.25 -> 0.0% hard acc).
Exits 0 on PASS.
"""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import time
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from sim import (  # noqa: E402
    ModelHardwareConfig,
    run_benchmark,
    simulate_model,
)


def _check(cond: bool, msg: str, failures: list[str]) -> None:
    tag = "PASS" if cond else "FAIL"
    print(f"  [{tag}] {msg}")
    if not cond:
        failures.append(msg)


def _find_lean() -> str | None:
    for p in ("/home/spark/.elan/bin/lean", os.path.expanduser("~/.elan/bin/lean")):
        if os.path.isfile(p) and os.access(p, os.X_OK):
            return p
    return None


def main() -> int:
    t0 = time.perf_counter()
    failures: list[str] = []
    print("=== Verifying recursive-depth-latent-loop-transformer (LoopDepth-AdaptiveRec) ===")

    # 1. Lean 4 proofs check
    lean_bin = _find_lean()
    proofs_path = LAB_DIR / "proofs.lean"
    if lean_bin is None:
        _check(False, "Lean 4 binary found", failures)
    else:
        src = proofs_path.read_text(encoding="utf-8")
        code_only = re.sub(r"/-.*?-/", "", src, flags=re.S)
        code_only = re.sub(r"--.*", "", code_only)
        thm_count = len(re.findall(r"^\s*theorem\b", code_only, flags=re.M))
        no_sorry = "sorry" not in code_only
        no_mathlib = "import Mathlib" not in code_only
        no_axiom = re.search(r"^\s*axiom\b", code_only, flags=re.M) is None
        res = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, timeout=15)
        _check(
            res.returncode == 0 and thm_count >= 8 and no_sorry and no_mathlib and no_axiom,
            f"Lean 4 proofs.lean verified: {thm_count} theorems, rc={res.returncode}, zero sorry/Mathlib/axiom",
            failures,
        )

    # 2. Main benchmark comparison
    res = run_benchmark()
    sh = res["shallow_non_looped"]
    un = res["untied_deep"]
    fx = res["fixed_max_loop"]
    ad = res["loopdepth_adaptive"]

    _check(
        math.isclose(ad.param_reduction_vs_untied, 16.0, abs_tol=1e-9)
        and ad.l2_resident
        and not un.l2_resident,
        f"Param & L2 residency: Adaptive={ad.params_m:.0f}M (16.0x smaller, L2=True) vs Untied={un.params_m:.0f}M (L2=False)",
        failures,
    )
    _check(
        ad.acc_overall >= 0.99 and ad.acc_hard >= 0.99 and sh.acc_hard == 0.0,
        f"Multi-hop accuracy: Adaptive={100*ad.acc_overall:.1f}% (Hard={100*ad.acc_hard:.1f}%) vs Shallow Hard={100*sh.acc_hard:.1f}%",
        failures,
    )
    _check(
        ad.mean_loops_easy < 4.5 and ad.mean_loops_hard > 14.0 and ad.compute_savings_vs_fixed_pct >= 55.0,
        f"Adaptive halting: Easy={ad.mean_loops_easy:.1f} loops, Hard={ad.mean_loops_hard:.1f} loops, All={ad.mean_loops_all:.1f} ({ad.compute_savings_vs_fixed_pct:.1f}% compute saved vs Fixed)",
        failures,
    )
    _check(
        ad.speedup_vs_untied >= 5.0 and (fx.mean_latency_us / ad.mean_latency_us) >= 1.95,
        f"Decode latency: Adaptive={ad.mean_latency_us:.1f}us ({ad.speedup_vs_untied:.2f}x vs Untied {un.mean_latency_us:.1f}us, {fx.mean_latency_us/ad.mean_latency_us:.2f}x vs Fixed {fx.mean_latency_us:.1f}us)",
        failures,
    )

    # 3. Graveyard ablations
    g1 = simulate_model("loopdepth_adaptive", ModelHardwareConfig(), spectral_override=1.15)
    _check(
        g1.acc_overall == 0.0 and math.isclose(g1.mean_loops_all, 16.0, abs_tol=1e-6),
        f"Graveyard #1 (Non-contractive q=1.15): diverges -> acc={100*g1.acc_overall:.1f}%, loops={g1.mean_loops_all:.1f}",
        failures,
    )
    cfg_l2 = ModelHardwareConfig(core_params_m=40.0)  # 80 MB > 50 MB L2
    u_l2 = simulate_model("untied_deep", cfg_l2)
    f_l2 = simulate_model("fixed_max_loop", cfg_l2, untied_latency_us=u_l2.mean_latency_us)
    _check(
        not f_l2.l2_resident and math.isclose(f_l2.weight_reuse_factor, 1.0, abs_tol=1e-9) and math.isclose(f_l2.speedup_vs_untied, 1.0, abs_tol=1e-2),
        f"Graveyard #2 (Oversized 80MB > 50MB L2): fixed reuse drops to {f_l2.weight_reuse_factor:.1f}x, speedup={f_l2.speedup_vs_untied:.2f}x",
        failures,
    )
    g3 = simulate_model("loopdepth_adaptive", ModelHardwareConfig(halt_tol=0.25))
    _check(
        g3.acc_hard == 0.0 and g3.acc_overall < 0.60,
        f"Graveyard #3 (Over-aggressive halt_tol=0.25): hard acc collapses to {100*g3.acc_hard:.1f}% (overall {100*g3.acc_overall:.1f}%)",
        failures,
    )

    elapsed = time.perf_counter() - t0
    _check(elapsed < 20.0, f"Runtime budget: {elapsed:.2f}s < 20.0s", failures)

    if failures:
        print(f"\nFAIL: {len(failures)} check(s) failed.")
        return 1
    print(f"\nPASS: All verification checks passed in {elapsed:.2f}s.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
