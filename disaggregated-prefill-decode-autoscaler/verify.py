"""Full verification suite for `disaggregated-prefill-decode-autoscaler` (Wave 25).

Verifies:
  1. `DynPD-AutoScale` beats Static 1:3 P/D, Colocated Serving, and Naive Zero-Hysteresis
     on overall SLO goodput across the deterministic 600s multi-regime trace.
  2. Hysteresis + cooldown + KV-drain amortization reduces rebalances >10x and KV-drain
     GPU-seconds >5x vs Naive Zero-Hysteresis while maintaining p95 TTFT <= 500 ms SLO.
  3. All 3 graveyard failure modes (Static 1:3 RAG collapse, Colocated RAG TPOT collapse,
     Zero-Hysteresis thrashing collapse in noisy mixed regime).
  4. Lean 4 proof compilation (`/home/spark/.elan/bin/lean proofs.lean`, >=8 theorems,
     zero `import Mathlib`, zero `sorry`, zero custom `axiom`).

Exits 0 on PASS, non-zero on FAIL.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import time

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from sim import ClusterConfig, run_all_policies  # noqa: E402


def _find_lean_binary() -> str | None:
    elan_lean = "/home/spark/.elan/bin/lean"
    if os.path.isfile(elan_lean) and os.access(elan_lean, os.X_OK):
        return elan_lean
    return shutil.which("lean")


def verify_lean_proofs() -> tuple[bool, int, str]:
    proofs_path = os.path.join(_THIS_DIR, "proofs.lean")
    if not os.path.isfile(proofs_path):
        return False, 0, "proofs.lean not found"
    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()

    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--.*", "", code_only)
    if re.search(r"^\s*import\s+Mathlib\b", code_only, re.MULTILINE):
        return False, 0, "Forbidden `import Mathlib` found in proofs.lean"
    if re.search(r"\bsorry\b", code_only):
        return False, 0, "Forbidden `sorry` found in proofs.lean"
    if re.search(r"^\s*axiom\b", code_only, re.MULTILINE):
        return False, 0, "Forbidden custom `axiom` found in proofs.lean"

    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code_only, re.MULTILINE)
    if len(theorems) < 8:
        return False, len(theorems), f"Expected >=8 theorems, found {len(theorems)}"

    lean_bin = _find_lean_binary()
    if lean_bin is None:
        return False, len(theorems), "Lean 4 binary not found"

    proc = subprocess.run([lean_bin, proofs_path], capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        return False, len(theorems), f"Lean failed (rc={proc.returncode}): {proc.stderr or proc.stdout}"
    return True, len(theorems), f"{len(theorems)} theorems checked via {lean_bin}"


def main() -> int:
    t0 = time.perf_counter()
    failures: list[str] = []
    cfg = ClusterConfig()

    print("=== Verifying `disaggregated-prefill-decode-autoscaler` (Wave 25) ===")
    res = run_all_policies(seed=42, cfg=cfg)
    dyn = res["dynpd_autoscale"]
    stat = res["static_1_3_pd"]
    colo = res["colocated_serving"]
    zero = res["naive_zero_hysteresis"]

    # 1. DynPD-AutoScale overall dominance & TTFT SLO compliance
    print(
        f"[1] DynPD-AutoScale: overall={dyn.overall_slo_goodput_pct:.1f}% "
        f"(vs Static {stat.overall_slo_goodput_pct:.1f}%, Colocated {colo.overall_slo_goodput_pct:.1f}%, "
        f"ZeroHyst {zero.overall_slo_goodput_pct:.1f}%), p95_TTFT={dyn.p95_ttft_ms:.1f}ms"
    )
    if not (
        dyn.overall_slo_goodput_pct > stat.overall_slo_goodput_pct + 40.0
        and dyn.overall_slo_goodput_pct > colo.overall_slo_goodput_pct + 8.0
        and dyn.overall_slo_goodput_pct > zero.overall_slo_goodput_pct + 15.0
        and dyn.p95_ttft_ms <= cfg.ttft_slo_ms
    ):
        failures.append(f"DynPD dominance check failed: {dyn}")

    # 2. Thrashing & KV-drain reduction vs Naive Zero-Hysteresis
    reb_red = zero.num_rebalances / max(1, dyn.num_rebalances)
    drain_red = zero.kv_drain_gpu_seconds / max(1.0, dyn.kv_drain_gpu_seconds)
    print(
        f"[2] Thrashing Prevention: rebalances {zero.num_rebalances} -> {dyn.num_rebalances} ({reb_red:.2f}x fewer), "
        f"KV-drain {zero.kv_drain_gpu_seconds:.1f}s -> {dyn.kv_drain_gpu_seconds:.1f}s ({drain_red:.2f}x less)"
    )
    if reb_red < 10.0 or drain_red < 5.0:
        failures.append(f"Thrashing prevention check failed: reb_red={reb_red:.2f}x, drain_red={drain_red:.2f}x")

    # 3. Graveyard failure modes
    if stat.rag_slo_goodput_pct >= 5.0 or stat.p95_ttft_ms <= 5000.0:
        failures.append(f"Graveyard #1 (Static 1:3 RAG collapse) mismatch: {stat}")
    if colo.rag_slo_goodput_pct >= 45.0 or colo.p95_tpot_ms <= cfg.tpot_slo_ms:
        failures.append(f"Graveyard #2 (Colocated RAG TPOT interference) mismatch: {colo}")
    if zero.noisy_slo_goodput_pct >= 5.0 or zero.num_rebalances < 40:
        failures.append(f"Graveyard #3 (Zero-Hysteresis noisy thrashing) mismatch: {zero}")
    print(
        f"[3] Graveyard Cliffs: Static RAG={stat.rag_slo_goodput_pct:.1f}% (p95 TTFT={stat.p95_ttft_ms:.1f}ms), "
        f"Colocated RAG={colo.rag_slo_goodput_pct:.1f}% (p95 TPOT={colo.p95_tpot_ms:.1f}ms), "
        f"ZeroHyst Noisy={zero.noisy_slo_goodput_pct:.1f}% ({zero.num_rebalances} rebalances)"
    )

    # 4. Lean 4 proofs
    lean_ok, n_thms, lean_msg = verify_lean_proofs()
    print(f"[4] Lean 4 proofs: {'PASS' if lean_ok else 'FAIL'} — {lean_msg}")
    if not lean_ok:
        failures.append(lean_msg)

    elapsed = time.perf_counter() - t0
    print(f"\nElapsed: {elapsed:.2f}s")
    if failures:
        print("FAILURES:")
        for msg in failures:
            print(f"  - {msg}")
        return 1

    print("ALL CHECKS PASSED (PASS)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
