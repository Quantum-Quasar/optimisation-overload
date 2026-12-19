#!/usr/bin/env python3
"""Deterministic verification script for byzantine-geo-wan-diloco."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from algorithms import SimConfig, run_simulation, simulate_wan_wallclock  # noqa: E402


def find_lean() -> str | None:
    lean = shutil.which("lean")
    if lean:
        return lean
    cand = Path.home() / ".elan" / "bin" / "lean"
    return str(cand) if cand.exists() else None


def main() -> int:
    t0 = time.perf_counter()
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        status = "PASS" if cond else "FAIL"
        print(f"[{status}] {msg}")
        if not cond:
            failures.append(msg)

    # 1. Core combined stress: tau=4, skew=0.6, byz=0.25 (sign_flip)
    r_bg = run_simulation(SimConfig(method="byzguard_delay_diloco", tau=4, skew=0.6, byz_frac=0.25, attack="sign_flip"))
    r_dc = run_simulation(SimConfig(method="dc_stream_diloco", tau=4, skew=0.6, byz_frac=0.25, attack="sign_flip"))
    r_cm = run_simulation(SimConfig(method="coord_median", tau=4, skew=0.6, byz_frac=0.25, attack="sign_flip"))
    check(
        not r_bg.diverged and r_bg.final_loss < 0.20 and r_bg.loss_ratio < 0.01,
        f"Combined stress (tau=4, skew=0.6, byz=0.25 sign_flip): ByzGuard final={r_bg.final_loss:.4f} ratio={r_bg.loss_ratio:.4f} vs DC-Stream={r_dc.final_loss:.2e} (div={r_dc.diverged}), CoordMed={r_cm.final_loss:.4f}",
    )
    check(
        r_bg.mean_byz_reputation < 0.10 and r_bg.mean_honest_reputation > 0.80,
        f"Reputation gating separation: byz_rep={r_bg.mean_byz_reputation:.3f}, honest_rep={r_bg.mean_honest_reputation:.3f}",
    )

    # 2. Staleness wall sweep (skew=0.6, byz=0.0): breaks DC-StreamDiLoCo at tau>=4
    r_t4_bg = run_simulation(SimConfig(method="byzguard_delay_diloco", tau=4, skew=0.6, byz_frac=0.0))
    r_t4_dc = run_simulation(SimConfig(method="dc_stream_diloco", tau=4, skew=0.6, byz_frac=0.0))
    r_t8_bg = run_simulation(SimConfig(method="byzguard_delay_diloco", tau=8, skew=0.6, byz_frac=0.0))
    r_t8_un = run_simulation(SimConfig(method="unweighted_async", tau=8, skew=0.6, byz_frac=0.0))
    check(
        r_t4_bg.final_loss < 0.05 and r_t4_dc.final_loss > 10.0,
        f"Staleness tau=4 wall broken: ByzGuard={r_t4_bg.final_loss:.4f} vs DC-Stream={r_t4_dc.final_loss:.2f}",
    )
    check(
        r_t8_bg.final_loss < 1.0 and r_t8_un.diverged,
        f"Staleness tau=8 stability: ByzGuard={r_t8_bg.final_loss:.4f} vs UnweightedAsync div={r_t8_un.diverged}",
    )

    # 3. Non-IID skew=0.7 minority-domain preservation
    r_sk_bg = run_simulation(SimConfig(method="byzguard_delay_diloco", tau=2, skew=0.7, byz_frac=0.0))
    r_sk_cm = run_simulation(SimConfig(method="coord_median", tau=2, skew=0.7, byz_frac=0.0))
    r_sk_dc = run_simulation(SimConfig(method="dc_stream_diloco", tau=2, skew=0.7, byz_frac=0.0))
    check(
        r_sk_bg.minority_final_err < 0.05 and r_sk_bg.minority_final_err < r_sk_cm.minority_final_err / 10.0,
        f"Non-IID skew=0.7 minority error: ByzGuard={r_sk_bg.minority_final_err:.4f} vs CoordMed={r_sk_cm.minority_final_err:.4f}, DC-Stream={r_sk_dc.minority_final_err:.4f}",
    )

    # 4. Scaled attack Byzantine sweep + f >= n/2 impossibility cliff
    r_b40 = run_simulation(SimConfig(method="byzguard_delay_diloco", tau=2, skew=0.4, byz_frac=0.40, attack="scaled_attack"))
    r_b51 = run_simulation(SimConfig(method="byzguard_delay_diloco", tau=2, skew=0.4, byz_frac=0.51, attack="scaled_attack"))
    check(
        not r_b40.diverged and r_b40.final_loss < 0.50 and r_b40.mean_byz_reputation < 0.05,
        f"Byzantine f/n=0.40 scaled_attack resisted: final={r_b40.final_loss:.4f}, byz_rep={r_b40.mean_byz_reputation:.3f}",
    )
    check(
        r_b51.diverged,
        f"Graveyard f/n=0.51 impossibility cliff confirmed: final={r_b51.final_loss:.2e}, div={r_b51.diverged}",
    )

    # 5. WAN wall-clock hiding
    wan = simulate_wan_wallclock()
    bg_wan = wan["byzguard_delay_diloco"]
    dc_wan = wan["dc_stream_diloco"]
    check(
        bg_wan.wan_hiding_pct > 80.0 and bg_wan.speedup_vs_sync_ddp > 400.0,
        f"WAN hiding (tau=4, 1G/180ms): ByzGuard={bg_wan.wan_hiding_pct:.1f}% hidden, {bg_wan.speedup_vs_sync_ddp:.1f}x vs SyncDDP (DC-Stream={dc_wan.speedup_vs_sync_ddp:.1f}x)",
    )

    # 6. Canonical claim.json check
    claim_path = HERE / "claim.json"
    claim_data = json.loads(claim_path.read_text())
    check(
        claim_data.get("schema_version") == "1.0" and claim_data.get("lab") == "byzantine-geo-wan-diloco" and len(claim_data.get("claims", [])) >= 5,
        f"Canonical claim.json v1 valid ({len(claim_data.get('claims', []))} claims)",
    )

    # 7. Lean 4 proofs compilation
    lean_bin = find_lean()
    proofs_path = HERE / "proofs.lean"
    if lean_bin and proofs_path.exists():
        import re
        raw = proofs_path.read_text()
        txt = re.sub(r"/-.*?-/", "", raw, flags=re.S)
        txt = re.sub(r"--.*", "", txt)
        has_sorry = bool(re.search(r"\bsorry\b", txt))
        has_mathlib = bool(re.search(r"\bimport\s+Mathlib\b", txt))
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, timeout=60)
        check(
            proc.returncode == 0 and not has_sorry and not has_mathlib,
            f"Lean 4 proofs ({lean_bin}): rc={proc.returncode}, sorry={has_sorry}, mathlib={has_mathlib}",
        )
    else:
        print("[SKIP] Lean 4 binary not found on PATH")

    elapsed = time.perf_counter() - t0
    print(f"\nElapsed: {elapsed:.2f}s | Failures: {len(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
