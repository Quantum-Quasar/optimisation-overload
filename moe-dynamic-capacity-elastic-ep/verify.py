#!/usr/bin/env python3
"""Deterministic verification script for moe-dynamic-capacity-elastic-ep."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from simulator import run_benchmark_suite  # noqa: E402


def find_lean() -> str | None:
    cand = Path.home() / ".elan" / "bin" / "lean"
    if cand.exists():
        return str(cand)
    return shutil.which("lean")


def main() -> int:
    t0 = time.perf_counter()
    failures: list[str] = []

    def check(cond: bool, msg: str) -> None:
        status = "PASS" if cond else "FAIL"
        print(f"[{status}] {msg}")
        if not cond:
            failures.append(msg)

    res = run_benchmark_suite(seed=42)

    # 1. Exact zero-drop conservation & HBM safety across all ElasticEP-ShadowMig runs
    all_cons_zero = all(
        r.conservation_error == 0
        for bench in res.values()
        for r in bench.values()
    )
    check(all_cons_zero, "Exact token conservation (conservation_error == 0 across all policies & traces)")

    # 2. Domain-shift scaling (64, 128, 256 GPUs): ElasticEP-ShadowMig vs Static EPLB, C=2.0, C=1.0
    for gpus, min_speedup_eplb in ((64, 10.0), (128, 15.0), (256, 20.0)):
        b = res[f"domain_shift_{gpus}gpu"]
        el = b["elastic_ep_shadowmig"]
        ep = b["static_eplb"]
        c2 = b["overprov_c2_pad"]
        c1 = b["static_c1_drop"]
        sp_eplb = ep.mean_step_ms / el.mean_step_ms
        check(
            el.drop_rate == 0.0
            and not el.hbm_oom
            and el.peak_hbm_gb <= 78.4 + 1e-6
            and sp_eplb >= min_speedup_eplb
            and el.effective_mfu_pct > max(ep.effective_mfu_pct, c2.effective_mfu_pct, c1.effective_mfu_pct)
            and el.quality_loss_delta < c1.quality_loss_delta / 10.0,
            (
                f"Domain shift {gpus} GPUs: ElasticEP={el.mean_step_ms:.2f}ms (MFU={el.effective_mfu_pct:.1f}%, "
                f"drop=0%, HBM={el.peak_hbm_gb:.1f}GB) -> {sp_eplb:.2f}x vs StaticEPLB ({ep.mean_step_ms:.2f}ms), "
                f"q_pen={el.quality_loss_delta:.4f} vs C1={c1.quality_loss_delta:.4f}, C2={c2.quality_loss_delta:.4f}"
            ),
        )

    # 3. Sudden Zipfian burst (s=0.0 -> 1.6) + Unbounded HBM OOM Graveyard
    zb = res["zipf_burst_64gpu"]
    el_z = zb["elastic_ep_shadowmig"]
    ep_z = zb["static_eplb"]
    c2_z = zb["overprov_c2_pad"]
    unb_z = zb["unbounded_replica_mig"]
    check(
        el_z.drop_rate == 0.0
        and not el_z.hbm_oom
        and (ep_z.mean_step_ms / el_z.mean_step_ms) > 7.0
        and el_z.mean_step_ms < c2_z.mean_step_ms,
        (
            f"Sudden Zipf s=0.0->1.6 (64 GPUs): ElasticEP={el_z.mean_step_ms:.2f}ms "
            f"({ep_z.mean_step_ms / el_z.mean_step_ms:.2f}x vs StaticEPLB, "
            f"{c2_z.mean_step_ms / el_z.mean_step_ms:.2f}x vs C=2.0), drop=0%, HBM={el_z.peak_hbm_gb:.1f}GB"
        ),
    )
    check(
        unb_z.hbm_oom and unb_z.peak_hbm_gb > 80.0,
        f"Graveyard [Unbounded Replica HBM Blowup]: peak_hbm={unb_z.peak_hbm_gb:.1f}GB > 80.0GB (OOM={unb_z.hbm_oom})",
    )

    # 4. Zero-hysteresis thrashing Graveyard on noisy oscillation
    no = res["noisy_oscillation_64gpu"]
    el_n = no["elastic_ep_shadowmig"]
    zh_n = no["zero_hysteresis_mig"]
    check(
        el_n.total_migrations == 0
        and el_n.total_thrashing_events == 0
        and zh_n.total_thrashing_events > 500
        and zh_n.mean_step_ms > el_n.mean_step_ms * 1.8,
        (
            f"Graveyard [Zero-Hysteresis Thrashing]: ElasticEP mig={el_n.total_migrations} thrash={el_n.total_thrashing_events} "
            f"({el_n.mean_step_ms:.2f}ms) vs ZeroHyst mig={zh_n.total_migrations} thrash={zh_n.total_thrashing_events} "
            f"({zh_n.mean_step_ms:.2f}ms, {zh_n.mean_step_ms / el_n.mean_step_ms:.2f}x slower)"
        ),
    )

    # 5. Hard C=1.0 drop cliff & Overprov C=2.0 padding tax Graveyard
    c1_s0 = res["zipf_sweep_s0.0"]["static_c1_drop"]
    c1_s12 = res["zipf_sweep_s1.2"]["static_c1_drop"]
    c1_s16 = res["zipf_sweep_s1.6"]["static_c1_drop"]
    c2_s0 = res["zipf_sweep_s0.0"]["overprov_c2_pad"]
    el_s0 = res["zipf_sweep_s0.0"]["elastic_ep_shadowmig"]
    check(
        c1_s0.drop_rate < 0.02 and c1_s12.drop_rate > 0.60 and c1_s16.drop_rate > 0.80,
        f"Graveyard [Hard C=1.0 Drop Spike]: drop s=0.0={c1_s0.drop_rate*100:.2f}%, s=1.2={c1_s12.drop_rate*100:.2f}%, s=1.6={c1_s16.drop_rate*100:.2f}%",
    )
    check(
        c2_s0.mean_step_ms / el_s0.mean_step_ms > 1.90,
        f"Graveyard [Overprov C=2.0 Padding Tax]: s=0.0 C2={c2_s0.mean_step_ms:.2f}ms vs ElasticEP={el_s0.mean_step_ms:.2f}ms ({c2_s0.mean_step_ms / el_s0.mean_step_ms:.2f}x tax)",
    )

    # 6. Canonical claim.json v1 validation
    claim_path = HERE / "claim.json"
    claim_data = json.loads(claim_path.read_text())
    not_prom = [c for c in claim_data.get("claims", []) if c.get("verdict") == "NOT_PROMISING"]
    check(
        claim_data.get("schema_version") == "1.0"
        and claim_data.get("lab") == "moe-dynamic-capacity-elastic-ep"
        and len(claim_data.get("claims", [])) >= 6
        and len(not_prom) >= 3,
        f"Canonical claim.json v1 valid ({len(claim_data.get('claims', []))} claims, {len(not_prom)} NOT_PROMISING)",
    )

    # 7. Lean 4 pure Init proofs check
    lean_bin = find_lean()
    proofs_path = HERE / "proofs.lean"
    check(lean_bin is not None and proofs_path.exists(), f"Lean 4 binary & proofs.lean present ({lean_bin})")
    if lean_bin and proofs_path.exists():
        raw = proofs_path.read_text()
        txt = re.sub(r"/-.*?-/", "", raw, flags=re.S)
        txt = re.sub(r"--.*", "", txt)
        has_sorry = bool(re.search(r"\bsorry\b", txt))
        has_mathlib = bool(re.search(r"\bimport\s+Mathlib\b", txt))
        has_axiom = bool(re.search(r"\baxiom\b", txt))
        thm_count = len(re.findall(r"\btheorem\s+", txt))
        proc = subprocess.run([lean_bin, str(proofs_path)], capture_output=True, text=True, timeout=60)
        check(
            proc.returncode == 0 and not has_sorry and not has_mathlib and not has_axiom and thm_count >= 6,
            f"Lean 4 proofs ({thm_count} theorems): rc={proc.returncode}, sorry={has_sorry}, mathlib={has_mathlib}, axiom={has_axiom}",
        )

    elapsed = time.perf_counter() - t0
    check(elapsed < 20.0, f"Runtime budget <20s satisfied ({elapsed:.2f}s)")
    print(f"\nElapsed: {elapsed:.2f}s | Failures: {len(failures)}")
    return 0 if not failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
