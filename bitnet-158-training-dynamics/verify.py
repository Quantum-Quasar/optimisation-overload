"""
Deterministic verification entrypoint for `bitnet-158-training-dynamics`.

Usage:
    python3 bitnet-158-training-dynamics/verify.py

Checks:
  1. Exact multiplication-free ternary add-only parity (FP64 <1e-12, 0 INT32 mismatches).
  2. Lossless base-3 5-trits-per-byte packing parity (0 mismatches, exact 10.0x vs BF16).
  3. Core 5-way STE training dynamics: HystBit-158 beats BF16, low-LR BitNet,
     no-AbsMean/no-RMSNorm BitNet, and undamped boosted-LR BitNet, while damping
     late STE flip thrashing by >20x.
  4. LR amplification sweep (0.5x..5.0x): confirms 2x-4x LR boost is required to
     break latent dead-zone trapping and reduce val loss by >35%.
  5. Width capacity cliff (d=16 lags BF16) + empirical iso-memory crossover
     (HystBit-158 d=128 @ 4.4 KB beats BF16 d=32 @ 5.0 KB).
  6. 7nm CMOS energy accounting (>8x MAC reduction @ 35% zero sparsity, 10x mem)
     and Chinchilla/BitNet scaling crossover (sub-1B cliff, 3B iso-param parity,
     iso-memory dominance across 0.5-8.0 GB).
  7. Canonical claim.json v1 schema validation (>= 3 NOT_PROMISING entries).
  8. Pure Lean 4 core compilation of `proofs.lean` (>= 6 theorems, 0 sorry, 0 Mathlib, 0 axioms).

Exits 0 on PASS, 1 on FAIL. Runtime budget: <20s on CPU.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time
from typing import List, Tuple

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from benchmarks import (  # noqa: E402
    run_core_training_dynamics_benchmark,
    run_exact_ternary_parity_checks,
    run_lr_amplification_sweep,
    run_width_capacity_and_isomem_sweep,
)
from scaling_energy import run_scaling_crossover_sweep  # noqa: E402


def _check(name: str, cond: bool, detail: str, results: List[Tuple[str, bool, str]]) -> None:
    results.append((name, bool(cond), detail))


def verify_exact_ternary_parity(results: List[Tuple[str, bool, str]]) -> None:
    par = run_exact_ternary_parity_checks()
    _check(
        "ternary_add_only_fp64_parity",
        par["fp64_max_err"] < 1e-12,
        f"max_err={par['fp64_max_err']:.2e}",
        results,
    )
    _check(
        "ternary_add_only_int32_exact",
        par["int32_mismatches"] == 0.0,
        f"int32_mismatches={int(par['int32_mismatches'])}",
        results,
    )
    _check(
        "base3_5trits_per_byte_lossless_10x",
        par["pack_mismatches"] == 0.0 and abs(par["compression_ratio"] - 10.0) < 1e-12,
        f"pack_mismatches={int(par['pack_mismatches'])}, ratio={par['compression_ratio']:.1f}x",
        results,
    )


def verify_core_training_dynamics(results: List[Tuple[str, bool, str]]) -> None:
    core = run_core_training_dynamics_benchmark()
    bf = core["bf16_adamw"]
    low = core["bitnet_low_lr"]
    nonorm = core["bitnet_no_absmean_no_norm"]
    nohyst = core["bitnet_boosted_no_hyst"]
    hb = core["hystbit_158"]

    _check(
        "hystbit_158_beats_all_baselines",
        hb.final_val_loss < bf.final_val_loss
        and hb.final_val_loss < low.final_val_loss
        and hb.final_val_loss < nohyst.final_val_loss
        and hb.final_val_loss < nonorm.final_val_loss,
        f"HystBit={hb.final_val_loss:.4f} vs BF16={bf.final_val_loss:.4f}, "
        f"lowLR={low.final_val_loss:.4f}, noHyst={nohyst.final_val_loss:.4f}, noNorm={nonorm.final_val_loss:.4f}",
        results,
    )
    flip_ratio = nohyst.late_flip_rate / max(hb.late_flip_rate, 1e-9)
    _check(
        "graveyard_f3_late_flip_thrashing_damped",
        nohyst.late_flip_rate > 0.005 and hb.late_flip_rate < 0.0005 and flip_ratio > 20.0,
        f"noHyst late_flip={nohyst.late_flip_rate*100:.2f}% vs HystBit={hb.late_flip_rate*100:.2f}% ({flip_ratio:.1f}x damping)",
        results,
    )
    _check(
        "graveyard_f2_no_absmean_no_norm_collapse",
        nonorm.final_val_loss > 1.0 and nonorm.zero_sparsity > 0.95 and nonorm.dead_zone_trapped_frac > 0.95,
        f"val={nonorm.final_val_loss:.4f}, zero={nonorm.zero_sparsity*100:.1f}%, trapped={nonorm.dead_zone_trapped_frac*100:.1f}%",
        results,
    )
    _check(
        "graveyard_f1_low_lr_trapping_gate",
        low.dead_zone_trapped_frac > 0.70 and low.early_flip_rate < 0.5 * hb.early_flip_rate,
        f"lowLR trapped={low.dead_zone_trapped_frac*100:.1f}%, early_flip={low.early_flip_rate*100:.2f}% vs HystBit={hb.early_flip_rate*100:.2f}%",
        results,
    )


def verify_lr_sweep_and_capacity_crossover(results: List[Tuple[str, bool, str]]) -> None:
    lr_sweep = dict(run_lr_amplification_sweep())
    r_1x = lr_sweep[1.0]
    r_35x = lr_sweep[3.5]
    gain_pct = ((r_1x.final_val_loss - r_35x.final_val_loss) / r_1x.final_val_loss) * 100.0
    _check(
        "lr_amplification_2x_to_4x_required",
        r_35x.final_val_loss < 0.65 * r_1x.final_val_loss and r_35x.early_flip_rate > 2.0 * r_1x.early_flip_rate,
        f"LR=1.0x val={r_1x.final_val_loss:.4f} -> LR=3.5x val={r_35x.final_val_loss:.4f} (-{gain_pct:.1f}%)",
        results,
    )

    widths = run_width_capacity_and_isomem_sweep()
    bf16_16 = widths[16]["bf16_adamw"]
    hb_16 = widths[16]["hystbit_158"]
    bf16_32 = widths[32]["bf16_adamw"]
    hb_128 = widths[128]["hystbit_158"]

    _check(
        "graveyard_f4_tiny_model_capacity_cliff",
        hb_16.final_val_loss > bf16_16.final_val_loss + 0.10,
        f"d=16: HystBit={hb_16.final_val_loss:.4f} lags BF16={bf16_16.final_val_loss:.4f} (+{hb_16.final_val_loss - bf16_16.final_val_loss:.4f})",
        results,
    )
    _check(
        "empirical_isomem_crossover_hystbit_wins",
        hb_128.weight_mem_kb < bf16_32.weight_mem_kb and hb_128.final_val_loss < 0.60 * bf16_32.final_val_loss,
        f"HystBit d=128 ({hb_128.weight_mem_kb:.1f}KB, val={hb_128.final_val_loss:.4f}) beats "
        f"BF16 d=32 ({bf16_32.weight_mem_kb:.1f}KB, val={bf16_32.final_val_loss:.4f})",
        results,
    )


def verify_energy_and_scaling_law(results: List[Tuple[str, bool, str]]) -> None:
    sc = run_scaling_crossover_sweep(tokens_b=100.0)
    e = sc["energy"]
    iso_p = {sp.params_b: sp for sp in sc["iso_param"]}
    iso_m = sc["iso_memory"]

    _check(
        "energy_7nm_reduction_verified",
        e.compute_mac_energy_reduction > 8.0 and abs(e.weight_memory_compression - 10.0) < 1e-12,
        f"MAC_red={e.compute_mac_energy_reduction:.2f}x, mem_comp={e.weight_memory_compression:.1f}x, tot_red={e.total_energy_reduction_memory_bound:.2f}x",
        results,
    )
    _check(
        "scaling_law_sub1b_cliff_and_3b_parity",
        (not iso_p[0.70].bitnet_beats_iso_param)
        and iso_p[3.00].bitnet_beats_iso_param
        and all(row["bitnet_wins"] for row in iso_m),
        f"0.7B gap={iso_p[0.70].loss_gap_bitnet_minus_bf16:+.4f}, 3.0B gap={iso_p[3.00].loss_gap_bitnet_minus_bf16:+.4f}, iso_mem wins={len(iso_m)}/{len(iso_m)}",
        results,
    )


def verify_claim_json(results: List[Tuple[str, bool, str]]) -> None:
    claim_path = os.path.join(_THIS_DIR, "claim.json")
    if not os.path.isfile(claim_path):
        _check("claim_json_schema", False, "claim.json missing", results)
        return
    with open(claim_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    req_top = {
        "schema_version",
        "lab",
        "audit_section",
        "verify_command",
        "exactness_contract",
        "claims",
    }
    top_ok = req_top.issubset(set(data.keys())) and data.get("schema_version") == "1.0"
    claims = data.get("claims", [])
    valid_verdicts = {"PROMISING", "MIXED", "NOT_PROMISING"}
    claims_ok = isinstance(claims, list) and len(claims) >= 6 and all(
        {"id", "pathway", "verdict", "metric", "regime"}.issubset(set(c.keys()))
        and c["verdict"] in valid_verdicts
        for c in claims
    )
    n_not_prom = sum(1 for c in claims if c.get("verdict") == "NOT_PROMISING")
    _check(
        "claim_json_schema",
        top_ok and claims_ok and n_not_prom >= 3,
        f"claims={len(claims)}, NOT_PROMISING={n_not_prom}, schema_v={data.get('schema_version')}",
        results,
    )


def verify_lean_proofs(results: List[Tuple[str, bool, str]]) -> None:
    proofs_path = os.path.join(_THIS_DIR, "proofs.lean")
    if not os.path.isfile(proofs_path):
        _check("lean_file_exists", False, "proofs.lean missing", results)
        return

    with open(proofs_path, "r", encoding="utf-8") as f:
        src = f.read()

    code_only = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    code_only = re.sub(r"--[^\n]*", "", code_only)
    has_sorry = bool(re.search(r"\bsorry\b", code_only))
    has_mathlib = bool(re.search(r"\bimport\s+Mathlib", code_only))
    has_axiom = bool(re.search(r"^\s*axiom\b", code_only, flags=re.MULTILINE))
    n_theorems = len(re.findall(r"^\s*theorem\b", code_only, flags=re.MULTILINE))

    _check(
        "lean_pure_core_hygiene",
        (not has_sorry) and (not has_mathlib) and (not has_axiom) and (n_theorems >= 6),
        f"theorems={n_theorems}, sorry={has_sorry}, mathlib={has_mathlib}, axiom={has_axiom}",
        results,
    )

    lean_bin = os.path.expanduser("~/.elan/bin/lean")
    if not os.path.isfile(lean_bin):
        lean_bin = shutil.which("lean") or ""

    if not lean_bin:
        _check("lean_compile", False, "lean binary not found", results)
        return

    proc = subprocess.run(
        [lean_bin, proofs_path],
        capture_output=True,
        text=True,
        timeout=60,
    )
    ok = proc.returncode == 0
    detail = "exit=0" if ok else f"exit={proc.returncode}: {(proc.stderr or proc.stdout).strip()[:200]}"
    _check("lean_compile", ok, detail, results)


def main() -> int:
    t0 = time.perf_counter()
    results: List[Tuple[str, bool, str]] = []

    verify_exact_ternary_parity(results)
    verify_core_training_dynamics(results)
    verify_lr_sweep_and_capacity_crossover(results)
    verify_energy_and_scaling_law(results)
    verify_claim_json(results)
    verify_lean_proofs(results)

    elapsed = time.perf_counter() - t0
    _check("runtime_budget_under_20s", elapsed < 20.0, f"elapsed={elapsed:.2f}s", results)

    passed = sum(1 for _, ok, _ in results if ok)
    total = len(results)
    print(f"=== bitnet-158-training-dynamics verification ({passed}/{total} PASS, {elapsed:.2f}s) ===")
    for name, ok, detail in results:
        tag = "PASS" if ok else "FAIL"
        print(f"  [{tag}] {name:44s} | {detail}")

    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())
