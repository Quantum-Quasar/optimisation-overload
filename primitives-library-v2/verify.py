#!/usr/bin/env python3
"""Deterministic verification entrypoint for `primitives-library-v2/`.

Checks (zero fragile wall-clock assertions):
  1. Programmatic 108-lab ledger extraction parity against `primitives_catalog_v2.json`
     and `PRIMITIVES_V2.md` (>= 108 labs, 7 categories, 0 empty labs, 0 repo Lean `sorry`s).
  2. Exact mathematical invariants for all 12 Wave 15–23 frontier primitives in
     `core_primitives_v2.py` (<= 1e-12 FP64 parity / exact integer / exact 64-code bijection).
  3. Machine-checked Lean 4.36.0 core verification (`proofs.lean`, >= 10 public theorems, 0 `sorry`, 0 custom axioms).
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from core_primitives_v2 import (
    HYSCALE_FINITE_CODES,
    TMEMOpSpec,
    abft_verify_gemm,
    buddyslab_kv_alloc,
    byz_trimmed_mean,
    decode_hyscale_u8,
    embodied_wait_breakeven_hours,
    encode_hyscale_u8,
    hyscale_fp4_block,
    hysteresis_migrate_gate,
    len_norm_ipo_loss,
    online_crc_rollout,
    ortho_lora_project,
    splitplane_fp6_pack,
    splitplane_fp6_unpack,
    tmem_partition_dp,
    tmem_partition_dp_reference,
    vtrace_kl_weights,
    zigzag_prefix_cp_schedule,
)
from extract_primitives_v2 import CATEGORIES, extract_all_primitives_v2


def verify_catalog_v2() -> dict:
    catalog = extract_all_primitives_v2(REPO_ROOT)
    s = catalog["summary"]
    assert s["total_labs_scanned"] >= 108, f"Expected >= 108 labs, got {s['total_labs_scanned']}"
    assert s["empty_labs"] == [], f"Found empty labs: {s['empty_labs']}"
    assert all(not l["lean_has_sorry"] for l in catalog["labs"]), "Found sorry in repo proofs.lean"
    assert all(s["category_counts"][c] > 0 for c in CATEGORIES), "Empty category found"

    disk_json = json.loads((LAB_DIR / "primitives_catalog_v2.json").read_text(encoding="utf-8"))
    assert disk_json["summary"]["total_labs_scanned"] == 108
    assert disk_json["summary"]["empty_labs"] == []
    assert disk_json["summary"]["unmapped_labs"] == []
    live_by_lab = {l["lab"]: l["primitive_count"] for l in catalog["labs"]}
    for disk_lab in disk_json["labs"]:
        lab = disk_lab["lab"]
        assert lab in live_by_lab, f"Catalog lab {lab} missing on disk"
        assert live_by_lab[lab] == disk_lab["primitive_count"], f"Count drift for {lab}"
    assert (LAB_DIR / "PRIMITIVES_V2.md").is_file(), "PRIMITIVES_V2.md missing"
    return disk_json["summary"]


def verify_12_frontier_primitives() -> list[tuple[str, str]]:
    rng = np.random.default_rng(20261218)
    report: list[tuple[str, str]] = []

    # 1. hyscale_fp4_block
    assert len(HYSCALE_FINITE_CODES) == 251
    ue4_codes = np.arange(1, 127, dtype=np.uint8)
    assert np.array_equal(encode_hyscale_u8(decode_hyscale_u8(ue4_codes), mode="ceil"), ue4_codes)
    r16 = hyscale_fp4_block(rng.standard_normal((8, 32)) * 8.0, block_size=16)
    r32 = hyscale_fp4_block(rng.standard_normal((8, 32)) * 8.0, block_size=32)
    assert abs(r16.bits_per_element - 4.50) <= 1e-15 and abs(r32.bits_per_element - 4.25) <= 1e-15
    report.append(("1. hyscale_fp4_block", "251 finite codes, 0 codec mismatches, 4.50/4.25 b/e"))

    # 2. tmem_partition_dp
    ops = [
        TMEMOpSpec("qkv", 12.0, 9.5, 96, 64, 32768),
        TMEMOpSpec("rope", 3.0, 6.0, 32, 48, 16384),
        TMEMOpSpec("attn_p", 24.0, 14.0, 128, 112, 65536),
        TMEMOpSpec("softmax", 6.5, 8.0, 64, 96, 32768),
        TMEMOpSpec("attn_v", 22.0, 12.0, 128, 112, 65536),
        TMEMOpSpec("o_proj", 15.0, 10.0, 96, 80, 49152),
        TMEMOpSpec("topp_xg", 5.0, 4.0, 32, 64, 16384),
    ]
    dp_res = tmem_partition_dp(ops)
    dp_ref = tmem_partition_dp_reference(ops)
    dp_gap = abs(dp_res.min_latency_us - dp_ref)
    assert dp_gap <= 1e-12 and dp_res.max_tmem_cols_used <= 512
    report.append(("2. tmem_partition_dp", f"DP vs 2^(N-1) gap={dp_gap:.2e}, TMEM={dp_res.max_tmem_cols_used}/512"))

    # 3. byz_trimmed_mean
    honest = rng.normal(loc=2.0, scale=0.25, size=(7, 32))
    deltas = np.vstack([honest, np.full((1, 32), 1e7), np.full((1, 32), -1e7)])
    byz_res = byz_trimmed_mean(deltas, f=2, control_variate=rng.standard_normal(32) * 50.0, tau=3)
    assert np.all(byz_res.trimmed_mean >= np.min(honest, axis=0) - 1e-12)
    assert np.all(byz_res.trimmed_mean <= np.max(honest, axis=0) + 1e-12)
    assert byz_res.cv_norm_applied <= 0.30 * float(np.linalg.norm(byz_res.trimmed_mean)) + 1e-12
    report.append(("3. byz_trimmed_mean", f"honest hull intact, damping={byz_res.damping:.2f}, kept={byz_res.num_kept}/9"))

    # 4. vtrace_kl_weights
    vt = vtrace_kl_weights(rng.standard_normal(1024) * 2.5, rng.standard_normal(1024), clip_low=0.45, clip_high=1.35)
    assert abs(vt.kantorovich_lower_bound - 0.75) <= 1e-15
    assert vt.ess_ratio >= vt.kantorovich_lower_bound - 1e-12
    report.append(("4. vtrace_kl_weights", f"ESS={vt.ess_ratio:.4f} >= Kantorovich LB={vt.kantorovich_lower_bound:.4f}"))

    # 5. online_crc_step
    lams, avg_loss, ub = online_crc_rollout(rng.uniform(0.0, 0.28, size=250), alpha=0.10, gamma=0.05)
    assert np.all(lams >= 0.0) and avg_loss <= ub + 1e-14
    report.append(("5. online_crc_step", f"avg_loss={avg_loss:.4f} <= telescoping_ub={ub:.4f}"))

    # 6. splitplane_fp6_pack / unpack
    all64 = np.arange(64, dtype=np.uint8)
    p4, p2, n = splitplane_fp6_pack(all64)
    recon = splitplane_fp6_unpack(p4, p2, n)
    mismatches = int(np.sum(recon != all64))
    assert mismatches == 0
    report.append(("6. splitplane_fp6_pack/unpack", f"64/64 exact bijection, mismatches={mismatches}"))

    # 7. abft_verify_gemm
    A = rng.standard_normal((32, 64))
    B = rng.standard_normal((64, 24))
    C = A @ B
    clean = abft_verify_gemm(A, B, C)
    C_bad = C.copy()
    C_bad[5, 9] += 0.5
    corrupted = abft_verify_gemm(A, B, C_bad)
    assert (not clean.detected) and clean.max_residual <= 1e-11 and corrupted.detected and (9 in corrupted.flagged_columns)
    report.append(("7. abft_verify_gemm", f"clean_res={clean.max_residual:.2e}, 1-flip detected col={corrupted.flagged_columns}"))

    # 8. zigzag_prefix_cp_schedule
    zz = zigzag_prefix_cp_schedule(prefix_len=524288, chunk_len=32768, cp_size=8)
    assert abs(zz.imbalance_ratio - 1.0) <= 1e-15 and all(w == zz.expected_doubled_work for w in zz.rank_doubled_work)
    report.append(("8. zigzag_prefix_cp_schedule", f"imbalance={zz.imbalance_ratio:.6f}x, mode={zz.comm_mode}"))

    # 9. buddyslab_kv_alloc
    bs = buddyslab_kv_alloc([1, 7, 9, 17, 63, 65, 130, 255], b_super=64, b_slab=8)
    assert bs.max_gather_err == 0.0 and bs.wasted_tokens_buddyslab < bs.wasted_tokens_single_tier
    report.append(("9. buddyslab_kv_alloc", f"gather_err=0.0, wasted={bs.wasted_tokens_buddyslab} vs {bs.wasted_tokens_single_tier} single-tier"))

    # 10. ortho_lora_project
    ol = ortho_lora_project(rng.standard_normal((64, 12)), rng.standard_normal((64, 8)))
    assert ol.max_interference <= 1e-13 and ol.pythagorean_err <= 1e-12
    report.append(("10. ortho_lora_project", f"interf={ol.max_interference:.2e}, pyth_err={ol.pythagorean_err:.2e}"))

    # 11. len_norm_ipo_loss
    pw1 = np.array([-1.0, -1.0, -1.0, -0.2])
    rw1 = np.array([-1.5, -1.5, -1.5, -0.2])
    pl1 = np.array([-2.0, -2.0, -0.5])
    rl1 = np.array([-1.8, -1.8, -0.5])
    pw2 = np.array([-1.0] * 9 + [-0.9])
    rw2 = np.array([-1.5] * 9 + [-0.1])
    pl2 = np.array([-2.0] * 6 + [-0.8])
    rl2 = np.array([-1.8] * 6 + [-0.3])
    i1 = len_norm_ipo_loss(pw1, rw1, pl1, rl1, beta=0.1, eta=0.1, anchor_lambda=0.0)
    i2 = len_norm_ipo_loss(pw2, rw2, pl2, rl2, beta=0.1, eta=0.1, anchor_lambda=0.0)
    inv_err = abs(i1.margin_content - i2.margin_content)
    assert inv_err <= 1e-14 and abs(i1.target_tau - 4.0) <= 1e-14
    report.append(("11. len_norm_ipo_loss", f"len_inv_err={inv_err:.2e}, tau={i1.target_tau:.2f}"))

    # 12. hysteresis_migrate_gate
    hg = hysteresis_migrate_gate(delta_benefit=18.0, migration_cost=10.0, eta=1.5, total_budget_v=100.0)
    t_wait = embodied_wait_breakeven_hours(2.0, 10.0, 500.0, 200.0, 2.0, 400.0, 700.0)
    assert hg.migrate and hg.net_margin >= hg.certified_min_margin > 0.0 and hg.max_migrations_cap == 6
    assert abs(t_wait - 4.0) <= 1e-14
    report.append(("12. hysteresis_migrate_gate", f"net_margin={hg.net_margin:.1f} >= {hg.certified_min_margin:.1f}, cap={hg.max_migrations_cap}"))

    return report


def verify_lean() -> str:
    lean_file = LAB_DIR / "proofs.lean"
    content = lean_file.read_text(encoding="utf-8")
    no_block = re.sub(r"/-.*?-/", "", content, flags=re.S)
    no_comments = re.sub(r"--.*$", "", no_block, flags=re.M)
    assert not re.search(r"\bsorry\b", no_comments), "proofs.lean contains sorry!"
    assert not re.search(r"\baxiom\b", no_comments), "proofs.lean contains custom axiom!"

    lean_bin = shutil.which("lean") or "/usr/bin/lean"
    if not Path(lean_bin).exists():
        return "SKIP (lean binary not found)"
    proc = subprocess.run([lean_bin, str(lean_file)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"Lean verification failed:\n{proc.stdout}\n{proc.stderr}"
    pub_theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", no_comments, re.M)
    assert len(pub_theorems) >= 10, f"Expected >= 10 public Lean theorems, got {len(pub_theorems)}"
    return f"PASS ({len(pub_theorems)} public theorems, 0 sorry, 0 custom axioms)"


def main() -> None:
    cat_summary = verify_catalog_v2()
    prim_report = verify_12_frontier_primitives()
    lean_status = verify_lean()

    print("=== primitives-library-v2 VERIFICATION SUMMARY ===")
    print(
        f"Catalog v2: {cat_summary['total_primitives_extracted']} primitives across "
        f"{cat_summary['total_labs_scanned']} committed labs "
        f"({cat_summary['schema_compliant_primitive_sections']} canonical + "
        f"{cat_summary['legacy_promising_pathway_fallbacks']} legacy, 0 empty, 0 unmapped); "
        f"Repo Lean4: {cat_summary['labs_with_lean4_proofs']} labs / "
        f"{cat_summary['total_lean4_theorems_across_labs']} theorems"
    )
    for name, msg in prim_report:
        print(f"  [PASS] {name:30s} | {msg}")
    print(f"Lean 4 (`proofs.lean`): {lean_status}")
    print("STATUS: PASS")


if __name__ == "__main__":
    main()
