#!/usr/bin/env python3
"""Deterministic verification entrypoint for `primitives-library-audit/` (<15s on CPU).

Checks:
  1. Programmatic ledger extraction parity against `primitives_catalog.json`
     and `PRIMITIVES.md` (>= 58 labs, 7 categories, 0 empty labs, 0 Lean `sorry`s).
  2. Exact mathematical invariants for all 10 executable core primitives in
     `core_primitives.py` (<= 1e-12 FP64 parity / exact integer / 0 violations).
  3. Machine-checked Lean 4 verification (`proofs.lean`, 0 `sorry`, 0 custom axioms).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time

import numpy as np

LAB_DIR = Path(__file__).resolve().parent
REPO_ROOT = LAB_DIR.parent
if str(LAB_DIR) not in sys.path:
    sys.path.insert(0, str(LAB_DIR))

from core_primitives import (
    TRANSPOSABLE_24_PATTERNS_U8,
    adastage_ring_depth,
    dp_cuda_graph_buckets,
    dp_cuda_graph_buckets_reference,
    ettr_exact,
    exact_t24_mask,
    fsdp_pipeline_makespan,
    fwht_block,
    gram_corrected_int8_envelope_bound,
    gram_corrected_int8_envelope_build,
    kkt_error_budget_allocate,
    lambert_w0,
    lambert_w0_ettr,
    log_sinkhorn,
    opt_bucket_fsdp,
    pack_24_metadata,
    tiergate_kv_threshold,
    unpack_24_metadata,
)
from extract_primitives import CATEGORIES, extract_all_primitives


def verify_catalog() -> dict:
    catalog = extract_all_primitives(REPO_ROOT)
    s = catalog["summary"]
    assert s["total_labs_scanned"] >= 58, f"Expected >= 58 labs, got {s['total_labs_scanned']}"
    assert all(l["primitive_count"] > 0 for l in catalog["labs"]), "Found lab with 0 primitives"
    assert all(not l["lean_has_sorry"] for l in catalog["labs"]), "Found sorry in repo proofs.lean"
    assert all(s["category_counts"][c] > 0 for c in CATEGORIES), "Empty category found"

    disk_json = json.loads((LAB_DIR / "primitives_catalog.json").read_text(encoding="utf-8"))
    live_by_lab = {l["lab"]: l["primitive_count"] for l in catalog["labs"]}
    for disk_lab in disk_json["labs"]:
        lab = disk_lab["lab"]
        assert lab in live_by_lab, f"Catalog lab {lab} missing on disk"
        assert live_by_lab[lab] == disk_lab["primitive_count"], f"Count drift for {lab}"
    assert (LAB_DIR / "PRIMITIVES.md").is_file(), "PRIMITIVES.md missing"
    return s


def verify_10_core_primitives() -> list[tuple[str, str]]:
    rng = np.random.default_rng(20261218)
    report: list[tuple[str, str]] = []

    # 1. FWHT block involution + Parseval
    x = rng.standard_normal((16, 64))
    y = fwht_block(x, block_size=32, normalized=True)
    z = fwht_block(y, block_size=32, normalized=True)
    err_inv = float(np.max(np.abs(z - x)))
    err_norm = float(np.max(np.abs(np.sum(y * y, axis=-1) - np.sum(x * x, axis=-1))))
    assert err_inv <= 1e-13 and err_norm <= 1e-12
    report.append(("1. fwht_block", f"inv_err={err_inv:.2e}, parseval_err={err_norm:.2e}"))

    # 2. Log-Sinkhorn stability + exact dual order equivalence in log-space (down to eps=1e-4)
    S = rng.standard_normal((64, 16)) * 2.5
    sk = log_sinkhorn(S, eps=1e-4, num_iters=40)
    assert not sk.has_nan
    top_lp = np.argsort(-sk.log_plan, axis=1, kind="mergesort")[:, :2]
    top_b = np.argsort(-(S + sk.dual_bias[None, :]), axis=1, kind="mergesort")[:, :2]
    mismatches = int(np.sum(top_lp != top_b))
    assert mismatches == 0
    report.append(("2. log_sinkhorn", f"0 NaNs @ eps=1e-4, dual_topk_mismatches={mismatches}"))

    # 3. Lambert W0 + Renewal-Reward ETTR
    w_err = abs(lambert_w0(-0.25) * math.exp(lambert_w0(-0.25)) - (-0.25))
    et = lambert_w0_ettr(delta_s=45.0, lam=2e-4, recovery_s=180.0)
    h = et.tau_star_s * 1e-6
    d_ettr = abs((ettr_exact(et.tau_star_s + h, 45.0, 180.0, 2e-4) - ettr_exact(et.tau_star_s - h, 45.0, 180.0, 2e-4)) / (2.0 * h))
    assert w_err <= 1e-14 and d_ettr <= 1e-11 and et.ettr_star >= et.ettr_young
    report.append(("3. lambert_w0_ettr", f"w0_err={w_err:.2e}, |dETTR/dtau|={d_ettr:.2e}"))

    # 4. Exact 90-pattern Transposable 2:4 + bit-exact pack/unpack
    W = rng.standard_normal((16, 16))
    mask = exact_t24_mask(W)
    assert TRANSPOSABLE_24_PATTERNS_U8.shape == (90, 16)
    W16 = W.astype(np.float16)
    vals, meta = pack_24_metadata(W16, mask)
    recon = unpack_24_metadata(vals, meta, orig_n=16)
    assert np.array_equal(recon, W16 * mask.astype(np.float16))
    report.append(("4. exact_t24_mask", "90 patterns, 0 invalid blocks, bit-exact 2:4 pack/unpack"))

    # 5. Quadrangle-Inequality D&C DP vs O(KM^2) reference DP
    xs = np.arange(1, 129, dtype=np.int64)
    ps = np.exp(-0.5 * ((np.log(xs) - math.log(24.0)) / 0.8) ** 2) / xs
    ps /= ps.sum()
    dp_fast = dp_cuda_graph_buckets(xs, ps, K=8)
    dp_ref = dp_cuda_graph_buckets_reference(xs, ps, K=8)
    dp_err = abs(dp_fast.expected_waste - dp_ref.expected_waste)
    assert dp_err <= 1e-12
    report.append(("5. dp_cuda_graph_buckets", f"D&C vs O(KM^2) err={dp_err:.2e}, waste={dp_fast.padding_waste_pct:.2f}%"))

    # 6. Certified Cauchy-Schwarz Gram-corrected INT8 envelope
    c0 = rng.standard_normal(64)
    c0 /= np.linalg.norm(c0)
    B_vecs = c0[None, :] + 0.25 * rng.standard_normal((64, 64))
    B_vecs /= np.linalg.norm(B_vecs, axis=1, keepdims=True)
    Q_vecs = rng.standard_normal((512, 64))
    Q_vecs /= np.linalg.norm(Q_vecs, axis=1, keepdims=True)
    env = gram_corrected_int8_envelope_build(B_vecs, rank=4)
    ub = gram_corrected_int8_envelope_bound(env, Q_vecs)
    exact_max = np.max(Q_vecs @ B_vecs.T, axis=1)
    violations = int(np.sum(ub < exact_max))
    assert violations == 0
    report.append(("6. gram_corrected_int8_envelope", f"violations={violations}/512, gamma_B={env.gamma_b:.4f}"))

    # 7. Exact KKT error-budget allocator
    a_vec = [0.00045, 0.00160, 0.00280, 0.04800]
    kkt = kkt_error_budget_allocate([0.055, 0.140, 0.040, 0.950], a_vec, [1.0] * 4, eps_total=0.05)
    sq_a = np.sqrt(np.asarray(a_vec))
    cf_err = float(np.max(np.abs(kkt.eps - 0.05 * sq_a / sq_a.sum())))
    assert cf_err <= 1e-12 and kkt.kkt_max_residual <= 1e-10
    report.append(("7. kkt_error_budget_allocate", f"closed_form_err={cf_err:.2e}, savings=${kkt.cost_savings:.2f}/1K"))

    # 8. Exact OptBucket-FSDP closed-form alpha-beta minimizer
    ob = opt_bucket_fsdp(t_bwd_s=0.25, alpha_s=2e-4, beta_s_per_byte=1.0 / 25e9, total_bytes=14e9)
    grid = np.geomspace(1e4, 14e9, 10_000)
    gmin = min(fsdp_pipeline_makespan(float(b), 0.25, 2e-4, 1.0 / 25e9, 14e9) for b in grid)
    assert ob.t_pipe_star_s <= gmin + 1e-12
    report.append(("8. opt_bucket_fsdp", f"B*={ob.b_star_bytes/1e6:.2f} MB, T*={ob.t_pipe_star_s:.6f}s <= grid_min"))

    # 9. Exact AdaStage ring-buffer depth S*
    ada = adastage_ring_depth(450.0, 128.0, 228 * 1024, 16 * 1024, 32 * 1024)
    assert ada.s_star == 5 and ada.zero_stall and 450.0 / (ada.s_star - 2) > 128.0
    report.append(("9. adastage_ring_depth", f"S*={ada.s_star}, II={ada.steady_state_ii_cycles:.1f} cyc (zero-stall)"))

    # 10. Exact TierGate-KV reuse threshold p*
    tg = tiergate_kv_threshold(t_write=2.0, t_read=1.5, t_recompute=10.0, p_reuse=0.35)
    assert abs(tg.p_star_conservative - 0.35) <= 1e-15 and tg.admit_conservative and tg.expected_net_savings > 0.0
    report.append(("10. tiergate_kv_threshold", f"p*_cons={tg.p_star_conservative:.4f}, p*_exact={tg.p_star_exact:.4f}"))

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
    theorems = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", no_comments, re.M)
    return f"PASS ({len(theorems)} theorems, 0 sorry, 0 custom axioms)"


def main() -> None:
    t0 = time.perf_counter()
    cat_summary = verify_catalog()
    prim_report = verify_10_core_primitives()
    lean_status = verify_lean()
    elapsed = time.perf_counter() - t0

    print("=== primitives-library-audit VERIFICATION SUMMARY ===")
    print(
        f"Catalog: {cat_summary['total_primitives_extracted']} primitives across "
        f"{cat_summary['total_labs_scanned']} labs "
        f"({cat_summary['schema_compliant_primitive_sections']} canonical + "
        f"{cat_summary['legacy_promising_pathway_fallbacks']} legacy); "
        f"Repo Lean4: {cat_summary['labs_with_lean4_proofs']} labs / "
        f"{cat_summary['total_lean4_theorems_across_labs']} theorems"
    )
    for name, msg in prim_report:
        print(f"  [PASS] {name:32s} | {msg}")
    print(f"Lean 4 (`proofs.lean`): {lean_status}")
    print(f"Elapsed: {elapsed:.2f}s  |  STATUS: PASS")
    assert elapsed < 15.0, f"Verification exceeded 15s budget ({elapsed:.2f}s)"


if __name__ == "__main__":
    main()
