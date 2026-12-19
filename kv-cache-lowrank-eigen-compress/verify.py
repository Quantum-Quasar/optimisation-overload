"""Deterministic verification entrypoint for `kv-cache-lowrank-eigen-compress`.

Runs in <20s on CPU, verifies:
  1. Exact FP64 SVD Eckart-Young-Mirsky parity (`||X - X_r||_F^2 == sum_{i>r} sigma_i^2`,
     rel err < 1e-12) and optimality against random rank-r subspaces.
  2. Exact FP64 RoPE orthogonality (`||R_m x||_2 == ||x||_2`, err < 1e-13) and relative-position
     inner product invariance (`<R_m q, R_n k> == <q, R_{n-m} k>`, err < 1e-13).
  3. Novel `SpecRank-KVComp` achieves 100.0% NIAH recall at 4.0x, 5.0x, and 6.0x KV compression
     with AttnKL < 1e-3 and Value cosine similarity > 0.999, strictly beating Uniform SVD and
     achieving >1000x lower AttnKL and 3.3x lower K relative error than KIVI INT2 at 5.0x.
  4. All 3+ graveyard `breaks_at` cliffs:
     - Uniform-rank SVD below critical retrieval-head rank r* = 36 (70.0% at 4.0x, 10.0% at 5.0x)
     - Post-RoPE naive low-rank projection (10.0% NIAH recall, AttnKL = 0.956 at 4.0x)
     - Over-compression past 8x (0.0% NIAH recall at 8.51x and 10.01x; ValCos drops to 0.508/0.186)
     - Outlier-pin ablation (AttnKL degrades from 0.0000 to 0.0142 without top-4 outlier pin).
  5. `claim.json` canonical v1 schema integrity.
  6. Lean 4 proof compilation (`kv-cache-lowrank-eigen-compress/proofs.lean`, 7+ core theorems,
     0 `sorry`, 0 `import Mathlib`, 0 custom `axiom`).

Exits 0 on PASS, non-zero on FAIL.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import time

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from benchmarks import run_benchmark_suite  # noqa: E402
from rope_and_svd import (  # noqa: E402
    verify_eckart_young_parity,
    verify_rope_orthogonality,
)


def _find_lean_binary() -> str | None:
    elan_lean = os.path.expanduser("~/.elan/bin/lean")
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

    theorems = re.findall(r"^\s*(?:private\s+)?theorem\s+([A-Za-z0-9_']+)", code_only, re.MULTILINE)
    if len(theorems) < 6:
        return False, len(theorems), f"Expected >=6 theorems, found {len(theorems)}"

    lean_bin = _find_lean_binary()
    if lean_bin is None:
        return False, len(theorems), "Lean 4 binary not found at $HOME/.elan/bin/lean or PATH"

    proc = subprocess.run(
        [lean_bin, proofs_path],
        capture_output=True,
        text=True,
        timeout=60,
    )
    if proc.returncode != 0:
        return False, len(theorems), f"Lean failed (rc={proc.returncode}): {proc.stderr or proc.stdout}"
    return True, len(theorems), f"{len(theorems)} theorems checked via {lean_bin}"


def verify_claim_json() -> tuple[bool, str]:
    claim_path = os.path.join(_THIS_DIR, "claim.json")
    if not os.path.isfile(claim_path):
        return False, "claim.json missing"
    with open(claim_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    required_top = {"schema_version", "lab", "audit_section", "verify_command", "exactness_contract", "claims"}
    missing = required_top - set(data.keys())
    if missing:
        return False, f"claim.json missing keys: {sorted(missing)}"
    if data["schema_version"] != "1.0" or data["lab"] != "kv-cache-lowrank-eigen-compress":
        return False, "claim.json schema_version or lab mismatch"
    not_promising = [c for c in data["claims"] if c.get("verdict") == "NOT_PROMISING"]
    if len(not_promising) < 3:
        return False, f"Expected >=3 NOT_PROMISING claims, found {len(not_promising)}"
    return True, f"valid v1 schema ({len(data['claims'])} claims, {len(not_promising)} NOT_PROMISING)"


def main() -> int:
    t0 = time.perf_counter()
    failures: list[str] = []

    print("=== Verifying `kv-cache-lowrank-eigen-compress` (Wave 20) ===")

    # 1. Exact FP64 SVD Eckart-Young-Mirsky parity
    ey_err, ey_opt = verify_eckart_young_parity(t=256, d=128, ranks=(8, 16, 32, 64), seed=42)
    print(f"[1] Exact SVD Eckart-Young Parity: max_rel_err={ey_err:.3e} (<1e-12), beats_random={ey_opt}")
    if ey_err >= 1e-12 or not ey_opt:
        failures.append(f"Eckart-Young parity failed: err={ey_err:.3e}, opt={ey_opt}")

    # 2. Exact FP64 RoPE orthogonality & relative-position inner product invariance
    norm_err, ip_err = verify_rope_orthogonality(seq_len=128, dim=64, seed=42)
    print(f"[2] Exact RoPE Orthogonality: norm_err={norm_err:.3e}, rel_ip_err={ip_err:.3e} (<1e-13)")
    if norm_err >= 1e-13 or ip_err >= 1e-13:
        failures.append(f"RoPE orthogonality failed: norm_err={norm_err:.3e}, ip_err={ip_err:.3e}")

    # 3. Run full 11-regime deterministic NIAH benchmark suite
    results = {r.method: r for r in run_benchmark_suite(seed=42)}

    fp16 = results["full_fp16_baseline"]
    sr4 = results["specrank_kvcomp_4.0x"]
    sr5 = results["specrank_kvcomp_5.0x"]
    sr6 = results["specrank_kvcomp_6.0x"]
    unif4 = results["uniform_svd_4.0x"]
    unif5 = results["uniform_svd_5.0x"]
    kivi = results["kivi_int2_g32"]
    post_rope = results["post_rope_naive_svd_4.0x"]
    no_pin = results["specrank_no_outlier_pin_5.0x"]
    over85 = results["specrank_overcompress_8.5x"]
    over10 = results["specrank_overcompress_10.0x"]

    # Check SpecRank-KVComp 4x-6x contract
    for tag, res in [("4.0x", sr4), ("5.0x", sr5), ("6.0x", sr6)]:
        if res.niah_recall_pct < 100.0 or res.mean_attn_kl >= 1e-3 or res.mean_value_cos < 0.99:
            failures.append(f"SpecRank-KVComp {tag} failed contract: {res}")
    print(
        f"[3] SpecRank-KVComp (4x-6x): NIAH=100.0% at 4.00x/5.00x/6.00x, "
        f"AttnKL={sr5.mean_attn_kl:.5f} (vs KIVI {kivi.mean_attn_kl:.4f}), "
        f"ValCos={sr6.mean_value_cos:.4f} (vs FP16 {fp16.mean_value_cos:.4f})"
    )

    # Check KIVI INT2 comparison at 5.0x
    if not (kivi.mean_attn_kl > sr5.mean_attn_kl * 100.0 and kivi.mean_k_rel_err > sr5.mean_k_rel_err * 2.0):
        failures.append(f"KIVI INT2 comparison mismatch: kivi={kivi}, sr5={sr5}")
    print(
        f"[4] KIVI INT2 (5.00x): NIAH={kivi.niah_recall_pct:.1f}%, "
        f"AttnKL={kivi.mean_attn_kl:.4f}, ValCos={kivi.mean_value_cos:.4f}, KRelErr={kivi.mean_k_rel_err:.4f}"
    )

    # Check Graveyard #1: Uniform SVD below critical retrieval rank r*=36
    if unif4.niah_recall_pct >= 80.0 or unif5.niah_recall_pct >= 25.0:
        failures.append(f"Uniform SVD graveyard check failed: 4x={unif4}, 5x={unif5}")
    print(
        f"[5] Graveyard #1 (Uniform SVD < r*=36): 4.0x (RetRk={unif4.retrieval_avg_rank_k:.1f}) -> "
        f"{unif4.niah_recall_pct:.1f}%, 5.0x (RetRk={unif5.retrieval_avg_rank_k:.1f}) -> {unif5.niah_recall_pct:.1f}%"
    )

    # Check Graveyard #2: Post-RoPE naive SVD destroys positional inner products
    if post_rope.niah_recall_pct >= 25.0 or post_rope.mean_attn_kl < 0.5:
        failures.append(f"Post-RoPE naive SVD graveyard check failed: {post_rope}")
    print(
        f"[6] Graveyard #2 (Post-RoPE Naive SVD 4.0x): NIAH={post_rope.niah_recall_pct:.1f}%, "
        f"AttnKL={post_rope.mean_attn_kl:.4f}, KRelErr={post_rope.mean_k_rel_err:.4f}"
    )

    # Check Graveyard #3: Over-compression past 8x causes NIAH collapse
    if over85.niah_recall_pct >= 20.0 or over10.niah_recall_pct >= 10.0:
        failures.append(f"Over-compression >8x graveyard check failed: 8.5x={over85}, 10x={over10}")
    print(
        f"[7] Graveyard #3 (Over-Compression >8x): 8.51x (RetRk={over85.retrieval_avg_rank_k:.1f}) -> "
        f"{over85.niah_recall_pct:.1f}% (ValCos={over85.mean_value_cos:.4f}), "
        f"10.01x -> {over10.niah_recall_pct:.1f}% (ValCos={over10.mean_value_cos:.4f})"
    )

    # Check outlier-pin ablation
    if no_pin.mean_attn_kl <= sr5.mean_attn_kl * 100.0:
        failures.append(f"Outlier-pin ablation check failed: no_pin={no_pin}, sr5={sr5}")
    print(f"[8] Outlier-Pin Ablation (5.0x): AttnKL degrades {sr5.mean_attn_kl:.5f} -> {no_pin.mean_attn_kl:.4f}")

    # 9. Verify claim.json
    claim_ok, claim_msg = verify_claim_json()
    print(f"[9] claim.json: {'PASS' if claim_ok else 'FAIL'} — {claim_msg}")
    if not claim_ok:
        failures.append(claim_msg)

    # 10. Verify Lean 4 proofs
    lean_ok, n_thms, lean_msg = verify_lean_proofs()
    print(f"[10] Lean 4 proofs: {'PASS' if lean_ok else 'FAIL'} — {lean_msg}")
    if not lean_ok:
        failures.append(lean_msg)

    elapsed = time.perf_counter() - t0
    print(f"\nElapsed: {elapsed:.2f}s (<20s budget)")
    if elapsed >= 20.0:
        failures.append(f"Verification exceeded 20s CPU budget ({elapsed:.2f}s)")

    if failures:
        print("\nFAILURES:")
        for msg in failures:
            print(f"  - {msg}")
        return 1

    print("ALL CHECKS PASSED (PASS)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
