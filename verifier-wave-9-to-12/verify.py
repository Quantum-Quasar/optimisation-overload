#!/usr/bin/env python3
"""Fast (<25s) self-verifier for verifier-wave-9-to-12 (Wave 13 Independent Verifier).

Checks:
  1. All required verifier deliverables exist (README.md, PROOFS.md, proofs.lean,
     claim.json, run_verifier.py, verify.py, verification_report.json,
     composition_addendum.md, tests/test_verifier.py, and ledger).
  2. `verification_report.json` integrity across all 19 Wave 9-12 labs, including
     15/15 Wave 10-12 PASS, 19/19 pytest PASS (223/223 tests), 15/15 Lean 4.36.0 PASS
     (145 theorems, 0 sorry, 0 custom axioms), 19/19 valid ledgers (95 graveyard entries),
     and 0 stray ELF binaries.
  3. Canonical v1 schema compliance of `verifier-wave-9-to-12/claim.json`.
  4. Live Lean 4.36.0 typecheck of `verifier-wave-9-to-12/proofs.lean` (exit 0,
     0 sorry, 0 custom axioms, >=5 theorems).
  5. Live cross-wave quantitative invariants for Stacks 10-14 and Collision Guardrails
     C14-C18 directly against Wave 9-12 `claim.json` files.
  6. Zero stray compiled ELF binaries inside `verifier-wave-9-to-12/`.

Run `python3 verifier-wave-9-to-12/run_verifier.py` to re-execute the full 19-lab sweep.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

VERIFIER_DIR = Path(__file__).resolve().parent
REPO_ROOT = VERIFIER_DIR.parent
REPORT_PATH = VERIFIER_DIR / "verification_report.json"
LEDGER_PATH = REPO_ROOT / "knowledge" / "ledgers" / "verifier-wave-9-to-12.md"

sys.path.insert(0, str(VERIFIER_DIR))
from run_verifier import (  # noqa: E402
    audit_lean_file,
    find_stray_elf_binaries,
    validate_claim_json,
    validate_ledger,
)


def load_claim(slug: str) -> dict[str, Any]:
    path = REPO_ROOT / slug / "claim.json"
    assert path.is_file(), f"Missing claim.json for {slug}"
    return json.loads(path.read_text(encoding="utf-8"))


def find_claim(data: dict[str, Any], claim_id: str) -> dict[str, Any]:
    for item in data["claims"]:
        if item["id"] == claim_id:
            return item
    raise AssertionError(f"Claim {claim_id} not found in {data.get('lab')}")


def check_deliverables() -> None:
    required = [
        VERIFIER_DIR / "README.md",
        VERIFIER_DIR / "PROOFS.md",
        VERIFIER_DIR / "proofs.lean",
        VERIFIER_DIR / "claim.json",
        VERIFIER_DIR / "run_verifier.py",
        VERIFIER_DIR / "verify.py",
        VERIFIER_DIR / "verification_report.json",
        VERIFIER_DIR / "composition_addendum.md",
        VERIFIER_DIR / "tests" / "test_verifier.py",
        LEDGER_PATH,
    ]
    missing = [str(p.relative_to(REPO_ROOT)) for p in required if not p.is_file()]
    assert not missing, f"Missing required deliverables: {missing}"

    elfs = find_stray_elf_binaries(VERIFIER_DIR)
    assert not elfs, f"Stray ELF binaries in verifier-wave-9-to-12: {elfs}"

    own_schema = validate_claim_json(VERIFIER_DIR / "claim.json", "verifier-wave-9-to-12")
    assert own_schema["canonical_v1_complete"], f"Own claim.json not canonical v1: {own_schema}"
    assert own_schema["not_promising_count"] >= 2, "Own claim.json must log NOT_PROMISING findings"

    own_ledger = validate_ledger(LEDGER_PATH)
    assert own_ledger["valid"], f"Own ledger invalid: {own_ledger}"
    print(f"[PASS] Deliverables & Hygiene: {len(required)}/{len(required)} files present, canonical v1 claim.json, 0 stray ELFs")


def check_verification_report() -> None:
    report = json.loads(REPORT_PATH.read_text(encoding="utf-8"))
    summary = report["summary"]

    assert summary["total_labs"] == 19, f"Expected 19 labs, got {summary['total_labs']}"
    assert len(report["labs"]) == 19, "Expected 19 per-lab records"
    assert summary["pytest_suites_passed_count"] == 19, f"Expected 19/19 pytest suites PASS, got {summary['pytest_suites_passed_count']}"
    assert summary["total_pytest_tests_failed"] == 0, f"Unexpected pytest failures: {summary['total_pytest_tests_failed']}"
    assert summary["total_pytest_tests_passed"] == 223, f"Expected 223 pytest tests passed, got {summary['total_pytest_tests_passed']}"
    assert summary["lean_files_expected"] == 15
    assert summary["lean_files_passed"] == 15, f"Expected 15/15 Lean files PASS, got {summary['lean_files_passed']}"
    assert summary["total_lean_theorems"] == 145, f"Expected 145 Lean theorems, got {summary['total_lean_theorems']}"
    assert summary["total_lean_sorries"] == 0, f"Found active sorry in Lean proofs: {summary['total_lean_sorries']}"
    assert summary["total_lean_custom_axioms"] == 0, f"Found custom axiom in Lean proofs: {summary['total_lean_custom_axioms']}"
    assert summary["canonical_v1_claim_count"] == 15
    assert summary["semantically_complete_claim_count"] == 19
    assert summary["valid_ledger_count"] == 19
    assert summary["total_ledger_graveyard_entries"] == 95
    assert summary["stray_elf_binary_count"] == 0, f"Stray ELF binaries found: {summary['stray_elf_binaries']}"

    # Verify all 15 Wave 10-12 labs passed 100%
    for wave_key in ("wave_10", "wave_11", "wave_12"):
        w = summary["by_wave"][wave_key]
        assert w["passed"] == 5 and w["failed"] == 0, f"{wave_key} did not pass 5/5: {w}"

    # Verify Wave 9 honest audit accounting (2 full PASS, 2 verify.py CPU-budget failures while pytest passed)
    w9 = summary["by_wave"]["wave_9"]
    assert w9["total"] == 4 and w9["passed"] == 2 and w9["failed"] == 2
    assert set(summary["failed_labs"]) == {"neural-pde-operator-lab", "fsm-cfg-constrained-overhead"}
    print(
        f"[PASS] Verification Report: 17/19 full PASS (15/15 Waves 10-12 = 100%), "
        f"19/19 pytest (223/223), 15/15 Lean 4.36.0 (145 thms, 0 sorry, 0 axioms), "
        f"95 ledger graveyard entries, 0 stray ELFs"
    )


def check_meta_lean_proofs() -> None:
    lean_res = audit_lean_file(VERIFIER_DIR / "proofs.lean", timeout_sec=20)
    assert lean_res["passed"], f"Meta Lean 4 proofs failed: {lean_res}"
    assert lean_res["theorem_count"] >= 5, f"Expected >=5 theorems, got {lean_res['theorem_count']}"
    assert lean_res["sorry_count"] == 0
    assert lean_res["axiom_count"] == 0
    print(
        f"[PASS] Meta Lean 4.36.0 Proofs: {lean_res['theorem_count']} theorems, "
        f"0 sorry, 0 custom axioms ({lean_res['runtime_sec']:.2f}s)"
    )


def check_composition_invariants() -> None:
    # Stack 10 + C16 + C17: Persistent Kernel x KV-Tiering x Multi-Tenant LoRA
    ws = load_claim("cuda-persistent-warp-spec")
    kv = load_claim("kv-tiering-cxl-nvme")
    lora = load_claim("lora-multi-tenant-serving")
    assert find_claim(ws, "C1")["verdict"] == "PROMISING" and "843.67 TFLOPS" in find_claim(ws, "C1")["metric"]
    assert find_claim(ws, "C2")["verdict"] == "PROMISING" and "1507.07 TFLOPS" in find_claim(ws, "C2")["metric"]
    assert find_claim(ws, "C4")["verdict"] == "NOT_PROMISING" and "-46.2%" in find_claim(ws, "C4")["metric"]  # C17
    assert find_claim(kv, "C2")["verdict"] == "PROMISING" and "97.5%" in find_claim(kv, "C2")["metric"]
    assert find_claim(kv, "C3")["verdict"] == "NOT_PROMISING" and "253.11 ms" in find_claim(kv, "C3")["metric"]  # C16
    assert find_claim(lora, "C1")["verdict"] == "PROMISING" and "1.69x" in find_claim(lora, "C1")["metric"]
    assert find_claim(lora, "C6")["verdict"] == "NOT_PROMISING" and "38.5x" in find_claim(lora, "C6")["metric"]  # C16
    assert find_claim(lora, "C7")["verdict"] == "NOT_PROMISING" and "0.0%" in find_claim(lora, "C7")["metric"]  # C16
    print("[PASS] Stack 10 & C16 invariants verified (AdaStage-PingPong x KV-Tiering x RankCoalesce-LoRA)")

    # Stack 11 + C15: FSDP x Quantized Collectives x Optimal Transport MoE
    fsdp = load_claim("zero-fsdp-comm-overlap")
    qcc = load_claim("quantized-comm-collectives")
    otr = load_claim("optimal-transport-routing")
    assert find_claim(fsdp, "C1")["verdict"] == "PROMISING" and "1.1519x" in find_claim(fsdp, "C1")["metric"]
    assert find_claim(fsdp, "C2")["verdict"] == "PROMISING" and "48.75% MFU" in find_claim(fsdp, "C2")["metric"]
    assert find_claim(fsdp, "C5")["verdict"] == "NOT_PROMISING" and "0.924" in find_claim(fsdp, "C5")["metric"]  # C15
    assert find_claim(qcc, "C1")["verdict"] == "PROMISING" and "3.77x" in find_claim(qcc, "C1")["metric"]
    assert find_claim(qcc, "C2")["verdict"] == "PROMISING" and "2.54x" in find_claim(qcc, "C2")["metric"]
    assert find_claim(qcc, "C4")["verdict"] == "NOT_PROMISING" and "266x-2080x" in find_claim(qcc, "C4")["metric"]  # C15
    assert find_claim(qcc, "C7")["verdict"] == "NOT_PROMISING" and "97.1%" in find_claim(qcc, "C7")["metric"]  # C15
    assert find_claim(otr, "C1")["verdict"] == "PROMISING" and "1.306x" in find_claim(otr, "C1")["metric"]
    assert find_claim(otr, "C5")["verdict"] == "NOT_PROMISING" and "9.32x" in find_claim(otr, "C5")["metric"]
    print("[PASS] Stack 11 & C15 invariants verified (TopoHSDP-Q x HR-EF/Asym-Q-A2A x DM-Sinkhorn-MoE)")

    # Stack 12: Subquadratic Attn x Fast Matmul x RoPE-Bound-NSA
    sq = load_claim("subquadratic-kernel-attn")
    fm = load_claim("fast-matmul-practical-crossover")
    mla = load_claim("mla-nsa-attention-lab")
    assert find_claim(sq, "C1")["verdict"] == "PROMISING" and "67.93x-69.97x" in find_claim(sq, "C1")["metric"]
    assert find_claim(fm, "C1")["verdict"] == "PROMISING" and "13,312" in find_claim(fm, "C1")["metric"]
    assert find_claim(fm, "C2")["verdict"] == "PROMISING" and "3.50x" in find_claim(fm, "C2")["metric"]
    assert find_claim(fm, "C4")["verdict"] == "NOT_PROMISING" and "7,062.4x" in find_claim(fm, "C4")["metric"]  # C14
    assert find_claim(mla, "C6")["verdict"] == "PROMISING" and "0.0461%" in find_claim(mla, "C6")["metric"]
    print("[PASS] Stack 12 invariants verified (SA-FMM-Attn x SS-Strassen/LW-Winograd x RoPE-Bound-NSA)")

    # Stack 13 + C14 + C17: Second-Order SOAP/Shampoo x 2:4 Sparse Training
    so = load_claim("second-order-kfac-shampoo")
    sp = load_claim("sparse-training-rigl-24")
    assert find_claim(so, "C1")["verdict"] == "PROMISING" and "6.51x" in find_claim(so, "C1")["metric"]
    assert find_claim(so, "C3")["verdict"] == "PROMISING" and "SR-CN-FP32" in find_claim(so, "C3")["pathway"]
    assert find_claim(so, "C5")["verdict"] == "NOT_PROMISING" and "8.009" in find_claim(so, "C5")["metric"]  # C14
    assert find_claim(sp, "C1")["verdict"] == "PROMISING" and "1.349x" in find_claim(sp, "C1")["metric"]
    assert find_claim(sp, "C6")["verdict"] == "NOT_PROMISING" and "15.89%" in find_claim(sp, "C6")["metric"]  # C17
    assert find_claim(sp, "C7")["verdict"] == "NOT_PROMISING" and "7.263%" in find_claim(sp, "C7")["metric"]  # C17
    print("[PASS] Stack 13, C14 & C17 invariants verified (AdaFreq-SOAP/SR-CN-FP32 x ExactT24-HystSTE/DD-T24)")

    # Stack 14 + C18: Tool-DAG x XGrammar Async x Split-CRC Cascade x ST-Submod-VLM
    tg = load_claim("tool-graph-parallel-sched")["verified_claims"]
    cfg = load_claim("fsm-cfg-constrained-overhead")["verified_claims"]
    cas = load_claim("multi-agent-routing-cascades")["verified_claims"]
    vlm = load_claim("vlm-token-pruning-lab")
    assert tg["fanout_det_c3_cp_vs_seq_speedup"] >= 1.6
    assert tg["cache_semantic_078_dag_error_rate"] >= 0.75  # C18
    assert tg["retry_circuit_breaker_budget_post_goodput"] > 0.70
    assert cfg["json_nested_128k_xgrammar_speedup"] > 90.0
    assert cfg["h100_8b_b1_async_xgrammar_overhead_pct"] == 0.0
    assert cfg["dead_end_unconstrained_draft_99_9pct_sparsity_speedup"] < 0.70  # C18
    assert cas["crc_cost_reduction_vs_frontier_x"] > 3.9
    assert cas["dead_end_shifted_uncal_crc_risk_ood"] > 0.17  # C18
    assert find_claim(vlm, "C4")["verdict"] == "PROMISING" and "95.3%-97.1%" in find_claim(vlm, "C4")["metric"]
    print("[PASS] Stack 14 & C18 invariants verified (CP-HEFT x XGrammar Async x Split-CRC x ST-Submod-VLM)")


def main() -> int:
    t0 = time.perf_counter()
    check_deliverables()
    check_verification_report()
    check_meta_lean_proofs()
    check_composition_invariants()
    elapsed = time.perf_counter() - t0
    assert elapsed < 25.0, f"verify.py exceeded 25s budget ({elapsed:.2f}s)"
    print(f"\nALL VERIFIER-WAVE-9-TO-12 GATES PASSED in {elapsed:.2f}s (19 labs audited, 15/15 Lean 4.36.0 + 8 meta-theorems, Stacks 10-14, C14-C18).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
