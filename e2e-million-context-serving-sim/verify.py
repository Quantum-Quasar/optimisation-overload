"""Standalone verification script for e2e-million-context-serving-sim.

Asserts:
  1. Exact GPU pool conservation (N_P + N_D == 64) across all disaggregated sweeps
  2. INT2-KV net compression ratio (>7.5x vs BF16) and 1M-context HBM feasibility vs BF16 OOM
  3. MillionCtx-DisaggOpt dominates all baselines in SLO-compliant goodput across 32K, 128K, 512K, 1M
  4. At 1M context, MillionCtx-DisaggOpt achieves >=99% SLO attainment, TTFT < 65s, TPOT < 10ms
  5. Speculative draft-tree amortization (E[tau] > 3.2) and prefix-cache hit retention (>45% at 1M)
  6. Graveyard failure modes: BF16 1M OOM, Colocated BF16 TPOT explosion, Colocated Chunked 1M SLO collapse
  7. Pure Lean 4 Init proof verification (/home/spark/.elan/bin/lean proofs.lean: 0 sorry, 0 Mathlib, 0 axioms, >=8 theorems)
"""

from __future__ import annotations

from pathlib import Path
import re
import subprocess
import sys
import time

import sim

LAB_DIR = Path(__file__).resolve().parent
PROOFS_FILE = LAB_DIR / "proofs.lean"
LEAN_BIN = Path("/home/spark/.elan/bin/lean")


def check(name: str, condition: bool, detail: str) -> bool:
    status = "PASS" if condition else "FAIL"
    print(f"[{status}] {name}: {detail}")
    return condition


def _strip_lean_comments(src: str) -> str:
    no_block = re.sub(r"/-.*?-/", "", src, flags=re.DOTALL)
    return re.sub(r"--[^\n]*", "", no_block)


def verify_lean_proofs() -> list[bool]:
    src = PROOFS_FILE.read_text(encoding="utf-8")
    code = _strip_lean_comments(src)
    has_mathlib = bool(re.search(r"^\s*import\s+Mathlib", code, re.MULTILINE))
    has_sorry = bool(re.search(r"\bsorry\b", code))
    has_axiom = bool(re.search(r"^\s*axiom\b", code, re.MULTILINE))
    theorem_names = re.findall(r"^\s*theorem\s+([A-Za-z0-9_']+)", code, re.MULTILINE)

    proc = subprocess.run(
        [str(LEAN_BIN), str(PROOFS_FILE)],
        capture_output=True,
        text=True,
        check=False,
    )
    lean_ok = proc.returncode == 0 and not proc.stderr.strip() and not proc.stdout.strip()

    return [
        check("lean_no_mathlib", not has_mathlib, "zero Mathlib imports"),
        check("lean_no_sorry", not has_sorry, "zero sorry tokens"),
        check("lean_no_axioms", not has_axiom, "zero custom axioms"),
        check(
            "lean_theorem_count",
            len(theorem_names) >= 8,
            f"{len(theorem_names)} formal theorems (>= 8 required)",
        ),
        check(
            "lean_typecheck",
            lean_ok,
            f"exit={proc.returncode}, stdout/stderr clean"
            if lean_ok
            else f"exit={proc.returncode}, err={proc.stderr.strip() or proc.stdout.strip()}",
        ),
    ]


def main() -> int:
    t0 = time.perf_counter()
    outcomes: list[bool] = []

    res = sim.run_context_benchmark(seed=42)
    best_1m, sweep_1m = sim.optimize_disagg_pool_ratio(1048576, seed=42)

    # 1. GPU pool conservation across all disaggregated pool sweeps
    pool_ok = all(r.n_prefill_gpus + r.n_decode_gpus == 64 for r in sweep_1m)
    outcomes.append(
        check(
            "gpu_pool_conservation",
            pool_ok and len(sweep_1m) == 7,
            f"N_P + N_D == 64 verified across all {len(sweep_1m)} node splits",
        )
    )

    # 2. INT2-KV compression & 1M HBM feasibility
    r1m_bf16 = res[1048576]["disagg_bf16_static"]
    r1m_opt = res[1048576]["millionctx_disagg_opt"]
    kv_ratio = r1m_bf16.kv_gb_per_seq / r1m_opt.kv_gb_per_seq
    outcomes.append(
        check(
            "int2_kv_compression_and_1m_feasibility",
            not r1m_bf16.hbm_feasible and r1m_opt.hbm_feasible and kv_ratio > 7.5,
            f"BF16={r1m_bf16.kv_gb_per_seq:.1f}GB (OOM) vs INT2={r1m_opt.kv_gb_per_seq:.1f}GB (OK), {kv_ratio:.2f}x reduction",
        )
    )

    # 3. Goodput dominance across all 4 context lengths (32K, 128K, 512K, 1M)
    dom_all = True
    details = []
    for L in (32768, 131072, 524288, 1048576):
        opt = res[L]["millionctx_disagg_opt"]
        best_base = max(
            res[L]["colocated_bf16_naive"].goodput_rps,
            res[L]["disagg_bf16_static"].goodput_rps,
            res[L]["colocated_chunked_int2"].goodput_rps,
        )
        if opt.goodput_rps <= best_base or opt.slo_attainment < 0.90:
            dom_all = False
        details.append(f"{L // 1024}K:{opt.goodput_rps:.3f} vs {best_base:.3f} rps")
    outcomes.append(
        check(
            "goodput_dominance_32k_to_1m",
            dom_all,
            ", ".join(details),
        )
    )

    # 4. 1M context SLO, TTFT, TPOT targets
    outcomes.append(
        check(
            "million_context_slo_and_latency",
            r1m_opt.slo_attainment >= 0.99
            and r1m_opt.ttft_s < 65.0
            and r1m_opt.tpot_ms < 10.0
            and r1m_opt.goodput_rps > 0.02,
            f"1M Opt (P/D={r1m_opt.n_prefill_gpus}/{r1m_opt.n_decode_gpus}, CP={r1m_opt.cp_degree}): "
            f"TTFT={r1m_opt.ttft_s:.2f}s, TPOT={r1m_opt.tpot_ms:.2f}ms, SLO={r1m_opt.slo_attainment*100:.1f}%, Goodput={r1m_opt.goodput_rps:.3f} rps",
        )
    )

    # 5. Speculative draft-tree amortization & prefix cache hit rate
    e_tau = sim.expected_spec_accepted_tokens(gamma=4, alpha=0.78)
    outcomes.append(
        check(
            "spec_tree_and_prefix_cache_active",
            e_tau > 3.2 and r1m_opt.prefix_hit_rate > 0.45,
            f"E[tau]={e_tau:.3f} tok/verify (>3.2), 1M prefix_hit={r1m_opt.prefix_hit_rate*100:.1f}% (>45%)",
        )
    )

    # 6. Graveyard: Colocated BF16 head-of-line TPOT explosion at 32K/128K
    r128_coloc = res[131072]["colocated_bf16_naive"]
    outcomes.append(
        check(
            "graveyard_colocated_bf16_tpot_explosion",
            r128_coloc.tpot_ms > 4000.0 and r128_coloc.slo_attainment == 0.0,
            f"128K Colocated BF16 TPOT={r128_coloc.tpot_ms:.1f}ms, SLO={r128_coloc.slo_attainment*100:.1f}%",
        )
    )

    # 7. Graveyard: Colocated Chunked INT2 1M SLO collapse
    r1m_chunk = res[1048576]["colocated_chunked_int2"]
    outcomes.append(
        check(
            "graveyard_colocated_chunked_1m_collapse",
            r1m_chunk.hbm_feasible and r1m_chunk.tpot_ms > 300.0 and r1m_chunk.slo_attainment == 0.0,
            f"1M Colocated Chunked INT2 TTFT={r1m_chunk.ttft_s:.1f}s, TPOT={r1m_chunk.tpot_ms:.1f}ms, SLO=0.0%",
        )
    )

    # 8. Lean 4 proofs
    outcomes.extend(verify_lean_proofs())

    elapsed = time.perf_counter() - t0
    passed = sum(1 for x in outcomes if x)
    total = len(outcomes)
    print(f"\nSUMMARY: {passed}/{total} checks PASSED in {elapsed:.2f}s")
    return 0 if all(outcomes) else 1


if __name__ == "__main__":
    sys.exit(main())
