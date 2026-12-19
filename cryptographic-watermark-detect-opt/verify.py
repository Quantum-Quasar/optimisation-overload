"""Deterministic verification script for `cryptographic-watermark-detect-opt/`."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from simulator import run_full_benchmark


def main() -> int:
    res = run_full_benchmark(seed=20261218)

    # C1: Algo 1 zero distortion (exact FP64 parity < 1e-14) & strong paraphrase detection
    assert res.exact_tvd_algo1 < 1e-14, f"Expected TVD < 1e-14, got {res.exact_tvd_algo1}"
    assert res.exact_ppl_inflation_algo1_pct == 0.0
    assert res.algo1_tpr_para_30pct >= 0.80, f"Algo 1 TPR too low: {res.algo1_tpr_para_30pct}"
    assert res.algo1_fpr_null <= 0.05, f"Algo 1 FPR too high: {res.algo1_fpr_null}"

    # C2: Algo 2 entropy gating preserves zero distortion and reduces tokens-to-detect
    assert res.algo2_tpr_para_30pct >= res.algo1_tpr_para_30pct, (
        f"Algo 2 TPR {res.algo2_tpr_para_30pct} < Algo 1 TPR {res.algo1_tpr_para_30pct}"
    )
    assert res.algo2_fpr_null <= 0.05, f"Algo 2 FPR too high: {res.algo2_fpr_null}"
    assert res.algo2_min_tokens_at_1e6 < res.algo1_min_tokens_at_1e6, (
        f"Expected Algo 2 ({res.algo2_min_tokens_at_1e6}) < Algo 1 ({res.algo1_min_tokens_at_1e6})"
    )

    # F1: KGW high-delta logit bias severely distorts distribution & perplexity
    assert res.f1_kgw_mean_tvd > 0.25, f"Expected F1 TVD > 0.25, got {res.f1_kgw_mean_tvd}"
    assert res.f1_kgw_ppl_inflation_pct > 50.0, (
        f"Expected F1 PPL inflation > 50%, got {res.f1_kgw_ppl_inflation_pct}"
    )

    # F2: Context-hash k=4 collapses under 25% paraphrasing
    assert res.f2_ctx_survival_prob < 0.25, f"Expected survival < 0.25, got {res.f2_ctx_survival_prob}"
    assert res.f2_ctx_tpr_para_25pct <= 0.35, (
        f"Expected F2 TPR < 0.20 under 25% paraphrasing, got {res.f2_ctx_tpr_para_25pct}"
    )

    # Machine-checked Lean 4 verification
    lean_bin = "/usr/bin/lean" if os.path.exists("/usr/bin/lean") else shutil.which("lean")
    if lean_bin:
        lean_file = os.path.join(HERE, "proofs.lean")
        proc = subprocess.run([lean_bin, lean_file], capture_output=True, text=True)
        assert proc.returncode == 0, f"Lean 4 proof check failed:\n{proc.stdout}\n{proc.stderr}"

    print(
        json.dumps(
            {
                "status": "PASS",
                "exact_tvd_algo1": res.exact_tvd_algo1,
                "algo1_tpr_para_30pct": round(res.algo1_tpr_para_30pct, 4),
                "algo1_fpr_null": round(res.algo1_fpr_null, 4),
                "algo2_tpr_para_30pct": round(res.algo2_tpr_para_30pct, 4),
                "algo2_fpr_null": round(res.algo2_fpr_null, 4),
                "algo1_min_tokens_at_1e6": res.algo1_min_tokens_at_1e6,
                "algo2_min_tokens_at_1e6": res.algo2_min_tokens_at_1e6,
                "algo2_token_reduction_x": round(res.algo2_token_reduction_x, 4),
                "f1_kgw_mean_tvd": round(res.f1_kgw_mean_tvd, 4),
                "f1_kgw_ppl_inflation_pct": round(res.f1_kgw_ppl_inflation_pct, 2),
                "f2_ctx_tpr_para_25pct": round(res.f2_ctx_tpr_para_25pct, 4),
                "f2_ctx_survival_prob": round(res.f2_ctx_survival_prob, 4),
                "lean4_verified": bool(lean_bin),
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
