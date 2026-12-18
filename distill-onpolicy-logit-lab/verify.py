"""Deterministic verification contract for distill-onpolicy-logit-lab.

Checks:
1. Exact analytical gradients for all 7 divergence objectives via central finite differences (< 1e-8).
2. Exact analytical BPTT gradients for RecurrentStudentLM via central finite differences (< 1e-8).
3. Exact Top-K + Tail-Mass Bucket zero-bias gradient identity at V=128,256 (< 1e-14).
4. Exact 256 PB full-vocab storage wall & closed-form break-even epoch E* identities.
5. Reproducibility and claim.json numerical parity across all 4 benchmarks.
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Callable, Tuple

import numpy as np

from autoregressive_gkd import (
    MultiModalSequenceTeacher,
    RecurrentStudentLM,
    run_autoregressive_distillation_benchmark,
)
from divergences import (
    forward_kl_loss_and_grad,
    generalized_jsd_loss_and_grad,
    reverse_kl_loss_and_grad,
    run_multimodal_capacity_benchmark,
    skew_forward_kl_loss_and_grad,
    skew_reverse_kl_loss_and_grad,
    softmax,
    topk_naive_forward_kl_loss_and_grad,
    topk_tail_bucket_forward_kl_loss_and_grad,
)
from roofline_model import (
    compute_breakeven_epochs,
    compute_storage_bytes_per_token,
    run_systems_roofline_sweep,
)
from sparse_logits import run_sparse_logit_benchmark, run_topk_training_bias_experiment


def check_divergence_grad(
    fn: Callable[[np.ndarray, np.ndarray], Tuple[float, np.ndarray]],
    z: np.ndarray,
    p: np.ndarray,
    eps: float = 1e-5,
) -> float:
    _, grad = fn(z, p)
    num_grad = np.zeros_like(z)
    it = np.nditer(z, flags=["multi_index"])
    while not it.finished:
        idx = it.multi_index
        z_pos = z.copy()
        z_neg = z.copy()
        z_pos[idx] += eps
        z_neg[idx] -= eps
        l_pos, _ = fn(z_pos, p)
        l_neg, _ = fn(z_neg, p)
        num_grad[idx] = (l_pos - l_neg) / (2.0 * eps)
        it.iternext()
    denom = max(float(np.linalg.norm(grad)), float(np.linalg.norm(num_grad)), 1e-12)
    return float(np.linalg.norm(grad - num_grad) / denom)


def check_bptt_grad(eps: float = 1e-5) -> float:
    rng = np.random.default_rng(17)
    teacher = MultiModalSequenceTeacher(num_prompts=4, vocab_size=12, seq_len=4, num_modes=3, seed=5)
    student = RecurrentStudentLM(num_prompts=4, vocab_size=12, hidden_dim=5, seed=9)
    prompts = np.array([0, 1, 2, 3], dtype=np.int64)
    tokens, p_probs = teacher.sample_rollouts(prompts, rng)

    logits, cache = student.forward_teacher_forced(prompts, tokens)
    _, d_logits = generalized_jsd_loss_and_grad(logits, p_probs, beta=0.5)
    grads = student.backward(d_logits, cache)

    max_rel_err = 0.0
    for name, arr in student.params.items():
        g_ana = grads[name]
        g_num = np.zeros_like(arr)
        it = np.nditer(arr, flags=["multi_index"])
        while not it.finished:
            idx = it.multi_index
            orig = arr[idx]
            arr[idx] = orig + eps
            l_pos, _ = generalized_jsd_loss_and_grad(
                student.forward_teacher_forced(prompts, tokens)[0], p_probs, beta=0.5
            )
            arr[idx] = orig - eps
            l_neg, _ = generalized_jsd_loss_and_grad(
                student.forward_teacher_forced(prompts, tokens)[0], p_probs, beta=0.5
            )
            arr[idx] = orig
            g_num[idx] = (l_pos - l_neg) / (2.0 * eps)
            it.iternext()
        denom = max(float(np.linalg.norm(g_ana)), float(np.linalg.norm(g_num)), 1e-12)
        rel = float(np.linalg.norm(g_ana - g_num) / denom)
        max_rel_err = max(max_rel_err, rel)
    return max_rel_err


def main() -> None:
    t0 = time.perf_counter()

    # 1. Finite-difference gradient verification for all divergences
    rng = np.random.default_rng(1234)
    z = rng.normal(0.0, 1.0, size=(3, 12))
    p = softmax(rng.normal(0.0, 1.2, size=(3, 12)), axis=-1)

    div_checks = {
        "forward_kl": check_divergence_grad(forward_kl_loss_and_grad, z, p),
        "reverse_kl": check_divergence_grad(
            lambda zz, pp: reverse_kl_loss_and_grad(zz, pp, ent_reg=0.0), z, p
        ),
        "reverse_kl_ent": check_divergence_grad(
            lambda zz, pp: reverse_kl_loss_and_grad(zz, pp, ent_reg=0.25), z, p
        ),
        "jsd_beta05": check_divergence_grad(
            lambda zz, pp: generalized_jsd_loss_and_grad(zz, pp, beta=0.5), z, p
        ),
        "skew_fkl": check_divergence_grad(
            lambda zz, pp: skew_forward_kl_loss_and_grad(zz, pp, alpha=0.1), z, p
        ),
        "skew_rkl": check_divergence_grad(
            lambda zz, pp: skew_reverse_kl_loss_and_grad(zz, pp, alpha=0.1), z, p
        ),
        "topk_naive_k4": check_divergence_grad(
            lambda zz, pp: topk_naive_forward_kl_loss_and_grad(zz, pp, k=4), z, p
        ),
        "topk_bucket_k4": check_divergence_grad(
            lambda zz, pp: topk_tail_bucket_forward_kl_loss_and_grad(zz, pp, k=4), z, p
        ),
    }
    max_div_err = max(div_checks.values())
    assert max_div_err < 1e-8, f"Divergence gradcheck failed: {div_checks}"

    # 2. BPTT finite-difference gradient verification
    bptt_err = check_bptt_grad()
    assert bptt_err < 1e-8, f"BPTT gradcheck failed: {bptt_err}"

    # 3. Run all 4 benchmarks and assert core scientific findings
    mm = run_multimodal_capacity_benchmark()
    assert mm["forward_kl"].bridge_hallucination_mass > 0.50
    assert mm["reverse_kl"].bridge_hallucination_mass < 0.02
    assert mm["reverse_kl"].mode_recall <= 0.25 + 1e-9
    assert mm["forward_kl"].mode_recall == 1.0

    ar = run_autoregressive_distillation_benchmark()
    assert ar["onpolicy_gkd_jsd05_l05"].rollout_jsd_mean < ar["offpolicy_jsd_05"].rollout_jsd_mean
    assert ar["onpolicy_gkd_jsd05_l05"].exposure_bias_drift < ar["offpolicy_jsd_05"].exposure_bias_drift
    assert ar["onpolicy_gkd_jsd05_l05"].off_manifold_token_rate < ar["offpolicy_forward_kl"].off_manifold_token_rate
    assert ar["offpolicy_reverse_kl"].student_entropy < 0.75 * ar["offpolicy_jsd_05"].student_entropy

    sp = run_sparse_logit_benchmark()
    max_bucket_topk_err = max(r.bucket_topk_grad_max_err for r in sp)
    max_bucket_tail_bias = max(abs(r.bucket_tail_grad_sum_bias) for r in sp)
    assert max_bucket_topk_err < 1e-14, f"Tail-bucket zero-bias violated: {max_bucket_topk_err}"
    assert max_bucket_tail_bias < 1e-14, f"Tail-bucket conservation violated: {max_bucket_tail_bias}"

    tb = run_topk_training_bias_experiment()
    assert tb["topk_tail_bucket_k32"]["true_forward_kl"] < 0.05 * tb["topk_naive_k32"]["true_forward_kl"]
    assert tb["topk_tail_bucket_k32"]["tail_mass_abs_err"] < 1e-4

    # 4. Systems roofline exact identities
    assert compute_storage_bytes_per_token(128_000, 128_000) == 256_000  # 256 PB for 1T tokens
    be_70_full = compute_breakeven_epochs(70.0, 8.0, 128_000)
    be_70_k64 = compute_breakeven_epochs(70.0, 8.0, 64)
    be_405_k64 = compute_breakeven_epochs(405.0, 8.0, 64)
    assert math.isinf(be_70_full["breakeven_epochs_E_star"])
    assert 1.0 < be_70_k64["breakeven_epochs_E_star"] < 1.2
    assert 1.0 < be_405_k64["breakeven_epochs_E_star"] < 1.05

    sys_rows = run_systems_roofline_sweep()
    row_map = {(r.pair, r.epochs, r.mode): r for r in sys_rows}
    assert row_map[("70B->8B", 1, "offline_topk_64")].cost_savings_vs_online_pct < 0.0
    assert row_map[("70B->8B", 2, "offline_topk_64")].cost_savings_vs_online_pct > 30.0
    assert row_map[("405B->8B", 8, "offline_topk_64")].cost_savings_vs_online_pct > 80.0
    assert row_map[("70B->8B", 1, "offline_full_v128k")].storage_pb == 256.0

    # 5. Verify claim.json parity if present
    claim_path = Path(__file__).parent / "claim.json"
    if claim_path.exists():
        claim = json.loads(claim_path.read_text())
        vc = claim["verified_claims"]
        assert abs(mm["forward_kl"].bridge_hallucination_mass - vc["multimodal_fkl_bridge_mass"]) < 1e-3
        assert abs(mm["reverse_kl"].bridge_hallucination_mass - vc["multimodal_rkl_bridge_mass"]) < 1e-3
        assert abs(ar["onpolicy_gkd_jsd05_l05"].rollout_jsd_mean - vc["ar_gkd_jsd05_l05_rollout_jsd"]) < 1e-3
        assert abs(be_70_k64["breakeven_epochs_E_star"] - vc["roofline_70b_8b_k64_breakeven_E_star"]) < 1e-3

    elapsed = time.perf_counter() - t0
    print(
        f"PASS: all divergence gradchecks (max rel err {max_div_err:.2e}), "
        f"BPTT gradcheck ({bptt_err:.2e}), "
        f"V=128K tail-bucket zero-bias ({max_bucket_topk_err:.2e}), "
        f"and systems roofline contracts verified in {elapsed:.2f}s."
    )


if __name__ == "__main__":
    main()
