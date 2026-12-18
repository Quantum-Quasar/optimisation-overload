"""Run all data-mixing-scaling-laws benchmarks and print deterministic quantitative results."""

from __future__ import annotations

import json
import time
import numpy as np

from data_constrained import (
    ScalingParams,
    epoch_sweep_report,
    marginal_quality_crossover_epoch,
    optimal_clean_noisy_split,
    solve_parameter_epoch_tradeoff,
    total_quality_crossover_epoch,
)
from domain_mixing import evaluate_proxy_to_target_transfer
from model_collapse import (
    VerifierRegime,
    collapse_generation_threshold,
    critical_verifier_precision_threshold,
    simulate_gaussian_mean_drift,
    simulate_variance_collapse,
    simulate_verifier_filtered_dynamics,
    truncated_normal_variance_factor,
    verifier_tail_decay_closed_form,
)


def main() -> None:
    t0 = time.perf_counter()
    params = ScalingParams()

    print("=== TRACK 1: DATA-CONSTRAINED SCALING LAWS (Muennighoff et al.) ===")
    rows = epoch_sweep_report(U_D=1e10, N=1e9, epochs_list=(1, 2, 4, 8, 12, 16), params=params)
    for r in rows:
        print(
            f"  ep={int(r['epochs']):2d} (R_D={int(r['R_D']):2d}) | D'/U_D={r['D_eff_over_U_D']:5.2f} "
            f"| avg_eff={r['avg_token_eff']:.4f} | marg_eff={r['marg_token_eff']:.4f} "
            f"| L_rep={r['loss_repeated']:.4f} | gap_vs_fresh=+{r['loss_gap_vs_fresh']:.4f} "
            f"| dL/2x={r['loss_gain_per_2x_tokens']:.4f}"
        )

    print("\n  [Narrow/Deduplicated Corpus Stress Test: R_D^* = 4.0]")
    narrow_params = ScalingParams(R_D_star=4.0)
    rows_narrow = epoch_sweep_report(U_D=1e10, N=1e9, epochs_list=(1, 2, 4, 8, 16), params=narrow_params)
    for r in rows_narrow:
        print(
            f"  ep={int(r['epochs']):2d} | avg_eff={r['avg_token_eff']:.4f} | marg_eff={r['marg_token_eff']:.4f} "
            f"| L_rep={r['loss_repeated']:.4f} | gap_vs_fresh=+{r['loss_gap_vs_fresh']:.4f} "
            f"| dL/2x={r['loss_gain_per_2x_tokens']:.4f}"
        )

    print("\n  [Parameter-Epoch Trade-off Solver (U_D = 1e10)]")
    for C in (1e21, 1e22, 1e23):
        sol = solve_parameter_epoch_tradeoff(C=C, U_D=1e10, params=params)
        print(
            f"  C={C:.0e} | N*={sol.N_opt/1e9:5.2f}B | D*={sol.D_opt/1e9:6.1f}B (ep={sol.epochs_opt:5.2f}) "
            f"| L_opt={sol.loss_opt:.5f} vs L_fixed_ChN={sol.loss_fixed_chinchilla_N:.5f} "
            f"(gain={sol.loss_fixed_chinchilla_N - sol.loss_opt:+.5f}) | KKT={sol.kkt_residual:.2e}"
        )

    print("\n  [Quality vs. Quantity Crossover Thresholds (R_D^* = 15.096)]")
    for q in (0.90, 0.80, 0.70, 0.50):
        e_marg = marginal_quality_crossover_epoch(q, params.R_D_star)
        e_tot = total_quality_crossover_epoch(q, params.R_D_star)
        split = optimal_clean_noisy_split(U_clean=1e10, D_total=1e11, q_noisy=q, R_D_star=params.R_D_star)
        print(
            f"  q_noisy={q:.2f} | E_marg*={e_marg:5.2f} ep | E_tot*={e_tot:5.2f} ep "
            f"| 10x budget opt: {split['epochs_clean']:.2f} ep clean + {split['D_noisy']/1e9:.1f}B noisy "
            f"(D_eff_opt={split['D_eff_optimal']/1e9:.2f}B vs all_rep={split['D_eff_all_repeat']/1e9:.2f}B "
            f"vs all_noisy={split['D_eff_all_noisy_extra']/1e9:.2f}B)"
        )

    print("\n=== TRACK 2: AUTOMATED DOMAIN MIXING (DoReMi vs. RegMix) ===")
    for emergent in (False, True):
        tag = "EMERGENT MATH PHASE TRANSITION" if emergent else "SMOOTH MULTI-DOMAIN TRANSFER"
        print(f"\n  --- {tag} ---")
        res = evaluate_proxy_to_target_transfer(emergent_math=emergent)
        print(f"  RegMix proxy R^2 = {res['proxy_r2']:.5f}")
        for label, sdata in res["scales"].items():
            print(
                f"  Scale {label} | grad_cos_sim={sdata['grad_cosine_sim']:.4f} | grad_L2_shift={sdata['grad_l2_shift']:.4f}"
            )
            for m_name, m in sdata["methods"].items():
                print(
                    f"    {m_name:18s} | L={m['target_loss']:.5f} | regret=+{m['regret_vs_oracle']:.5f} "
                    f"| token_speedup={m['token_speedup_vs_prop']:5.2f}x "
                    f"| w_noisy={m['noisy_weight']:.3f} w_math={m['math_weight']:.3f} w_code={m['code_weight']:.3f}"
                )

    print("\n=== TRACK 3: SYNTHETIC MODEL COLLAPSE vs. ACCUMULATION vs. VERIFIER ===")
    drift = simulate_gaussian_mean_drift(generations=20, n=100, n_trials=2000)
    print(
        f"  Mean-Drift (g=20, n=100): Rep emp={drift['emp_var_replacement'][-1]:.5f} (theo={drift['theo_var_replacement'][-1]:.5f}) "
        f"| Acc emp={drift['emp_var_accumulation'][-1]:.5f} (theo={drift['theo_var_accumulation'][-1]:.5f}, "
        f"Basel asymptote={drift['basel_asymptote']:.5f})"
    )

    vcol = simulate_variance_collapse(generations=20, n=100, gamma_sampling=0.90, alpha_real_anchor=0.25, n_trials=1000)
    g10 = collapse_generation_threshold(vcol["rho"], 0.10)
    g50 = collapse_generation_threshold(vcol["rho"], 0.50)
    print(
        f"  Var-Collapse (g=20, rho={vcol['rho']:.4f}, g_50%={g50}, g_10%={g10}):"
    )
    print(
        f"    Replacement:  var={vcol['emp_var_replacement'][-1]:.4f} (theo={vcol['theo_var_replacement'][-1]:.4f}) "
        f"| 3-sigma tail retention={vcol['tail_3s_ratio_replacement'][-1]:.2e}"
    )
    print(
        f"    Accumulation: var={vcol['emp_var_accumulation'][-1]:.4f} "
        f"| 3-sigma tail retention={vcol['tail_3s_ratio_accumulation'][-1]:.4f}"
    )
    print(
        f"    Anchored 25%: var={vcol['emp_var_anchored'][-1]:.4f} (theo_inf={vcol['theo_anchored_steady_state']:.4f}) "
        f"| 3-sigma tail retention={vcol['tail_3s_ratio_anchored'][-1]:.4f}"
    )

    gamma_2s = truncated_normal_variance_factor(2.0)
    print(
        f"  Continuous Truncated-Gaussian Verifier (c=2.0 sigma): gamma={gamma_2s:.4f}, "
        f"var_g20={gamma_2s**20:.4f}, g_10%={collapse_generation_threshold(gamma_2s, 0.10)}"
    )

    min_lr = critical_verifier_precision_threshold(q0=0.60, noise_drift=0.02)
    print(f"  Critical Verifier Likelihood Ratio (q0=0.60, drift=2%): LR > {min_lr:.4f}")
    regimes = [
        VerifierRegime("Noisy-Verifier (p_ver<q0)", r_head=0.65, r_tail=0.65, fpr=0.65, alpha_real=0.0),
        VerifierRegime("Biased-HighPrec (p=1.0, r_tail<r_head)", r_head=0.90, r_tail=0.65, fpr=0.0, alpha_real=0.0),
        VerifierRegime("Formal-Unbiased (p=1.0, r_tail=r_head)", r_head=0.90, r_tail=0.90, fpr=0.0, alpha_real=0.0),
        VerifierRegime("Biased-Verifier + 20% Real Anchor", r_head=0.90, r_tail=0.65, fpr=0.05, alpha_real=0.20),
    ]
    for reg in regimes:
        out = simulate_verifier_filtered_dynamics(reg, generations=20, q0=0.60, pi0=0.10)
        print(
            f"    {reg.name:40s} | q_0={out['valid_quality_q'][0]:.3f}->q_20={out['valid_quality_q'][-1]:.4f} "
            f"| pi_0={out['tail_share_pi'][0]:.3f}->pi_20={out['tail_share_pi'][-1]:.5f} "
            f"| p_ver_0={out['verifier_precision'][0]:.3f}"
        )
    cf_pi20 = verifier_tail_decay_closed_form(0.10, 0.65, 0.90, 20)
    print(f"  Closed-form biased-verifier pi_20 = {cf_pi20:.6f}")

    elapsed = time.perf_counter() - t0
    print(f"\nCompleted in {elapsed:.3f}s")


if __name__ == "__main__":
    main()
