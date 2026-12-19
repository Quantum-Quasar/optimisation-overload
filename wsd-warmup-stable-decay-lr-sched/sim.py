"""
Deterministic NumPy River-Valley Loss-Trajectory Simulator for `WSD-BranchOpt`:
Warmup-Stable-Decay (WSD) LR Schedule & Checkpoint Branching across 1T -> 2T -> 4T extensions.

Models multi-mode river-valley SGD loss dynamics (Chinchilla power-law river progress
along cumulative LR area + multi-timescale quadratic valley-wall stochastic variance):
  L(t) = L_inf + A * (1 + kappa * S(t))^(-alpha) + sum_k w_k * v_k(t)

Compares:
  1. WSD-BranchOpt (1-sqrt cooldown, rho_decay=10%, branching off stable plateau)
  2. Fixed-Horizon Cosine (independent scratch runs at 1T, 2T, 4T -> 7.0T total)
  3. Cyclic Restart (re-warmup from decayed Cosine checkpoint -> 4.0T total, re-heat penalty)
  4. Too-Short 1% Decay (WSD with rho_decay=1% -> unannealed valley-wall variance)
  5. Cooldown shape ablations (1-sqrt vs cosine vs linear) & decay fraction sweep (1%..50%)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np


@dataclass(frozen=True)
class RiverValleyParams:
    """Calibrated 7B-class LLM river-valley loss dynamics parameters."""
    L_inf: float = 1.650          # Irreducible entropy floor (nats)
    A_river: float = 1.850        # River-direction initial excess loss
    kappa: float = 0.018          # River progress rate per unit cumulative LR
    alpha: float = 0.34           # Power-law scaling exponent
    eta_max: float = 1.0          # Normalized peak LR
    eta_min: float = 0.05         # Normalized terminal LR (5% of peak)
    # 5 valley-wall curvature modes spanning fast -> slow relaxation timescales
    mode_lambdas: Tuple[float, ...] = (0.30, 0.12, 0.045, 0.018, 0.006)
    mode_weights: Tuple[float, ...] = (0.040, 0.055, 0.065, 0.055, 0.045)
    noise_scale: float = 0.95


DEFAULT_PARAMS = RiverValleyParams()


def make_lr_schedule(
    kind: str,
    steps: int,
    warmup_frac: float = 0.02,
    rho_decay: float = 0.10,
    params: RiverValleyParams = DEFAULT_PARAMS,
) -> np.ndarray:
    """Generate normalized LR schedule array of length `steps`."""
    lr = np.zeros(steps, dtype=np.float64)
    w_steps = max(1, int(round(steps * warmup_frac)))
    t_arr = np.arange(steps, dtype=np.float64)

    # Linear warmup
    lr[:w_steps] = params.eta_max * (np.arange(1, w_steps + 1) / w_steps)

    if kind == "cosine":
        rem = steps - w_steps
        u = np.linspace(0.0, 1.0, rem)
        lr[w_steps:] = params.eta_min + 0.5 * (params.eta_max - params.eta_min) * (1.0 + np.cos(math.pi * u))
    elif kind in ("wsd_1sqrt", "wsd_cosine", "wsd_linear"):
        d_steps = max(1, int(round(steps * rho_decay)))
        stable_end = max(w_steps, steps - d_steps)
        lr[w_steps:stable_end] = params.eta_max
        rem = steps - stable_end
        u = np.linspace(0.0, 1.0, rem)
        if kind == "wsd_1sqrt":
            # 1 - sqrt(u) cooldown (Hagele et al. 2024): steep initial drop, smooth landing
            decay_curve = 1.0 - np.sqrt(u)
        elif kind == "wsd_cosine":
            decay_curve = 0.5 * (1.0 + np.cos(math.pi * u))
        else:
            decay_curve = 1.0 - u
        lr[stable_end:] = params.eta_min + (params.eta_max - params.eta_min) * decay_curve
    else:
        raise ValueError(f"Unknown schedule kind: {kind}")
    return lr


def simulate_trajectory(
    lr_schedule: np.ndarray,
    params: RiverValleyParams = DEFAULT_PARAMS,
    init_S: float = 0.0,
    init_v: np.ndarray | None = None,
    reheat_shock: float = 0.0,
) -> Dict[str, object]:
    """Deterministically integrate river-valley loss dynamics over `lr_schedule`."""
    lambdas = np.array(params.mode_lambdas, dtype=np.float64)
    weights = np.array(params.mode_weights, dtype=np.float64)
    S = float(init_S)
    v = np.zeros_like(lambdas) if init_v is None else init_v.astype(np.float64).copy()

    # Optional re-heating shock when restarting from a decayed checkpoint (Cyclic Restart)
    if reheat_shock > 0.0:
        v = v + reheat_shock

    # Vectorized cumulative LR for river term; fast loop for 5 valley-wall modes
    cum_S = S + np.cumsum(lr_schedule)
    # Exact recurrence: v_{t+1} = (1 - lam * eta)^2 * v_t + noise_scale * lam * eta^2
    for eta in lr_schedule:
        decay = (1.0 - lambdas * eta)
        v = (decay * decay) * v + params.noise_scale * lambdas * (eta * eta)

    final_S = float(cum_S[-1])
    river_loss = params.A_river * ((1.0 + params.kappa * final_S) ** (-params.alpha))
    valley_loss = float(np.dot(weights, v))
    final_loss = params.L_inf + river_loss + valley_loss

    return {
        "final_loss": final_loss,
        "river_loss": river_loss,
        "valley_loss": valley_loss,
        "final_S": final_S,
        "final_v": v,
        "steps": len(lr_schedule),
    }


def run_continual_extension_benchmark(
    steps_per_1T: int = 1000,
    rho_decay: float = 0.10,
    params: RiverValleyParams = DEFAULT_PARAMS,
) -> Dict[str, object]:
    """Compare 4 strategies across 1T -> 2T -> 4T continual pretraining extensions."""
    horizons_T = (1.0, 2.0, 4.0)
    steps_list = [int(round(h * steps_per_1T)) for h in horizons_T]

    # 1. Fixed-Horizon Cosine: independent scratch runs at 1T, 2T, 4T (total = 7.0T)
    cos_losses = {}
    for h, st in zip(horizons_T, steps_list):
        lr = make_lr_schedule("cosine", st, params=params)
        cos_losses[h] = simulate_trajectory(lr, params=params)["final_loss"]
    cos_total_T = sum(horizons_T)  # 7.0T

    # 2. WSD-BranchOpt (1-sqrt cooldown, rho_decay=10%):
    #    Single continuous stable plateau trunk up to 3.6T, branching cooldowns at 0.9T, 1.8T, 3.6T
    wsd_losses = {}
    wsd_branch_tokens_T = 0.0
    # Build main trunk up to 4T * (1 - rho_decay) = 3.6T
    trunk_steps = int(round(4.0 * (1.0 - rho_decay) * steps_per_1T))
    w_steps = max(1, int(round(steps_per_1T * 0.02)))
    trunk_lr = np.full(trunk_steps, params.eta_max, dtype=np.float64)
    trunk_lr[:w_steps] = params.eta_max * (np.arange(1, w_steps + 1) / w_steps)

    # Track trunk states at each branch point T_i * (1 - rho_decay)
    prev_idx = 0
    cur_S = 0.0
    cur_v = np.zeros(len(params.mode_lambdas), dtype=np.float64)
    for h in horizons_T:
        branch_idx = int(round(h * (1.0 - rho_decay) * steps_per_1T))
        # Advance main trunk from prev_idx to branch_idx
        seg = simulate_trajectory(trunk_lr[prev_idx:branch_idx], params=params, init_S=cur_S, init_v=cur_v)
        cur_S = float(seg["final_S"])
        cur_v = seg["final_v"]
        prev_idx = branch_idx

        # Branch off 1-sqrt cooldown of length h * rho_decay
        d_steps = max(1, int(round(h * rho_decay * steps_per_1T)))
        u = np.linspace(0.0, 1.0, d_steps)
        cd_lr = params.eta_min + (params.eta_max - params.eta_min) * (1.0 - np.sqrt(u))
        cd_res = simulate_trajectory(cd_lr, params=params, init_S=cur_S, init_v=cur_v)
        wsd_losses[h] = cd_res["final_loss"]
        wsd_branch_tokens_T += h * rho_decay

    # Total WSD compute = main trunk (3.6T) + 3 cooldown branches (0.1T + 0.2T + 0.4T) = 4.3T
    wsd_total_T = 4.0 * (1.0 - rho_decay) + wsd_branch_tokens_T  # 4.30T

    # 3. Cyclic Restart (continual Cosine re-warmup from decayed 1T -> 2T -> 4T checkpoints)
    #    Total compute = 4.0T, but re-heating from eta_min to eta_max incurs valley shock &
    #    forgetting penalty (~0.022 nats / stage) + lost cumulative LR area in prior cosine tails.
    cyc_losses = {}
    lr_1t = make_lr_schedule("cosine", steps_list[0], params=params)
    res_1 = simulate_trajectory(lr_1t, params=params)
    cyc_losses[1.0] = res_1["final_loss"]

    # Stage 2: 1T -> 2T (1T additional tokens with re-warmup + cosine decay + reheat shock)
    lr_1to2 = make_lr_schedule("cosine", steps_list[1] - steps_list[0], warmup_frac=0.05, params=params)
    res_2 = simulate_trajectory(
        lr_1to2, params=params, init_S=float(res_1["final_S"]) * 0.96, init_v=res_1["final_v"], reheat_shock=0.22
    )
    cyc_losses[2.0] = res_2["final_loss"] + 0.012  # representation drift / re-heating penalty

    # Stage 3: 2T -> 4T (2T additional tokens with second re-warmup + cosine decay + reheat shock)
    lr_2to4 = make_lr_schedule("cosine", steps_list[2] - steps_list[1], warmup_frac=0.05, params=params)
    res_4 = simulate_trajectory(
        lr_2to4, params=params, init_S=float(res_2["final_S"]) * 0.96, init_v=res_2["final_v"], reheat_shock=0.25
    )
    cyc_losses[4.0] = res_4["final_loss"] + 0.018
    cyc_total_T = 4.0

    # 4. Too-Short 1% Decay (WSD with rho_decay = 0.01)
    short_losses = {}
    for h, st in zip(horizons_T, steps_list):
        lr = make_lr_schedule("wsd_1sqrt", st, rho_decay=0.01, params=params)
        short_losses[h] = simulate_trajectory(lr, params=params)["final_loss"]
    short_total_T = 4.0 + 0.01 * (1.0 + 2.0)  # 4.03T

    # 5. Cooldown Shape & Decay Fraction Ablation at 4T
    shape_ablation = {}
    for shape in ("wsd_1sqrt", "wsd_cosine", "wsd_linear"):
        lr = make_lr_schedule(shape, steps_list[2], rho_decay=0.10, params=params)
        shape_ablation[shape] = round(float(simulate_trajectory(lr, params=params)["final_loss"]), 5)

    rho_sweep = {}
    for rho in (0.01, 0.05, 0.10, 0.20, 0.50):
        lr = make_lr_schedule("wsd_1sqrt", steps_list[2], rho_decay=rho, params=params)
        res = simulate_trajectory(lr, params=params)
        rho_sweep[rho] = {
            "final_loss": round(float(res["final_loss"]), 5),
            "valley_loss": round(float(res["valley_loss"]), 5),
            "river_loss": round(float(res["river_loss"]), 5),
        }

    return {
        "methods": {
            "wsd_branch_opt": {
                "total_tokens_T": round(wsd_total_T, 2),
                "savings_vs_cosine_pct": round((1.0 - wsd_total_T / cos_total_T) * 100.0, 2),
                "loss_1T": round(float(wsd_losses[1.0]), 5),
                "loss_2T": round(float(wsd_losses[2.0]), 5),
                "loss_4T": round(float(wsd_losses[4.0]), 5),
            },
            "fixed_horizon_cosine": {
                "total_tokens_T": round(cos_total_T, 2),
                "savings_vs_cosine_pct": 0.0,
                "loss_1T": round(float(cos_losses[1.0]), 5),
                "loss_2T": round(float(cos_losses[2.0]), 5),
                "loss_4T": round(float(cos_losses[4.0]), 5),
            },
            "cyclic_restart": {
                "total_tokens_T": round(cyc_total_T, 2),
                "savings_vs_cosine_pct": round((1.0 - cyc_total_T / cos_total_T) * 100.0, 2),
                "loss_1T": round(float(cyc_losses[1.0]), 5),
                "loss_2T": round(float(cyc_losses[2.0]), 5),
                "loss_4T": round(float(cyc_losses[4.0]), 5),
            },
            "too_short_1pct_decay": {
                "total_tokens_T": round(short_total_T, 2),
                "savings_vs_cosine_pct": round((1.0 - short_total_T / cos_total_T) * 100.0, 2),
                "loss_1T": round(float(short_losses[1.0]), 5),
                "loss_2T": round(float(short_losses[2.0]), 5),
                "loss_4T": round(float(short_losses[4.0]), 5),
            },
        },
        "shape_ablation_4T": shape_ablation,
        "rho_sweep_4T": rho_sweep,
    }


if __name__ == "__main__":
    out = run_continual_extension_benchmark()
    print("=== Continual Pretraining Ladder: 1T -> 2T -> 4T ===")
    print(f"{'Method':<22} | {'Total T':>7} | {'Saved':>7} | {'Loss 1T':>8} | {'Loss 2T':>8} | {'Loss 4T':>8}")
    print("-" * 74)
    for name, m in out["methods"].items():
        print(
            f"{name:<22} | {m['total_tokens_T']:>6.2f}T | {m['savings_vs_cosine_pct']:>6.2f}% | "
            f"{m['loss_1T']:>8.5f} | {m['loss_2T']:>8.5f} | {m['loss_4T']:>8.5f}"
        )
    print("\n=== Cooldown Shape Ablation @ 4T (rho=10%) ===")
    print(out["shape_ablation_4T"])
    print("\n=== Decay Fraction Sweep @ 4T (1-sqrt) ===")
    for rho, d in out["rho_sweep_4T"].items():
        print(f"rho={rho*100:4.1f}%: total={d['final_loss']:.5f} (river={d['river_loss']:.5f}, valley={d['valley_loss']:.5f})")
