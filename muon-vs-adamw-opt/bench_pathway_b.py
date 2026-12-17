"""
bench_pathway_b.py — Pathway B:
  1. Fused W_QKV vs. Split W_Q, W_K, W_V Failure Mode (spectral leakage + LM training)
  2. RMS Update-Norm Matching across Rectangular Aspect Ratios (unscaled vs. aspect vs. Moonlight)
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np

from optimizers import AdamW, Muon, cosine_lr
from polar_poly import get_schedule, newton_schulz_polar
from transformer_lm import ModelConfig, TransformerLM, make_lm_dataset


def eval_loss(model: TransformerLM, X_val: np.ndarray, Y_val: np.ndarray, batch_size: int = 64) -> float:
    losses = []
    for i in range(0, len(X_val), batch_size):
        l, _ = model.forward_backward(X_val[i : i + batch_size], Y_val[i : i + batch_size], compute_grads=False)
        losses.append(l)
    return float(np.mean(losses))


def experiment_b1_spectral_leakage() -> dict:
    """
    Quantify how orthogonalizing fused [G_Q; G_K; G_V] couples singular values across
    Q, K, V blocks and suppresses smaller-norm blocks (Q, K) when ||G_V|| >> ||G_Q||, ||G_K||.
    """
    rng = np.random.default_rng(42)
    d = 64
    sched = get_schedule("polar_express_5")
    results = {}

    for ratio in [1.0, 2.0, 5.0, 10.0]:
        # Simulate realistic Transformer gradient norm imbalance: ||G_V|| = ratio * ||G_Q||
        Gq = rng.standard_normal((d, d)).astype(np.float32)
        Gk = rng.standard_normal((d, d)).astype(np.float32)
        Gv = (ratio * rng.standard_normal((d, d))).astype(np.float32)

        Oq_s = newton_schulz_polar(Gq, sched)
        Ok_s = newton_schulz_polar(Gk, sched)
        Ov_s = newton_schulz_polar(Gv, sched)

        Gqkv = np.concatenate([Gq, Gk, Gv], axis=0)
        Oqkv_f = newton_schulz_polar(Gqkv, sched)
        Oq_f, Ok_f, Ov_f = np.split(Oqkv_f, 3, axis=0)

        def cos_sim(A: np.ndarray, B: np.ndarray) -> float:
            return float(np.sum(A * B) / (np.linalg.norm(A) * np.linalg.norm(B) + 1e-12))

        norm_q_s = float(np.linalg.norm(Oq_s))
        norm_v_s = float(np.linalg.norm(Ov_s))
        norm_q_f = float(np.linalg.norm(Oq_f))
        norm_v_f = float(np.linalg.norm(Ov_f))

        # Orthogonality error of Q slice after fused orthogonalization
        ortho_q_s = float(np.linalg.norm(Oq_s @ Oq_s.T - np.eye(d)) / math.sqrt(d))
        ortho_q_f = float(np.linalg.norm(Oq_f @ Oq_f.T - np.eye(d)) / math.sqrt(d))

        results[f"ratio_{ratio:.0f}x"] = {
            "norm_ratio_Q_over_V_split": round(norm_q_s / norm_v_s, 4),
            "norm_ratio_Q_over_V_fused": round(norm_q_f / norm_v_f, 4),
            "Q_step_suppression_pct": round((1.0 - norm_q_f / norm_q_s) * 100.0, 2),
            "cos_sim_Q_fused_vs_split": round(cos_sim(Oq_f, Oq_s), 4),
            "cos_sim_V_fused_vs_split": round(cos_sim(Ov_f, Ov_s), 4),
            "ortho_err_Q_split": round(ortho_q_s, 4),
            "ortho_err_Q_fused": round(ortho_q_f, 4),
        }
    return results


def experiment_b2_qkv_training(X_tr, Y_tr, X_va, Y_va) -> dict:
    """
    End-to-end Transformer LM training comparing Muon on Split Q/K/V vs. Fused QKV,
    plus AdamW Split vs. Fused as an invariance control.
    """
    steps = 200
    batch_size = 32
    eval_every = 25
    results = {}

    configs = [
        ("muon_split_qkv", True, "muon", 0.008),
        ("muon_fused_qkv", False, "muon", 0.008),
        ("adamw_split_qkv", True, "adamw", 0.006),
        ("adamw_fused_qkv", False, "adamw", 0.006),
    ]

    for label, split_qkv, opt_kind, lr in configs:
        cfg = ModelConfig(vocab_size=64, seq_len=36, d_model=64, n_heads=4, n_layers=2, d_ff=256, split_qkv=split_qkv, seed=42)
        model = TransformerLM(cfg)
        if opt_kind == "muon":
            opt = Muon(model.params, model.is_2d_hidden, lr=lr, adam_lr=0.006, schedule_name="polar_express_5", rms_scaling="moonlight", weight_decay=0.01)
        else:
            opt = AdamW(model.params, lr=lr, weight_decay=0.01)

        rng = np.random.default_rng(777)
        val_curve = []
        q_v_grad_ratios = []
        t0 = time.perf_counter()
        for step in range(1, steps + 1):
            bidx = rng.integers(0, len(X_tr), size=batch_size)
            _, grads = model.forward_backward(X_tr[bidx], Y_tr[bidx], compute_grads=True)
            if split_qkv and step in (1, 10, 50, 150, 300):
                gq = float(np.linalg.norm(grads["l0.W_q"]))
                gk = float(np.linalg.norm(grads["l0.W_k"]))
                gv = float(np.linalg.norm(grads["l0.W_v"]))
                q_v_grad_ratios.append({"step": step, "||Gq||": round(gq, 5), "||Gk||": round(gk, 5), "||Gv||": round(gv, 5), "Gv/Gq": round(gv / (gq + 1e-12), 2)})
            lr_s = cosine_lr(step, steps, 1.0, warmup_steps=20)
            opt.step(grads, lr_scale=lr_s)
            if step % eval_every == 0 or step == 1:
                vl = eval_loss(model, X_va, Y_va)
                val_curve.append({"step": step, "val_loss": round(vl, 5)})
        elapsed = time.perf_counter() - t0
        results[label] = {
            "final_val_loss": val_curve[-1]["val_loss"],
            "best_val_loss": min(p["val_loss"] for p in val_curve),
            "wall_s": round(elapsed, 2),
            "curve": val_curve,
            "qkv_grad_norms": q_v_grad_ratios,
        }
        print(f"  [B2] {label:<18}: final_val={val_curve[-1]['val_loss']:.4f}, best={results[label]['best_val_loss']:.4f}, time={elapsed:.2f}s")
    return results


def experiment_b3_rms_aspect_ratios() -> dict:
    """
    Measure actual update RMS = ||Delta W||_F / sqrt(A*B) across rectangular
    aspect ratios (1:1 to 16:1, both tall and wide) for unscaled, aspect, and Moonlight scaling.
    """
    rng = np.random.default_rng(101)
    sched = get_schedule("polar_express_5")
    shapes = [(64, 64), (256, 64), (512, 64), (1024, 64), (64, 256), (64, 512), (64, 1024)]
    rows = []
    for A, B in shapes:
        G = rng.standard_normal((A, B)).astype(np.float32)
        O = newton_schulz_polar(G, sched)
        rms_raw = float(np.linalg.norm(O) / math.sqrt(A * B))
        rms_aspect = rms_raw * math.sqrt(max(1.0, A / B))
        rms_moonlight = rms_raw * 0.2 * math.sqrt(max(A, B))
        # Analytic expectation for exact polar factor U V^T: ||UV^T||_F = sqrt(min(A,B))
        # => RMS(UV^T) = sqrt(min(A,B) / (A*B)) = 1 / sqrt(max(A,B))
        rows.append({
            "shape": f"{A}x{B}",
            "aspect": round(A / B, 4),
            "rms_unscaled": round(rms_raw, 5),
            "rms_aspect_sqrt_max1_A_B": round(rms_aspect, 5),
            "rms_moonlight_0p2_sqrt_maxAB": round(rms_moonlight, 5),
        })
    return {"shapes": rows}


def experiment_b4_rms_scaling_training(X_tr, Y_tr, X_va, Y_va) -> dict:
    """
    Train Transformer with wide/tall rectangular MLP (d_model=64, d_ff=512 -> 8:1 aspect ratio)
    at AdamW's tuned LR (lr=0.006) under unscaled, aspect, and Moonlight scaling.
    Tests LR transferability without per-shape tuning.
    """
    steps = 200
    batch_size = 32
    eval_every = 25
    shared_lr = 0.006
    results = {}

    for mode in ["unscaled", "aspect", "moonlight"]:
        cfg = ModelConfig(vocab_size=64, seq_len=36, d_model=64, n_heads=4, n_layers=2, d_ff=512, split_qkv=True, seed=42)
        model = TransformerLM(cfg)
        opt = Muon(
            model.params,
            model.is_2d_hidden,
            lr=shared_lr,
            adam_lr=shared_lr,
            schedule_name="polar_express_5",
            rms_scaling=mode,
            weight_decay=0.01,
        )
        rng = np.random.default_rng(777)
        val_curve = []
        for step in range(1, steps + 1):
            bidx = rng.integers(0, len(X_tr), size=batch_size)
            _, grads = model.forward_backward(X_tr[bidx], Y_tr[bidx], compute_grads=True)
            lr_s = cosine_lr(step, steps, 1.0, warmup_steps=20)
            opt.step(grads, lr_scale=lr_s)
            if step % eval_every == 0 or step == 1:
                vl = eval_loss(model, X_va, Y_va)
                val_curve.append({"step": step, "val_loss": round(vl, 5)})
        results[mode] = {
            "shared_lr": shared_lr,
            "final_val_loss": val_curve[-1]["val_loss"],
            "best_val_loss": min(p["val_loss"] for p in val_curve),
            "curve": val_curve,
        }
        print(f"  [B4 d_ff=8d] {mode:<12}: final_val={val_curve[-1]['val_loss']:.4f}, best={results[mode]['best_val_loss']:.4f}")
    return results


def main() -> None:
    print("=== Pathway B1: Fused QKV Spectral Leakage Analysis ===")
    b1 = experiment_b1_spectral_leakage()
    for k, v in b1.items():
        print(f"  {k}: Q/V_fused={v['norm_ratio_Q_over_V_fused']:.4f} (Q suppressed {v['Q_step_suppression_pct']:.1f}%), cos_Q={v['cos_sim_Q_fused_vs_split']:.4f}, ortho_Q_fused={v['ortho_err_Q_fused']:.4f}")

    print("\n=== Pathway B3: RMS Update-Norm Matching Across Aspect Ratios ===")
    b3 = experiment_b3_rms_aspect_ratios()
    for r in b3["shapes"]:
        print(f"  {r['shape']:>9}: unscaled={r['rms_unscaled']:.5f} | aspect={r['rms_aspect_sqrt_max1_A_B']:.5f} | moonlight={r['rms_moonlight_0p2_sqrt_maxAB']:.5f}")

    X_tr, Y_tr = make_lm_dataset(4096, seq_len=36, vocab_size=64, seed=100)
    X_va, Y_va = make_lm_dataset(256, seq_len=36, vocab_size=64, seed=200)

    print("\n=== Pathway B2: Fused vs. Split QKV End-to-End LM Training ===")
    b2 = experiment_b2_qkv_training(X_tr, Y_tr, X_va, Y_va)

    print("\n=== Pathway B4: Rectangular 8:1 MLP LR-Transfer Training ===")
    b4 = experiment_b4_rms_scaling_training(X_tr, Y_tr, X_va, Y_va)

    out = {"b1_spectral_leakage": b1, "b2_qkv_training": b2, "b3_rms_aspect_ratios": b3, "b4_rms_training": b4}
    out_path = Path(__file__).parent / "pathway_b_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
