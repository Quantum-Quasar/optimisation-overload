"""
bench_pathway_c.py — Pathway C: Head-to-Head Transformer LM Training Benchmark.

Compares 6 tuned optimizers:
  1. AdamW (cosine + warmup)
  2. Schedule-Free AdamW (constant LR + warmup + Polyak-Ruppert averaging)
  3. Muon (5-step Jordan quintic, Moonlight RMS scaling)
  4. Muon (3-step Polar-Express minimax quintic, Moonlight RMS scaling)
  5. SOAP (two-sided Kronecker eigenbasis, precond_freq=10)
  6. SOAP-1S (one-sided Kronecker eigenbasis on smaller dim, precond_freq=10)

Evaluated across TWO batch-size regimes:
  - Small batch (B=8, noisy gradients, 350 steps)
  - Large batch (B=128, low-noise / large-batch scaling regime, 120 steps)

Measures:
  - Step time (ms/step: forward+backward vs. optimizer overhead)
  - Optimizer state memory (bytes & ratio vs. AdamW)
  - Exact FLOPs per step (model + optimizer)
  - Validation loss curve & Associative-Recall/Copy token loss curve
  - Wall-clock time & total FLOPs to reach equal target validation loss
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Optional

import numpy as np

from optimizers import AdamW, Muon, SOAP, ScheduleFreeAdamW, cosine_lr
from transformer_lm import ModelConfig, TransformerLM, make_lm_dataset


def eval_metrics(model: TransformerLM, X_val: np.ndarray, Y_val: np.ndarray) -> tuple[float, float]:
    """Return (overall_val_loss, recall_copy_val_loss)."""
    # Overall loss via model.forward_backward
    # Also compute exact per-token loss on positions immediately following
    # QUERY_MARKER (token 1 -> predict key then value) and COPY_MARKER (token 2)
    B, T = X_val.shape
    cfg = model.cfg
    D = cfg.d_model
    H = cfg.n_heads
    dh = model.d_head
    scale = 1.0 / np.sqrt(dh)
    P = model.params

    x = P["W_tok"][X_val] + P["W_pos"][:T][None, :, :]
    for l in range(cfg.n_layers):
        # rmsnorm 1
        ms = np.mean(x * x, axis=-1, keepdims=True)
        h1 = (x / np.sqrt(ms + 1e-5)) * P[f"l{l}.g1"]
        h1_2d = h1.reshape(B * T, D)
        q_2d = h1_2d @ P[f"l{l}.W_q"].T
        k_2d = h1_2d @ P[f"l{l}.W_k"].T
        v_2d = h1_2d @ P[f"l{l}.W_v"].T
        Q = q_2d.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
        K = k_2d.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
        V = v_2d.reshape(B, T, H, dh).transpose(0, 2, 1, 3)
        scores = np.matmul(Q, K.transpose(0, 1, 3, 2)) * scale + model._causal_mask[:T, :T]
        scores -= np.max(scores, axis=-1, keepdims=True)
        exp_s = np.exp(scores)
        attn = exp_s / np.sum(exp_s, axis=-1, keepdims=True)
        ctx = np.matmul(attn, V).transpose(0, 2, 1, 3).reshape(B * T, D)
        x = x + (ctx @ P[f"l{l}.W_o"].T).reshape(B, T, D)
        ms2 = np.mean(x * x, axis=-1, keepdims=True)
        h2 = (x / np.sqrt(ms2 + 1e-5)) * P[f"l{l}.g2"]
        u = h2.reshape(B * T, D) @ P[f"l{l}.W_up"].T
        c = np.sqrt(2.0 / np.pi)
        a = 0.5 * u * (1.0 + np.tanh(c * (u + 0.044715 * u * u * u)))
        x = x + (a @ P[f"l{l}.W_down"].T).reshape(B, T, D)

    msf = np.mean(x * x, axis=-1, keepdims=True)
    xf = ((x / np.sqrt(msf + 1e-5)) * P["g_f"]).reshape(B * T, D)
    logits = xf @ P["W_head"].T
    logits -= np.max(logits, axis=-1, keepdims=True)
    log_probs = logits - np.log(np.sum(np.exp(logits), axis=-1, keepdims=True))
    tok_losses = -log_probs[np.arange(B * T), Y_val.reshape(-1)].reshape(B, T)

    overall = float(np.mean(tok_losses))
    # Recall positions: target is the value after [QUERY_MARKER=1, key] -> X_val[:, t-1] == 1
    # Copy positions: positions following COPY_MARKER=2
    mask = np.zeros((B, T), dtype=bool)
    mask[:, 1:] |= (X_val[:, :-1] == 1)  # predicting v given [1, k]
    for offset in (1, 2, 3, 4):
        if offset < T:
            mask[:, offset:] |= (X_val[:, :-offset] == 2)
    recall_loss = float(np.mean(tok_losses[mask])) if np.any(mask) else overall
    return overall, recall_loss


def first_crossing(curve: list[dict], key: str, target: float) -> Optional[dict]:
    """Linearly interpolate step, wall_s, and total_flops when metric first reaches <= target."""
    for i, pt in enumerate(curve):
        if pt[key] <= target:
            if i == 0:
                return {"step": pt["step"], "wall_s": pt["wall_s"], "total_flops": pt["total_flops"]}
            prev = curve[i - 1]
            denom = prev[key] - pt[key]
            frac = (prev[key] - target) / denom if denom > 1e-12 else 1.0
            frac = max(0.0, min(1.0, frac))
            return {
                "step": round(prev["step"] + frac * (pt["step"] - prev["step"]), 2),
                "wall_s": round(prev["wall_s"] + frac * (pt["wall_s"] - prev["wall_s"]), 3),
                "total_flops": int(prev["total_flops"] + frac * (pt["total_flops"] - prev["total_flops"])),
            }
    return None


def run_regime(
    regime_name: str,
    batch_size: int,
    steps: int,
    eval_every: int,
    X_tr: np.ndarray,
    Y_tr: np.ndarray,
    X_va: np.ndarray,
    Y_va: np.ndarray,
    opt_specs: list[dict],
) -> dict:
    print(f"\n================ {regime_name} (B={batch_size}, steps={steps}) ================")
    results = {}
    warmup = max(10, steps // 10)

    for spec in opt_specs:
        name = spec["name"]
        cfg = ModelConfig(vocab_size=64, seq_len=32, d_model=64, n_heads=4, n_layers=2, d_ff=256, split_qkv=True, seed=42)
        model = TransformerLM(cfg)
        kind = spec["kind"]
        lr = spec["lr"]

        if kind == "adamw":
            opt = AdamW(model.params, lr=lr, weight_decay=0.01)
        elif kind == "sf_adamw":
            opt = ScheduleFreeAdamW(model.params, lr=lr, weight_decay=0.01, warmup_steps=warmup)
        elif kind == "muon_j5":
            opt = Muon(model.params, model.is_2d_hidden, lr=lr, adam_lr=spec["adam_lr"], schedule_name="jordan_5", rms_scaling="moonlight", weight_decay=0.01)
        elif kind == "muon_pe3":
            opt = Muon(model.params, model.is_2d_hidden, lr=lr, adam_lr=spec["adam_lr"], schedule_name="polar_express_3", rms_scaling="moonlight", weight_decay=0.01)
        elif kind == "soap":
            opt = SOAP(model.params, model.is_2d_hidden, lr=lr, precond_freq=10, one_sided=False, weight_decay=0.01)
        elif kind == "soap_1s":
            opt = SOAP(model.params, model.is_2d_hidden, lr=lr, precond_freq=10, one_sided=True, weight_decay=0.01)
        else:
            raise ValueError(kind)

        fb_flops = model.forward_backward_flops(batch_size)
        opt_flops = opt.step_flops()
        step_total_flops = fb_flops + opt_flops
        state_bytes = opt.state_bytes()

        rng = np.random.default_rng(2026)
        curve = []
        train_fb_time = 0.0
        train_opt_time = 0.0

        # Initial eval (step 0)
        v0, r0 = eval_metrics(model, X_va, Y_va)
        curve.append({"step": 0, "wall_s": 0.0, "total_flops": 0, "val_loss": round(v0, 5), "recall_loss": round(r0, 5)})

        for step in range(1, steps + 1):
            bidx = rng.integers(0, len(X_tr), size=batch_size)
            t0 = time.perf_counter()
            _, grads = model.forward_backward(X_tr[bidx], Y_tr[bidx], compute_grads=True)
            t1 = time.perf_counter()
            lr_s = cosine_lr(step, steps, 1.0, warmup_steps=warmup)
            opt.step(grads, lr_scale=lr_s)
            t2 = time.perf_counter()

            train_fb_time += t1 - t0
            train_opt_time += t2 - t1

            if step % eval_every == 0 or step == steps:
                opt.eval_mode()
                vl, rl = eval_metrics(model, X_va, Y_va)
                opt.train_mode()
                curve.append({
                    "step": step,
                    "wall_s": round(train_fb_time + train_opt_time, 3),
                    "total_flops": int(step * step_total_flops),
                    "val_loss": round(vl, 5),
                    "recall_loss": round(rl, 5),
                })

        total_wall = train_fb_time + train_opt_time
        ms_fb = train_fb_time * 1000.0 / steps
        ms_opt = train_opt_time * 1000.0 / steps
        ms_step = total_wall * 1000.0 / steps

        results[name] = {
            "lr": lr,
            "state_bytes": state_bytes,
            "fb_flops_per_step": fb_flops,
            "opt_flops_per_step": opt_flops,
            "opt_flops_pct": round(100.0 * opt_flops / step_total_flops, 2),
            "ms_per_step": round(ms_step, 3),
            "ms_fb": round(ms_fb, 3),
            "ms_opt": round(ms_opt, 3),
            "opt_time_pct": round(100.0 * ms_opt / ms_step, 2),
            "final_val_loss": curve[-1]["val_loss"],
            "best_val_loss": min(p["val_loss"] for p in curve),
            "final_recall_loss": curve[-1]["recall_loss"],
            "best_recall_loss": min(p["recall_loss"] for p in curve),
            "curve": curve,
        }
        print(
            f"  {name:<16} | val={curve[-1]['val_loss']:.4f} (recall={curve[-1]['recall_loss']:.4f}) | "
            f"{ms_step:6.2f} ms/step (opt={ms_opt:5.2f}ms, {results[name]['opt_time_pct']:4.1f}%) | "
            f"mem={state_bytes/1024:6.1f} KB"
        )

    # Compute time-to-target and FLOPs-to-target using AdamW's final validation loss (and recall target)
    target_val = results["AdamW"]["best_val_loss"]
    target_recall = results["AdamW"]["best_recall_loss"]
    print(f"\n  --- Time & FLOPs to AdamW's Best Val Loss ({target_val:.4f}) ---")
    adam_cross = first_crossing(results["AdamW"]["curve"], "val_loss", target_val)
    for name, r in results.items():
        cr = first_crossing(r["curve"], "val_loss", target_val)
        cr_rec = first_crossing(r["curve"], "recall_loss", target_recall)
        r["to_adamw_val_target"] = cr
        r["to_adamw_recall_target"] = cr_rec
        if cr and adam_cross:
            t_sp = adam_cross["wall_s"] / cr["wall_s"] if cr["wall_s"] > 0 else 1.0
            f_sp = adam_cross["total_flops"] / cr["total_flops"] if cr["total_flops"] > 0 else 1.0
            print(f"  {name:<16}: step={cr['step']:6.1f} | wall={cr['wall_s']:6.2f}s ({t_sp:4.2f}x) | FLOPs={cr['total_flops']/1e9:6.2f}G ({f_sp:4.2f}x)")
        else:
            print(f"  {name:<16}: NOT REACHED (best={r['best_val_loss']:.4f})")

    return {"batch_size": batch_size, "steps": steps, "target_val": target_val, "target_recall": target_recall, "optimizers": results}


def main() -> None:
    X_tr, Y_tr = make_lm_dataset(4096, seq_len=32, vocab_size=64, seed=100)
    X_va, Y_va = make_lm_dataset(256, seq_len=32, vocab_size=64, seed=200)

    small_specs = [
        {"name": "AdamW", "kind": "adamw", "lr": 0.006},
        {"name": "ScheduleFree", "kind": "sf_adamw", "lr": 0.012},
        {"name": "Muon-Jordan5", "kind": "muon_j5", "lr": 0.012, "adam_lr": 0.006},
        {"name": "Muon-PE3", "kind": "muon_pe3", "lr": 0.012, "adam_lr": 0.006},
        {"name": "SOAP-2S", "kind": "soap", "lr": 0.006},
        {"name": "SOAP-1S", "kind": "soap_1s", "lr": 0.006},
    ]

    large_specs = [
        {"name": "AdamW", "kind": "adamw", "lr": 0.006},
        {"name": "ScheduleFree", "kind": "sf_adamw", "lr": 0.006},
        {"name": "Muon-Jordan5", "kind": "muon_j5", "lr": 0.020, "adam_lr": 0.006},
        {"name": "Muon-PE3", "kind": "muon_pe3", "lr": 0.020, "adam_lr": 0.006},
        {"name": "SOAP-2S", "kind": "soap", "lr": 0.008},
        {"name": "SOAP-1S", "kind": "soap_1s", "lr": 0.008},
    ]

    small_res = run_regime("Small-Batch Noisy Regime", batch_size=8, steps=350, eval_every=25, X_tr=X_tr, Y_tr=Y_tr, X_va=X_va, Y_va=Y_va, opt_specs=small_specs)
    large_res = run_regime("Large-Batch Regime", batch_size=128, steps=110, eval_every=10, X_tr=X_tr, Y_tr=Y_tr, X_va=X_va, Y_va=Y_va, opt_specs=large_specs)

    out = {"small_batch": small_res, "large_batch": large_res}
    out_path = Path(__file__).parent / "pathway_c_results.json"
    out_path.write_text(json.dumps(out, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
