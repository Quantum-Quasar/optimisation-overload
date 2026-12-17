"""
bench_pathway_d.py — Pathway D: Memory-Footprint & Low-Rank Hybrid Muon.

Tests whether combining Muon (Polar-Express 3-step) with:
  - BF16 momentum + BF16 Newton-Schulz (2 bytes/2D-param -> 4x less than FP32 AdamW)
  - 8-bit blockwise-quantized momentum (block-64, 1.0625 bytes/2D-param -> 7.5x less than FP32 AdamW)
  - Low-rank SVD subspace projection (GaLore-Muon hybrid, r=0.50d and r=0.25d)
preserves Muon's convergence advantage or collapses (identifying dead ends clearly).
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from bench_pathway_c import eval_metrics, first_crossing
from optimizers import AdamW, LowRankMuon, Muon, cosine_lr
from transformer_lm import ModelConfig, TransformerLM, make_lm_dataset


def main() -> None:
    X_tr, Y_tr = make_lm_dataset(4096, seq_len=32, vocab_size=64, seed=100)
    X_va, Y_va = make_lm_dataset(256, seq_len=32, vocab_size=64, seed=200)

    batch_size = 128
    steps = 110
    eval_every = 10
    warmup = 11

    specs = [
        {"name": "AdamW-FP32", "kind": "adamw", "lr": 0.006},
        {"name": "Muon-FP32", "kind": "muon_fp32", "lr": 0.020, "adam_lr": 0.006},
        {"name": "Muon-BF16-Mom+NS", "kind": "muon_bf16", "lr": 0.020, "adam_lr": 0.006},
        {"name": "Muon-Int8-Mom", "kind": "muon_int8", "lr": 0.020, "adam_lr": 0.006},
        {"name": "LowRank-Muon-r50", "kind": "lr_muon_50", "lr": 0.020, "adam_lr": 0.006},
        {"name": "LowRank-Muon-r25", "kind": "lr_muon_25", "lr": 0.020, "adam_lr": 0.006},
    ]

    results = {}
    print(f"=== Pathway D: Memory-Footprint & Low-Rank Muon (B={batch_size}, steps={steps}) ===")
    for spec in specs:
        name = spec["name"]
        cfg = ModelConfig(vocab_size=64, seq_len=32, d_model=64, n_heads=4, n_layers=2, d_ff=256, split_qkv=True, seed=42)
        model = TransformerLM(cfg)
        kind = spec["kind"]
        if kind == "adamw":
            opt = AdamW(model.params, lr=spec["lr"], weight_decay=0.01)
        elif kind == "muon_fp32":
            opt = Muon(model.params, model.is_2d_hidden, lr=spec["lr"], adam_lr=spec["adam_lr"], schedule_name="polar_express_3", use_bf16_ns=False, momentum_dtype="fp32", rms_scaling="moonlight", weight_decay=0.01)
        elif kind == "muon_bf16":
            opt = Muon(model.params, model.is_2d_hidden, lr=spec["lr"], adam_lr=spec["adam_lr"], schedule_name="polar_express_3", use_bf16_ns=True, momentum_dtype="bf16", rms_scaling="moonlight", weight_decay=0.01)
        elif kind == "muon_int8":
            opt = Muon(model.params, model.is_2d_hidden, lr=spec["lr"], adam_lr=spec["adam_lr"], schedule_name="polar_express_3", use_bf16_ns=True, momentum_dtype="int8_block64", rms_scaling="moonlight", weight_decay=0.01)
        elif kind == "lr_muon_50":
            opt = LowRankMuon(model.params, model.is_2d_hidden, rank_ratio=0.50, proj_freq=20, lr=spec["lr"], adam_lr=spec["adam_lr"], schedule_name="polar_express_3", weight_decay=0.01)
        elif kind == "lr_muon_25":
            opt = LowRankMuon(model.params, model.is_2d_hidden, rank_ratio=0.25, proj_freq=20, lr=spec["lr"], adam_lr=spec["adam_lr"], schedule_name="polar_express_3", weight_decay=0.01)
        else:
            raise ValueError(kind)

        fb_flops = model.forward_backward_flops(batch_size)
        opt_flops = opt.step_flops()
        step_total_flops = fb_flops + opt_flops
        state_bytes = opt.state_bytes()
        # 2D-only bytes (excludes shared AdamW on embed/head/norms, which dominates in tiny toy models
        # but is <10% of params in 7B+ LLMs)
        non_2d_bytes = sum(p.size * 8 for k, p in model.params.items() if not model.is_2d_hidden[k])
        hidden_2d_bytes = state_bytes - non_2d_bytes
        hidden_2d_params = model.num_hidden_2d_params()
        bytes_per_2d_param = hidden_2d_bytes / hidden_2d_params

        rng = np.random.default_rng(2026)
        curve = []
        v0, r0 = eval_metrics(model, X_va, Y_va)
        curve.append({"step": 0, "wall_s": 0.0, "total_flops": 0, "val_loss": round(v0, 5), "recall_loss": round(r0, 5)})

        train_time = 0.0
        for step in range(1, steps + 1):
            bidx = rng.integers(0, len(X_tr), size=batch_size)
            t0 = time.perf_counter()
            _, grads = model.forward_backward(X_tr[bidx], Y_tr[bidx], compute_grads=True)
            opt.step(grads, lr_scale=cosine_lr(step, steps, 1.0, warmup_steps=warmup))
            train_time += time.perf_counter() - t0
            if step % eval_every == 0 or step == steps:
                vl, rl = eval_metrics(model, X_va, Y_va)
                curve.append({
                    "step": step,
                    "wall_s": round(train_time, 3),
                    "total_flops": int(step * step_total_flops),
                    "val_loss": round(vl, 5),
                    "recall_loss": round(rl, 5),
                })

        results[name] = {
            "total_state_bytes": state_bytes,
            "hidden_2d_bytes": hidden_2d_bytes,
            "bytes_per_2d_param": round(bytes_per_2d_param, 3),
            "ms_per_step": round(train_time * 1000.0 / steps, 2),
            "final_val_loss": curve[-1]["val_loss"],
            "best_val_loss": min(p["val_loss"] for p in curve),
            "final_recall_loss": curve[-1]["recall_loss"],
            "curve": curve,
        }
        print(
            f"  {name:<18} | val={curve[-1]['val_loss']:.4f} (recall={curve[-1]['recall_loss']:.4f}) | "
            f"2D_mem={bytes_per_2d_param:5.2f} B/param ({8.0/bytes_per_2d_param:4.2f}x vs AdamW) | "
            f"total_mem={state_bytes/1024:5.1f} KB | {train_time*1000/steps:6.1f} ms/step"
        )

    target_val = results["AdamW-FP32"]["best_val_loss"]
    adam_cross = first_crossing(results["AdamW-FP32"]["curve"], "val_loss", target_val)
    print(f"\n  --- Steps & FLOPs to AdamW-FP32 Target ({target_val:.4f}) ---")
    for name, r in results.items():
        cr = first_crossing(r["curve"], "val_loss", target_val)
        r["to_adamw_target"] = cr
        if cr and adam_cross:
            f_sp = adam_cross["total_flops"] / cr["total_flops"]
            print(f"  {name:<18}: step={cr['step']:6.1f} | FLOPs={cr['total_flops']/1e9:6.2f}G ({f_sp:4.2f}x)")
        else:
            print(f"  {name:<18}: NOT REACHED (best={r['best_val_loss']:.4f})")

    out_path = Path(__file__).parent / "pathway_d_results.json"
    out_path.write_text(json.dumps({"batch_size": batch_size, "steps": steps, "target_val": target_val, "results": results}, indent=2))
    print(f"\nSaved {out_path}")


if __name__ == "__main__":
    main()
