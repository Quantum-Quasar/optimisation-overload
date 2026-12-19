"""Deterministic benchmark suite for `diffusion-llm-parallel-decoding` (Wave 19).

Evaluates:
  1. 4-way comparison across prompt lengths (`L_p = 512, 2048, 4096`, `L_g = 512`) on
     structured/standard generation (`pair_fraction = 0.25`).
  2. Quality-vs-Throughput crossover across coupling densities (`pair_fraction = 0.25, 0.40, 0.85`).
  3. Block size sweep (`B_blk = 4, 16, 32, 64, 128`).
  4. All 4 `[NOT PROMISING]` graveyard probes (`G1`–`G4`).
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from decoders import (
    run_blockdiff_ent_remask,
    run_causal_ar,
    run_eagle3_specdec,
    run_full_bidirectional_mdlm,
)
from model_fabric import default_h100_8b_profile


def run_all_benchmarks(save_json: bool = False) -> dict:
    profile = default_h100_8b_profile()
    gen_len = 512

    # 1. Context-length sweep (4-way comparison at pair_fraction = 0.25)
    prompt_lens = [512, 2048, 4096]
    context_sweep: dict[str, list[dict]] = {}
    for lp in prompt_lens:
        rows = [
            run_causal_ar(profile, prompt_len=lp, gen_len=gen_len),
            run_eagle3_specdec(profile, prompt_len=lp, gen_len=gen_len, gamma=5, acceptance_alpha=0.78),
            run_full_bidirectional_mdlm(profile, prompt_len=lp, gen_len=gen_len, pair_fraction=0.25, k_unmask=4, seed=42),
            run_blockdiff_ent_remask(profile, prompt_len=lp, gen_len=gen_len, block_size=64, pair_fraction=0.25, seed=42),
        ]
        context_sweep[f"Lp_{lp}"] = [asdict(r) for r in rows]

    # 2. Quality-vs-Throughput crossover across entropy / coupling regimes (L_p = 2048)
    lp_nom = 2048
    regime_configs = [
        ("structured_low_ent", 0.25, 0.78),
        ("general_med_ent", 0.40, 0.72),
        ("high_ent_coupled", 0.85, 0.62),
    ]
    regime_sweep: dict[str, list[dict]] = {}
    for tag, pf, alpha in regime_configs:
        rows = [
            run_causal_ar(profile, prompt_len=lp_nom, gen_len=gen_len),
            run_eagle3_specdec(profile, prompt_len=lp_nom, gen_len=gen_len, gamma=5, acceptance_alpha=alpha),
            run_blockdiff_ent_remask(
                profile,
                prompt_len=lp_nom,
                gen_len=gen_len,
                block_size=64,
                pair_fraction=pf,
                mode="greedy_parallel",
                fixed_k=8,
                seed=42,
                name="BlockDiff-GreedyUnguarded",
            ),
            run_blockdiff_ent_remask(
                profile,
                prompt_len=lp_nom,
                gen_len=gen_len,
                block_size=64,
                pair_fraction=pf,
                mode="ent_remask",
                seed=42,
                name="BlockDiff-EntRemask",
            ),
        ]
        regime_sweep[tag] = [asdict(r) for r in rows]

    # 3. Block-size sweep (L_p = 2048, pair_fraction = 0.25)
    block_sweep: list[dict] = []
    for b_blk in [4, 16, 32, 64, 128]:
        r = run_blockdiff_ent_remask(
            profile,
            prompt_len=lp_nom,
            gen_len=gen_len,
            block_size=b_blk,
            pair_fraction=0.25,
            seed=42,
            name=f"BlockDiff-B{b_blk}",
        )
        block_sweep.append(asdict(r))

    # 4. Graveyard Probes (G1 - G4)
    ar_2048 = run_causal_ar(profile, prompt_len=2048, gen_len=gen_len)
    eagle_2048 = run_eagle3_specdec(profile, prompt_len=2048, gen_len=gen_len, gamma=5, acceptance_alpha=0.78)
    l_star_vs_ar = profile.full_mdlm_crossover_length(k_unmask=4.0, ref_tok_per_s=ar_2048.throughput_tok_per_s)
    l_star_vs_eagle = profile.full_mdlm_crossover_length(k_unmask=4.0, ref_tok_per_s=eagle_2048.throughput_tok_per_s)

    # G1: Full-Bidirectional MDLM at L_p = 4096 (L = 4608 > L*)
    lp4096 = context_sweep["Lp_4096"]
    g1_ar = next(r for r in lp4096 if r["decoder_name"] == "Causal-AR-KVCache")
    g1_mdlm = next(r for r in lp4096 if r["decoder_name"] == "Full-Bidir-MDLM")
    g1_blk = next(r for r in lp4096 if r["decoder_name"] == "BlockDiff-EntRemask")

    # G2: Greedy unguarded parallel unmasking on high-entropy coupled tokens (pair_fraction = 0.40)
    reg_med = regime_sweep["general_med_ent"]
    g2_greedy = next(r for r in reg_med if r["decoder_name"] == "BlockDiff-GreedyUnguarded")
    g2_guarded = next(r for r in reg_med if r["decoder_name"] == "BlockDiff-EntRemask")

    # G3: Too-small block size B_blk = 4 vs EAGLE-3 and B_blk = 64
    g3_b4 = next(r for r in block_sweep if r["decoder_name"] == "BlockDiff-B4")
    g3_b64 = next(r for r in block_sweep if r["decoder_name"] == "BlockDiff-B64")

    # G4: Unbounded remasking without budget cap (tau_remask = 0.90 >= tau_unmask = 0.80)
    g4_unbounded = run_blockdiff_ent_remask(
        profile,
        prompt_len=lp_nom,
        gen_len=gen_len,
        block_size=64,
        pair_fraction=0.25,
        mode="unbounded_remask",
        tau_unmask=0.80,
        tau_remask=0.90,
        seed=42,
        name="Unbounded-Remask",
    )

    summary = {
        "hardware": {
            "model_params_b": profile.num_params_b,
            "weight_gb": profile.weight_bytes / 1e9,
            "kv_kb_per_tok": profile.kv_bytes_per_token / 1024.0,
            "compute_tflops_eff": profile.compute_tflops_eff,
            "hbm_bw_tbps_eff": profile.hbm_bw_tbps_eff,
            "ridge_point_tokens_at_2k": round(profile.ridge_point_tokens(2048), 2),
        },
        "context_sweep": context_sweep,
        "regime_sweep": regime_sweep,
        "block_size_sweep": block_sweep,
        "graveyard_probes": {
            "G1_full_mdlm_quadratic_wall": {
                "L_star_vs_AR": l_star_vs_ar,
                "L_star_vs_EAGLE3": l_star_vs_eagle,
                "at_L_4608_mdlm_tps": g1_mdlm["throughput_tok_per_s"],
                "at_L_4608_ar_tps": g1_ar["throughput_tok_per_s"],
                "at_L_4608_blockdiff_tps": g1_blk["throughput_tok_per_s"],
                "at_L_4608_mdlm_tflops": g1_mdlm["total_tflops"],
                "at_L_4608_blockdiff_tflops": g1_blk["total_tflops"],
                "mdlm_slowdown_vs_ar": g1_ar["throughput_tok_per_s"] / g1_mdlm["throughput_tok_per_s"],
                "mdlm_slowdown_vs_blockdiff": g1_blk["throughput_tok_per_s"] / g1_mdlm["throughput_tok_per_s"],
            },
            "G2_greedy_parallel_coherence_collapse": {
                "pair_fraction": 0.40,
                "greedy_violation_rate": g2_greedy["coherence_violation_rate"],
                "ent_remask_violation_rate": g2_guarded["coherence_violation_rate"],
                "ent_remask_tps": g2_guarded["throughput_tok_per_s"],
            },
            "G3_small_block_B4_ceiling": {
                "block_size": 4,
                "b4_effective_k": g3_b4["effective_k"],
                "b4_tps": g3_b4["throughput_tok_per_s"],
                "eagle3_tps": eagle_2048.throughput_tok_per_s,
                "b64_tps": g3_b64["throughput_tok_per_s"],
                "b4_slowdown_vs_eagle3": eagle_2048.throughput_tok_per_s / g3_b4["throughput_tok_per_s"],
            },
            "G4_unbounded_remask_thrashing": {
                "unbounded_steps": g4_unbounded.total_steps,
                "unbounded_terminated_cleanly": g4_unbounded.terminated_cleanly,
                "unbounded_tps": g4_unbounded.throughput_tok_per_s,
                "guarded_steps": g3_b64["total_steps"],
                "guarded_terminated_cleanly": g3_b64["terminated_cleanly"],
                "guarded_tps": g3_b64["throughput_tok_per_s"],
                "step_blowup_ratio": g4_unbounded.total_steps / float(g3_b64["total_steps"]),
            },
        },
    }

    if save_json:
        out_dir = Path(__file__).resolve().parent / "results"
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "benchmark_summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    return summary


if __name__ == "__main__":
    res = run_all_benchmarks(save_json=True)
    print(json.dumps(res, indent=2))
