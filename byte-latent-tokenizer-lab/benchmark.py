"""End-to-end benchmark runner for byte-latent-tokenizer-lab.

Runs:
1. BPE vs. SuperBPE training & evaluation across 4 realistic domains
   (English prose, Python/C++ code, Math/LaTeX, Multilingual UTF-8).
2. Character/spelling, arithmetic digit-splitting, and code edit-boundary probes.
3. Vocabulary embedding & LM-head HBM/FLOP overhead across V in {32K, 128K, 256K, 512K}
   and 1B/3B/8B/70B scales.
4. Byte-level entropy model + Fixed-Stride (P=4,6,8), BLT Global-Threshold,
   BLT Monotonic-Relative, and BLT Guarded-Adaptive patchers across domains & stress streams.
5. Exact FLOPs/byte, KV-cache/byte, decode latency/byte Pareto & closed-form
   crossover P* across 1B/8B/70B scales.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict, List

from blt_patcher import (
    ByteEntropyModel,
    patch_fixed_stride,
    patch_global_threshold,
    patch_monotonic_relative,
)
from compute_pareto import (
    MODELS,
    blt_metrics,
    bpe_metrics,
    exact_blt_crossover_patch_size,
)
from corpora import get_domain_corpora, get_probe_suites, get_stress_streams
from tokenizers import ByteLevelBPE, evaluate_probes, vocab_overhead_analysis


def run_all_benchmarks(vocab_size_sim: int = 1024) -> Dict[str, Any]:
    t0 = time.perf_counter()
    domain_splits = get_domain_corpora()
    stress_streams = get_stress_streams()
    probes = get_probe_suites()

    # Concatenate all domain training splits for joint multi-domain training
    train_corpus = b"\n\n".join(tr for tr, _ in domain_splits.values())

    # 1. Train BPE (t=1.0) vs SuperBPE (t=0.75)
    bpe = ByteLevelBPE(name="BPE", superbpe_transition_frac=1.0)
    bpe.train(train_corpus, target_vocab_size=vocab_size_sim)

    superbpe = ByteLevelBPE(name="SuperBPE(t=0.75)", superbpe_transition_frac=0.75)
    superbpe.train(train_corpus, target_vocab_size=vocab_size_sim)

    domain_tok_results: Dict[str, Dict[str, Any]] = {}
    for domain, (_, eval_bytes) in domain_splits.items():
        b_stat = bpe.evaluate_domain(domain, eval_bytes)
        s_stat = superbpe.evaluate_domain(domain, eval_bytes)
        domain_tok_results[domain] = {
            "bpe": asdict(b_stat),
            "superbpe": asdict(s_stat),
            "superbpe_compression_gain_pct": 100.0
            * (s_stat.bytes_per_token / b_stat.bytes_per_token - 1.0),
            "superbpe_token_reduction_pct": 100.0
            * (1.0 - s_stat.num_tokens / b_stat.num_tokens),
        }

    # 2. Accuracy probes (character/spelling, arithmetic digit-splitting, code edit boundaries)
    probe_results = {
        "bpe": evaluate_probes(bpe, probes),
        "superbpe": evaluate_probes(superbpe, probes),
        "byte_level_blt": {
            "char_visibility_acc": 1.0,
            "digit_exact_alignment_acc": 1.0,
            "digit_op_contamination_rate": 0.0,
            "code_edit_prefix_preserved_rate": 1.0,
        },
    }

    # 3. Vocab embedding & LM-head overhead across 1B/3B/8B/70B and V in {32K, 128K, 256K, 512K}
    vocab_overhead = vocab_overhead_analysis((32768, 128256, 256000, 512000))

    # 4. Train lightweight byte-level entropy model and run BLT patching across domains & stress streams
    ent_model = ByteEntropyModel(max_order=4, alpha_unigram=0.25)
    ent_model.train(train_corpus)

    patching_domains: Dict[str, Dict[str, Any]] = {}
    for domain, (_, eval_bytes) in domain_splits.items():
        ent, _ = ent_model.compute_entropies(eval_bytes)
        _, fx4 = patch_fixed_stride(eval_bytes, ent, 4, domain)
        _, fx6 = patch_fixed_stride(eval_bytes, ent, 6, domain)
        _, fx8 = patch_fixed_stride(eval_bytes, ent, 8, domain)
        _, glb = patch_global_threshold(eval_bytes, ent, theta_g=1.80, domain=domain, max_patch=32)
        _, mon = patch_monotonic_relative(eval_bytes, ent, theta_r=0.80, domain=domain, max_patch=16, min_patch=1)
        _, grd = patch_monotonic_relative(eval_bytes, ent, theta_r=0.80, domain=domain, max_patch=16, min_patch=3)
        patching_domains[domain] = {
            "fixed_p4": asdict(fx4),
            "fixed_p6": asdict(fx6),
            "fixed_p8": asdict(fx8),
            "blt_global": asdict(glb),
            "blt_monotonic": asdict(mon),
            "blt_guarded": asdict(grd),
        }

    stress_results: Dict[str, Dict[str, Any]] = {}
    for sname, sbytes in stress_streams.items():
        ent, _ = ent_model.compute_entropies(sbytes)
        b_stat = bpe.evaluate_domain(sname, sbytes)
        s_stat = superbpe.evaluate_domain(sname, sbytes)
        _, fx6 = patch_fixed_stride(sbytes, ent, 6, sname)
        _, glb = patch_global_threshold(sbytes, ent, theta_g=1.80, domain=sname, max_patch=32)
        _, mon = patch_monotonic_relative(sbytes, ent, theta_r=0.80, domain=sname, max_patch=16, min_patch=1)
        _, grd = patch_monotonic_relative(sbytes, ent, theta_r=0.80, domain=sname, max_patch=16, min_patch=3)
        stress_results[sname] = {
            "bpe": asdict(b_stat),
            "superbpe": asdict(s_stat),
            "fixed_p6": asdict(fx6),
            "blt_global": asdict(glb),
            "blt_monotonic": asdict(mon),
            "blt_guarded": asdict(grd),
        }

    # 5. Exact FLOPs, KV-cache & H100-SXM5 Decode Latency Pareto across 1B/8B/70B
    # Calibrated production compression ratios (bytes/token) for Llama-3-128K BPE, SuperBPE-128K,
    # and BLT dynamic patching on standard English/code vs high-entropy OOD streams.
    pareto_rows: List[Dict[str, Any]] = []
    crossovers: Dict[str, Dict[str, float]] = {}

    for mname, cfg in MODELS.items():
        crossovers[mname] = {
            "vs_bpe128k_c4_2": exact_blt_crossover_patch_size(cfg, 4.2, 128256, context_bytes=16384),
            "vs_bpe256k_c4_5": exact_blt_crossover_patch_size(cfg, 4.5, 256000, context_bytes=16384),
            "vs_superbpe128k_c5_3": exact_blt_crossover_patch_size(cfg, 5.3, 128256, context_bytes=16384),
            "vs_bpe32k_c3_8": exact_blt_crossover_patch_size(cfg, 3.8, 32768, context_bytes=16384),
        }
        # Compare representative operating points at 16KB context, batch=1 (latency-critical) & batch=64 (compute-bound)
        configs = [
            ("BPE-32K (c=3.8)", "bpe", 3.8, 32768),
            ("BPE-128K (c=4.2)", "bpe", 4.2, 128256),
            ("BPE-256K (c=4.5)", "bpe", 4.5, 256000),
            ("BPE-512K (c=4.7)", "bpe", 4.7, 512000),
            ("SuperBPE-128K (c=5.3)", "bpe", 5.3, 128256),
            ("BLT-Prose (P=6.0)", "blt", 6.0, 256),
            ("BLT-Code/LowEnt (P=8.0)", "blt", 8.0, 256),
            ("BLT-Global-Base64Collapse (P=1.05)", "blt", 1.05, 256),
            ("BLT-Guarded-Base64 (P=3.0)", "blt", 3.0, 256),
        ]
        for label, kind, comp, v in configs:
            if kind == "bpe":
                m_b1 = bpe_metrics(cfg, comp, v, context_bytes=16384, batch_size=1)
                m_b64 = bpe_metrics(cfg, comp, v, context_bytes=16384, batch_size=64)
            else:
                m_b1 = blt_metrics(cfg, comp, context_bytes=16384, batch_size=1)
                m_b64 = blt_metrics(cfg, comp, context_bytes=16384, batch_size=64)
            pareto_rows.append({
                "model": mname,
                "scheme": label,
                "compression_or_patch": comp,
                "gflops_per_byte": m_b1["gflops_per_byte"],
                "kv_bytes_per_input_byte": m_b1["kv_bytes_per_input_byte"],
                "total_weight_gb": m_b1["total_weight_gb"],
                "decode_us_per_byte_b1": m_b1["decode_latency_us_per_byte"],
                "decode_us_per_byte_b64": m_b64["decode_latency_us_per_byte"],
            })

    elapsed = time.perf_counter() - t0
    return {
        "runtime_sec": elapsed,
        "vocab_size_sim": vocab_size_sim,
        "domain_tokenization": domain_tok_results,
        "probes": probe_results,
        "vocab_overhead": vocab_overhead,
        "patching_domains": patching_domains,
        "stress_streams": stress_results,
        "blt_crossover_patch_size": crossovers,
        "pareto": pareto_rows,
    }


def _print_summary(res: Dict[str, Any]) -> None:
    print(f"=== Byte-Latent Tokenizer Lab Benchmark ({res['runtime_sec']:.2f}s) ===\n")

    print("1. Multi-Domain BPE vs. SuperBPE (V_sim=1024, lossless round-trip):")
    for dom, d in res["domain_tokenization"].items():
        b, s = d["bpe"], d["superbpe"]
        print(
            f"  {dom:18s} | BPE: {b['bytes_per_token']:.2f} B/tok (fert {b['fertility_tokens_per_word']:.2f}) "
            f"| SuperBPE: {s['bytes_per_token']:.2f} B/tok (fert {s['fertility_tokens_per_word']:.2f}, "
            f"cross-ws {100*s['cross_whitespace_frac']:.1f}%, gain {d['superbpe_compression_gain_pct']:+.1f}%)"
        )

    print("\n2. Structural Accuracy Probes:")
    for k, v in res["probes"].items():
        print(
            f"  {k:15s} | char_vis={v['char_visibility_acc']:.2f} "
            f"| digit_exact={v['digit_exact_alignment_acc']:.2f} "
            f"| digit_op_contam={v['digit_op_contamination_rate']:.2f} "
            f"| code_edit_preserved={v['code_edit_prefix_preserved_rate']:.2f}"
        )

    print("\n3. BLT Dynamic vs. Fixed-Stride Patching (Multi-Domain Eval):")
    for dom, p in res["patching_domains"].items():
        print(
            f"  {dom:18s} | Fixed6: P={p['fixed_p6']['mean_patch_bytes']:.2f} (UTF8-brk={100*p['fixed_p6']['utf8_broken_patch_rate']:.1f}%, ws_waste={p['fixed_p6']['whitespace_waste_patches']}) "
            f"| Global: P={p['blt_global']['mean_patch_bytes']:.2f} "
            f"| Monotonic: P={p['blt_monotonic']['mean_patch_bytes']:.2f} "
            f"| Guarded: P={p['blt_guarded']['mean_patch_bytes']:.2f}"
        )

    print("\n4. Stress Streams (High-Entropy vs. Low-Entropy Boilerplate):")
    for sname, p in res["stress_streams"].items():
        print(
            f"  {sname:18s} | H={p['blt_global']['mean_entropy_bits']:.2f}b "
            f"| BPE={p['bpe']['bytes_per_token']:.2f} "
            f"| Global={p['blt_global']['mean_patch_bytes']:.2f} "
            f"| Monotonic={p['blt_monotonic']['mean_patch_bytes']:.2f} "
            f"| Guarded={p['blt_guarded']['mean_patch_bytes']:.2f}"
        )

    print("\n5. Exact BLT Crossover Patch Size P* (FLOPs/byte break-even):")
    for mname, c in res["blt_crossover_patch_size"].items():
        print(
            f"  {mname:4s} | vs BPE-32K(3.8): P*={c['vs_bpe32k_c3_8']:.2f} "
            f"| vs BPE-128K(4.2): P*={c['vs_bpe128k_c4_2']:.2f} "
            f"| vs BPE-256K(4.5): P*={c['vs_bpe256k_c4_5']:.2f} "
            f"| vs SuperBPE-128K(5.3): P*={c['vs_superbpe128k_c5_3']:.2f}"
        )


if __name__ == "__main__":
    results = run_all_benchmarks()
    _print_summary(results)
    out_path = Path(__file__).parent / "results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved full results to {out_path.name}")
