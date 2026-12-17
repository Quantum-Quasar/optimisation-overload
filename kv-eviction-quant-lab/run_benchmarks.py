"""
Master Benchmark Runner for Problem 7: KV-Cache Compression Stress Lab.

Runs Pathways A, B, C, and D across 8K, 16K, and 32K contexts,
plus targeted adversarial boundary stress tests:
  - Tight-margin 64-symbol passkey stress test (2-bit vs. 3-bit quantization boundary)
  - Rare 1-token needle Frobenius washout test for xKV (cross-layer SVD)
Prints structured comparison tables and saves JSON results to results/benchmark_results.json.
"""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path
import numpy as np

from kv_lab.harness import (
    KVConfig,
    cosine_sim,
    exact_attention,
    generate_multilayer_kv,
    generate_stress_context,
    rel_l2_error,
)
from kv_lab.eviction import evaluate_eviction_suite
from kv_lab.quantization import evaluate_quantization_suite, quantize_kv_scheme
from kv_lab.cross_layer_hybrid import (
    HybridKIVIQuestCache,
    _fast_truncated_svd,
    evaluate_hybrid_suite,
    evaluate_xkv,
)


def run_tight_passkey_stress(seq_len: int = 8192, n_digits: int = 12, vocab_size: int = 64, seed: int = 77) -> dict:
    """
    Adversarial stress test for Pathway C & D2:
    12-symbol exact passkey from a 64-symbol dense non-orthogonal codebook
    (moderate SNR) to locate the exact bit-width cliff between 2-bit and 3-bit KV quantization.
    """
    rng = np.random.default_rng(seed)
    ctx = generate_stress_context(KVConfig(seq_len=seq_len, needle_len=n_digits, seed=seed))
    K = ctx.K.copy()
    V = ctx.V.copy()
    d = ctx.config.head_dim

    clean_mask = np.ones(d, dtype=bool)
    clean_mask[ctx.outlier_channels] = False
    clean_idx = np.where(clean_mask)[0]

    # Dense 64-symbol codebook in clean subspace (unit vectors)
    codebook = np.zeros((vocab_size, d), dtype=np.float32)
    raw = rng.normal(0.0, 1.0, size=(vocab_size, len(clean_idx))).astype(np.float32)
    raw /= np.linalg.norm(raw, axis=-1, keepdims=True) + 1e-12
    codebook[:, clean_idx] = raw

    # Plant 12 needle tokens with moderate signal margin + realistic token-level V variance
    true_syms = rng.integers(0, vocab_size, size=n_digits)
    needle_pos = ctx.needle_indices
    pos_keys = np.zeros((n_digits, d), dtype=np.float32)
    pk_raw = rng.normal(0.0, 1.0, size=(n_digits, len(clean_idx))).astype(np.float32)
    pk_raw /= np.linalg.norm(pk_raw, axis=-1, keepdims=True) + 1e-12
    pos_keys[:, clean_idx] = pk_raw

    queries = []
    for i, pos in enumerate(needle_pos):
        K[pos] = K[pos] * 0.5 + 8.0 * pos_keys[i]
        # Moderate value norm (2.2) + noise so 2-bit quantization noise actually competes with symbol margin
        V[pos] = 2.2 * codebook[true_syms[i]] + rng.normal(0.0, 0.35, size=d).astype(np.float32)
        q = 9.5 * pos_keys[i] + rng.normal(0.0, 0.15, size=d).astype(np.float32)
        q[ctx.outlier_channels] = rng.normal(0.0, 0.15, size=len(ctx.outlier_channels)).astype(np.float32)
        queries.append(q)
    queries = np.stack(queries, axis=0)

    def _eval_kv(K_h: np.ndarray, V_h: np.ndarray) -> tuple[float, bool]:
        ok = 0
        for i in range(n_digits):
            out, _, _ = exact_attention(queries[i], K_h, V_h)
            pred = int(np.argmax(codebook @ out))
            if pred == int(true_syms[i]):
                ok += 1
        return ok / n_digits, (ok == n_digits)

    out_map = {}
    fp16_acc, fp16_em = _eval_kv(K, V)
    out_map["FP16 Exact"] = {"sym_acc": fp16_acc, "exact_match": fp16_em}

    for label, scheme, bits in [
        ("Uniform-INT2 (per-token)", "uniform_per_token", 2),
        ("Uniform-INT4 (per-token)", "uniform_per_token", 4),
        ("KIVI-2bit (no sink/res)", "kivi_no_protect", 2),
        ("KIVI-2bit (full)", "kivi_full", 2),
        ("KVQuant-2bit (1% sparse)", "kvquant_sparse", 2),
        ("KIVI-3bit (full)", "kivi_full", 3),
    ]:
        K_h, V_h, _ = quantize_kv_scheme(
            K, V, scheme=scheme, bits=bits, group_size=64, n_sink=ctx.config.n_sink, residual_len=128
        )
        acc, em = _eval_kv(K_h, V_h)
        out_map[label] = {"sym_acc": acc, "exact_match": em}

    for bits in (2, 3):
        hyb = HybridKIVIQuestCache(K, V, bits=bits, page_size=32, v_group_size=64, n_sink=ctx.config.n_sink, residual_len=128)
        ok = 0
        for i in range(n_digits):
            out, _, _ = hyb.attend(queries[i], budget=1024)
            if int(np.argmax(codebook @ out)) == int(true_syms[i]):
                ok += 1
        out_map[f"Hybrid KIVI-{bits}b+Quest(P=32)"] = {"sym_acc": ok / n_digits, "exact_match": (ok == n_digits)}

    return out_map


def run_xkv_rare_needle_washout(seq_len: int = 8192, head_dim: int = 128, num_layers: int = 8, seed: int = 202) -> list[dict]:
    """
    Adversarial stress test for Pathway D1 (xKV):
    Single-token buried needle (needle_len=1, moderate norm 5.5) with layer-specific key direction
    under high cross-layer background alignment (rho=0.92).
    Tests whether global Frobenius-optimal truncated SVD washes out rare low-energy needles.
    """
    rng = np.random.default_rng(seed)
    ml = generate_multilayer_kv(
        seq_len=seq_len, head_dim=head_dim, num_layers=num_layers,
        cross_layer_alignment=0.92, shared_rank=24, needle_len=1, seed=seed
    )
    # Replace the planted needle with a realistic moderate-norm (6.0) single-token spike
    K_layers = ml["K"].copy()
    V_layers = ml["V"].copy()
    pos = int(ml["needle_indices"][0])
    q_niah = np.zeros((num_layers, head_dim), dtype=np.float32)
    for l in range(num_layers):
        u = rng.normal(0.0, 1.0, size=head_dim).astype(np.float32)
        u /= np.linalg.norm(u) + 1e-12
        v = rng.normal(0.0, 1.0, size=head_dim).astype(np.float32)
        v = 4.0 * v / (np.linalg.norm(v) + 1e-12)
        K_layers[l, pos] = 6.5 * u
        V_layers[l, pos] = v
        q_niah[l] = 10.0 * u

    M_K = np.transpose(K_layers, (1, 0, 2)).reshape(seq_len, num_layers * head_dim)
    M_V = np.transpose(V_layers, (1, 0, 2)).reshape(seq_len, num_layers * head_dim)
    exact_outs = [exact_attention(q_niah[l], K_layers[l], V_layers[l]) for l in range(num_layers)]

    rows = []
    for r in (512, 256, 128, 64):
        A_K, B_K = _fast_truncated_svd(M_K, r)
        A_V, B_V = _fast_truncated_svd(M_V, r)
        l2s, coss, mass_ratios = [], [], []
        for l in range(num_layers):
            B_Kl = B_K[:, l * head_dim : (l + 1) * head_dim]
            B_Vl = B_V[:, l * head_dim : (l + 1) * head_dim]
            logits = (A_K @ (B_Kl @ q_niah[l])) / np.sqrt(head_dim)
            w = np.exp(logits - np.max(logits))
            w /= np.sum(w)
            out = (w @ A_V) @ B_Vl
            l2s.append(rel_l2_error(out, exact_outs[l][0]))
            coss.append(cosine_sim(out, exact_outs[l][0]))
            mass_ratios.append(float(w[pos] / (exact_outs[l][1][pos] + 1e-12)))
        rows.append({
            "rank": r,
            "niah_rel_l2": round(float(np.mean(l2s)), 4),
            "niah_cosine": round(float(np.mean(coss)), 4),
            "needle_mass_ratio": round(float(np.mean(mass_ratios)), 4),
        })
    return rows


def main() -> None:
    out_dir = Path(__file__).parent / "results"
    out_dir.mkdir(parents=True, exist_ok=True)

    all_results = {}

    # ------------------------------------------------------------------
    # Pathway A: Validate Stress Harness Statistics (8K, 16K, 32K)
    # ------------------------------------------------------------------
    print("=" * 80)
    print("PATHWAY A: ADVERSARIAL LONG-CONTEXT KV STRESS HARNESS DIAGNOSTICS")
    print("=" * 80)
    harness_diag = {}
    contexts = {}
    for N in (8192, 16384, 32768):
        ctx = generate_stress_context(KVConfig(seq_len=N, seed=42))
        contexts[N] = ctx

        clean_mask = np.ones(ctx.config.head_dim, dtype=bool)
        clean_mask[ctx.outlier_channels] = False
        outlier_rms = float(np.sqrt(np.mean(ctx.K[:, ctx.outlier_channels] ** 2)))
        clean_rms = float(np.sqrt(np.mean(ctx.K[:, clean_mask] ** 2)))
        v_norms = np.linalg.norm(ctx.V, axis=-1)
        v_norm_p99_p10 = float(np.percentile(v_norms, 99) / (np.percentile(v_norms, 10) + 1e-8))

        _, w_loc, _ = exact_attention(ctx.q_local, ctx.K, ctx.V)
        _, w_niah, _ = exact_attention(ctx.q_niah, ctx.K, ctx.V)
        _, w_shift, _ = exact_attention(ctx.q_topic_shift, ctx.K, ctx.V)

        sink_mass_loc = float(np.sum(w_loc[ctx.sink_indices]))
        needle_mass_niah = float(np.sum(w_niah[ctx.needle_indices]))
        topic_b_mass_shift = float(np.sum(w_shift[ctx.topic_b_indices]))
        t1_logits = (ctx.turn1_queries @ ctx.K.T) / np.sqrt(ctx.config.head_dim)
        t1_w = np.exp(t1_logits - np.max(t1_logits, axis=-1, keepdims=True))
        t1_w /= np.sum(t1_w, axis=-1, keepdims=True)
        needle_turn1_mass = float(np.mean(np.sum(t1_w[:, ctx.needle_indices], axis=-1)))

        diag = {
            "seq_len": N,
            "key_outlier_to_clean_rms": round(outlier_rms / clean_rms, 2),
            "value_token_norm_p99_to_p10": round(v_norm_p99_p10, 2),
            "sink_mass_local_query": round(sink_mass_loc, 4),
            "needle_mass_niah_query": round(needle_mass_niah, 4),
            "needle_mass_turn1_prior": round(needle_turn1_mass, 6),
            "topic_b_mass_shift_query": round(topic_b_mass_shift, 4),
        }
        harness_diag[str(N)] = diag
        print(
            f"N={N:5d} | K outlier/clean RMS={diag['key_outlier_to_clean_rms']:5.2f}x | "
            f"V p99/p10={diag['value_token_norm_p99_to_p10']:5.2f}x | "
            f"Sink mass={diag['sink_mass_local_query']:.3f} | "
            f"Needle(NIAH)={diag['needle_mass_niah_query']:.3f} (Turn1={diag['needle_mass_turn1_prior']:.5f}) | "
            f"TopicB(Shift)={diag['topic_b_mass_shift_query']:.3f}"
        )
    all_results["pathway_a_diagnostics"] = harness_diag

    # ------------------------------------------------------------------
    # Pathway B: Eviction (StreamingLLM, H2O, SnapKV) vs. Quest
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PATHWAY B: PERMANENT EVICTION vs. QUEST PAGE SELECTION (N=8192 & 32768, Budget=1024)")
    print("=" * 80)
    pathway_b = {}
    for N in (8192, 32768):
        res_b = evaluate_eviction_suite(contexts[N], budget=1024, quest_page_sizes=(16, 32, 64, 128))
        pathway_b[str(N)] = {k: asdict(v) for k, v in res_b.items()}

        print(f"\n--- Context N={N}, Token Budget=1024 ---")
        print(
            f"{'Method':<16} | {'Regime':<11} | {'Recall':>6} | {'MassCap':>7} | "
            f"{'RelL2':>7} | {'CosSim':>6} | {'CapSav%':>8} | {'BWSav%':>7}"
        )
        print("-" * 88)
        for key, r in res_b.items():
            if r.method in ("StreamingLLM", "H2O", "SnapKV", "Quest(P=16)", "Quest(P=32)", "Quest(P=128)"):
                print(
                    f"{r.method:<16} | {r.regime:<11} | {r.target_token_recall:6.2f} | "
                    f"{r.target_mass_captured:7.3f} | {r.rel_l2_error:7.4f} | "
                    f"{r.cosine_sim:6.4f} | {r.hbm_capacity_saved_pct:7.2f}% | {r.hbm_bandwidth_saved_pct:6.2f}%"
                )
    all_results["pathway_b_eviction_vs_quest"] = pathway_b

    # ------------------------------------------------------------------
    # Pathway C: Asymmetric 2-Bit KV Quantization (KIVI vs Uniform)
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PATHWAY C: ASYMMETRIC 2-BIT QUANTIZATION (KIVI vs. UNIFORM INT2/INT4)")
    print("=" * 80)
    pathway_c = {}
    for N in (8192, 32768):
        res_c = evaluate_quantization_suite(contexts[N], group_size=64, residual_len=128)
        pathway_c[str(N)] = {k: asdict(v) for k, v in res_c.items()}

        print(f"\n--- Context N={N}, GroupSize=64, Residual=128 ---")
        print(
            f"{'Method':<26} | {'Comp':>5} | {'CapSav%':>7} | {'LocRMSE':>7} | "
            f"{'NIAH_L2':>7} | {'NIAH_Cos':>8} | {'Passkey':>7} | {'Exact'}"
        )
        print("-" * 92)
        for label, r in res_c.items():
            print(
                f"{r.method:<26} | {r.compression_ratio:4.2f}x | {r.hbm_capacity_saved_pct:6.2f}% | "
                f"{r.local_logit_rmse:7.4f} | {r.niah_rel_l2:7.4f} | {r.niah_cosine:8.4f} | "
                f"{r.passkey_digit_acc*100:6.1f}% | {r.passkey_exact_match}"
            )
    all_results["pathway_c_quantization"] = pathway_c

    # Tight-margin 64-symbol passkey stress test
    print("\n--- Adversarial Stress: 12-Symbol Dense-Vocab (64-Symbol) Exact Passkey (N=8192) ---")
    tight_pk = run_tight_passkey_stress(seq_len=8192)
    all_results["pathway_c_tight_passkey_stress"] = tight_pk
    for label, stats in tight_pk.items():
        print(f"{label:<28} | Symbol Acc={stats['sym_acc']*100:5.1f}% | Exact Match={stats['exact_match']}")

    # ------------------------------------------------------------------
    # Pathway D1: Cross-Layer Online SVD (xKV)
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PATHWAY D1: CROSS-LAYER ONLINE SVD (xKV) — ALIGNMENT & NIAH STRESS (L=8, N=8192)")
    print("=" * 80)
    pathway_d_xkv = {}
    for align in (0.92, 0.35):
        ml_data = generate_multilayer_kv(
            seq_len=8192, head_dim=128, num_layers=8, cross_layer_alignment=align, shared_rank=24, seed=101
        )
        xkv_res = evaluate_xkv(ml_data, alignment=align, ranks=(512, 256, 128, 64))
        pathway_d_xkv[f"align_{align:.2f}"] = [asdict(r) for r in xkv_res]

        print(f"\n--- Cross-Layer Alignment rho={align:.2f} (L=8, d=128, N=8192) ---")
        print(
            f"{'Rank':>4} | {'Comp':>5} | {'CapSav%':>7} | {'UnfusBW%':>8} | {'SVD_ms':>7} | "
            f"{'Loc_L2':>7} | {'NIAH_L2':>7} | {'NIAH_Cos':>8} | {'NdlMass':>7}"
        )
        print("-" * 86)
        for r in xkv_res:
            print(
                f"{r.rank:4d} | {r.compression_ratio:4.2f}x | {r.hbm_capacity_saved_pct:6.2f}% | "
                f"{r.unfused_per_layer_bw_saved_pct:7.2f}% | {r.svd_time_ms:7.1f} | "
                f"{r.local_rel_l2:7.4f} | {r.niah_rel_l2:7.4f} | {r.niah_cosine:8.4f} | "
                f"{r.niah_needle_mass_ratio:7.3f}"
            )
    all_results["pathway_d_xkv"] = pathway_d_xkv

    print("\n--- Adversarial Stress: xKV Rare 1-Token Needle Washout (rho=0.92, L=8, N=8192) ---")
    washout = run_xkv_rare_needle_washout(seq_len=8192)
    all_results["pathway_d_xkv_rare_needle_washout"] = washout
    for row in washout:
        print(
            f"Rank={row['rank']:3d} | NIAH_L2={row['niah_rel_l2']:.4f} | "
            f"NIAH_Cos={row['niah_cosine']:.4f} | NeedleMassRatio={row['needle_mass_ratio']:.4f}"
        )

    # ------------------------------------------------------------------
    # Pathway D2: Hybrid KIVI + Quest (Zero-Extra-Metadata Envelope Fusion)
    # ------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("PATHWAY D2: HYBRID KIVI + QUEST (ZERO-EXTRA-METADATA FUSION, P=32, Budget=1024)")
    print("=" * 80)
    pathway_d_hybrid = {}
    for N in (8192, 32768):
        hyb_res = evaluate_hybrid_suite(contexts[N], budget=1024, page_size=32, bits_list=(2, 3))
        pathway_d_hybrid[str(N)] = [asdict(r) for r in hyb_res]

        print(f"\n--- Context N={N}, PageSize=32, Budget=1024 ---")
        print(
            f"{'Method':<27} | {'Regime':<11} | {'Comp':>5} | {'CapSav%':>7} | "
            f"{'BWSav%':>7} | {'Recall':>6} | {'RelL2':>7} | {'CosSim':>6} | {'PK_Acc':>6}"
        )
        print("-" * 102)
        for r in hyb_res:
            print(
                f"{r.method:<27} | {r.regime:<11} | {r.compression_ratio:4.2f}x | "
                f"{r.hbm_capacity_saved_pct:6.2f}% | {r.hbm_bandwidth_saved_pct:6.2f}% | "
                f"{r.target_token_recall:6.2f} | {r.rel_l2_error:7.4f} | {r.cosine_sim:6.4f} | "
                f"{r.passkey_digit_acc*100:5.1f}%"
            )
    all_results["pathway_d_hybrid_kivi_quest"] = pathway_d_hybrid

    out_path = out_dir / "benchmark_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved full benchmark results to {out_path}")


if __name__ == "__main__":
    main()
