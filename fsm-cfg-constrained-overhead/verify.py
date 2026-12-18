#!/usr/bin/env python3
"""Deterministic verification & benchmark harness for fsm-cfg-constrained-overhead.

Runs in <20s, compiles C++20 engine on-the-fly in a private temp dir (zero binaries
left in repo), verifies 0 bit mismatches against the pure-Python ground-truth RPDA
oracle, benchmarks all 4 research pillars, and falsifies all 4 [NOT PROMISING] dead ends.
"""

from __future__ import annotations

import json
import math
import time
from typing import Dict, List

from cpp_bridge import CppGrammarEngine, bench_ambiguous_state_explosion
from engine_ref import ReferencePDA
from grammars import (
    build_json_flat_grammar,
    build_json_nested_grammar,
    build_sample_outputs,
    build_sql_arith_grammar,
)
from speculative_sim import (
    evaluate_cpu_gpu_overlap,
    evaluate_speculative_grammar_decoding,
    measure_fast_forward,
)
from vocab import generate_bpe_vocab, encode_greedy


def _bench_structural_prefix(eng: CppGrammarEngine, vocab, target_bytes: bytes, repeats: int = 10):
    """Benchmark high-sparsity structural/enum prefix (before free-form STR bodies)."""
    # Prefix up to '"status": "active"' exercises structural keys, INT, and ENUM (>99% sparse)
    prefix_bytes = b'{"id": 1, "name": "a", "status": "active", "tags": [], "children": []}'
    tids = encode_greedy(vocab, prefix_bytes)
    u_naive, _, _, _ = eng.bench_trajectory("naive", tids, repeats=1)
    u_trie, _, tn_v, _ = eng.bench_trajectory("trie", tids, repeats=repeats)
    u_xg, _, _, _ = eng.bench_trajectory("xgrammar", tids, repeats=repeats)
    return u_naive, u_trie, u_xg, tn_v / len(tids)


def run_all(emit_json: bool = False) -> Dict:
    t_start = time.perf_counter()
    samples = build_sample_outputs()
    grammars = [
        build_json_flat_grammar(),
        build_json_nested_grammar(),
        build_sql_arith_grammar(),
    ]

    print("=" * 84)
    print("FSM / CFG CONSTRAINED DECODING OVERHEAD LAB — VERIFICATION & BENCHMARK")
    print("=" * 84)

    # -----------------------------------------------------------------------
    # 1. Exactness Parity (V = 32,768) against pure-Python RPDA oracle + full C++ parity
    # -----------------------------------------------------------------------
    vocab_32k = generate_bpe_vocab(32768, seed=42)
    total_py_checks = 0
    total_cpp_checks = 0
    total_bit_mismatches = 0
    total_bits_checked = 0

    engines_32k: Dict[str, CppGrammarEngine] = {}
    tids_32k: Dict[str, List[int]] = {}

    for g in grammars:
        tids = encode_greedy(vocab_32k, samples[g.name])
        tids_32k[g.name] = tids
        eng = CppGrammarEngine(g, vocab_32k)
        engines_32k[g.name] = eng
        ref = ReferencePDA(g)

        # Pure-Python ground-truth oracle parity on first 4 steps per grammar (exact bit-for-bit)
        ref_s = ref.initial_stacks()
        eng.reset()
        for step in range(min(4, len(tids))):
            m_ref = bytes(ref.compute_mask(ref_s, vocab_32k))
            m_naive = eng.mask_bytes("naive")
            m_xg = eng.mask_bytes("xgrammar")
            m_trie = eng.mask_bytes("trie")
            m_tc = eng.mask_bytes("trie_cached")
            for m in (m_naive, m_xg, m_trie, m_tc):
                if m != m_ref:
                    total_bit_mismatches += 1
            assert eng.forced_prefix() == ref.forced_prefix(ref_s)
            total_py_checks += 1
            total_bits_checked += vocab_32k.size * 4
            ref_s = ref.advance_bytes(ref_s, vocab_32k.tokens[tids[step]])
            assert eng.advance(tids[step])

        # Full-trajectory C++ cross-engine parity (every single token in trajectory)
        eng.reset()
        eng.clear_prefix_cache()
        for tid in tids:
            m_naive = eng.mask_bytes("naive")
            m_xg = eng.mask_bytes("xgrammar")
            m_trie = eng.mask_bytes("trie")
            m_tc = eng.mask_bytes("trie_cached")
            if not (m_naive == m_xg == m_trie == m_tc):
                total_bit_mismatches += 1
            total_cpp_checks += 1
            total_bits_checked += vocab_32k.size * 3
            assert eng.advance(tid)
        assert eng.is_complete(), f"{g.name} failed to reach accepting state"

    assert total_bit_mismatches == 0, f"Bit mismatches detected: {total_bit_mismatches}"
    print(
        f"[EXACTNESS PASS] 0 bit mismatches across {total_py_checks} Python-oracle steps "
        f"+ {total_cpp_checks} full-trajectory steps ({total_bits_checked:,} mask bits verified)"
    )

    # -----------------------------------------------------------------------
    # 2. Grammar Benchmark @ V = 32K & V = 128K (FSM vs PDA/CFG, XGrammar vs Trie)
    # -----------------------------------------------------------------------
    print("\n--- Pillar 1: FSM (json_flat) vs. Recursive CFG/PDA (json_nested, sql_arith) ---")
    pillar1: Dict[str, Dict] = {}

    vocab_128k = generate_bpe_vocab(131072, seed=42)
    for v_label, vocab in [("32K", vocab_32k), ("128K", vocab_128k)]:
        print(f"\n[Vocab V={vocab.size:,} (mean_len={vocab.mean_len:.2f}B)]")
        print(
            f"{'Grammar':<12} {'Compile':>8} {'Cache(KiB)':>16} {'Naive':>10} "
            f"{'XGrammar':>10} {'Trie':>10} {'Trie+Cache':>11} {'XG Spd':>8} {'Sparsity':>9}"
        )
        for g in grammars:
            tids = encode_greedy(vocab, samples[g.name])
            eng = engines_32k[g.name] if v_label == "32K" else CppGrammarEngine(g, vocab)
            st = eng.get_stats()

            xg_reps = 10 if v_label == "32K" else 6
            tr_reps = 3 if v_label == "32K" else 1
            u_naive, vb, _, _ = eng.bench_trajectory("naive", tids, repeats=1)
            u_xg, _, _, cd_e = eng.bench_trajectory("xgrammar", tids, repeats=xg_reps)
            u_trie, _, tn_v, _ = eng.bench_trajectory("trie", tids, repeats=tr_reps)
            eng.clear_prefix_cache()
            u_tc, _, _, _ = eng.bench_trajectory("trie_cached", tids, repeats=xg_reps)

            sparsity = 100.0 * (1.0 - vb / (len(tids) * vocab.size))
            xg_spd = u_naive / u_xg
            tc_spd = u_naive / u_tc
            comp_ratio = st.dense_bytes / max(1, st.adaptive_bytes)

            print(
                f"{g.name:<12} {st.compile_ms:6.2f}ms "
                f"{st.adaptive_bytes/1024:6.1f}/{st.dense_bytes/1024:6.1f} "
                f"{u_naive:8.1f}us {u_xg:8.2f}us {u_trie:8.1f}us {u_tc:9.2f}us "
                f"{xg_spd:7.1f}x {sparsity:8.2f}%"
            )

            pillar1[f"{g.name}_{v_label}"] = {
                "V": vocab.size,
                "tokens": len(tids),
                "compile_ms": round(st.compile_ms, 2),
                "adaptive_kib": round(st.adaptive_bytes / 1024.0, 2),
                "dense_kib": round(st.dense_bytes / 1024.0, 2),
                "cache_compression_x": round(comp_ratio, 2),
                "naive_us": round(u_naive, 2),
                "xgrammar_us": round(u_xg, 2),
                "trie_us": round(u_trie, 2),
                "trie_cached_us": round(u_tc, 2),
                "xgrammar_speedup": round(xg_spd, 2),
                "trie_cached_speedup": round(tc_spd, 2),
                "sparsity_pct": round(sparsity, 2),
                "avg_cd_evals": round(cd_e / len(tids), 1),
                "avg_trie_nodes": round(tn_v / len(tids), 1),
                "total_trie_nodes": st.trie_nodes,
            }
            if v_label == "128K" and g.name == "json_nested":
                eng_128k_nested = eng
                tids_128k_nested = tids
            elif v_label == "128K":
                eng.close()

    # -----------------------------------------------------------------------
    # 3. Pillar 2: Vocab Scaling 32K -> 128K -> 256K (json_nested: full vs structural-sparse)
    # -----------------------------------------------------------------------
    print("\n--- Pillar 2: Vocabulary Scaling 32K -> 128K -> 256K (json_nested) ---")
    vocab_256k = generate_bpe_vocab(262144, seed=42)
    g_nested = grammars[1]
    tids_256k = encode_greedy(vocab_256k, samples["json_nested"])
    eng_256k = CppGrammarEngine(g_nested, vocab_256k)
    st_256k = eng_256k.get_stats()
    u_naive_256, _, _, _ = eng_256k.bench_trajectory("naive", tids_256k, repeats=1)
    u_xg_256, _, _, _ = eng_256k.bench_trajectory("xgrammar", tids_256k, repeats=5)
    u_trie_256, _, tn_256, _ = eng_256k.bench_trajectory("trie", tids_256k, repeats=1)
    eng_256k.clear_prefix_cache()
    u_tc_256, _, _, _ = eng_256k.bench_trajectory("trie_cached", tids_256k, repeats=5)

    # Structural-sparse JSON object (short string, high structural/enum density)
    s32_n, s32_tr, s32_xg, s32_nodes = _bench_structural_prefix(engines_32k["json_nested"], vocab_32k, samples["json_nested"], repeats=5)
    s128_n, s128_tr, s128_xg, s128_nodes = _bench_structural_prefix(eng_128k_nested, vocab_128k, samples["json_nested"], repeats=3)
    s256_n, s256_tr, s256_xg, s256_nodes = _bench_structural_prefix(eng_256k, vocab_256k, samples["json_nested"], repeats=2)
    eng_256k.close()

    p32 = pillar1["json_nested_32K"]
    p128 = pillar1["json_nested_128K"]
    p256 = {
        "V": vocab_256k.size,
        "compile_ms": round(st_256k.compile_ms, 2),
        "adaptive_kib": round(st_256k.adaptive_bytes / 1024.0, 2),
        "dense_kib": round(st_256k.dense_bytes / 1024.0, 2),
        "naive_us": round(u_naive_256, 2),
        "xgrammar_us": round(u_xg_256, 2),
        "trie_us": round(u_trie_256, 2),
        "trie_cached_us": round(u_tc_256, 2),
        "xgrammar_speedup": round(u_naive_256 / u_xg_256, 2),
        "trie_cached_speedup": round(u_naive_256 / u_tc_256, 2),
        "avg_trie_nodes": round(tn_256 / len(tids_256k), 1),
        "total_trie_nodes": st_256k.trie_nodes,
    }
    beta_naive = math.log(p256["naive_us"] / p32["naive_us"]) / math.log(8.0)
    beta_xg = math.log(p256["xgrammar_us"] / p32["xgrammar_us"]) / math.log(8.0)
    beta_trie = math.log(p256["trie_us"] / p32["trie_us"]) / math.log(8.0)
    beta_tc = math.log(p256["trie_cached_us"] / p32["trie_cached_us"]) / math.log(8.0)

    print(
        f"  Full Trajectory 32K -> 128K -> 256K (8x V):\n"
        f"    Naive      : {p32['naive_us']:.1f} -> {p128['naive_us']:.1f} -> {p256['naive_us']:.1f} us/tok (beta={beta_naive:.2f})\n"
        f"    XGrammar   : {p32['xgrammar_us']:.2f} -> {p128['xgrammar_us']:.2f} -> {p256['xgrammar_us']:.2f} us/tok (beta={beta_xg:.2f}, {p256['xgrammar_speedup']:.1f}x @ 256K)\n"
        f"    Trie       : {p32['trie_us']:.1f} -> {p128['trie_us']:.1f} -> {p256['trie_us']:.1f} us/tok (beta={beta_trie:.2f})\n"
        f"    Trie+Cache : {p32['trie_cached_us']:.2f} -> {p128['trie_cached_us']:.2f} -> {p256['trie_cached_us']:.2f} us/tok (beta={beta_tc:.2f}, {p256['trie_cached_speedup']:.1f}x @ 256K)\n"
        f"  High-Sparsity Structural/Enum JSON 32K -> 128K -> 256K:\n"
        f"    Naive      : {s32_n:.1f} -> {s128_n:.1f} -> {s256_n:.1f} us/tok\n"
        f"    Trie       : {s32_tr:.1f} ({s32_n/s32_tr:.1f}x) -> {s128_tr:.1f} ({s128_n/s128_tr:.1f}x) -> {s256_tr:.1f} us/tok ({s256_n/s256_tr:.1f}x)\n"
        f"    XGrammar   : {s32_xg:.2f} ({s32_n/s32_xg:.1f}x) -> {s128_xg:.2f} ({s128_n/s128_xg:.1f}x) -> {s256_xg:.2f} us/tok ({s256_n/s256_xg:.1f}x)"
    )

    # -----------------------------------------------------------------------
    # 4. Pillar 3: Speculative K-Token Persistent-Stack Verify + Fast-Forward + CPU-GPU Overlap
    # -----------------------------------------------------------------------
    print("\n--- Pillar 3: Speculative Persistent-Stack Verify, Fast-Forward & CPU-GPU Overlap ---")
    spec_k_results = {}
    for k in (4, 8, 16):
        us_step, rb_exact = eng_128k_nested.bench_speculative_k(
            tids_128k_nested, k=k, accept_len=k // 2, mode="xgrammar", repeats=10
        )
        assert rb_exact, f"Speculative rollback parity failed for K={k}"
        spec_k_results[f"K={k}"] = round(us_step, 2)
        print(f"  Speculative K={k:2d} verify+rollback (V=128K, XGrammar): {us_step:6.2f} us/draft-step (rollback exact={rb_exact})")

    ff_results = {}
    for g in grammars:
        ff = measure_fast_forward(engines_32k[g.name], vocab_32k, samples[g.name])
        ff_results[g.name] = {
            "standard_tokens": ff.standard_tokens,
            "llm_decode_steps": ff.llm_decode_steps,
            "forced_spans": ff.forced_spans,
            "forced_bytes": ff.forced_bytes,
            "step_reduction_pct": round(ff.step_reduction_pct, 2),
        }
        print(
            f"  Fast-Forward {g.name:<12}: {ff.standard_tokens:3d} -> {ff.llm_decode_steps:3d} LLM steps "
            f"(-{ff.step_reduction_pct:.1f}%, {ff.forced_spans} forced spans, {ff.forced_bytes}/{ff.total_bytes}B)"
        )

    naive_128 = p128["naive_us"]
    xg_128 = p128["xgrammar_us"]
    overlap_cases = [
        ("H100-FP8-8B B=1 (Naive)", naive_128, 2500.0, 1, 1),
        ("H100-FP8-8B B=1 (XGrammar)", xg_128, 2500.0, 1, 1),
        ("H100-FP8-8B B=32 (Naive, 8T)", naive_128, 7500.0, 32, 8),
        ("H100-FP8-8B B=32 (XGrammar, 8T)", xg_128, 7500.0, 32, 8),
        ("H100-FP8-70B B=64 (XGrammar, 8T)", xg_128, 28000.0, 64, 8),
    ]
    overlap_out = []
    print("\n  CPU-GPU Overlap (V=128K json_nested):")
    for label, m_us, tpot, bsz, nth in overlap_cases:
        ov = evaluate_cpu_gpu_overlap(m_us, label, tpot, bsz, nth, vocab_size=131072)
        overlap_out.append(ov.__dict__)
        print(
            f"    {label:<34} | Async: {ov.async_overhead_pct:6.2f}% ovh "
            f"| Sync-Barrier: {ov.sync_overhead_pct:6.2f}% ovh | Stalls Async? {ov.stalls_gpu_async}"
        )

    assert overlap_out[0]["stalls_gpu_async"] is True, "Naive 128K must stall H100 8B B=1 TPOT!"
    assert overlap_out[1]["async_overhead_pct"] == 0.0, "XGrammar async must have 0% stall @ B=1!"
    assert overlap_out[1]["sync_overhead_pct"] > 7.0, "Sync barrier must add >7% overhead @ 2.5ms TPOT!"

    # -----------------------------------------------------------------------
    # 5. Pillar 4: Explicit [NOT PROMISING] Dead-End Falsification
    # -----------------------------------------------------------------------
    print("\n--- Pillar 4: Explicit [NOT PROMISING] Dead-End Falsification ---")
    exp_rows = bench_ambiguous_state_explosion(max_depth=18)
    d12 = exp_rows[11]
    d16 = exp_rows[15]
    d18 = exp_rows[17]
    print(
        f"  Dead End — Uncached Ambiguous CFG State Explosion:\n"
        f"    depth=12: {d12[1]:>7,} uncached states ({d12[2]:7.1f} us) vs {d12[3]} dedup ({d12[4]:.2f} us)\n"
        f"    depth=16: {d16[1]:>7,} uncached states ({d16[2]:7.1f} us) vs {d16[3]} dedup ({d16[4]:.2f} us)\n"
        f"    depth=18: {d18[1]:>7,} uncached states ({d18[2]:7.1f} us) vs {d18[3]} dedup ({d18[4]:.2f} us)"
    )
    assert d18[1] == 2**18 and d18[3] == 2

    spec_models = evaluate_speculative_grammar_decoding(
        gpu_target_tpot_ms=11.0,
        draft_cost_ratio=0.08,
        verify_overhead_ratio=0.12,
        draft_k=8,
        base_alpha=0.80,
        mask_us_per_tok=xg_128,
        fast_forward_step_reduction_pct=ff_results["json_nested"]["step_reduction_pct"],
    )
    print("\n  Speculative Drafting under >99% Grammar Sparsity (70B target 11ms, K=8):")
    for sr in spec_models:
        print(
            f"    {sr.mode:<56} | alpha={sr.effective_alpha:.2f} | E[tok]={sr.expected_tokens_per_step:.2f} | "
            f"TPOT={sr.effective_tpot_ms:5.2f}ms | {sr.speedup_vs_ar:.2f}x"
        )
    assert spec_models[1].speedup_vs_ar < 1.0
    assert spec_models[2].speedup_vs_ar < 1.0
    assert spec_models[3].speedup_vs_ar > 2.5
    assert spec_models[4].speedup_vs_ar > 3.5

    eng_128k_nested.close()
    for e in engines_32k.values():
        e.close()

    elapsed = time.perf_counter() - t_start
    print(f"\n[ALL VERIFICATION CHECKS PASSED in {elapsed:.2f}s]")
    assert elapsed < 20.0, f"verify.py exceeded 20s budget ({elapsed:.2f}s)"

    summary = {
        "elapsed_s": round(elapsed, 2),
        "exactness": {
            "bit_mismatches": total_bit_mismatches,
            "python_oracle_steps": total_py_checks,
            "full_cpp_steps": total_cpp_checks,
            "total_bits_verified": total_bits_checked,
        },
        "pillar1": pillar1,
        "pillar2_256k": p256,
        "pillar2_structural": {
            "32K": {"naive_us": round(s32_n, 2), "trie_us": round(s32_tr, 2), "xg_us": round(s32_xg, 2), "trie_speedup": round(s32_n / s32_tr, 2), "xg_speedup": round(s32_n / s32_xg, 2)},
            "128K": {"naive_us": round(s128_n, 2), "trie_us": round(s128_tr, 2), "xg_us": round(s128_xg, 2), "trie_speedup": round(s128_n / s128_tr, 2), "xg_speedup": round(s128_n / s128_xg, 2)},
            "256K": {"naive_us": round(s256_n, 2), "trie_us": round(s256_tr, 2), "xg_us": round(s256_xg, 2), "trie_speedup": round(s256_n / s256_tr, 2), "xg_speedup": round(s256_n / s256_xg, 2)},
        },
        "pillar2_exponents": {
            "naive": round(beta_naive, 3),
            "xgrammar": round(beta_xg, 3),
            "trie": round(beta_trie, 3),
            "trie_cached": round(beta_tc, 3),
        },
        "speculative_k_us": spec_k_results,
        "fast_forward": ff_results,
        "cpu_gpu_overlap": overlap_out,
        "ambiguous_explosion": {
            "d12_states": d12[1],
            "d12_us": round(d12[2], 2),
            "d16_states": d16[1],
            "d16_us": round(d16[2], 2),
            "d18_states": d18[1],
            "d18_us": round(d18[2], 2),
            "dedup_states": d18[3],
            "dedup_us": round(d18[4], 2),
        },
        "speculative_models": [s.__dict__ for s in spec_models],
    }
    if emit_json:
        print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run_all(emit_json=False)
