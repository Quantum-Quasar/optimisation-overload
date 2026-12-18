"""Deterministic verification suite for byte-latent-tokenizer-lab.

Verifies:
1. 100% lossless byte round-trip for BPE, SuperBPE, FixedStride, BLT-Global,
   BLT-Monotonic, and BLT-Guarded across all 4 domains and 5 stress streams.
2. ByteEntropyModel exact probability normalization (sum=1, p>=0) and Shannon
   entropy bounds (0 <= H <= 8 bits).
3. Exact closed-form BLT vs. BPE crossover P* matches direct FLOPs/byte
   evaluation to < 1e-9 relative error across 1B/8B/70B and all vocab sizes.
4. All [PROMISING] gains and [NOT PROMISING] failure thresholds hold deterministically.
"""

from __future__ import annotations

import math
import time

import numpy as np

from benchmark import run_all_benchmarks
from blt_patcher import ByteEntropyModel
from compute_pareto import (
    MODELS,
    blt_metrics,
    bpe_metrics,
    exact_blt_crossover_patch_size,
)
from corpora import get_domain_corpora


def verify_all() -> None:
    t0 = time.perf_counter()

    # 1. Entropy model mathematical exactness
    splits = get_domain_corpora()
    train_corpus = b"\n\n".join(tr for tr, _ in splits.values())
    em = ByteEntropyModel(max_order=4)
    em.train(train_corpus)

    max_prob_sum_err = 0.0
    for domain, (_, eval_bytes) in splits.items():
        sample = eval_bytes[:256]
        for t in range(len(sample)):
            p = em.next_byte_probs(sample[max(0, t - 4) : t])
            assert p.shape == (256,)
            assert np.all(p >= 0.0), f"Negative probability in {domain}"
            max_prob_sum_err = max(max_prob_sum_err, abs(float(p.sum()) - 1.0))
        ent, surp = em.compute_entropies(sample)
        assert np.all((ent >= -1e-12) & (ent <= 8.0 + 1e-12)), "Entropy out of [0, 8]"
        assert np.all(surp >= -1e-12), "Negative surprisal"
    assert max_prob_sum_err < 1e-12, f"Prob sum error too high: {max_prob_sum_err}"

    # 2. Closed-form BLT crossover P* exactness check
    max_crossover_rel_err = 0.0
    for mname, cfg in MODELS.items():
        for comp, vocab in [(3.8, 32768), (4.2, 128256), (4.5, 256000), (5.3, 128256)]:
            p_star = exact_blt_crossover_patch_size(cfg, comp, vocab, context_bytes=16384)
            assert math.isfinite(p_star) and p_star > 0.0
            f_bpe = bpe_metrics(cfg, comp, vocab, context_bytes=16384)["flops_per_byte"]
            f_blt = blt_metrics(cfg, p_star, context_bytes=16384)["flops_per_byte"]
            rel_err = abs(f_blt - f_bpe) / f_bpe
            max_crossover_rel_err = max(max_crossover_rel_err, rel_err)
    assert max_crossover_rel_err < 1e-9, f"Crossover relative error too high: {max_crossover_rel_err}"

    # 3. Run full end-to-end benchmark and verify all contracts
    res = run_all_benchmarks(vocab_size_sim=1024)

    # Lossless round-trip across all domains
    for dom, d in res["domain_tokenization"].items():
        assert d["bpe"]["lossless_roundtrip"], f"BPE roundtrip failed on {dom}"
        assert d["superbpe"]["lossless_roundtrip"], f"SuperBPE roundtrip failed on {dom}"
    for dom, p in res["patching_domains"].items():
        for k, stat in p.items():
            assert stat["lossless_roundtrip"], f"{k} roundtrip failed on {dom}"
    for sname, p in res["stress_streams"].items():
        for k in ("bpe", "superbpe", "fixed_p6", "blt_global", "blt_monotonic", "blt_guarded"):
            assert p[k]["lossless_roundtrip"], f"{k} roundtrip failed on {sname}"

    # Verify SuperBPE edit/arithmetic boundary failure mode
    assert res["probes"]["bpe"]["digit_op_contamination_rate"] == 0.0
    assert res["probes"]["superbpe"]["digit_op_contamination_rate"] > 0.10
    assert res["probes"]["bpe"]["code_edit_prefix_preserved_rate"] == 1.0
    assert res["probes"]["superbpe"]["code_edit_prefix_preserved_rate"] < 0.95

    # Verify FixedStride UTF-8 breakage and whitespace waste dead end
    assert res["patching_domains"]["multilingual_utf8"]["fixed_p6"]["utf8_broken_patch_rate"] > 0.45
    assert res["patching_domains"]["code"]["fixed_p6"]["whitespace_waste_patches"] >= 10

    # Verify BLT-Global collapse on high-entropy streams vs BLT-Monotonic & BLT-Guarded salvage
    assert res["stress_streams"]["base64_stream"]["blt_global"]["mean_patch_bytes"] < 1.20
    assert res["stress_streams"]["hex_hashes"]["blt_global"]["mean_patch_bytes"] < 1.25
    assert res["stress_streams"]["base64_stream"]["blt_monotonic"]["mean_patch_bytes"] > 3.0
    assert res["stress_streams"]["base64_stream"]["blt_guarded"]["mean_patch_bytes"] > 4.5

    # Verify V=512K dead end on 1B (FLOPs/byte worse than V=32K)
    pareto_idx = {(r["model"], r["scheme"]): r for r in res["pareto"]}
    p_1b_32k = pareto_idx[("1B", "BPE-32K (c=3.8)")]
    p_1b_512k = pareto_idx[("1B", "BPE-512K (c=4.7)")]
    assert p_1b_512k["gflops_per_byte"] > p_1b_32k["gflops_per_byte"] * 1.35
    assert p_1b_512k["decode_us_per_byte_b1"] > p_1b_32k["decode_us_per_byte_b1"] * 1.50

    # Verify 70B BLT-Prose & BLT-Code wins over BPE-128K
    p_70b_bpe = pareto_idx[("70B", "BPE-128K (c=4.2)")]
    p_70b_blt_prose = pareto_idx[("70B", "BLT-Prose (P=6.0)")]
    p_70b_blt_code = pareto_idx[("70B", "BLT-Code/LowEnt (P=8.0)")]
    p_70b_blt_collapse = pareto_idx[("70B", "BLT-Global-Base64Collapse (P=1.05)")]
    assert p_70b_bpe["gflops_per_byte"] / p_70b_blt_prose["gflops_per_byte"] > 1.44
    assert p_70b_bpe["gflops_per_byte"] / p_70b_blt_code["gflops_per_byte"] > 1.93
    assert p_70b_blt_collapse["gflops_per_byte"] / p_70b_bpe["gflops_per_byte"] > 4.75

    elapsed = time.perf_counter() - t0
    print(
        f"PASS: byte-latent-tokenizer-lab verified in {elapsed:.2f}s "
        f"(prob_sum_err={max_prob_sum_err:.2e}, crossover_rel_err={max_crossover_rel_err:.2e}, "
        f"0 roundtrip mismatches)"
    )


if __name__ == "__main__":
    verify_all()
