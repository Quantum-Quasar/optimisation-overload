"""Pytest suite for byte-latent-tokenizer-lab."""

from __future__ import annotations

import numpy as np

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


def test_bpe_and_superbpe_lossless_and_deterministic() -> None:
    splits = get_domain_corpora()
    train_corpus = b"\n\n".join(tr for tr, _ in splits.values())

    bpe1 = ByteLevelBPE("BPE", superbpe_transition_frac=1.0)
    bpe2 = ByteLevelBPE("BPE", superbpe_transition_frac=1.0)
    bpe1.train(train_corpus, target_vocab_size=512)
    bpe2.train(train_corpus, target_vocab_size=512)
    assert bpe1.merges == bpe2.merges

    sbpe = ByteLevelBPE("SuperBPE", superbpe_transition_frac=0.75)
    sbpe.train(train_corpus, target_vocab_size=512)
    for dom, (_, ev) in splits.items():
        assert bpe1.decode(bpe1.encode(ev)) == ev, f"BPE mismatch on {dom}"
        assert sbpe.decode(sbpe.encode(ev)) == ev, f"SuperBPE mismatch on {dom}"


def test_entropy_model_and_patchers_lossless() -> None:
    splits = get_domain_corpora()
    train_corpus = b"\n\n".join(tr for tr, _ in splits.values())
    em = ByteEntropyModel(max_order=4)
    em.train(train_corpus)

    for sname, sbytes in get_stress_streams().items():
        ent, surp = em.compute_entropies(sbytes[:512])
        assert np.all((ent >= -1e-12) & (ent <= 8.0 + 1e-12))
        assert np.all(surp >= -1e-12)
        _, fx = patch_fixed_stride(sbytes[:512], ent, 6, sname)
        _, gl = patch_global_threshold(sbytes[:512], ent, 1.8, sname)
        _, mn = patch_monotonic_relative(sbytes[:512], ent, 0.8, sname, max_patch=16, min_patch=1)
        gd_patches, gd = patch_monotonic_relative(
            sbytes[:512], ent, 0.8, sname, max_patch=16, min_patch=3
        )
        assert fx.lossless_roundtrip and gl.lossless_roundtrip
        assert mn.lossless_roundtrip and gd.lossless_roundtrip
        # All interior patches obey min_patch floor (final trailing patch may be shorter)
        assert all(len(p) >= 3 for p in gd_patches[:-1])
        assert all(len(p) <= 16 for p in gd_patches)


def test_exact_crossover_formula() -> None:
    for cfg in MODELS.values():
        p_star = exact_blt_crossover_patch_size(cfg, 4.2, 128256, context_bytes=16384)
        f_bpe = bpe_metrics(cfg, 4.2, 128256, context_bytes=16384)["flops_per_byte"]
        f_blt = blt_metrics(cfg, p_star, context_bytes=16384)["flops_per_byte"]
        assert abs(f_blt - f_bpe) / f_bpe < 1e-9
        assert blt_metrics(cfg, p_star * 1.1, context_bytes=16384)["flops_per_byte"] < f_bpe
        assert blt_metrics(cfg, p_star * 0.9, context_bytes=16384)["flops_per_byte"] > f_bpe


def test_vocab_512k_bloats_1b_beyond_backbone() -> None:
    rows = vocab_overhead_analysis((32768, 512000))
    idx = {(r["model"], int(r["vocab_size"])): r for r in rows}
    r_1b_512 = idx[("1B", 512000)]
    assert r_1b_512["vocab_param_share_pct"] > 65.0
    assert r_1b_512["lm_head_flop_share_pct"] > 50.0


def test_probes_detect_superbpe_boundary_contamination() -> None:
    splits = get_domain_corpora()
    train_corpus = b"\n\n".join(tr for tr, _ in splits.values())
    bpe = ByteLevelBPE("BPE", superbpe_transition_frac=1.0)
    bpe.train(train_corpus, target_vocab_size=1024)
    sbpe = ByteLevelBPE("SuperBPE", superbpe_transition_frac=0.75)
    sbpe.train(train_corpus, target_vocab_size=1024)
    probes = get_probe_suites()
    pb = evaluate_probes(bpe, probes)
    ps = evaluate_probes(sbpe, probes)
    assert pb["digit_op_contamination_rate"] == 0.0
    assert ps["digit_op_contamination_rate"] > 0.0
    assert pb["code_edit_prefix_preserved_rate"] > ps["code_edit_prefix_preserved_rate"]
