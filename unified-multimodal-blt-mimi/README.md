# `unified-multimodal-blt-mimi` — UniDyn-TokenFree

Wave 16 / Loop 2 of 12 addressing **Audit v2 Frontier #10**: unifying guarded monotonic byte patching (**BLT**), causal `12.5 Hz / Q=8` split semantic-acoustic audio RVQ (**Mimi** + Moshi Depth Transformer), and reversible block-local submodular visual tokens (**ST-Submod-VLM** + **Rev-Delta-Paging**) into a single dynamic-compute multimodal backbone simulator (`UniDyn-TokenFree`).

## Compared Methods
1. **`fixed_bpe_75hz_vit`**: Fixed BPE-128K (`4.2 B/tok`) + flattened `75 Hz × 9` audio (`675 tok/s`) + unpruned ViT (`576 patches/frame`).
2. **`naive_unguarded_concat`**: Unguarded global-threshold BLT ($\theta_g = 1.80$ bits) + flattened `12.5 Hz × 8` audio (`100 tok/s`) + naive cross-frame merge / uniform subsampling (`R=10%`).
3. **`independent_per_modality_opt`**: Guarded BLT (`min=3, max=16`) + Mimi `12.5 Hz / Q=8` Depth + ST-Submod-VLM (`R=5%`) scaled uniformly with no cross-modal KKT slack transfer.
4. **`unidyn_tokenfree_kkt` (Novel)**: Joint water-filling KKT allocator across `(text_bytes, audio_rvq_frames, video_patches)` maximizing $\sum_m w_m \log(1 + (n_m - l_m)/s_m)$ subject to $\sum_m n_m \le B$ and modality-specific fidelity floors $l_m \le n_m \le u_m$.

## Headline Results (7B GQA-8 BF16, H100 SXM5)

| Regime | Budget | Method | Tokens | KV (MiB) | FLOPs (GFLOP) | TTFT (ms) | M2E p95 (ms) | OCR | Phoneme | Blur | Floors |
| :--- | ---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| `text_code` | 4,200 | `fixed_bpe_75hz_vit` | 23,960 | 2,995.0 | 623,964.9 | 1,148.0 | 66,866.8 | 1.00 | 0.96 | 0.00 | Yes |
| `text_code` | 4,200 | `independent_per_modality_opt` | 4,200 | 525.0 | 75,431.9 | 139.5 | 190.7 | 1.00 | 0.93 | 0.00 | **No** |
| `text_code` | 4,200 | **`unidyn_tokenfree_kkt`** | **4,200** | **525.0** | **75,431.9** | **139.5** | **171.7** | **1.00** | **0.96** | **0.00** | **Yes** |
| `base64_audio_stream` | 4,800 | `fixed_bpe_75hz_vit` | 46,705 | 5,838.1 | 1,773,242.7 | 3,261.0 | 200,600.4 | 1.00 | 0.96 | 0.00 | Yes |
| `base64_audio_stream` | 4,800 | `naive_unguarded_concat` | 22,614 | 2,826.8 | 578,852.2 | 1,065.1 | 268.0 | 0.90 | 0.96 | 0.00 | **No** |
| `base64_audio_stream` | 4,800 | **`unidyn_tokenfree_kkt`** | **2,350** | **293.8** | **42,631.7** | **79.1** | **171.7** | **1.00** | **0.96** | **0.00** | **Yes** |
| `fastpan_video_ocr_speech` | 2,600 | `fixed_bpe_75hz_vit` | 20,992 | 2,624.0 | 514,007.0 | 945.9 | 53,493.4 | 1.00 | 0.96 | 0.00 | Yes |
| `fastpan_video_ocr_speech` | 2,600 | `naive_unguarded_concat` | 3,421 | 427.6 | 53,725.5 | 99.5 | 268.0 | 0.00 | 0.96 | 4.21 | **No** |
| `fastpan_video_ocr_speech` | 2,600 | **`unidyn_tokenfree_kkt`** | **2,600** | **325.0** | **40,642.9** | **75.5** | **171.7** | **1.00** | **0.96** | **0.00** | **Yes** |
| `extreme_low_budget` | 1,400 | `fixed_bpe_75hz_vit` | 32,392 | 4,049.0 | 986,749.0 | 1,815.0 | 100,300.2 | 1.00 | 0.96 | 0.00 | Yes |
| `extreme_low_budget` | 1,400 | `independent_per_modality_opt` | 1,400 | 175.0 | 25,403.5 | 47.5 | 274.6 | 0.61 | 0.72 | 0.00 | **No** |
| `extreme_low_budget` | 1,400 | **`unidyn_tokenfree_kkt`** | **1,400** | **175.0** | **25,403.5** | **47.5** | **171.7** | **1.00** | **0.96** | **0.00** | **Yes** |

- **KV HBM reduction vs. baseline:** `5.70×` (`text_code`) to **`23.14×`** (`extreme_low_budget`).
- **FLOPs reduction vs. baseline:** `8.27×` (`text_code`) to **`41.59×`** (`base64_audio_stream`).
- **BLT closed-form crossover ($7\text{B}, 4096\text{ B}$):** $\bar{P}^* = 4.34$ bytes/patch.
- **Fixed-stride $P=6$ multilingual UTF-8 break rate:** `53.1%` mid-codepoint `UnicodeDecodeError`.
- **Lean 4 proofs (`proofs.lean`):** 8 pure `Init` theorems (`0 import Mathlib`, `0 sorry`, `0 axiom`).

## Modules
- `config.py`: Backbone, H100 roofline, modality constants, and 4 benchmark regimes.
- `modalities.py`: Guarded BLT patcher, unguarded/fixed-stride baselines, closed-form $P^*$, Mimi RVQ model, `Rev-Delta-Paging` & `ST-Submod-VLM` memory models.
- `kkt_allocator.py`: Deterministic water-filling KKT solver with modality fidelity floors and optimality checker.
- `simulator.py`: End-to-end multimodal simulator across all 4 methods × 4 regimes.
- `proofs.lean`: 8 pure Lean 4 `Init` theorems.
- `verify.py`: Deterministic verification entrypoint (`<20s` CPU).
- `tests/test_unified_multimodal.py`: Pytest unit & parity suite.

## Reproduction Commands
```bash
python3 unified-multimodal-blt-mimi/verify.py
python3 -m pytest unified-multimodal-blt-mimi/
"$HOME/.elan/bin/lean" unified-multimodal-blt-mimi/proofs.lean
```
