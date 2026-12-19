# Graveyard: Rejected & Failed Hybrid RAG Retrieval Designs

Every rejected design below was evaluated in `sim.py` on the same 300-query (`100` exact-ID, `100` semantic-paraphrase, `100` hybrid-mixed) 4,000-document benchmark (`seed = 42`).

---

## 1. `[NOT PROMISING]` Dense-Only Retrieval (`dense_only`)
- **Design**: Cosine similarity over dense embeddings alone (`EvalDocs = 4,000`, `1.0x`).
- **Failure Mode (`breaks_at`)**: Collapses on rare alphanumeric identifiers, error codes, SKUs, and API symbols (`exact_id`) where semantic embeddings conflate conceptually related documents lacking the exact token.
- **Verified Quantitative Evidence**:
  - `ExactID Recall@10 = 0.080` (vs `CalibRRF-HybridRAG` **`1.000`**).
  - Overall `Recall@10 = 0.6933`, `MRR@10 = 0.4132`, `NDCG@10 = 0.5389` (vs **`1.0000 / 0.9811 / 0.9428`**).

---

## 2. `[NOT PROMISING]` BM25-Only Retrieval (`bm25_only`)
- **Design**: Lexical BM25 inverted-index scoring alone.
- **Failure Mode (`breaks_at`)**: Complete zero-recall blind spot on conceptual paraphrases and synonym queries (`semantic_paraphrase`) with minimal lexical overlap.
- **Verified Quantitative Evidence**:
  - `Semantic Recall@10 = 0.000` (vs `CalibRRF-HybridRAG` **`1.000`**).
  - Overall `Recall@10 = 0.6593`, `MRR@10 = 0.4000`, `NDCG@10 = 0.5197`.

---

## 3. `[NOT PROMISING]` Uncalibrated Raw Sum Fusion (`uncalib_sum`, `s_BM25 + s_dense`)
- **Design**: Directly adding raw BM25 scores (`[0, 38]`) and raw dense cosine similarities (`[-0.2, 1.0]`) without scale normalization.
- **Failure Mode (`breaks_at`)**: Formally proved in `proofs.lean` (Theorem 5: `uncalibrated_sum_scale_domination_cliff`): because BM25 scores span `~38x` the range of dense cosine scores, any lexical decoy with a `>= 2.0` BM25 gap completely drowns the maximum possible dense cosine signal (`<= 1.0`), reducing hybrid search to BM25-only!
- **Verified Quantitative Evidence**:
  - `Semantic Recall@10 = 0.000` (identical collapse to `bm25_only`!).
  - Overall `Recall@10 = 0.6620`, `MRR@10 = 0.4000`, `NDCG@10 = 0.5213`.

---

## 4. `[NOT PROMISING]` Extreme Unsmoothed RRF (`rrf_k1_extreme`, `k = 1`)
- **Design**: Reciprocal Rank Fusion with tiny smoothing constant `k = 1` (`1/(1 + r_B) + 1/(1 + r_D)`).
- **Failure Mode (`breaks_at`)**: Formally proved in `proofs.lean` (Theorem 9: `calibrated_k_star_beats_unsmoothed_k0`): extreme low `k` assigns disproportionate weight to rank-1 single-modality decoys (`1/2 = 0.50` vs `1/3 = 0.33`), allowing hard lexical or semantic decoys in `hybrid_mixed` queries to outrank dual-modality consensus documents.
- **Verified Quantitative Evidence**:
  - `Hybrid NDCG@10 = 0.451` (vs `CalibRRF-HybridRAG` **`1.000`**, `-0.549` collapse!).
  - Overall `MRR@10 = 0.6414`, `NDCG@10 = 0.6926` (vs **`0.9811 / 0.9428`**).
