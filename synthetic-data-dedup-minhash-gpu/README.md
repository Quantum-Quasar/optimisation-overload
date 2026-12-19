# GPU-Accelerated MinHash-LSH & Semantic Near-Deduplication at 10T-Token Scale

Deduplicating $10\text{T}$-token ($N = 10^{10}$ documents) pretraining and synthetic corpora exposes three bottlenecks: quadratic $O(N^2)$ exact comparison, Zipfian boilerplate mega-bucket $O(M^2)$ verification blowups with suboptimal $(b, r)$ banding, and lexical-blind semantic paraphrases.

## Pathways Tested

| Pathway | Verdict | Headline Result |
| :--- | :--- | :--- |
| **Algo 1: `ExactBand-GPU-MinHashLSH`** | `[PROMISING]` | Optimal $(b^*, r^*) = (12, 9)$ (`k=108 <= 128`, `95.76%` recall) cuts background FP rate **201.10x** vs F2; pivot chaining gives `0` mismatches & **5,000x** mega-bucket work reduction; **4.17e8x** less work than F1 at 10T tokens |
| **Algo 2: `Hybrid-MinHash-SimHash-Cascade`** | `[PROMISING]` | Boosts semantic paraphrase recall ($s=0.25, \cos=0.94$) from `0.0046%` (F3) to `99.50%` (**21,737x** gain, MC `99.50%`) with `0.53%` background FP rate |
| **F1: Exact All-Pairs Shingle Jaccard** | `[NOT PROMISING]` | Requires $5.0 \times 10^{19}$ pair comparisons at $N=10^{10}$ docs (**4.17e8x** more work than Algo 1) |
| **F2: Uncapped Naive MinHash-LSH ($b=20, r=5$)** | `[NOT PROMISING]` | **201.10x** higher background FP rate (`4.75%` vs `0.024%`) and **5,000x** mega-bucket edge blowup at $M=10{,}000$ |
| **F3: Pure Lexical MinHash-Only** | `[NOT PROMISING]` | Fails on paraphrased synthetic duplicates: `0.0046%` exact (`0.0%` MC) recall vs `99.50%` for Algo 2 |

## Reproduction

```bash
/usr/bin/lean synthetic-data-dedup-minhash-gpu/proofs.lean
python3 synthetic-data-dedup-minhash-gpu/verify.py
pytest -q synthetic-data-dedup-minhash-gpu/
```
