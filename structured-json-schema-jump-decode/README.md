# Deterministic Schema-Forced Multi-Token Jump-Forward Decoding

Wave 54 research lab studying deterministic schema-forced multi-token jump-forward decoding across 60 structured JSON, XML, and SQL outputs — coalescing constant structural and enum-suffix spans into 0-decode-step emissions with piggybacked 1-pass KV-cache synchronization.

## Tested Pathways

- **`Lookahead-PrefixTrie-JumpSpec` (Novel, `[PROMISING]`)**: Coalesces maximal singular DFA chains AND post-disambiguation enum suffixes with BPE-aligned jump tables and piggybacked 1-pass KV updates.
- **`Coalesced-DFA-JumpForward-BatchedKV` (Novel, `[PROMISING]`)**: Coalesces all constant structural spans (JSON keys/delimiters, XML tags, SQL clauses) with BPE-aligned tokens and piggybacked 1-pass KV updates.
- **`TokenByToken-LogitMask-Only` (`[NOT PROMISING]`)**: Standard constrained logit masking running 1 full GPU forward pass per forced token.
- **`Naive-SkipKV-JumpForward` (`[NOT PROMISING]`)**: Jumps forced spans without syncing KV cache — corrupts 60/60 downstream attention states.
- **`CharNaive-Unaligned-Jump` (`[NOT PROMISING]`)**: Jumps raw strings without BPE boundary alignment — causes 280 BPE merge mismatches.

## Headline Quantitative Results (60 JSON/XML/SQL Outputs, 1,881 Tokens, Seed 42)

| Method | Speedup vs TBT | Forward Passes | Jumped % | KV Corruptions | BPE Mismatches | Exact Parity |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: |
| `Lookahead-PrefixTrie-JumpSpec` | **5.13x** | **360** | **80.9%** | **0** | **0** | **True** |
| `Coalesced-DFA-JumpForward-BatchedKV` | **3.21x** | **581** | **69.1%** | **0** | **0** | **True** |
| `TokenByToken-LogitMask-Only` | 1.00x | 1,881 | 0.0% | 0 | 0 | True |
| `Naive-SkipKV-JumpForward` | 3.24x | 581 | 69.1% | 60 | 0 | False |
| `CharNaive-Unaligned-Jump` | 3.21x | 581 | 69.1% | 0 | 280 | False |

## Reproduction

```bash
python3 structured-json-schema-jump-decode/verify.py
pytest -q structured-json-schema-jump-decode/tests/
/usr/bin/lean structured-json-schema-jump-decode/proofs.lean
```
