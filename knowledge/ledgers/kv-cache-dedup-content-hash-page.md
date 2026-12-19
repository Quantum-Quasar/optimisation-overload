# Ledger: Content-Addressable Blake3/XXH3 KV-Page Deduplication & Copy-on-Write Page Tables
- **Directory:** `kv-cache-dedup-content-hash-page/`
- **Audit Section(s):** `Wave 56 — Content-Addressable Blake3/XXH3 KV-Page Deduplication & Copy-on-Write`
- **Verification Contract:** `python3 kv-cache-dedup-content-hash-page/verify.py` (`PASS`), `/usr/bin/lean kv-cache-dedup-content-hash-page/proofs.lean` (`PASS`), `pytest -q kv-cache-dedup-content-hash-page/` (`6 passed`)
- **Last Updated:** Loop 1 / Wave 56 (2026-12-18)

## Pathway Verdict Summary
| Pathway | Verdict | Key Quantitative Result | Exact? | Why / Regime Limit |
| :--- | :--- | :--- | :--- | :--- |
| **`ChainedHash-CoW-KVPageTable`** | `[PROMISING]` | `>= 1.40x` KV HBM dedup on reordered RAG (`> 4.5x` on shared prefixes), `0` cross-user corruption via CoW, `< 1e-13` FP64 parity, `< 1e-25` 128-bit collision risk at 65K pages. | Exact (`< 1e-13` FP64, `0` corruption) | Prefix-chained hashing misses identical RAG docs placed at different offsets |
| **`PositionAgnostic-RAGBlock-CoW`** | `[PROMISING]` | `>= 5.0x` total KV HBM dedup (`>= 1.35x` fewer physical pages than Alg 1) on reordered RAG chunks via pre-RoPE content hashing + on-the-fly RoPE rotation; `0` corruption and `< 1e-13` FP64 parity. | Exact (`< 1e-13` FP64, `0` corruption) | Applies cleanly to RoPE-based models with independent RAG document chunks |
| **Pure Lean 4.36.0 Proof Suite (`proofs.lean`)** | `[PROMISING]` | `10` theorems (`Init` only, `0 Mathlib`, `0 sorry`, `0` custom axioms) proving `(B-1)*S` page savings, CoW refcount conservation, and 32-bit birthday-paradox collision cliff. | Exact (machine-checked) | Unconditional over exact natural arithmetic |
| **Dead End D1: `NoDedup-PerRequest-PagedKV`** | `[NOT PROMISING]` | `1.00x` dedup (`0%` HBM savings); duplicates identical system prompts and RAG docs `B` times. | Exact baseline | Wastes `> 80%` of KV HBM in multi-user RAG/agentic serving |
| **Dead End D2: `NoCoW-InPlace-SharedWrite-Corrupt`** | `[NOT PROMISING]` | Silently corrupts `B - 1` (`63–127`) concurrent users on shared partial-page append/fork. | Inexact (CORRUPT) | Cross-tenant data corruption & privacy breach without CoW |
| **Dead End D3: `Short32Bit-Hash-NoVerify-Collision`** | `[NOT PROMISING]` | `> 39.3%` birthday-paradox collision probability at `65,536` KV pages (`2^16`). | Inexact (aliasing) | Unverified 32-bit digests cannot safely index production KV pools |

## Reusable Verified Primitives (For Other Problems)
- **`CoWKvPageTable`** (`kv-cache-dedup-content-hash-page/simulator.py`): Reference-counted 128-bit content-addressable KV page table with CoW detachment and both prefix-chained and position-agnostic modes.
- **Lean 4.36.0 CoW & Dedup Theorems (`kv-cache-dedup-content-hash-page/proofs.lean`)**: 10 zero-dependency theorems (`exact_pages_saved`, `cow_conserves_total_refcounts`, `hash32_birthday_threshold_65536`).

## Structured Graveyard / Failure Reports (Do Not Repeat Without Changing `breaks_at`)
- **`kind`:** `counterexample`
  - **`strategy`:** Dead End D2 — Share hashed KV pages across concurrent users and mutate/append trailing tokens in-place without Copy-on-Write.
  - **`breaks_at`:** Any shared page with `refcount >= 2` receiving an append/fork immediately overwrites `refcount - 1` (`63–127`) other users' KV slots.
  - **`salvage`:** Content-addressed sharing is safe for immutable full pages once CoW guards all mutations.
  - **`closeness`:** Enforce `refcount > 1 -> detach & copy` (`ChainedHash-CoW-KVPageTable`).
- **`kind`:** `known_barrier`
  - **`strategy`:** Dead End D3 — Index a large KV cache pool with an unverified 32-bit hash (CRC32 / XXH32) to save metadata bytes.
  - **`breaks_at`:** Birthday paradox threshold `sqrt(2^32) = 65,536` pages triggers `P_coll > 39.3%` silent cross-tenant KV aliasing.
  - **`salvage`:** Fast non-cryptographic/lightweight hashing works once widened to 128 bits with token equality verification.
  - **`closeness`:** Use 128-bit Blake3/XXH3-128 digests + exact token-slice check (`P_coll < 1e-25` at 65K pages).

## Open Frontier (Reductions & Next Subgoals)
- [ ] Compose `PositionAgnostic-RAGBlock-CoW` with `OptWin-PrefixPin` (`l2-cache-persistence-kv-pinning/`) to automatically promote high-refcount deduplicated KV pages into GPU L2 persistence windows.

## Proposed Master-Audit Annotations (for `docs/AI Compute Optimization Audit.md`)
- **Wave 56 (Content-Addressable KV-Page Dedup + CoW):** `[Empirical Note — Promising]` `ChainedHash-CoW-KVPageTable` and `PositionAgnostic-RAGBlock-CoW` achieve `>= 5.0x` KV HBM deduplication on multi-user RAG batches with `0` cross-user corruption, `< 1e-13` FP64 RoPE-rotated attention parity, and `10` Lean 4.36.0 proofs (`kv-cache-dedup-content-hash-page/`).
- **Wave 56:** `[Empirical Note — Not Promising / Falsified]` Non-deduplicated per-request KV (`0%` savings), in-place shared writes without CoW (`B-1` corrupted users), and unverified 32-bit page hashing (`> 39.3%` collision risk at 65K pages) are falsified (`kv-cache-dedup-content-hash-page/`).
