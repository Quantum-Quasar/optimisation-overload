# Lock-Free Radix-Tree KV Prefix Cache GC & Slab Compaction (`paged-attention-prefix-radix-gc/`)

Lock-free reference-counted radix-tree KV prefix cache garbage collection with Epoch-Based Reclamation (EBR) and fragmentation-bounded incremental slab compaction for multi-tenant PagedAttention serving.

## Pathways Tested
1. **`LockFree-Epoch-RadixGC` (`[PROMISING]`)**: Atomic reference-counted radix tree with `refcount == 0` evictable LRU prefix cache and Epoch-Based Reclamation (`0` UAF violations, `0.00 ms` STW pauses, `70.2%` prefix hit rate).
2. **`BoundedFrag-Slab-Compactor` (`[PROMISING]`)**: Incremental sparse-slab evacuation ($\alpha = 0.75$, $K = 32$ blocks/slab) via copy-on-write + atomic page-table swap, cutting external fragmentation `16.49x` (`49.48% -> 3.00%`) and reclaiming `23/48` physical slabs.
3. **`STW-GlobalLock-RadixGC` (`[NOT PROMISING]`)**: Stop-the-world global-mutex mark-and-sweep radix GC (`6.66 ms` max STW stall blocking all decode/prefill threads).
4. **`Naive-LRU-NoCompaction` (`[NOT PROMISING]`)**: Non-compacting paged LRU allocator (`49.48%` external fragmentation, `48/48` slabs pinned).
5. **`EagerFree-NoPrefixCache` (`[NOT PROMISING]`)**: Immediately freeing KV blocks when `refcount == 0` (`0.0%` prefix hit rate, `3.36x` higher prefill compute).

## Headline Quantitative Results (320 Multi-Tenant Requests, 48 Slabs x 32 Blocks, Seed 42)
| Policy | Prefix Hit | Prefill Blocks | Max STW Pause | Ext. Frag | Used Slabs | Copies | UAF |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LockFree-Epoch-RadixGC + BoundedFrag-Slab` | `70.2%` | `2,094` | `0.00 ms` | `3.00%` | `25 / 48` | `187` | `0` |
| `STW-GlobalLock-RadixGC` | `70.3%` | `2,091` | `6.66 ms` | `4.40%` | `44 / 48` | `55` | `0` |
| `Naive-LRU-NoCompaction` | `70.2%` | `2,094` | `0.00 ms` | `49.48%` | `48 / 48` | `0` | `0` |
| `EagerFree-NoPrefixCache` | `0.0%` | `7,035` | `0.00 ms` | `0.00%` | `0 / 48` | `0` | `0` |

## Reproduction
```bash
/usr/bin/lean paged-attention-prefix-radix-gc/proofs.lean
python3 paged-attention-prefix-radix-gc/verify.py
pytest -q paged-attention-prefix-radix-gc/
```
