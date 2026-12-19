# Formal Proofs: HBM3e/HBM4 Bank-Group & Row-Buffer Locality-Aware Stride Permutation

All 10 core theorems are machine-checked in `proofs.lean` using pure Lean 4.36.0 core (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms).

## 1. Bijective GF(2) Bank-Group XOR Permutation (`bg_xor_involutive`, `bg_xor_injective`, `bg_xor_distinct_consecutive_rows`)
Let `bg' = bg XOR (row mod 4)` and `bank' = bank XOR ((row >> 2) mod 4)`.
- Involutivity `(bg ^^^ key) ^^^ key = bg` proves `BG-XOR-StridePerm` is an exact self-inverse bijection across all `(bg, bank, dram_row)` triples with `0` collisions and `0` extra bytes (`bg_xor_zero_memory_overhead`).
- For consecutive power-of-two strided rows $r$ and $r+1$ (e.g., $r \bmod 4 = 0$), `bg ^^^ (r % 4) != bg ^^^ ((r+1) % 4)`, proving consecutive rows never land on the same bank group.

## 2. Power-of-Two Stride Thrashing & Row-Miss Latency Cliff (`power_of_two_32kb_same_bank_thrash`, `row_miss_15x_row_hit`, `diff_bg_doubles_issue_rate`)
- On an HBM3e pseudo-channel (`16` banks $\times$ `2048 B` row buffer = `32,768 B`), any power-of-two stride multiple of `32 KB` satisfies `((addr + k * 32768) / 2048) % 16 = (addr / 2048) % 16` for all $k$: **100% of accesses alias to the exact same DRAM bank**.
- Each row-buffer conflict incurs $t_{\text{RP}} + t_{\text{RCD}} + t_{\text{CCD\_S}} = 14 + 14 + 2 = 30$ cycles — a **$15\times$ latency cliff** over a row-buffer hit ($t_{\text{CCD\_S}} = 2$ cycles).
- Interleaving across distinct bank groups ($t_{\text{CCD\_S}} = 2$ vs $t_{\text{CCD\_L}} = 4$) doubles peak command issue rate (`bg_round_robin_zero_tccdl`).

## 3. $t_{\text{FAW}}$ Random-Hash Wall & HBM4 Channel Scaling (`tfaw_random_hash_wall`, `hbm4_channel_doubling`)
- Hashing every 64B burst across random banks destroys 2 KB spatial row locality, requiring `16` ACTIVATEs for 16 bursts (`4` $t_{\text{FAW}}$ windows = `64` cycles) vs `1` ACTIVATE (`32` cycles) with spatial row hits.
- HBM4 doubles stack concurrency from `16` to `32` channels (`32 * bw = 2 * (16 * bw)`).
