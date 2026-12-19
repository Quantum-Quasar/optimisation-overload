# Formal Proofs & Derivations: `hbm4-2048bit-channel-sched`

All 10 core theorems are machine-checked in pure Lean 4.36.0 (`Init` only, 0 Mathlib, 0 `sorry`, 0 custom axioms) in `proofs.lean`.

## 1. HBM4 2048-bit Wide-Interface Geometry
An HBM4 stack doubles HBM3E's 1024-bit bus to 2048 bits via $C = 32$ independent 64-bit channels, each partitioned into 2 independent 32-bit pseudo-channels ($64$ PCs total, $1024$ banks per stack). Verified in `hbm4_interface_is_2048bit` and `hbm4_64_pcs_1024_banks`.

## 2. Bijective Bank-Group XOR Swizzling (Conflict-Freedom)
Let $g(r, c) = (c \oplus (r \bmod 4)) \bmod 4$. Because $c$ and $c+1$ differ in their least significant bit, $(c \oplus r) \bmod 4 \neq ((c+1) \oplus r) \bmod 4$ for every row $r$ and column burst $c$. Consequently, every consecutive 64B burst targets a distinct bank group, reducing CAS-to-CAS interval from $t_{\text{CCD\_L}} = 4$ ck to $t_{\text{CCD\_S}} = 2$ ck (exact `2.0x` CAS throughput gain). Verified in `xor_swizzle_consecutive_distinct`, `bg_swizzle_doubles_cas_throughput`, and `tccd_s_strictly_beats_tccd_l`.

## 3. Lookahead Precharge Hiding
Across 4 open bank groups (1 KB row buffer each = 4 KB super-row = 64 bursts), the active burst stream lasts $64 \times t_{\text{CCD\_S}} = 128$ cycles. Since $t_{\text{RP}} + t_{\text{RCDRD}} = 14 + 14 = 28 \le 128$ cycles, issuing `PRE` + next-row `ACT` on Bank Group $(g+2) \bmod 4$ hides 100% of steady-state row-switch latency (`unhiddenPrecharge = 0`). Verified in `lookahead_hides_100pct_precharge` and `lookahead_strictly_beats_reactive`.

## 4. Open-Page & Per-Bank Refresh (`REFsb`) Bounds
- Keeping a 1 KB row buffer open across 16 bursts takes $14 + 14 + 32 = 60$ cycles vs $16 \times 30 = 480$ cycles for closed-page auto-precharge (`8.0x` theoretical reduction; `open_page_beats_closed_page_8x`).
- Staggered per-bank refresh (`tRFCsb = 260` ck) blocks only $1/16$ banks per PC (`16` exposed cycles), cutting refresh stalls by `> 32x` vs synchronized all-bank refresh (`tRFCab = 520` ck; `refsb_cuts_stall_over_32x`).
