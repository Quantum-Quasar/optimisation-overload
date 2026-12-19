# HBM3e/HBM4 Bank-Group & Row-Buffer Locality-Aware Tensor Stride Permutation & Scheduling

Eliminates DRAM bank-group ($t_{\text{CCD\_L}}$) and same-bank row-buffer ($t_{\text{RP}} + t_{\text{RCD}}$) thrashing on power-of-2 strided tensor accesses (batched transpose, KV-cache head gathers, NHWC-to-NCHW Conv slices, and streaming tiles) for HBM3e (`4` bank groups $\times$ `4` banks/BG, `2 KB` row buffer, $t_{\text{CCD\_S}}=2, t_{\text{CCD\_L}}=4, t_{\text{RP}}=14, t_{\text{RCD}}=14, t_{\text{FAW}}=16$) and HBM4.

## Novel Algorithms & Falsified Baselines
- **Novel 1 — `BG-XOR-StridePerm`**: Bijective GF(2) bank-group & bank XOR permutation (`bg' = bg ^ (row & 3)`, `bank' = bank ^ ((row >> 2) & 3)`) preserving 2 KB spatial row-buffer locality with `0.0%` memory overhead.
- **Novel 2 — `FR-FCFS-BGAware-Sched`**: Bounded-window (`W=16`) First-Ready FCFS memory-controller scheduler prioritizing open-row hits in distinct bank groups ($t_{\text{CCD\_S}}$ over $t_{\text{CCD\_L}}$) with starvation-free age cap (`A_max=32`).
- **Dead End D1 — `Pow2-Contiguous-FIFO`**: Unpermuted power-of-2 strided layout + FIFO MC (`100%` same-bank thrashing).
- **Dead End D2 — `Prime-Stride-Pad`**: `+64B` odd-stride row padding (wastes `6.25%` VRAM, breaks 256B TMA alignment, and fails to eliminate cross-row bank conflicts).
- **Dead End D3 — `RandomHash-NoRowLocality`**: Uniform 64B cache-line hashing (destroys 2 KB row-buffer locality, dropping row hit rate `< 15%` and hitting the $t_{\text{FAW}}$ activation wall).

## Headline Results (`HBM3e` Pseudo-Channel Cycle-Accurate Simulator)

| Trace | `BG-XOR + FR-FCFS` | `BG-XOR + FIFO` | vs D1 (`Pow2-FIFO`) | vs D2 (`PrimePad`) | vs D3 (`RandomHash`) | Row Hit / Peak BW |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `BatchTranspose-32KBStride` | `526 cyc` | `910 cyc` | `5.08x` | `5.65x` | `3.97x` | `75%` / `97%` |
| `KVCache-HeadGather-64KB` | `556 cyc` | `782 cyc` | `7.80x` | `8.34x` | `3.57x` | `50%` / `92%` |
| `Conv-ChannelSlice-32KB` | `1030 cyc` | `1030 cyc` | `7.44x` | `8.12x` | `1.73x` | `0%` / `50%` |
| `StreamTile-8Burst-32KB` | `782 cyc` | `1454 cyc` | `3.54x` | `3.90x` | `3.98x` | `88%` / `98%` |

## Reproduction
```bash
/usr/bin/lean hbm-bank-group-conflict-sched/proofs.lean
python3 hbm-bank-group-conflict-sched/verify.py
pytest -q hbm-bank-group-conflict-sched/
```
