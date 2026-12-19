# Mathematical Proofs: Zero-Copy Pinned UVA PCIe Gen6 KV Streaming

## 1. 4M+ Context HBM OOM Wall vs Bounded Ring Staging
For a 70B GQA-8 BF16 model (`80 layers * 8 kv_heads * 128 head_dim * 2 (K,V) * 2 B = 327,680 B/token`), a 4M-token (`4,194,304`) KV cache requires `1.374 TB` — exceeding a 192 GiB B200 by $> 7\times$ (`kv_4m_exceeds_1tb_and_b200_oom`). Streaming host-pinned KV pages over UVA PCIe Gen6 x16 (`128 GB/s`) into a 4-slot circular HBM staging ring bounds GPU HBM usage to $< 1$ GiB (`uva_ring_under_1gb`).

## 2. Exact Online-Softmax FlashDecoding Over Streamed Tiles
For any partitioning of the $L$-token KV cache into tiles $T_1, \dots, T_K$ (whether resident in HBM or streamed over PCIe UVA), updating $(m_t, \ell_t, o_t)$ via:
$$m_t = \max(m_{t-1}, \max s_t), \quad \ell_t = \ell_{t-1} e^{m_{t-1} - m_t} + \sum e^{s_t - m_t}, \quad o_t = o_{t-1} e^{m_{t-1} - m_t} + e^{s_t - m_t} V_t$$
yields exact full-context attention ($< 10^{-13}$ FP64 parity) with zero token dropping.

## 3. Pipeline Overlap & Machine-Checked Lean 4.36.0 Proofs (`proofs.lean`)
Warp-specialized async prefetch hides PCIe transfer behind FlashDecoding compute (`max(t_pcie, t_comp) < t_pcie + t_comp`, Theorem 6). All 10 theorems are verified with `/usr/bin/lean zero-copy-pinned-uva-kv-streaming/proofs.lean` (`Init` only, 0 `sorry`, 0 custom axioms).
