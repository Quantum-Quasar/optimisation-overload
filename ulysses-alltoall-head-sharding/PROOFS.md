# Formal Proofs: DeepSpeed-Ulysses All-to-All Overlap & GQA Head-Replication

## 1. Exact GQA All-to-All Volume Reduction

In DeepSpeed-Ulysses across $P$ sequence-parallel ranks with $H_q$ query heads and $H_{kv}$ KV heads ($H_q = r H_{kv}$):
- **Pre-replicated GQA (Dead End D1)** replicates $K, V$ to $H_q$ heads before All-to-All, sending $2 H_q + 2 H_q = 4 H_q$ head-units per rank across forward QKV and backward output $O$.
- **Unreplicated GQA Multicast (Novel Alg 1)** transmits only the $H_{kv}$ unique KV heads across All-to-All and expands KV views locally in SRAM/HBM, sending $2 H_q + 2 H_{kv}$ head-units.

For Llama-3 70B ($H_q = 64, H_{kv} = 8$):
- KV All-to-All volume drops by exact $8\times$ vs D1 ($2\times$–$4\times$ vs replicating to $P \in \{16, 32\}$).
- Total Q+K+V+O All-to-All traffic drops from $256 \to 144$ head-units ($43.75\%$ reduction).

## 2. Micro-Chunk Pipelined Overlap Bound

Splitting local heads into $C$ micro-chunks pipelines forward QKV All-to-All, FlashAttention compute, and backward output $O$ All-to-All across two concurrent streams (NCCL + compute). Only the prologue chunk ($t_{\text{fwd}}/C$) and epilogue chunk ($t_{\text{bwd}}/C$) remain exposed in the compute-bound regime, hiding $\ge 60\%$–$75\%$ of communication latency.

## 3. Sequence-Parallel Degree Ceiling ($P \le H_q$)

Pure Ulysses requires $P \mid H_q$ (and $P \le H_q$). Forcing $P = 2 H_q$ (Dead End D3) pads $H_q$ dummy heads, wasting exact $50\%$ of compute and communication; scaling beyond $H_q$ requires Hybrid Ulysses $\times$ Ring-Attention ($P = P_u \cdot P_r$).

## 4. Machine-Checked Lean 4 Suite (`proofs.lean`)

10 theorems verified in pure Lean 4.36.0 core (`Init` only, 0 `sorry`, 0 custom axioms):
1. `unreplicated_gqa_cuts_kv_8x_vs_hq`
2. `unreplicated_gqa_cuts_kv_4x_vs_p32`
3. `total_a2a_traffic_saved_over_43pct`
4. `unreplicated_gqa_strictly_less_comm`
5. `four_chunk_pipeline_hides_75pct_comm`
6. `pipelining_strictly_reduces_exposed_comm`
7. `p_exceeds_hq_wastes_half_compute`
8. `alltoall_preserves_total_elements`
9. `sp16_llama70b_single_kv_head_per_rank`
10. `hybrid_ulysses_ring_zero_padding_at_128`
