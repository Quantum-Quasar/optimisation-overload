# Formal Proofs & Derivations: Two-Tier NVLink + InfiniBand Deduplicated MoE All-to-All

## 1. Up to $8\times$ Cross-Node InfiniBand Traffic Reduction
Let a token activate $k$ remote experts distributed across $m \le \min(k, N_{\text{nodes}})$ distinct remote nodes, with BF16 hidden vector size $s$.
- **Flat Pairwise IB All-to-All (D1):** Sends $k$ copies on dispatch and receives $k$ copies on combine: $B_{\text{flat}} = 2ks$.
- **2-Tier Deduplicated IB + Local NVLink Combine (Alg 1):** Sends $1$ copy per remote node over IB ($ms$), fans out locally over $900\text{ GB/s}$ NVLink ($18\times$ faster than $50\text{ GB/s}$ NDR IB, Theorem 5), performs exact weighted sum $\sum_{e \in \mathcal{E}_n} g_e f_e(x)$ locally on the destination node (exact by associativity, Theorem 8), and returns $1$ reduced vector per node over IB ($ms$):
$$B_{\text{2tier}} = 2ms, \qquad \frac{B_{\text{flat}}}{B_{\text{2tier}}} = \frac{k}{m}.$$
For $k=8$ on an 8-GPU NVLink node ($m=1$), this achieves an exact **$8.0\times$** cross-node IB traffic reduction (Theorem 1).

## 2. Why Uncombined Return (D2) Loses Most of the Gain
Deduplicating only dispatch while returning $k$ uncombined expert outputs sends $(m + k)s$ bytes. At $k=8, m=1$, D2 sends $9s$ vs. $2s$ for 2-tier combine — **$4.5\times$ more IB traffic** (Theorem 4).

## 3. Node-Affinity-Limited Routing Guarantee (Alg 2)
Constraining top-$k$ selection to at most $M \in \{1, 2\}$ nodes guarantees $m \le M$ even under uniform/high-entropy routing, certifying a deterministic $\ge k/M$ ($4\times\text{–}8\times$) IB traffic reduction (Theorem 6).
