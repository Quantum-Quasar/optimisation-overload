"""Neural & Dynamical Models for Continuous Latent Reasoning (Coconut) vs. Explicit CoT.

All models are implemented in pure vectorized NumPy (FP64) with exact analytical
backpropagation (AdamW) for complete determinism, zero framework overhead, and
sub-15s end-to-end verification.

Includes:
1. `LatentGraphTransformer`:
   A compact recurrent-depth graph-attention transformer supporting:
   - Explicit Discrete CoT (greedy single-path & DFS backtracking)
   - Coconut Continuous Latent Reasoning (multi-stage curriculum vs. direct from scratch)
   - Hybrid Periodic Discrete-Readout Anchoring (snap every `p` steps)
2. `superposition_capacity_experiment`:
   Empirical & analytical Johnson-Lindenstrauss / Welch SNR scaling of continuous
   BFS superposition vs. frontier size |F| and hidden dimension d.
3. `LatentRolloutStabilityAnalyzer`:
   Measures empirical Lyapunov exponent lambda_hat(K), norm drift ||h_K||/||h_0||,
   and cosine representation collapse (effective rank) across horizons
   K in {1, 2, 4, 8, 16, 32} for unnormalized vs. RMSNorm-only vs.
   RMSNorm+residual-anchored rollouts.
4. `ModularCarryReasoner`:
   Modular-arithmetic carry-chain engine comparing Explicit CoT (p=1),
   Pure Continuous Latent (p=inf), and Hybrid Periodic Discrete-Readout (p in {2,4,8})
   across horizons K in {1, 2, 4, 8, 16, 32}.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from benchmarks_data import DAGInstance, ModularChainInstance


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    ex = np.exp(x - x_max)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def _rmsnorm(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x / rms


def _rmsnorm_backward(x: np.ndarray, dy: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    d = x.shape[-1]
    ms = np.mean(x * x, axis=-1, keepdims=True) + eps
    inv_rms = 1.0 / np.sqrt(ms)
    y = x * inv_rms
    dot = np.sum(dy * y, axis=-1, keepdims=True)
    return (dy - y * (dot / d)) * inv_rms


def _effective_rank(H: np.ndarray) -> float:
    """Roy-Vetterli effective rank exp(H(sigma)) of a batch of hidden states (B, d)."""
    s = np.linalg.svd(H, compute_uv=False)
    s_sum = np.sum(s)
    if s_sum <= 1e-15:
        return 0.0
    p = s / s_sum
    p = p[p > 1e-15]
    return float(np.exp(-np.sum(p * np.log(p))))


class AdamW:
    """Deterministic AdamW optimizer for NumPy parameter dictionaries."""

    def __init__(
        self,
        params: Dict[str, np.ndarray],
        lr: float = 3e-2,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
        weight_decay: float = 1e-4,
    ) -> None:
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.weight_decay = weight_decay
        self.t = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]) -> None:
        self.t += 1
        bc1 = 1.0 - self.beta1**self.t
        bc2 = 1.0 - self.beta2**self.t
        for k, p in params.items():
            g = grads[k]
            gnorm = np.linalg.norm(g)
            if gnorm > 5.0:
                g = g * (5.0 / gnorm)
            self.m[k] = self.beta1 * self.m[k] + (1.0 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[k] / bc1
            v_hat = self.v[k] / bc2
            p -= self.lr * (m_hat / (np.sqrt(v_hat) + self.eps) + self.weight_decay * p)


class LatentGraphTransformer:
    """Recurrent-depth Graph-Attention Transformer for ProsQA DAG Reasoning.

    Architecture (shared identically across Explicit CoT, Coconut Latent, and Hybrid):
    - Node embedding table E in R^{N x d}
    - Recurrent Graph-Attention Block:
        1. q = h_t @ W_Q                                      (B, d)
        2. scores = (q @ (E @ W_K)^T) / sqrt(d) - b_gate      (B, N)
        3. p_curr = sigmoid(scores)                           (B, N)  [multi-node superposition]
        4. m_next = einsum("bn,bnm->bm", p_curr, adj)         (B, N)  [parallel BFS edge step]
        5. h_{t+1} = RMSNorm(tanh(m_next) @ (E @ W_V))        (B, d)
    - LM head W_lm in R^{N x d} for discrete token logits z = h @ W_lm^T.

    Modes:
    - Explicit CoT: projects h_{t+1} -> W_lm -> argmax -> re-embeds E[y_{t+1}], forcing
      single-path commitment (greedy) or O(b*D) sequential search (backtracking DFS).
    - Coconut Latent: feeds continuous h_{t+1} directly as next input without W_lm
      projection, propagating all b branches simultaneously in continuous superposition.
    """

    def __init__(self, num_nodes: int = 16, d_model: int = 32, seed: int = 0) -> None:
        self.num_nodes = num_nodes
        self.d_model = d_model
        rng = np.random.default_rng(seed)
        scale = 1.0 / np.sqrt(d_model)

        Q, _ = np.linalg.qr(rng.standard_normal((d_model, d_model)))
        E_init = (
            Q[:num_nodes, :] * np.sqrt(d_model)
            if num_nodes <= d_model
            else rng.standard_normal((num_nodes, d_model))
        )

        self.params: Dict[str, np.ndarray] = {
            "E": E_init.copy(),
            "W_Q": rng.standard_normal((d_model, d_model)) * scale,
            "W_K": rng.standard_normal((d_model, d_model)) * scale,
            "W_V": rng.standard_normal((d_model, d_model)) * scale,
            "W_lm": rng.standard_normal((num_nodes, d_model)) * scale,
            "b_gate": np.full((1,), 1.5, dtype=np.float64),
        }

    def copy_params(self) -> Dict[str, np.ndarray]:
        return {k: v.copy() for k, v in self.params.items()}

    def load_params(self, state: Dict[str, np.ndarray]) -> None:
        self.params = {k: v.copy() for k, v in state.items()}

    def _step_forward(
        self, h: np.ndarray, adj: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        E = self.params["E"]
        W_Q = self.params["W_Q"]
        W_K = self.params["W_K"]
        W_V = self.params["W_V"]
        b_gate = self.params["b_gate"]
        inv_sqrt_d = 1.0 / np.sqrt(self.d_model)

        q = h @ W_Q
        K = E @ W_K
        V = E @ W_V

        scores = (q @ K.T) * inv_sqrt_d - b_gate
        scores_clip = np.clip(scores, -30.0, 30.0)
        p_curr = 1.0 / (1.0 + np.exp(-scores_clip))

        m_next = np.einsum("bn,bnm->bm", p_curr, adj)
        m_sat = np.tanh(m_next)
        h_raw = m_sat @ V
        h_next = _rmsnorm(h_raw)

        cache = {
            "h": h,
            "adj": adj,
            "q": q,
            "K": K,
            "V": V,
            "p_curr": p_curr,
            "m_sat": m_sat,
            "h_raw": h_raw,
        }
        return h_next, cache

    def _step_backward(
        self, dh_next: np.ndarray, cache: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]
    ) -> np.ndarray:
        E = self.params["E"]
        W_Q = self.params["W_Q"]
        W_K = self.params["W_K"]
        W_V = self.params["W_V"]
        inv_sqrt_d = 1.0 / np.sqrt(self.d_model)

        h = cache["h"]
        adj = cache["adj"]
        q = cache["q"]
        K = cache["K"]
        V = cache["V"]
        p_curr = cache["p_curr"]
        m_sat = cache["m_sat"]
        h_raw = cache["h_raw"]

        dh_raw = _rmsnorm_backward(h_raw, dh_next)
        dm_sat = dh_raw @ V.T
        dV = m_sat.T @ dh_raw

        grads["W_V"] += E.T @ dV
        grads["E"] += dV @ W_V.T

        dm_next = dm_sat * (1.0 - m_sat * m_sat)
        dp_curr = np.einsum("bm,bnm->bn", dm_next, adj)
        dscores = dp_curr * p_curr * (1.0 - p_curr)
        grads["b_gate"] += np.array([-np.sum(dscores)], dtype=np.float64)

        dq = (dscores @ K) * inv_sqrt_d
        dK = (dscores.T @ q) * inv_sqrt_d

        grads["W_K"] += E.T @ dK
        grads["E"] += dK @ W_K.T
        grads["W_Q"] += h.T @ dq
        return dq @ W_Q.T

    def _batch_tensors(
        self, instances: List[DAGInstance]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        sources = np.array([inst.source for inst in instances], dtype=np.int64)
        adjs = np.stack([inst.adj for inst in instances], axis=0)
        cands = np.array([inst.candidates for inst in instances], dtype=np.int64)
        labels = np.array([inst.label for inst in instances], dtype=np.int64)
        return sources, adjs, cands, labels

    def compute_latent_loss_and_grads(
        self, instances: List[DAGInstance], latent_steps: int
    ) -> Tuple[float, Dict[str, np.ndarray]]:
        """Compute exact end-to-end latent loss and analytical gradients (also used for gradcheck)."""
        sources, adjs, cands, labels = self._batch_tensors(instances)
        B = len(instances)
        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        h = self.params["E"][sources]
        caches = []
        for _ in range(latent_steps):
            h, cache = self._step_forward(h, adjs)
            caches.append(cache)

        W_lm = self.params["W_lm"]
        all_logits = h @ W_lm.T
        pair_logits = np.stack(
            [all_logits[np.arange(B), cands[:, 0]], all_logits[np.arange(B), cands[:, 1]]],
            axis=-1,
        )
        probs = _softmax(pair_logits, axis=-1)
        loss = float(-np.mean(np.log(probs[np.arange(B), labels] + 1e-12)))

        dpair = probs.copy()
        dpair[np.arange(B), labels] -= 1.0
        dpair /= B

        dall_logits = np.zeros_like(all_logits)
        dall_logits[np.arange(B), cands[:, 0]] += dpair[:, 0]
        dall_logits[np.arange(B), cands[:, 1]] += dpair[:, 1]

        grads["W_lm"] += dall_logits.T @ h
        dh = dall_logits @ W_lm

        for cache in reversed(caches):
            dh = self._step_backward(dh, cache, grads)

        np.add.at(grads["E"], sources, dh)
        return loss, grads

    def train_stage0_cot(
        self,
        instances: List[DAGInstance],
        epochs: int = 80,
        lr: float = 4e-2,
    ) -> List[float]:
        """Stage 0 (Explicit CoT supervision): train single-hop transition & LM-head."""
        opt = AdamW(self.params, lr=lr)
        src_list, adj_list, tgt_list = [], [], []
        for inst in instances:
            for u in inst.true_path[:-1]:
                out_mask = inst.adj[u]
                if np.sum(out_mask) > 0:
                    src_list.append(u)
                    adj_list.append(inst.adj)
                    tgt_list.append(out_mask / np.sum(out_mask))
        src_arr = np.array(src_list, dtype=np.int64)
        adj_arr = np.stack(adj_list, axis=0)
        tgt_arr = np.stack(tgt_list, axis=0)
        M = len(src_arr)

        losses: List[float] = []
        for _ in range(epochs):
            grads = {k: np.zeros_like(v) for k, v in self.params.items()}
            h0 = self.params["E"][src_arr]
            h1, cache = self._step_forward(h0, adj_arr)
            logits = h1 @ self.params["W_lm"].T
            probs = _softmax(logits, axis=-1)
            loss = float(-np.mean(np.sum(tgt_arr * np.log(probs + 1e-12), axis=-1)))
            losses.append(loss)

            dlogits = (probs - tgt_arr) / M
            grads["W_lm"] += dlogits.T @ h1
            dh1 = dlogits @ self.params["W_lm"]
            dh0 = self._step_backward(dh1, cache, grads)
            np.add.at(grads["E"], src_arr, dh0)
            opt.step(self.params, grads)
        return losses

    def train_latent_end_to_end(
        self,
        instances: List[DAGInstance],
        latent_steps: int,
        epochs: int = 160,
        lr: float = 3.5e-2,
    ) -> List[float]:
        """Train continuous latent reasoning end-to-end via BPTT through `latent_steps`."""
        opt = AdamW(self.params, lr=lr)
        losses: List[float] = []
        for _ in range(epochs):
            loss, grads = self.compute_latent_loss_and_grads(instances, latent_steps)
            losses.append(loss)
            opt.step(self.params, grads)
        return losses

    def train_coconut_curriculum(
        self,
        instances: List[DAGInstance],
        depth: int,
        stage0_epochs: int = 80,
        stage_epochs: int = 35,
        lr: float = 4e-2,
    ) -> Dict[str, List[float]]:
        """Multi-stage Coconut curriculum:
        Stage 0: Explicit single-hop CoT supervision.
        Stages 2..depth: Gradually replace CoT steps with k continuous latent thoughts.
        """
        history: Dict[str, List[float]] = {}
        history["stage0_cot"] = self.train_stage0_cot(instances, epochs=stage0_epochs, lr=lr)

        for k in range(2, depth + 1):
            if k < depth:
                opt = AdamW(self.params, lr=lr * 0.7)
                sources, adjs, _, _ = self._batch_tensors(instances)
                B = len(instances)
                targets = np.zeros((B, self.num_nodes), dtype=np.float64)
                for i, inst in enumerate(instances):
                    f = np.zeros(self.num_nodes, dtype=np.float64)
                    f[inst.source] = 1.0
                    for _ in range(k):
                        f = (f @ inst.adj > 0.5).astype(np.float64)
                    s_f = np.sum(f)
                    if s_f > 0:
                        targets[i] = f / s_f
                stage_losses = []
                for _ in range(stage_epochs):
                    grads = {name: np.zeros_like(val) for name, val in self.params.items()}
                    h = self.params["E"][sources]
                    caches = []
                    for _s in range(k):
                        h, c = self._step_forward(h, adjs)
                        caches.append(c)
                    logits = h @ self.params["W_lm"].T
                    probs = _softmax(logits, axis=-1)
                    loss = float(-np.mean(np.sum(targets * np.log(probs + 1e-12), axis=-1)))
                    stage_losses.append(loss)
                    dlogits = (probs - targets) / B
                    grads["W_lm"] += dlogits.T @ h
                    dh = dlogits @ self.params["W_lm"]
                    for c in reversed(caches):
                        dh = self._step_backward(dh, c, grads)
                    np.add.at(grads["E"], sources, dh)
                    opt.step(self.params, grads)
                history[f"stage_latent_k{k}"] = stage_losses
            else:
                history[f"stage_latent_k{k}"] = self.train_latent_end_to_end(
                    instances, latent_steps=depth, epochs=stage_epochs * 2, lr=lr * 0.6
                )
        return history

    def evaluate_coconut_latent(
        self, instances: List[DAGInstance], latent_steps: int
    ) -> Dict[str, float]:
        """Evaluate pure continuous latent reasoning (0 intermediate LM-head projections)."""
        sources, adjs, cands, labels = self._batch_tensors(instances)
        B = len(instances)
        h = self.params["E"][sources]
        for _ in range(latent_steps):
            h, _ = self._step_forward(h, adjs)

        all_logits = h @ self.params["W_lm"].T
        pair_logits = np.stack(
            [all_logits[np.arange(B), cands[:, 0]], all_logits[np.arange(B), cands[:, 1]]],
            axis=-1,
        )
        preds = np.argmax(pair_logits, axis=-1)
        acc = float(np.mean(preds == labels))
        return {
            "accuracy": acc,
            "forward_steps": float(latent_steps),
            "lm_head_calls": 1.0,
            "discrete_tokens": 1.0,
        }

    def evaluate_explicit_cot_greedy(
        self, instances: List[DAGInstance], depth: int
    ) -> Dict[str, float]:
        """Evaluate Greedy Explicit Discrete CoT (LM-head + argmax at every step)."""
        B = len(instances)
        correct = 0
        lm_calls = 0
        for inst in instances:
            curr = inst.source
            adj = inst.adj[None, :, :]
            hit_dead_end = False
            for _step in range(depth):
                h = self.params["E"][curr : curr + 1]
                h_next, _ = self._step_forward(h, adj)
                logits = (h_next @ self.params["W_lm"].T)[0]
                lm_calls += 1
                out_neighbors = np.where(inst.adj[curr] > 0.5)[0]
                if len(out_neighbors) == 0:
                    hit_dead_end = True
                    break
                curr = int(out_neighbors[np.argmax(logits[out_neighbors])])

            if not hit_dead_end and curr == inst.candidates[0]:
                pred = 0
            elif not hit_dead_end and curr == inst.candidates[1]:
                pred = 1
            else:
                pred = 0
            if pred == inst.label:
                correct += 1

        return {
            "accuracy": correct / B,
            "forward_steps": float(depth),
            "lm_head_calls": lm_calls / B,
            "discrete_tokens": float(depth + 1),
        }

    def evaluate_explicit_cot_backtracking(
        self, instances: List[DAGInstance], depth: int
    ) -> Dict[str, float]:
        """Evaluate DFS-Backtracking Explicit CoT (accurate, but O(b * D) discrete tokens)."""
        B = len(instances)
        correct = 0
        total_steps = 0
        for inst in instances:
            adj = inst.adj[None, :, :]
            h0 = self.params["E"][inst.source : inst.source + 1]
            h1, _ = self._step_forward(h0, adj)
            logits0 = (h1 @ self.params["W_lm"].T)[0]
            root_neighbors = np.where(inst.adj[inst.source] > 0.5)[0]
            ranked = root_neighbors[np.argsort(-logits0[root_neighbors])]

            found_cand: Optional[int] = None
            steps_used = 0
            for first_hop in ranked:
                curr = int(first_hop)
                steps_used += 1
                for _ in range(1, depth):
                    h = self.params["E"][curr : curr + 1]
                    h_next, _ = self._step_forward(h, adj)
                    logits = (h_next @ self.params["W_lm"].T)[0]
                    steps_used += 1
                    outs = np.where(inst.adj[curr] > 0.5)[0]
                    if len(outs) == 0:
                        break
                    curr = int(outs[np.argmax(logits[outs])])
                if curr == inst.candidates[0]:
                    found_cand = 0
                    break
                if curr == inst.candidates[1]:
                    found_cand = 1
                    break

            pred = found_cand if found_cand is not None else 0
            if pred == inst.label:
                correct += 1
            total_steps += steps_used

        return {
            "accuracy": correct / B,
            "forward_steps": total_steps / B,
            "lm_head_calls": total_steps / B,
            "discrete_tokens": total_steps / B + 1.0,
        }


def superposition_capacity_experiment(
    dims: Tuple[int, ...] = (16, 32, 64, 128),
    frontier_sizes: Tuple[int, ...] = (2, 4, 8, 16, 32, 64),
    num_nodes: int = 256,
    trials: int = 300,
    seed: int = 7,
) -> Dict[str, Dict[str, float]]:
    """Verify the Johnson-Lindenstrauss / Welch SNR bound for latent BFS superposition.

    When h = (1/sqrt(k)) * sum_{v in F} u_v encodes k = |F| active nodes using
    unit-norm isotropic embeddings u_v in R^d:
      SNR = d / k.
    Pairwise retrieval probability is Phi(sqrt(d / (2k - 1))).
    """
    rng = np.random.default_rng(seed)
    results: Dict[str, Dict[str, float]] = {}
    for d in dims:
        U = rng.standard_normal((num_nodes, d))
        U /= np.linalg.norm(U, axis=-1, keepdims=True)
        dim_res: Dict[str, float] = {}
        for k in frontier_sizes:
            if k >= num_nodes // 2:
                continue
            hits = 0
            for _ in range(trials):
                idx = rng.choice(num_nodes, size=k + 1, replace=False)
                frontier = idx[:k]
                neg = idx[k]
                h = np.sum(U[frontier], axis=0) / np.sqrt(k)
                if float(h @ U[frontier[0]]) > float(h @ U[neg]):
                    hits += 1
            dim_res[f"k={k}"] = hits / trials
        results[f"d={d}"] = dim_res
    return results


@dataclass(frozen=True)
class HorizonStabilityPoint:
    horizon: int
    norm_ratio: float
    lyapunov_exp: float
    effective_rank: float
    mean_abs_cosine: float


class LatentRolloutStabilityAnalyzer:
    """Measures Lyapunov drift, norm explosion, and representation collapse over K in {1..32}.

    Compares three recurrent-depth latent feedback rules on a mildly expansive
    recurrent operator (dominant eigenvalue lambda_1 = 1.18, bulk spectrum 0.72..0.95):
    1. `unnormalized`: h_{t+1} = W h_t + 0.10 * tanh(U h_t)
       -> Exponential norm blowup (1.18^K), positive Lyapunov exponent (+0.165),
          and rank-1 representation collapse by K >= 16.
    2. `rmsnorm_only`: h_{t+1} = RMSNorm(W h_t + 0.10 * tanh(U h_t)) * sqrt(d)
       -> Norm strictly bounded at 1.000, BUT dominant eigenvector still causes
          effective rank collapse as K grows to 16..32.
    3. `rmsnorm_residual_anchored`: h_{t+1} = RMSNorm(h_t + 0.15 * tanh(W_orth h_t)) * sqrt(d)
       -> Bounded norm (1.000), near-zero Lyapunov exponent, and high effective rank
          preserved across the entire horizon K=1..32.
    """

    def __init__(self, d_model: int = 64, seed: int = 99) -> None:
        self.d_model = d_model
        rng = np.random.default_rng(seed)

        Q, _ = np.linalg.qr(rng.standard_normal((d_model, d_model)))
        # Symmetric/normal spectrum: 1 dominant expansive mode (1.18), 2nd mode 1.02, bulk 0.72..0.92
        eigs = np.linspace(0.92, 0.72, d_model)
        eigs[0] = 1.18
        eigs[1] = 1.02
        self.W_expansive = (Q * eigs) @ Q.T
        self.U_nonlin = rng.standard_normal((d_model, d_model)) / np.sqrt(d_model)
        self.W_orth = Q

    def _step(self, h: np.ndarray, mode: str) -> np.ndarray:
        if mode == "unnormalized":
            return h @ self.W_expansive.T + 0.10 * np.tanh(h @ self.U_nonlin.T)
        if mode == "rmsnorm_only":
            raw = h @ self.W_expansive.T + 0.10 * np.tanh(h @ self.U_nonlin.T)
            return _rmsnorm(raw) * np.sqrt(self.d_model)
        if mode == "rmsnorm_residual_anchored":
            raw = h + 0.15 * np.tanh(h @ self.W_orth.T)
            return _rmsnorm(raw) * np.sqrt(self.d_model)
        raise ValueError(f"Unknown mode: {mode}")

    def run_sweep(
        self,
        horizons: Tuple[int, ...] = (1, 2, 4, 8, 16, 32),
        batch_size: int = 64,
        eps0: float = 1e-6,
        seed: int = 101,
    ) -> Dict[str, List[HorizonStabilityPoint]]:
        rng = np.random.default_rng(seed)
        h0 = rng.standard_normal((batch_size, self.d_model))
        h0 = _rmsnorm(h0) * np.sqrt(self.d_model)
        delta0 = rng.standard_normal((batch_size, self.d_model))
        delta0 = delta0 / np.linalg.norm(delta0, axis=-1, keepdims=True) * eps0

        max_k = max(horizons)
        out: Dict[str, List[HorizonStabilityPoint]] = {}
        for mode in ("unnormalized", "rmsnorm_only", "rmsnorm_residual_anchored"):
            h = h0.copy()
            h_pert = h0 + delta0
            init_norm = float(np.mean(np.linalg.norm(h0, axis=-1)))
            points: List[HorizonStabilityPoint] = []
            for step in range(1, max_k + 1):
                h = self._step(h, mode)
                h_pert = self._step(h_pert, mode)
                if step in horizons:
                    cur_norm = float(np.mean(np.linalg.norm(h, axis=-1)))
                    norm_ratio = cur_norm / init_norm
                    diff_norm = np.linalg.norm(h_pert - h, axis=-1)
                    lyap = float(np.mean(np.log(np.maximum(diff_norm, 1e-18) / eps0) / step))
                    eff_rank = _effective_rank(h)
                    h_unit = h / np.maximum(np.linalg.norm(h, axis=-1, keepdims=True), 1e-12)
                    gram = np.abs(h_unit @ h_unit.T)
                    mean_abs_cos = (np.sum(gram) - batch_size) / (batch_size * (batch_size - 1))
                    points.append(
                        HorizonStabilityPoint(
                            horizon=step,
                            norm_ratio=norm_ratio,
                            lyapunov_exp=lyap,
                            effective_rank=eff_rank,
                            mean_abs_cosine=float(mean_abs_cos),
                        )
                    )
            out[mode] = points
        return out


class ModularCarryReasoner:
    """Modular arithmetic carry-chain reasoner testing discrete error-correction vs. latent drift.

    Each state x in {0, ..., M-1} has an orthonormal embedding E[x] in R^d.
    Each step (a_t, b_t) applies an approximate neural transition operator
    T_hat = (1 - leak) * P_exact + noise_op (representing realistic finite-precision
    / imperfect layer approximation error in a Transformer executing exact modular carries).

    - Explicit Discrete CoT (`anchor_period = 1`):
      Argmax projection snaps noisy state back to exact E[y_t] every step,
      achieving exact error correction whenever single-step error < margin/2.
    - Pure Continuous Latent (`anchor_period = None`):
      No intermediate snapping -> continuous perturbations compound exponentially/diffusively
      across K steps, collapsing accuracy for K >= 8..16.
    - Hybrid Periodic Discrete-Readout (`anchor_period in {2, 4, 8}`):
      Snaps every `p` steps -> restores high accuracy when p < p_max while eliminating
      (1 - 1/p) of intermediate LM-head projections!
    """

    def __init__(
        self,
        modulus: int = 16,
        d_model: int = 32,
        subspace_noise: float = 0.24,
        signal_decay: float = 0.90,
        seed: int = 2026,
    ) -> None:
        self.modulus = modulus
        self.d_model = d_model
        self.subspace_noise = subspace_noise
        self.signal_decay = signal_decay
        rng = np.random.default_rng(seed)

        Q, _ = np.linalg.qr(rng.standard_normal((d_model, d_model)))
        self.E = Q[:modulus, :].copy()  # (M, d) orthonormal state basis
        self.W_lm = self.E.copy()  # (M, d) tied LM head

        # Build imperfect neural operators inside the M-dim symbolic subspace
        # (mixing probability mass slightly into neighboring/confusable carry states)
        self.operators: Dict[Tuple[int, int], np.ndarray] = {}
        odd_mults = [a for a in range(1, modulus) if np.gcd(a, modulus) == 1]
        for a in odd_mults:
            for b in range(modulus):
                y_idx = np.array([(a * x + b) % modulus for x in range(modulus)])
                # Exact permutation in M-dim symbol space
                P_sym = np.zeros((modulus, modulus), dtype=np.float64)
                P_sym[y_idx, np.arange(modulus)] = 1.0
                # Finite-precision neural approximation error within symbol subspace
                eps_sym = rng.standard_normal((modulus, modulus)) * (
                    subspace_noise / np.sqrt(modulus)
                )
                T_sym = signal_decay * P_sym + eps_sym
                # Lift to d-dimensional embedding space: E^T @ T_sym @ E
                self.operators[(a, b)] = self.E.T @ T_sym @ self.E

    def evaluate(
        self,
        instances: List[ModularChainInstance],
        anchor_period: Optional[int],
        use_rmsnorm: bool = True,
    ) -> Dict[str, float]:
        B = len(instances)
        horizon = instances[0].horizon
        correct = 0
        total_lm_calls = 0

        for inst in instances:
            h = self.E[inst.x0].copy()
            lm_calls = 0
            for t in range(horizon):
                op = self.operators[(int(inst.a_seq[t]), int(inst.b_seq[t]))]
                h = op @ h
                if use_rmsnorm:
                    h = h / np.maximum(np.linalg.norm(h), 1e-12)

                is_last = t == horizon - 1
                should_snap = is_last or (
                    anchor_period is not None and ((t + 1) % anchor_period == 0)
                )
                if should_snap:
                    logits = self.W_lm @ h
                    pred_sym = int(np.argmax(logits))
                    lm_calls += 1
                    if not is_last:
                        h = self.E[pred_sym].copy()
                    else:
                        if pred_sym == int(inst.states[-1]):
                            correct += 1
            total_lm_calls += lm_calls

        return {
            "accuracy": correct / B,
            "horizon": float(horizon),
            "lm_head_calls": total_lm_calls / B,
            "lm_head_savings_pct": (1.0 - (total_lm_calls / B) / horizon) * 100.0,
        }
