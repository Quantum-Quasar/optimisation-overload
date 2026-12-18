"""Core algorithms, exact coupled-sequence oracle, and KV-cache attention parity
for `diffusion-llm-parallel-decode/`.

Implements:
1. Exact Block-Causal + Intra-Block Bidirectional Attention with Frozen Prefix KV
   Cache (FP64 numerical parity check against full recomputation).
2. Exact Coupled-Chain Sequence Oracle (exact forward-backward belief propagation
   for arbitrary masked/unmasked subsets) supporting:
   - Low-coupling prose/boilerplate spans
   - Strongly coupled arithmetic carry-propagation chains (deterministic & stochastic Markov)
   - Asymmetric code-syntax / bracket-binding pairs (80/20 branch priors)
3. Decoding Algorithms:
   - Autoregressive (exact sequential baseline, KL = 0)
   - KVBlock-ConfDiff (novel: exact prefix KV freezing + MI-gated parallel unmasking)
   - Hybrid-DiffAR (novel: span-coupling-triggered fallback to AR/EAGLE on high-coupling spans)
   - Dead Ends:
     * Aggressive-Parallel-Unmask (fixed k=4 parallel unmasking without coupling guard)
     * Naive-Confidence-NoMI (confidence threshold without entropy/MI coupling guard)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple
import math
import numpy as np


# ---------------------------------------------------------------------------
# 1. Exact Prefix KV-Cache Freezing Parity (Block-Causal + Intra-Block Bidir)
# ---------------------------------------------------------------------------


def _softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x_max = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - x_max)
    return e / np.sum(e, axis=axis, keepdims=True)


def full_block_causal_attention(
    Q: np.ndarray,
    K: np.ndarray,
    V: np.ndarray,
    block_size: int,
) -> np.ndarray:
    """Reference full-sequence block-causal attention (recomputed from scratch).

    Tokens in block m attend causally to all tokens in blocks 0..m-1 and
    bidirectionally to all tokens inside block m.
    Shapes: Q, K, V in (L, d_h) float64.
    """
    L, d_h = Q.shape
    scale = 1.0 / math.sqrt(d_h)
    scores = (Q @ K.T) * scale

    idx = np.arange(L)
    block_id = idx // block_size
    allowed = block_id[None, :] <= block_id[:, None]
    masked_scores = np.where(allowed, scores, -1e30)
    probs = _softmax(masked_scores, axis=-1)
    return probs @ V


def frozen_prefix_block_attention(
    Q_blocks: Sequence[np.ndarray],
    K_blocks: Sequence[np.ndarray],
    V_blocks: Sequence[np.ndarray],
) -> np.ndarray:
    """Incremental semi-autoregressive block attention with exact prefix KV freezing."""
    outs: List[np.ndarray] = []
    K_cache: Optional[np.ndarray] = None
    V_cache: Optional[np.ndarray] = None

    for Q_m, K_m, V_m in zip(Q_blocks, K_blocks, V_blocks):
        d_h = Q_m.shape[1]
        scale = 1.0 / math.sqrt(d_h)
        if K_cache is None:
            K_eff = K_m
            V_eff = V_m
        else:
            K_eff = np.concatenate([K_cache, K_m], axis=0)
            V_eff = np.concatenate([V_cache, V_m], axis=0)

        scores = (Q_m @ K_eff.T) * scale
        probs = _softmax(scores, axis=-1)
        outs.append(probs @ V_eff)

        K_cache = K_eff
        V_cache = V_eff

    return np.concatenate(outs, axis=0)


def verify_prefix_kv_freezing_parity(
    seq_len: int = 256,
    block_size: int = 32,
    d_head: int = 64,
    seed: int = 20261218,
) -> float:
    """Verify exact FP64 numerical parity between frozen-prefix block attention and
    full-matrix reference block-causal attention."""
    assert seq_len % block_size == 0
    rng = np.random.default_rng(seed)
    Q = rng.standard_normal((seq_len, d_head)).astype(np.float64)
    K = rng.standard_normal((seq_len, d_head)).astype(np.float64)
    V = rng.standard_normal((seq_len, d_head)).astype(np.float64)

    ref = full_block_causal_attention(Q, K, V, block_size=block_size)
    n_blocks = seq_len // block_size
    Q_blocks = [Q[i * block_size : (i + 1) * block_size] for i in range(n_blocks)]
    K_blocks = [K[i * block_size : (i + 1) * block_size] for i in range(n_blocks)]
    V_blocks = [V[i * block_size : (i + 1) * block_size] for i in range(n_blocks)]
    inc = frozen_prefix_block_attention(Q_blocks, K_blocks, V_blocks)

    return float(np.max(np.abs(ref - inc)))


# ---------------------------------------------------------------------------
# 2. Exact Coupled-Chain Sequence Oracle (Forward-Backward Belief Propagation)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ChainFactorModel:
    """Exact discrete chain graphical model over length W and vocabulary V."""

    unary: np.ndarray      # (W, V) positive potentials
    pairwise: np.ndarray   # (W - 1, V, V) positive potentials
    name: str = "chain"

    @property
    def W(self) -> int:
        return int(self.unary.shape[0])

    @property
    def V(self) -> int:
        return int(self.unary.shape[1])

    def _effective_unary(self, obs: Dict[int, int]) -> np.ndarray:
        u = self.unary.copy()
        for pos, val in obs.items():
            row = np.zeros(self.V, dtype=np.float64)
            row[val] = u[pos, val]
            u[pos] = row
        return u

    def _forward_backward(
        self, obs: Dict[int, int]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        """Exact normalized forward-backward messages in FP64."""
        W, V = self.W, self.V
        u = self._effective_unary(obs)

        alpha = np.zeros((W, V), dtype=np.float64)
        scales = np.zeros(W, dtype=np.float64)

        alpha[0] = u[0]
        s0 = float(np.sum(alpha[0]))
        if s0 <= 0.0:
            return alpha, np.zeros((W, V)), scales, -math.inf
        scales[0] = s0
        alpha[0] /= s0

        for i in range(1, W):
            msg = alpha[i - 1] @ self.pairwise[i - 1]
            alpha[i] = msg * u[i]
            si = float(np.sum(alpha[i]))
            if si <= 0.0:
                return alpha, np.zeros((W, V)), scales, -math.inf
            scales[i] = si
            alpha[i] /= si

        beta = np.zeros((W, V), dtype=np.float64)
        beta[W - 1] = 1.0
        for i in range(W - 2, -1, -1):
            msg = self.pairwise[i] @ (u[i + 1] * beta[i + 1])
            beta[i] = msg / scales[i + 1]

        log_Z = float(np.sum(np.log(scales)))
        return alpha, beta, scales, log_Z

    def log_partition(self, obs: Optional[Dict[int, int]] = None) -> float:
        _, _, _, log_Z = self._forward_backward({} if obs is None else obs)
        return log_Z

    def log_prob(self, seq: Sequence[int]) -> float:
        """Exact log p(x_0, ..., x_{W-1})."""
        log_Z = self.log_partition()
        val = 0.0
        for i in range(self.W):
            u_iv = float(self.unary[i, seq[i]])
            if u_iv <= 0.0:
                return -math.inf
            val += math.log(u_iv)
        for i in range(self.W - 1):
            p_ij = float(self.pairwise[i, seq[i], seq[i + 1]])
            if p_ij <= 0.0:
                return -math.inf
            val += math.log(p_ij)
        return val - log_Z

    def conditional_marginals(self, obs: Dict[int, int]) -> np.ndarray:
        """Exact p(x_i | x_obs) for all i in 0..W-1, shape (W, V)."""
        alpha, beta, _, log_Z = self._forward_backward(obs)
        if not math.isfinite(log_Z):
            raise ValueError("Conditioning on zero-probability assignment")
        marg = alpha * beta
        marg /= np.sum(marg, axis=-1, keepdims=True)
        return marg

    def exact_mi_from_position(
        self, pos: int, targets: Sequence[int], obs: Dict[int, int], marg: np.ndarray
    ) -> Dict[int, float]:
        """Exact conditional mutual information I(X_pos; X_j | x_obs) for j in targets."""
        p_i = marg[pos]
        cond_margs = np.zeros((self.V, self.W, self.V), dtype=np.float64)
        for v in range(self.V):
            if p_i[v] > 1e-15:
                obs_v = dict(obs)
                obs_v[pos] = v
                cond_margs[v] = self.conditional_marginals(obs_v)
        out: Dict[int, float] = {}
        for j in targets:
            p_j = marg[j]
            val = 0.0
            for v in range(self.V):
                if p_i[v] <= 1e-15:
                    continue
                p_j_given_v = cond_margs[v, j]
                for u in range(self.V):
                    p_joint = p_i[v] * p_j_given_v[u]
                    if p_joint > 1e-15 and p_j[u] > 1e-15:
                        val += p_joint * math.log(p_joint / (p_i[v] * p_j[u]))
            out[j] = max(0.0, val)
        return out

    def exact_adjacent_mi(self, obs: Dict[int, int]) -> List[float]:
        """Exact adjacent conditional mutual information I(X_i; X_{i+1} | x_obs) in O(W*V^2)
        directly from forward-backward messages (no repeated forward-backward passes!)."""
        alpha, beta, scales, log_Z = self._forward_backward(obs)
        if not math.isfinite(log_Z):
            raise ValueError("Conditioning on zero-probability assignment")
        u = self._effective_unary(obs)
        marg = alpha * beta
        marg /= np.sum(marg, axis=-1, keepdims=True)
        adj_mi: List[float] = []
        for i in range(self.W - 1):
            # Exact pairwise marginal p(x_i, x_{i+1} | obs)
            joint = (alpha[i][:, None] * self.pairwise[i] * (u[i + 1] * beta[i + 1])[None, :])
            joint /= np.sum(joint)
            p_i = marg[i]
            p_j = marg[i + 1]
            val = 0.0
            for a in range(self.V):
                for b in range(self.V):
                    if joint[a, b] > 1e-15 and p_i[a] > 1e-15 and p_j[b] > 1e-15:
                        val += joint[a, b] * math.log(joint[a, b] / (p_i[a] * p_j[b]))
            adj_mi.append(max(0.0, val))
        return adj_mi

    def sample_exact_ar(self, rng: np.random.Generator) -> List[int]:
        """Sample exactly from p(x_0, ..., x_{W-1}) autoregressively (KL = 0)."""
        obs: Dict[int, int] = {}
        seq: List[int] = []
        for i in range(self.W):
            marg = self.conditional_marginals(obs)[i]
            tok = int(rng.choice(self.V, p=marg))
            obs[i] = tok
            seq.append(tok)
        return seq


def make_prose_block_model(W: int = 16, V: int = 4, seed: int = 101) -> ChainFactorModel:
    """Low-coupling prose/boilerplate span: sharp peaked marginals + weak coupling."""
    rng = np.random.default_rng(seed)
    unary = np.zeros((W, V), dtype=np.float64)
    for i in range(W):
        dom = int(rng.integers(0, V))
        probs = np.full(V, 0.04, dtype=np.float64)
        probs[dom] = 0.88
        unary[i] = probs
    pairwise = np.ones((W - 1, V, V), dtype=np.float64)
    for i in range(W - 1):
        pairwise[i] = np.exp(0.15 * np.eye(V, dtype=np.float64))
    return ChainFactorModel(unary=unary, pairwise=pairwise, name="prose_low_coupling")


def make_carry_chain_model(
    W: int = 16,
    V: int = 2,
    eps_noise: float = 1e-6,
    prior_skew: float = 0.5,
) -> ChainFactorModel:
    """Strongly coupled arithmetic carry-propagation chain."""
    unary = np.ones((W, V), dtype=np.float64)
    unary[0, 0] = prior_skew
    unary[0, 1] = 1.0 - prior_skew
    pairwise = np.full((W - 1, V, V), eps_noise, dtype=np.float64)
    for i in range(W - 1):
        for v in range(V):
            pairwise[i, v, v] = 1.0
    return ChainFactorModel(unary=unary, pairwise=pairwise, name="carry_chain")


def make_asymmetric_syntax_pairs_model(
    W: int = 16,
    prior_high: float = 0.80,
    eps_noise: float = 1e-6,
) -> ChainFactorModel:
    """Asymmetric code-syntax / bracket-binding model (W/2 strongly coupled pairs).

    Each pair (2k, 2k+1) has symmetric unary potentials [sqrt(p), sqrt(1-p)] so
    BOTH tokens have identical marginal confidence p = prior_high (e.g. 0.80 >= 0.75),
    while P(0,1) = P(1,0) ~ 0. Exposes the exact failure of Naive-Confidence-NoMI
    and Aggressive-Parallel-Unmask!
    """
    assert W % 2 == 0
    V = 2
    unary = np.ones((W, V), dtype=np.float64)
    pairwise = np.ones((W - 1, V, V), dtype=np.float64)
    s0 = math.sqrt(prior_high)
    s1 = math.sqrt(1.0 - prior_high)
    for k in range(W // 2):
        i = 2 * k
        unary[i] = [s0, s1]
        unary[i + 1] = [s0, s1]
        pairwise[i] = np.array([[1.0, eps_noise], [eps_noise, 1.0]], dtype=np.float64)
        if i + 1 < W - 1:
            pairwise[i + 1] = np.ones((V, V), dtype=np.float64)
    return ChainFactorModel(unary=unary, pairwise=pairwise, name="asymmetric_syntax_pairs")


def is_carry_chain_valid(seq: Sequence[int]) -> bool:
    return all(seq[i] == seq[i + 1] for i in range(len(seq) - 1))


def is_syntax_pairs_valid(seq: Sequence[int]) -> bool:
    return all(seq[2 * k] == seq[2 * k + 1] for k in range(len(seq) // 2))


# ---------------------------------------------------------------------------
# 3. Decoding Algorithms
# ---------------------------------------------------------------------------


@dataclass
class DecodeTrace:
    tokens: List[int]
    steps: int
    nll: float
    exact_match: bool
    used_ar_fallback: bool
    mean_step_mi_sum: float
    tokens_per_step: float


def decode_autoregressive(
    model: ChainFactorModel,
    rng: np.random.Generator,
    validity_fn=None,
) -> DecodeTrace:
    """Exact autoregressive decoding (KL = 0, 1 token/step)."""
    seq = model.sample_exact_ar(rng)
    nll = -model.log_prob(seq)
    em = True if validity_fn is None else bool(validity_fn(seq))
    return DecodeTrace(
        tokens=seq,
        steps=model.W,
        nll=nll,
        exact_match=em,
        used_ar_fallback=True,
        mean_step_mi_sum=0.0,
        tokens_per_step=1.0,
    )


def decode_aggressive_parallel(
    model: ChainFactorModel,
    rng: np.random.Generator,
    k_parallel: int = 4,
    validity_fn=None,
) -> DecodeTrace:
    """Dead End: Unconditional parallel unmasking of k tokens per step without
    coupling guard (factorized product of marginals)."""
    obs: Dict[int, int] = {}
    steps = 0
    remaining = list(range(model.W))

    while remaining:
        marg = model.conditional_marginals(obs)
        confs = [(float(np.max(marg[i])), i) for i in remaining]
        confs.sort(key=lambda x: (-x[0], x[1]))
        chosen = [i for _, i in confs[:k_parallel]]

        for i in chosen:
            obs[i] = int(rng.choice(model.V, p=marg[i]))
            remaining.remove(i)
        steps += 1

    seq = [obs[i] for i in range(model.W)]
    nll = -model.log_prob(seq)
    em = True if validity_fn is None else bool(validity_fn(seq))
    return DecodeTrace(
        tokens=seq,
        steps=steps,
        nll=nll,
        exact_match=em,
        used_ar_fallback=False,
        mean_step_mi_sum=0.0,
        tokens_per_step=model.W / steps,
    )


def decode_naive_confidence_no_mi(
    model: ChainFactorModel,
    rng: np.random.Generator,
    tau_conf: float = 0.75,
    validity_fn=None,
) -> DecodeTrace:
    """Dead End: Naive confidence-threshold parallel unmasking (c_i >= tau_conf)
    WITHOUT mutual-information / coupling guard."""
    obs: Dict[int, int] = {}
    steps = 0
    remaining = list(range(model.W))

    while remaining:
        marg = model.conditional_marginals(obs)
        confs = [(float(np.max(marg[i])), i) for i in remaining]
        confs.sort(key=lambda x: (-x[0], x[1]))

        chosen = [i for c, i in confs if c >= tau_conf]
        if not chosen:
            chosen = [confs[0][1]]

        for i in chosen:
            obs[i] = int(rng.choice(model.V, p=marg[i]))
            remaining.remove(i)
        steps += 1

    seq = [obs[i] for i in range(model.W)]
    nll = -model.log_prob(seq)
    em = True if validity_fn is None else bool(validity_fn(seq))
    return DecodeTrace(
        tokens=seq,
        steps=steps,
        nll=nll,
        exact_match=em,
        used_ar_fallback=False,
        mean_step_mi_sum=0.0,
        tokens_per_step=model.W / steps,
    )


def decode_kvblock_confdiff(
    model: ChainFactorModel,
    rng: np.random.Generator,
    tau_conf: float = 0.70,
    eps_mi: float = 0.05,
    max_k: int = 8,
    validity_fn=None,
) -> DecodeTrace:
    """Novel Algorithm 1: `KVBlock-ConfDiff`.

    Semi-autoregressive block diffusion with exact prefix KV freezing and
    mutual-information-gated greedy parallel unmasking:
      1. Always selects the highest-confidence masked token i* (strict progress: S_b <= W).
      2. Greedily adds candidate j with c_j >= tau_conf iff adding j keeps the
         cumulative pairwise MI among simultaneously unmasked tokens <= eps_mi
         and |U_s| <= max_k.
    """
    obs: Dict[int, int] = {}
    steps = 0
    mi_sums: List[float] = []
    remaining = list(range(model.W))

    while remaining:
        marg = model.conditional_marginals(obs)
        confs = [(float(np.max(marg[i])), i) for i in remaining]
        confs.sort(key=lambda x: (-x[0], x[1]))

        first = confs[0][1]
        chosen = [first]
        cum_mi = 0.0

        # Only compute exact pairwise MI if there are additional confidence-eligible candidates
        eligible = [j for c, j in confs[1:] if c >= tau_conf]
        if eligible and max_k > 1:
            # Lazily cache MI rows only for tokens added to `chosen`
            mi_cache: Dict[int, Dict[int, float]] = {
                first: model.exact_mi_from_position(first, eligible, obs, marg)
            }
            for j in eligible:
                if len(chosen) >= max_k:
                    break
                added_mi = sum(mi_cache[u].get(j, 0.0) for u in chosen)
                if cum_mi + added_mi <= eps_mi:
                    chosen.append(j)
                    cum_mi += added_mi
                    # Populate MI from newly added token to remaining eligible candidates
                    rem_elig = [e for e in eligible if e not in chosen]
                    if rem_elig and len(chosen) < max_k:
                        mi_cache[j] = model.exact_mi_from_position(j, rem_elig, obs, marg)

        mi_sums.append(cum_mi)
        for i in chosen:
            obs[i] = int(rng.choice(model.V, p=marg[i]))
            remaining.remove(i)
        steps += 1

    seq = [obs[i] for i in range(model.W)]
    nll = -model.log_prob(seq)
    em = True if validity_fn is None else bool(validity_fn(seq))
    return DecodeTrace(
        tokens=seq,
        steps=steps,
        nll=nll,
        exact_match=em,
        used_ar_fallback=False,
        mean_step_mi_sum=float(np.mean(mi_sums)) if mi_sums else 0.0,
        tokens_per_step=model.W / steps,
    )


def estimate_block_coupling_density(model: ChainFactorModel) -> float:
    """Estimate span coupling density = mean adjacent conditional mutual information
    at step 0 (empty block observation) in O(W*V^2)."""
    if model.W <= 1:
        return 0.0
    return float(np.mean(model.exact_adjacent_mi({})))


def decode_hybrid_diff_ar(
    model: ChainFactorModel,
    rng: np.random.Generator,
    rho_crit: float = 0.15,
    tau_conf: float = 0.70,
    eps_mi: float = 0.05,
    max_k: int = 8,
    validity_fn=None,
) -> DecodeTrace:
    """Novel Algorithm 2: `Hybrid-DiffAR`.

    Measures the active block's coupling density rho_MI:
      - If rho_MI > rho_crit (high-coupling span: carry chain / nested syntax):
        hands off the exact frozen prefix KV cache to causal AR / EAGLE-3 (KL = 0).
      - Otherwise (low/moderate-coupling span: prose / boilerplate):
        runs `KVBlock-ConfDiff` parallel block unmasking (zero draft-model overhead).
    """
    rho = estimate_block_coupling_density(model)
    if rho > rho_crit:
        return decode_autoregressive(model, rng, validity_fn=validity_fn)
    return decode_kvblock_confdiff(
        model,
        rng,
        tau_conf=tau_conf,
        eps_mi=eps_mi,
        max_k=max_k,
        validity_fn=validity_fn,
    )


def exact_pair_factorized_kl_and_error(p00: float) -> Dict[str, float]:
    """Exact analytic calculation for a coupled binary pair P(0,0)=p00, P(1,1)=1-p00."""
    p11 = 1.0 - p00
    h = 0.0
    if p00 > 0.0:
        h -= p00 * math.log(p00)
    if p11 > 0.0:
        h -= p11 * math.log(p11)
    off_diag_err = 2.0 * p00 * p11
    return {
        "p00": p00,
        "p11": p11,
        "marginal_confidence": max(p00, p11),
        "mutual_information_nats": h,
        "factorized_kl_nats": h,
        "exact_tvd": off_diag_err,
        "off_diagonal_error_prob": off_diag_err,
        "legal_exact_match_prob": 1.0 - off_diag_err,
    }
