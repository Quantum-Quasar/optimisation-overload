"""Controlled autoregressive token+EOS preference-learning environment.

Models a contextual categorical token+EOS policy pi_theta(v | x) = softmax(W x + b)
over V=10 token classes (9 content classes + 1 <EOS> token) with decoding budget L_max=192.

Properties:
- Exact sequence log-probability: log pi_theta(y | x) = c(y)^T log pi_theta(. | x),
  where sum(c(y)) = L(y) (L-1 content tokens + 1 <EOS> token).
- Exact expected generated response length under max_new_tokens=L_max:
      E_{y ~ pi_theta}[min(L, L_max) | x] = (1 - (1 - pi_theta(EOS | x))^L_max) / pi_theta(EOS | x).
- Exact per-token true quality of generated responses:
      Q*(pi_theta; x) = sum_{v < EOS} pi_theta(v | x) * q_v(x) / (1 - pi_theta(EOS | x)).
- Exact closed-form per-token KL divergence: D_KL(pi_theta(. | x) || pi_ref(. | x)).
- Controllable label noise eta in [0, 0.5), length-bias confounding, high shared-token
  overlap (naturally inducing softmax likelihood displacement), and off-policy shift.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


VOCAB_SIZE = 10
EOS_IDX = 9
PROMPT_DIM = 12
MAX_GEN_LEN = 192

# Base true per-token quality weights for content tokens 0..8 (EOS=9 has no content quality).
# 0,1: concise high-quality reasoning
# 2,3: helpful factual detail
# 4,5: shared SFT boilerplate / neutral discourse
# 6,7: verbose filler / padding (slightly negative per-token quality)
# 8:   subtle error / hallucination
BASE_TOKEN_QUALITY = np.array(
    [2.2, 1.7, 1.0, 0.7, 0.05, 0.0, -0.35, -0.45, -2.4, 0.0],
    dtype=np.float64,
)

# Reference SFT logits bias: realistic SFT puts substantial mass on boilerplate (4,5)
# and moderate mass on factual/filler, with P(EOS) ~ 0.036 => mean length ~ 27 tokens.
REF_LOGIT_BIAS = np.array(
    [-0.9, -0.7, -0.2, -0.1, 0.95, 0.85, 0.15, 0.05, -0.6, -1.65],
    dtype=np.float64,
)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    exp_x = np.exp(shifted)
    return exp_x / np.sum(exp_x, axis=-1, keepdims=True)


def log_softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise log-softmax."""
    shifted = logits - np.max(logits, axis=-1, keepdims=True)
    log_z = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    return shifted - log_z


def expected_truncated_length(p_eos: np.ndarray, max_len: int = MAX_GEN_LEN) -> np.ndarray:
    """Exact expected length E[min(L, max_len)] for geometric stop prob p_eos."""
    p = np.clip(p_eos, 0.0, 1.0)
    # Safe handling as p -> 0: limit is max_len
    return np.where(
        p > 1e-7,
        (1.0 - np.power(1.0 - p, max_len)) / np.maximum(p, 1e-12),
        float(max_len),
    )


@dataclass(frozen=True)
class PolicyParams:
    """Linear contextual policy parameters: logits(x) = x @ W.T + b."""
    W: np.ndarray  # shape (VOCAB_SIZE, PROMPT_DIM)
    b: np.ndarray  # shape (VOCAB_SIZE,)

    def copy(self) -> "PolicyParams":
        return PolicyParams(W=self.W.copy(), b=self.b.copy())


@dataclass(frozen=True)
class PreferenceDataset:
    """Batch of preference pairs (x, y_w, y_l) with token-count representations."""
    prompts: np.ndarray      # (N, PROMPT_DIM)
    c_w: np.ndarray          # (N, VOCAB_SIZE) token counts of observed chosen response
    c_l: np.ndarray          # (N, VOCAB_SIZE) token counts of observed rejected response
    len_w: np.ndarray        # (N,) integer lengths = sum(c_w, axis=1)
    len_l: np.ndarray        # (N,) integer lengths = sum(c_l, axis=1)
    is_flipped: np.ndarray   # (N,) bool: True if label was corrupted by noise
    true_q_w: np.ndarray     # (N,) true per-token quality of observed y_w
    true_q_l: np.ndarray     # (N,) true per-token quality of observed y_l


@dataclass(frozen=True)
class GroupDataset:
    """Batch of group rollouts (x, {y_1..y_G}, {r_1..r_G}) for GRPO / Dr.GRPO."""
    prompts: np.ndarray         # (N, PROMPT_DIM)
    c_group: np.ndarray         # (N, G, VOCAB_SIZE)
    len_group: np.ndarray       # (N, G)
    rewards: np.ndarray         # (N, G) observed (possibly noisy + length-confounded) rewards
    true_qualities: np.ndarray  # (N, G) true per-token qualities
    old_log_probs: np.ndarray   # (N, G) behavior policy sequence log-probs


class PreferenceEnv:
    """Controlled preference-learning environment with exact analytical metrics."""

    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        # Context-dependent quality projection Q_mat: (VOCAB_SIZE, PROMPT_DIM)
        self.Q_mat = self.rng.normal(0.0, 0.85, size=(VOCAB_SIZE, PROMPT_DIM))
        self.Q_mat[EOS_IDX, :] = 0.0

        # Reference SFT policy parameters (weakly aligned with true quality)
        W_ref = 0.15 * self.Q_mat + self.rng.normal(0.0, 0.15, size=(VOCAB_SIZE, PROMPT_DIM))
        W_ref[EOS_IDX, :] = self.rng.normal(0.0, 0.05, size=(PROMPT_DIM,))
        b_ref = REF_LOGIT_BIAS.copy()
        self.ref_params = PolicyParams(W=W_ref, b=b_ref)

    def logits(self, params: PolicyParams, prompts: np.ndarray) -> np.ndarray:
        """Compute token logits of shape (N, VOCAB_SIZE)."""
        return prompts @ params.W.T + params.b[None, :]

    def log_probs(self, params: PolicyParams, prompts: np.ndarray) -> np.ndarray:
        """Compute token log-probabilities of shape (N, VOCAB_SIZE)."""
        return log_softmax(self.logits(params, prompts))

    def probs(self, params: PolicyParams, prompts: np.ndarray) -> np.ndarray:
        """Compute token probabilities of shape (N, VOCAB_SIZE)."""
        return softmax(self.logits(params, prompts))

    def token_qualities(self, prompts: np.ndarray) -> np.ndarray:
        """True per-token quality q_v(x) of shape (N, VOCAB_SIZE)."""
        q = BASE_TOKEN_QUALITY[None, :] + prompts @ self.Q_mat.T
        q[:, EOS_IDX] = 0.0
        return q

    def response_true_quality(self, prompts: np.ndarray, counts: np.ndarray) -> np.ndarray:
        """Exact per-token true quality of responses (excluding EOS token)."""
        q = self.token_qualities(prompts)
        content_counts = counts[:, :EOS_IDX]
        content_len = np.maximum(np.sum(content_counts, axis=1), 1.0)
        return np.sum(content_counts * q[:, :EOS_IDX], axis=1) / content_len

    def sample_prompts(self, n: int, rng: np.random.Generator, ood_shift: float = 0.0) -> np.ndarray:
        """Sample normalized prompts; ood_shift > 0 shifts context distribution."""
        x = rng.normal(ood_shift, 1.0, size=(n, PROMPT_DIM))
        norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-12
        return x / norms

    def _sample_response_counts(
        self,
        probs: np.ndarray,
        lengths: np.ndarray,
        rng: np.random.Generator,
        extra_filler: np.ndarray | None = None,
    ) -> np.ndarray:
        """Sample content token counts of length L-1 plus 1 EOS token."""
        n = probs.shape[0]
        content_p = probs[:, :EOS_IDX].copy()
        if extra_filler is not None:
            content_p[:, 6] += extra_filler
            content_p[:, 7] += extra_filler
            content_p[:, 4] += 0.5 * extra_filler
        content_p = content_p / np.sum(content_p, axis=1, keepdims=True)

        counts = np.zeros((n, VOCAB_SIZE), dtype=np.float64)
        for i in range(n):
            content_len = max(int(lengths[i]) - 1, 1)
            counts[i, :EOS_IDX] = rng.multinomial(content_len, content_p[i])
            counts[i, EOS_IDX] = 1.0
        return counts

    def generate_preference_dataset(
        self,
        n: int,
        noise_eta: float = 0.0,
        length_bias: float = 0.0,
        off_policy_shift: float = 0.0,
        shared_overlap: float = 0.45,
        seed: int = 100,
    ) -> PreferenceDataset:
        """Generate controlled preference pairs (x, y_w, y_l)."""
        rng = np.random.default_rng(seed)
        prompts = self.sample_prompts(n, rng, ood_shift=off_policy_shift)

        ref_logits = self.logits(self.ref_params, prompts)
        beh_logits = ref_logits.copy()
        if off_policy_shift > 0.0:
            beh_logits[:, 6] += 0.6 * off_policy_shift
            beh_logits[:, 7] += 0.5 * off_policy_shift
            beh_logits[:, 0] -= 0.3 * off_policy_shift
        beh_probs = softmax(beh_logits)

        if length_bias > 0.0:
            len_a = rng.integers(14, 34, size=n)
            len_b = rng.integers(45, 95, size=n)
            swap_ab = rng.random(n) < 0.5
            len_1 = np.where(swap_ab, len_b, len_a)
            len_2 = np.where(swap_ab, len_a, len_b)
        else:
            len_1 = rng.integers(18, 42, size=n)
            len_2 = rng.integers(18, 42, size=n)

        q_tok = self.token_qualities(prompts)
        logits_1 = beh_logits + 0.35 * q_tok + rng.normal(0.0, 0.25, size=beh_logits.shape)
        logits_2 = beh_logits - 0.35 * q_tok + rng.normal(0.0, 0.25, size=beh_logits.shape)
        p_1 = softmax(logits_1)
        p_2 = softmax(logits_2)

        min_len = np.minimum(len_1, len_2)
        shared_len = np.maximum((shared_overlap * (min_len - 1)).astype(int), 1)
        shared_p = np.zeros_like(beh_probs)
        shared_p[:, 4] = 0.52
        shared_p[:, 5] = 0.48
        c_shared = np.zeros((n, VOCAB_SIZE), dtype=np.float64)
        for i in range(n):
            c_shared[i, :EOS_IDX] = rng.multinomial(int(shared_len[i]), shared_p[i, :EOS_IDX])

        extra_1 = np.where(len_1 > 40, 0.15 * length_bias, 0.0)
        extra_2 = np.where(len_2 > 40, 0.15 * length_bias, 0.0)
        rem_1 = np.maximum(len_1 - shared_len, 2)
        rem_2 = np.maximum(len_2 - shared_len, 2)

        c_1 = c_shared + self._sample_response_counts(p_1, rem_1, rng, extra_filler=extra_1)
        c_2 = c_shared + self._sample_response_counts(p_2, rem_2, rng, extra_filler=extra_2)

        true_q_1 = self.response_true_quality(prompts, c_1)
        true_q_2 = self.response_true_quality(prompts, c_2)

        l1 = np.sum(c_1, axis=1)
        l2 = np.sum(c_2, axis=1)
        score_1 = true_q_1 + length_bias * 0.045 * l1
        score_2 = true_q_2 + length_bias * 0.045 * l2

        first_wins = score_1 >= score_2
        c_w = np.where(first_wins[:, None], c_1, c_2)
        c_l = np.where(first_wins[:, None], c_2, c_1)
        q_w = np.where(first_wins, true_q_1, true_q_2)
        q_l = np.where(first_wins, true_q_2, true_q_1)

        is_flipped = rng.random(n) < noise_eta
        c_w_obs = np.where(is_flipped[:, None], c_l, c_w)
        c_l_obs = np.where(is_flipped[:, None], c_w, c_l)
        q_w_obs = np.where(is_flipped, q_l, q_w)
        q_l_obs = np.where(is_flipped, q_w, q_l)

        return PreferenceDataset(
            prompts=prompts,
            c_w=c_w_obs,
            c_l=c_l_obs,
            len_w=np.sum(c_w_obs, axis=1),
            len_l=np.sum(c_l_obs, axis=1),
            is_flipped=is_flipped,
            true_q_w=q_w_obs,
            true_q_l=q_l_obs,
        )

    def generate_group_dataset(
        self,
        n: int,
        group_size: int = 8,
        noise_eta: float = 0.0,
        length_bias: float = 0.0,
        off_policy_shift: float = 0.0,
        seed: int = 200,
    ) -> GroupDataset:
        """Generate group rollouts (x, {y_1..y_G}, {r_1..r_G}) for GRPO / Dr.GRPO."""
        rng = np.random.default_rng(seed)
        prompts = self.sample_prompts(n, rng, ood_shift=off_policy_shift)

        ref_logits = self.logits(self.ref_params, prompts)
        beh_logits = ref_logits.copy()
        if off_policy_shift > 0.0:
            beh_logits[:, 6] += 0.6 * off_policy_shift
            beh_logits[:, 7] += 0.5 * off_policy_shift
            beh_logits[:, 0] -= 0.3 * off_policy_shift
        beh_log_p = log_softmax(beh_logits)
        q_tok = self.token_qualities(prompts)

        c_group = np.zeros((n, group_size, VOCAB_SIZE), dtype=np.float64)
        len_group = np.zeros((n, group_size), dtype=np.float64)
        true_qualities = np.zeros((n, group_size), dtype=np.float64)
        rewards = np.zeros((n, group_size), dtype=np.float64)
        old_log_probs = np.zeros((n, group_size), dtype=np.float64)

        for g in range(group_size):
            if length_bias > 0.0:
                lengths = rng.integers(14, 88, size=n)
            else:
                lengths = rng.integers(18, 42, size=n)
            scale = rng.normal(0.0, 0.45, size=(n, 1))
            logits_g = beh_logits + scale * q_tok + rng.normal(0.0, 0.25, size=beh_logits.shape)
            p_g = softmax(logits_g)
            extra = np.where(lengths > 40, 0.15 * length_bias, 0.0)
            c_g = self._sample_response_counts(p_g, lengths, rng, extra_filler=extra)

            c_group[:, g, :] = c_g
            len_group[:, g] = np.sum(c_g, axis=1)
            tq = self.response_true_quality(prompts, c_g)
            true_qualities[:, g] = tq
            old_log_probs[:, g] = np.sum(c_g * beh_log_p, axis=1)
            rewards[:, g] = tq + length_bias * 0.045 * len_group[:, g]

        med = np.median(rewards, axis=1, keepdims=True)
        bin_rew = (rewards >= med).astype(np.float64)
        if noise_eta > 0.0:
            flips = rng.random((n, group_size)) < noise_eta
            bin_rew = np.where(flips, 1.0 - bin_rew, bin_rew)

        return GroupDataset(
            prompts=prompts,
            c_group=c_group,
            len_group=len_group,
            rewards=bin_rew,
            true_qualities=true_qualities,
            old_log_probs=old_log_probs,
        )

    def evaluate_policy(
        self,
        params: PolicyParams,
        val_data: PreferenceDataset,
        ood_prompts: np.ndarray | None = None,
    ) -> dict[str, float]:
        """Compute exact analytical evaluation metrics for a trained policy."""
        prompts = val_data.prompts
        log_p = self.log_probs(params, prompts)
        log_p_ref = self.log_probs(self.ref_params, prompts)
        p = np.exp(log_p)
        p_ref = np.exp(log_p_ref)

        delta_w_sum = np.sum(val_data.c_w * (log_p - log_p_ref), axis=1)
        delta_l_sum = np.sum(val_data.c_l * (log_p - log_p_ref), axis=1)
        delta_w_norm = delta_w_sum / val_data.len_w
        delta_l_norm = delta_l_sum / val_data.len_l

        win_rate_norm = float(np.mean(delta_w_norm > delta_l_norm))
        win_rate_sum = float(np.mean(delta_w_sum > delta_l_sum))

        q_tok = self.token_qualities(prompts)
        gen_quality = float(
            np.mean(
                np.sum(p[:, :EOS_IDX] * q_tok[:, :EOS_IDX], axis=1)
                / np.maximum(1.0 - p[:, EOS_IDX], 1e-12)
            )
        )
        ref_quality = float(
            np.mean(
                np.sum(p_ref[:, :EOS_IDX] * q_tok[:, :EOS_IDX], axis=1)
                / np.maximum(1.0 - p_ref[:, EOS_IDX], 1e-12)
            )
        )

        # Exact expected truncated length under max_new_tokens=MAX_GEN_LEN
        mean_len = float(np.mean(expected_truncated_length(p[:, EOS_IDX], MAX_GEN_LEN)))
        ref_mean_len = float(np.mean(expected_truncated_length(p_ref[:, EOS_IDX], MAX_GEN_LEN)))
        length_ratio = mean_len / ref_mean_len

        kl_per_token = float(np.mean(np.sum(p * (log_p - log_p_ref), axis=1)))
        mean_chosen_delta_norm = float(np.mean(delta_w_norm))
        chosen_collapse_frac = float(np.mean(delta_w_norm < 0.0))

        ood_quality = gen_quality
        ood_kl = kl_per_token
        if ood_prompts is not None:
            log_p_ood = self.log_probs(params, ood_prompts)
            log_p_ref_ood = self.log_probs(self.ref_params, ood_prompts)
            p_ood = np.exp(log_p_ood)
            q_ood = self.token_qualities(ood_prompts)
            ood_quality = float(
                np.mean(
                    np.sum(p_ood[:, :EOS_IDX] * q_ood[:, :EOS_IDX], axis=1)
                    / np.maximum(1.0 - p_ood[:, EOS_IDX], 1e-12)
                )
            )
            ood_kl = float(np.mean(np.sum(p_ood * (log_p_ood - log_p_ref_ood), axis=1)))

        return {
            "win_rate_norm": win_rate_norm,
            "win_rate_sum": win_rate_sum,
            "gen_quality": gen_quality,
            "ref_quality": ref_quality,
            "quality_gain": gen_quality - ref_quality,
            "mean_len": mean_len,
            "ref_mean_len": ref_mean_len,
            "length_ratio": length_ratio,
            "kl_per_token": kl_per_token,
            "mean_chosen_delta_norm": mean_chosen_delta_norm,
            "chosen_collapse_frac": chosen_collapse_frac,
            "ood_quality": ood_quality,
            "ood_kl": ood_kl,
        }
