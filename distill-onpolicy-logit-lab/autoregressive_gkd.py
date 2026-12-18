"""Autoregressive Multi-Step Sequence Distillation & Exposure-Bias Benchmark.

Implements a multi-modal autoregressive teacher (T=8, V=36, M=3 modes) where ALL
tokens are used globally across prompts/modes, so a capacity-constrained student
cannot trivially mask out invalid tokens via a static output bias.

For any given prompt x:
  - At t=0: teacher branches across 2 valid modes (out of 3) with multi-modal support;
    the 3rd mode is prompt-invalid (off-manifold).
  - At t>=1:
    * On-manifold (y_{t-1} in a prompt-valid mode m): teacher stays strictly in mode m
      along a prompt-conditioned transition (zero probability on other modes).
    * Off-manifold (y_{t-1} in the prompt-invalid mode): teacher emits a sharp recovery
      transition back to the prompt's primary valid mode.
  - Because teacher rollouts NEVER enter the prompt-invalid mode, off-policy methods
    never observe off-manifold prefixes and suffer compounding exposure-bias drift
    when a capacity-constrained student steps off-manifold during autoregressive rollout.
  - On-Policy Distillation (GKD) samples rollouts from the student and queries the
    teacher on those exact visited prefixes, directly learning recovery dynamics.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np

from divergences import (
    entropy,
    forward_kl_loss_and_grad,
    generalized_jsd_loss_and_grad,
    kl_divergence,
    reverse_kl_loss_and_grad,
    softmax,
    topk_naive_forward_kl_loss_and_grad,
    topk_tail_bucket_forward_kl_loss_and_grad,
)


class MultiModalSequenceTeacher:
    """Prompt-conditioned multi-modal autoregressive teacher with off-manifold recovery."""

    def __init__(
        self,
        num_prompts: int = 12,
        vocab_size: int = 36,
        seq_len: int = 8,
        num_modes: int = 3,
        seed: int = 123,
    ) -> None:
        self.num_prompts = num_prompts
        self.vocab_size = vocab_size
        self.seq_len = seq_len
        self.num_modes = num_modes
        self.tokens_per_mode = vocab_size // num_modes  # 12
        self.bos_token = vocab_size

        rng = np.random.default_rng(seed)

        # Each prompt allows 2 valid modes (multi-modal!) and forbids 1 mode (off-manifold)
        # Every mode is valid for 8/12 prompts and forbidden for 4/12 prompts -> no globally dead tokens
        self.forbidden_mode = np.array([p % num_modes for p in range(num_prompts)], dtype=np.int64)
        self.valid_modes = np.array(
            [[m for m in range(num_modes) if m != self.forbidden_mode[p]] for p in range(num_prompts)],
            dtype=np.int64,
        )  # (P, 2)

        # Prompt-specific starting offsets in each valid mode
        self.prompt_starts = rng.integers(0, self.tokens_per_mode, size=(num_prompts, num_modes, 2))

        # Per-mode Markov transitions (prompt-modulated shift so capacity matters!)
        self.prompt_shift = rng.integers(1, 5, size=(num_prompts, num_modes))

    def _is_valid_token(self, prompt_id: int, token: int) -> bool:
        return (token // self.tokens_per_mode) != int(self.forbidden_mode[prompt_id])

    def next_token_probs(
        self, prompts: np.ndarray, prev_tokens: np.ndarray, step: int
    ) -> np.ndarray:
        """Return teacher distribution p_T(y_t | x, y_{t-1}) of shape (B, V)."""
        batch = prompts.shape[0]
        probs = np.full((batch, self.vocab_size), 1e-5, dtype=np.float64)
        tpm = self.tokens_per_mode

        if step == 0:
            for b in range(batch):
                p_id = int(prompts[b])
                for idx_m, m in enumerate(self.valid_modes[p_id]):
                    w = 0.55 if idx_m == 0 else 0.45
                    base = int(m) * tpm
                    o0 = int(self.prompt_starts[p_id, m, 0])
                    o1 = (o0 + 2) % tpm
                    probs[b, base + o0] += 0.60 * w
                    probs[b, base + o1] += 0.40 * w
        else:
            for b in range(batch):
                p_id = int(prompts[b])
                prev = int(prev_tokens[b])
                m = prev // tpm
                offset = prev % tpm
                if m != int(self.forbidden_mode[p_id]):
                    # On-manifold: stay in mode m with prompt-dependent cyclic transitions
                    base = m * tpm
                    sh = int(self.prompt_shift[p_id, m])
                    n1 = (offset + sh) % tpm
                    n2 = (offset + sh + 3) % tpm
                    n3 = (offset + sh + 5) % tpm
                    probs[b, base + n1] += 0.52
                    probs[b, base + n2] += 0.30
                    probs[b, base + n3] += 0.18
                else:
                    # Off-manifold (prompt-forbidden mode): sharp recovery to primary valid mode
                    rec_m = int(self.valid_modes[p_id, 0])
                    base = rec_m * tpm
                    rec_o = (offset * 2 + p_id) % tpm
                    alt_o = (rec_o + 1) % tpm
                    probs[b, base + rec_o] += 0.75
                    probs[b, base + alt_o] += 0.25

        probs /= np.sum(probs, axis=-1, keepdims=True)
        return probs

    def sample_rollouts(
        self, prompts: np.ndarray, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray]:
        batch = prompts.shape[0]
        tokens = np.zeros((batch, self.seq_len), dtype=np.int64)
        teacher_probs = np.zeros((batch, self.seq_len, self.vocab_size), dtype=np.float64)
        prev = np.full(batch, self.bos_token, dtype=np.int64)
        for t in range(self.seq_len):
            p_t = self.next_token_probs(prompts, prev, t)
            teacher_probs[:, t, :] = p_t
            cdf = np.cumsum(p_t, axis=-1)
            cdf[:, -1] = 1.0
            u = rng.random(batch)[:, None]
            tok = np.argmax(u <= cdf, axis=-1)
            tokens[:, t] = tok
            prev = tok
        return tokens, teacher_probs

    def score_sequence(self, prompts: np.ndarray, tokens: np.ndarray) -> np.ndarray:
        batch, seq_len = tokens.shape
        teacher_probs = np.zeros((batch, seq_len, self.vocab_size), dtype=np.float64)
        prev = np.full(batch, self.bos_token, dtype=np.int64)
        for t in range(seq_len):
            teacher_probs[:, t, :] = self.next_token_probs(prompts, prev, t)
            prev = tokens[:, t]
        return teacher_probs


class RecurrentStudentLM:
    """Capacity-constrained autoregressive tanh-RNN LM with exact analytical BPTT."""

    def __init__(
        self,
        num_prompts: int = 12,
        vocab_size: int = 36,
        hidden_dim: int = 6,
        seed: int = 7,
    ) -> None:
        self.num_prompts = num_prompts
        self.vocab_size = vocab_size
        self.hidden_dim = hidden_dim
        self.bos_token = vocab_size
        rng = np.random.default_rng(seed)

        scale = 0.25
        self.params: Dict[str, np.ndarray] = {
            "E_p": rng.normal(0.0, scale, size=(num_prompts, hidden_dim)),
            "E_y": rng.normal(0.0, scale, size=(vocab_size + 1, hidden_dim)),
            "W_h": rng.normal(0.0, 0.35 / np.sqrt(hidden_dim), size=(hidden_dim, hidden_dim)),
            "b_h": np.zeros(hidden_dim, dtype=np.float64),
            "W_o": rng.normal(0.0, scale, size=(hidden_dim, vocab_size)),
            "b_o": np.zeros(vocab_size, dtype=np.float64),
        }

    def forward_teacher_forced(
        self, prompts: np.ndarray, tokens: np.ndarray
    ) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        batch, seq_len = tokens.shape
        d = self.hidden_dim
        logits = np.zeros((batch, seq_len, self.vocab_size), dtype=np.float64)
        hs = np.zeros((batch, seq_len + 1, d), dtype=np.float64)
        inp_toks = np.zeros((batch, seq_len), dtype=np.int64)
        inp_toks[:, 0] = self.bos_token
        inp_toks[:, 1:] = tokens[:, :-1]

        e_p = self.params["E_p"][prompts]
        h = np.zeros((batch, d), dtype=np.float64)
        hs[:, 0, :] = h

        for t in range(seq_len):
            e_t = self.params["E_y"][inp_toks[:, t]]
            h = np.tanh(h @ self.params["W_h"] + e_t + e_p + self.params["b_h"])
            hs[:, t + 1, :] = h
            logits[:, t, :] = h @ self.params["W_o"] + self.params["b_o"]

        cache = {"prompts": prompts, "inp_toks": inp_toks, "hs": hs}
        return logits, cache

    def backward(
        self, d_logits: np.ndarray, cache: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        prompts = cache["prompts"]
        inp_toks = cache["inp_toks"]
        hs = cache["hs"]
        batch, seq_len, _ = d_logits.shape
        d = self.hidden_dim

        grads = {k: np.zeros_like(v) for k, v in self.params.items()}
        dh_next = np.zeros((batch, d), dtype=np.float64)

        for t in range(seq_len - 1, -1, -1):
            dl_t = d_logits[:, t, :]
            h_t = hs[:, t + 1, :]
            h_prev = hs[:, t, :]

            grads["W_o"] += h_t.T @ dl_t
            grads["b_o"] += np.sum(dl_t, axis=0)

            dh = dl_t @ self.params["W_o"].T + dh_next
            dpre = dh * (1.0 - h_t * h_t)

            grads["W_h"] += h_prev.T @ dpre
            grads["b_h"] += np.sum(dpre, axis=0)
            np.add.at(grads["E_y"], inp_toks[:, t], dpre)
            np.add.at(grads["E_p"], prompts, dpre)

            dh_next = dpre @ self.params["W_h"].T

        return grads

    def sample_rollouts(
        self,
        prompts: np.ndarray,
        seq_len: int,
        rng: np.random.Generator,
        temperature: float = 1.0,
        perturb_step: int | None = None,
        forbidden_modes: np.ndarray | None = None,
        tokens_per_mode: int = 12,
    ) -> Tuple[np.ndarray, np.ndarray]:
        batch = prompts.shape[0]
        d = self.hidden_dim
        tokens = np.zeros((batch, seq_len), dtype=np.int64)
        logits_all = np.zeros((batch, seq_len, self.vocab_size), dtype=np.float64)
        e_p = self.params["E_p"][prompts]
        h = np.zeros((batch, d), dtype=np.float64)
        prev = np.full(batch, self.bos_token, dtype=np.int64)

        for t in range(seq_len):
            e_t = self.params["E_y"][prev]
            h = np.tanh(h @ self.params["W_h"] + e_t + e_p + self.params["b_h"])
            z_t = h @ self.params["W_o"] + self.params["b_o"]
            logits_all[:, t, :] = z_t
            q_t = softmax(z_t / temperature, axis=-1)
            cdf = np.cumsum(q_t, axis=-1)
            cdf[:, -1] = 1.0
            u = rng.random(batch)[:, None]
            tok = np.argmax(u <= cdf, axis=-1)
            if perturb_step is not None and t == perturb_step and forbidden_modes is not None:
                tok = forbidden_modes[prompts] * tokens_per_mode + (np.arange(batch) % tokens_per_mode)
            tokens[:, t] = tok
            prev = tok

        return tokens, logits_all


@dataclass
class AutoregressiveEvalResult:
    method: str
    rollout_fkl_mean: float
    rollout_rkl_mean: float
    rollout_jsd_mean: float
    step1_rkl: float
    stepT_rkl: float
    exposure_bias_drift: float  # stepT_rkl - step1_rkl on student rollouts
    off_manifold_token_rate: float
    valid_seq_rate: float
    recovery_accuracy: float
    mode_precision: float
    mode_recall: float
    student_entropy: float


def _evaluate_student(
    student: RecurrentStudentLM,
    teacher: MultiModalSequenceTeacher,
    method: str,
    eval_samples: int = 240,
    seed: int = 999,
) -> AutoregressiveEvalResult:
    rng = np.random.default_rng(seed)
    prompts = np.tile(np.arange(teacher.num_prompts), eval_samples // teacher.num_prompts)
    tokens, logits = student.sample_rollouts(prompts, teacher.seq_len, rng)
    q_probs = softmax(logits, axis=-1)
    p_probs = teacher.score_sequence(prompts, tokens)

    fkl_steps = kl_divergence(p_probs, q_probs, axis=-1)
    rkl_steps = kl_divergence(q_probs, p_probs, axis=-1)
    m_mid = 0.5 * (p_probs + q_probs)
    jsd_steps = 0.5 * kl_divergence(p_probs, m_mid, axis=-1) + 0.5 * kl_divergence(
        q_probs, m_mid, axis=-1
    )

    tpm = teacher.tokens_per_mode
    forb = teacher.forbidden_mode[prompts][:, None]  # (B, 1)
    tok_modes = tokens // tpm
    is_off = tok_modes == forb
    off_rate = float(np.mean(is_off))
    valid_seq_rate = float(np.mean(~np.any(is_off, axis=-1)))

    # Mode precision = mass on prompt-valid modes; Mode recall = fraction of 2 valid modes covered at t=0
    valid_mass_list = []
    for b in range(len(prompts)):
        fm = int(teacher.forbidden_mode[prompts[b]])
        f_lo, f_hi = fm * tpm, (fm + 1) * tpm
        valid_mass_list.append(1.0 - np.sum(q_probs[b, :, f_lo:f_hi], axis=-1))
    mode_prec = float(np.mean(valid_mass_list))

    q0 = q_probs[:, 0, :]
    recalls = []
    for p_id in range(teacher.num_prompts):
        q_p = q0[p_id]
        covered = 0
        for m in teacher.valid_modes[p_id]:
            base = int(m) * tpm
            if float(np.sum(q_p[base : base + tpm])) >= 0.12:
                covered += 1
        recalls.append(covered / len(teacher.valid_modes[p_id]))
    mode_recall = float(np.mean(recalls))
    h_student = float(np.mean(entropy(q_probs, axis=-1)))

    # Perturbed rollout recovery test: inject forbidden-mode token at step 2, measure recovery at step 3
    rng_rec = np.random.default_rng(seed + 1)
    p_toks, p_logits = student.sample_rollouts(
        prompts,
        teacher.seq_len,
        rng_rec,
        perturb_step=2,
        forbidden_modes=teacher.forbidden_mode,
        tokens_per_mode=tpm,
    )
    q_after = softmax(p_logits[:, 3, :], axis=-1)
    p_after = teacher.next_token_probs(prompts, p_toks[:, 2], step=3)
    rec_support = p_after > 0.05
    recovery_acc = float(np.mean(np.sum(np.where(rec_support, q_after, 0.0), axis=-1)))

    step1_rkl = float(np.mean(rkl_steps[:, 0]))
    stepT_rkl = float(np.mean(rkl_steps[:, -1]))

    return AutoregressiveEvalResult(
        method=method,
        rollout_fkl_mean=float(np.mean(fkl_steps)),
        rollout_rkl_mean=float(np.mean(rkl_steps)),
        rollout_jsd_mean=float(np.mean(jsd_steps)),
        step1_rkl=step1_rkl,
        stepT_rkl=stepT_rkl,
        exposure_bias_drift=stepT_rkl - step1_rkl,
        off_manifold_token_rate=off_rate,
        valid_seq_rate=valid_seq_rate,
        recovery_accuracy=recovery_acc,
        mode_precision=mode_prec,
        mode_recall=mode_recall,
        student_entropy=h_student,
    )


def run_autoregressive_distillation_benchmark(
    steps: int = 240,
    batch_size: int = 48,
    lr: float = 0.035,
    hidden_dim: int = 6,
    seed: int = 42,
) -> Dict[str, AutoregressiveEvalResult]:
    """Train and evaluate all distillation algorithms on the multi-modal AR benchmark."""
    teacher = MultiModalSequenceTeacher(seed=123)

    rng_data = np.random.default_rng(seed)
    n_offline = 384
    offline_prompts = np.tile(np.arange(teacher.num_prompts), n_offline // teacher.num_prompts)
    offline_tokens, offline_p = teacher.sample_rollouts(offline_prompts, rng_data)

    LossFn = Callable[[np.ndarray, np.ndarray], Tuple[float, np.ndarray]]
    configs: List[Tuple[str, LossFn, float]] = [
        ("offpolicy_forward_kl", lambda z, p: forward_kl_loss_and_grad(z, p), 0.0),
        ("offpolicy_reverse_kl", lambda z, p: reverse_kl_loss_and_grad(z, p, ent_reg=0.0), 0.0),
        ("offpolicy_jsd_05", lambda z, p: generalized_jsd_loss_and_grad(z, p, beta=0.5), 0.0),
        ("onpolicy_gkd_jsd05_l10", lambda z, p: generalized_jsd_loss_and_grad(z, p, beta=0.5), 1.0),
        ("onpolicy_gkd_jsd05_l05", lambda z, p: generalized_jsd_loss_and_grad(z, p, beta=0.5), 0.5),
        (
            "onpolicy_gkd_rkl_ent015",
            lambda z, p: reverse_kl_loss_and_grad(z, p, ent_reg=0.15),
            0.5,
        ),
        (
            "offpolicy_topk_naive_k4",
            lambda z, p: topk_naive_forward_kl_loss_and_grad(z, p, k=4),
            0.0,
        ),
        (
            "offpolicy_topk_bucket_k4",
            lambda z, p: topk_tail_bucket_forward_kl_loss_and_grad(z, p, k=4),
            0.0,
        ),
    ]

    results: Dict[str, AutoregressiveEvalResult] = {}

    for name, loss_fn, on_policy_lam in configs:
        student = RecurrentStudentLM(
            num_prompts=teacher.num_prompts,
            vocab_size=teacher.vocab_size,
            hidden_dim=hidden_dim,
            seed=7,
        )
        rng = np.random.default_rng(seed + 101)
        m_opt = {k: np.zeros_like(v) for k, v in student.params.items()}
        v_opt = {k: np.zeros_like(v) for k, v in student.params.items()}
        b1, b2, eps_opt = 0.9, 0.999, 1e-8

        for step in range(1, steps + 1):
            n_on = int(round(batch_size * on_policy_lam))
            n_off = batch_size - n_on

            prompts_parts = []
            tokens_parts = []
            probs_parts = []

            if n_off > 0:
                idx = rng.integers(0, n_offline, size=n_off)
                prompts_parts.append(offline_prompts[idx])
                tokens_parts.append(offline_tokens[idx])
                probs_parts.append(offline_p[idx])

            if n_on > 0:
                p_on = rng.integers(0, teacher.num_prompts, size=n_on)
                t_on, _ = student.sample_rollouts(p_on, teacher.seq_len, rng, temperature=1.0)
                pt_on = teacher.score_sequence(p_on, t_on)
                prompts_parts.append(p_on)
                tokens_parts.append(t_on)
                probs_parts.append(pt_on)

            b_prompts = np.concatenate(prompts_parts, axis=0)
            b_tokens = np.concatenate(tokens_parts, axis=0)
            b_p = np.concatenate(probs_parts, axis=0)

            logits, cache = student.forward_teacher_forced(b_prompts, b_tokens)
            _, d_logits = loss_fn(logits, b_p)
            grads = student.backward(d_logits, cache)

            for k in student.params:
                g = np.clip(grads[k], -5.0, 5.0)
                m_opt[k] = b1 * m_opt[k] + (1.0 - b1) * g
                v_opt[k] = b2 * v_opt[k] + (1.0 - b2) * (g * g)
                m_hat = m_opt[k] / (1.0 - b1**step)
                v_hat = v_opt[k] / (1.0 - b2**step)
                student.params[k] -= lr * m_hat / (np.sqrt(v_hat) + eps_opt)

        results[name] = _evaluate_student(student, teacher, method=name)

    return results
