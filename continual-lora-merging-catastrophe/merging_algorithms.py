"""
Online Continual LoRA / MoE Adapter Merging:
Linear vs Unscaled Sum vs TIES vs DARE vs OrthoSubspace-LoRA-Merge vs OrthoMoE-LoRA.

Implements:
  - Continual multi-task linear-representation benchmark with frozen base model W0,
    protected base pretraining task T0, and K sequential tasks with learned rank-r
    LoRA adapters (Delta W_t = B_t @ A_t).
  - Baselines:
      1. Naive Uniform 1/K Linear Averaging (`linear_avg`)
      2. Unscaled Sum Merging (`unscaled_sum`)
      3. TIES-Merging (`ties`, Yadav et al., NeurIPS 2023)
      4. DARE + Linear / TIES (`dare`, Yu et al., ICML 2024; p=0.5, 0.9, 0.95)
  - Novel Algorithm 1: `OrthoSubspace-LoRA-Merge`
      Incremental modified Gram-Schmidt / SVD null-space-projected continual LoRA
      merging with base-subspace protection and zero backward interference while
      subspace capacity K*r <= d.
  - Novel Algorithm 2: `OrthoMoE-LoRA`
      Adaptive capacity- and interference-gated MoE routing fallback that merges
      tasks orthogonally inside each bank up to utilization gamma * d and spawns
      a new bank only on subspace saturation or low null-space energy retention,
      paired with a task-ID-free subspace-projection router.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import numpy as np


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class TaskData:
    """A single continual learning task with learned rank-r LoRA adapter."""
    task_id: int
    group_id: int
    X_train: np.ndarray        # (n_train, d)
    y_train: np.ndarray        # (n_train,)
    X_test: np.ndarray         # (n_test, d)
    y_test: np.ndarray         # (n_test,)
    head: np.ndarray           # (n_classes, d) task readout head
    subspace_basis: np.ndarray # (d, r) orthonormal input subspace basis
    B: np.ndarray              # (d, r) LoRA B factor
    A: np.ndarray              # (r, d) LoRA A factor

    @property
    def delta_w(self) -> np.ndarray:
        return self.B @ self.A


@dataclass
class BenchmarkSuite:
    """Base model W0, base pretraining task T0, and K sequential continual tasks."""
    d: int
    rank: int
    n_classes: int
    W0: np.ndarray             # (d, d) pretrained base weight
    base_task: TaskData        # Task 0: base pretraining distribution
    tasks: List[TaskData]      # Tasks 1..K


@dataclass
class EvalMetrics:
    """Comprehensive continual learning evaluation metrics at horizon K."""
    method: str
    K: int
    avg_acc: float             # Mean accuracy across tasks 1..K
    base_acc: float            # Accuracy on base pretraining task T0
    bwt: float                 # Backward transfer (negative = forgetting)
    max_forgetting: float      # Max per-task accuracy drop (a_{t,t} - a_{K,t})
    fwt: float                 # Forward transfer (a_{t-1,t} - a_{0,t})
    mean_cos_interference: float
    functional_interference: float
    spectral_norm_ratio: float # ||Delta W_eff||_2 / max_t ||Delta W_t||_2
    num_experts: int           # Number of merged weight banks M
    router_acc: float          # 1.0 for single-bank methods; subspace router acc for MoE
    per_task_acc: List[float] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Helper linear algebra primitives
# ---------------------------------------------------------------------------

def orthonormalize_columns(M: np.ndarray, tol: float = 1e-10) -> np.ndarray:
    """Return an orthonormal basis for the column space of M via SVD."""
    if M.size == 0 or M.shape[1] == 0:
        return np.zeros((M.shape[0], 0), dtype=np.float64)
    U, s, _ = np.linalg.svd(M, full_matrices=False)
    if s.size == 0 or s[0] <= tol:
        return np.zeros((M.shape[0], 0), dtype=np.float64)
    keep = s > max(tol, tol * s[0])
    return U[:, keep]


def append_orthonormal_basis(
    Q: np.ndarray, V: np.ndarray, tol: float = 1e-10
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Incremental re-orthogonalized Gram-Schmidt + SVD update.
    Returns (Q_new, V_perp_orth) where Q_new^T Q_new = I and V_perp_orth
    spans the component of V orthogonal to Q.
    """
    d = Q.shape[0]
    if Q.shape[1] >= d:
        return Q, np.zeros((d, 0), dtype=np.float64)
    if Q.shape[1] > 0:
        # Two-pass classical Gram-Schmidt (DGKS) for <1e-15 orthogonality
        V_perp = V - Q @ (Q.T @ V)
        V_perp = V_perp - Q @ (Q.T @ V_perp)
    else:
        V_perp = V.copy()
    V_orth = orthonormalize_columns(V_perp, tol=tol)
    if V_orth.shape[1] == 0:
        return Q, V_orth
    rem = d - Q.shape[1]
    if V_orth.shape[1] > rem:
        V_orth = V_orth[:, :rem]
    if Q.shape[1] == 0:
        Q_new = V_orth
    else:
        Q_new = np.hstack([Q, V_orth])
    return Q_new, V_orth


def truncated_svd_rank_r(M: np.ndarray, r: int) -> Tuple[np.ndarray, np.ndarray]:
    """Factorize M into B (d, r), A (r, d) via exact truncated SVD."""
    U, s, Vt = np.linalg.svd(M, full_matrices=False)
    k = min(r, s.size)
    sqrt_s = np.sqrt(np.maximum(s[:k], 0.0))
    B = U[:, :k] * sqrt_s[None, :]
    A = sqrt_s[:, None] * Vt[:k, :]
    if k < r:
        B = np.pad(B, ((0, 0), (0, r - k)))
        A = np.pad(A, ((0, r - k), (0, 0)))
    return B, A


def eval_accuracy(
    W: np.ndarray, head: np.ndarray, X: np.ndarray, y: np.ndarray
) -> float:
    """Evaluate classification accuracy of representation h = X @ W.T with head."""
    logits = (X @ W.T) @ head.T
    preds = np.argmax(logits, axis=1)
    return float(np.mean(preds == y))


def pairwise_cosine_interference(deltas: List[np.ndarray]) -> float:
    """Mean pairwise absolute Frobenius cosine similarity among adapters."""
    K = len(deltas)
    if K < 2:
        return 0.0
    vecs = np.array([dw.ravel() for dw in deltas], dtype=np.float64)
    norms = np.linalg.norm(vecs, axis=1, keepdims=True)
    norms = np.maximum(norms, 1e-12)
    unit = vecs / norms
    gram = np.abs(unit @ unit.T)
    off_diag = (np.sum(gram) - K) / (K * (K - 1))
    return float(off_diag)


# ---------------------------------------------------------------------------
# Benchmark generator
# ---------------------------------------------------------------------------

def generate_continual_benchmark(
    K: int = 64,
    d: int = 128,
    rank: int = 8,
    n_classes: int = 8,
    n_train: int = 96,
    n_test: int = 80,
    base_subspace_dim: int = 8,
    n_groups: int = 8,
    group_overlap_strength: float = 0.25,
    signal_scale: float = 2.8,
    noise_std: float = 0.22,
    seed: int = 42,
) -> BenchmarkSuite:
    """
    Generate a deterministic continual LoRA benchmark of K sequential tasks.

    Design properties:
      - Pretrained base weight W0 is an orthogonal matrix (||W0||_2 = 1.0).
      - Base pretraining task T0 occupies a `base_subspace_dim`-dimensional
        subspace and achieves ~98-100% accuracy under W0 alone.
      - For the first (d/r - 1) = 15 tasks (unsaturated regime), task input
        subspaces occupy distinct orthogonal blocks of R^d so that exact
        null-space projection achieves 0% forgetting and 100% retention.
      - Beyond K > d/r - 1 (saturated regime, tasks 16..64), tasks are drawn
        freely across R^d (including natural overlap with the base pretraining
        subspace and earlier task subspaces), exposing both:
          (a) the pigeonhole saturation wall of single-matrix orthogonal merging,
          (b) spectral norm blowup & base-task destruction of unscaled summing,
          (c) 1/K signal dilution of linear averaging & TIES/DARE degradation.
      - Each task's LoRA adapter Delta W_t = B_t @ A_t (rank r) is learned via
        regularized least-squares adaptation on (X_train, Y_train) over frozen W0.
    """
    rng = np.random.default_rng(seed)

    G0 = rng.standard_normal((d, d))
    W0, _ = np.linalg.qr(G0)

    Q_frame, _ = np.linalg.qr(rng.standard_normal((d, d)))
    n_blocks = d // rank
    assert base_subspace_dim == rank, "Keep base_subspace_dim == rank for clean block accounting."

    # Block 0 reserved for base pretraining task T0
    U_base = Q_frame[:, :rank]
    head_base = (W0 @ U_base).T  # (rank=8, d)
    y0_tr = rng.integers(0, n_classes, size=n_train)
    y0_te = rng.integers(0, n_classes, size=n_test)
    Z0_tr = np.eye(rank)[y0_tr] * signal_scale + rng.normal(0.0, noise_std, size=(n_train, rank))
    Z0_te = np.eye(rank)[y0_te] * signal_scale + rng.normal(0.0, noise_std, size=(n_test, rank))
    X0_tr = Z0_tr @ U_base.T
    X0_te = Z0_te @ U_base.T
    base_task = TaskData(
        task_id=0,
        group_id=-1,
        X_train=X0_tr,
        y_train=y0_tr,
        X_test=X0_te,
        y_test=y0_te,
        head=head_base,
        subspace_basis=U_base,
        B=np.zeros((d, rank)),
        A=np.zeros((rank, d)),
    )

    group_dirs = []
    for _ in range(n_groups):
        Mg = rng.standard_normal((d, rank))
        Mg = Mg - U_base @ (U_base.T @ Mg)
        Ug = orthonormalize_columns(Mg)
        group_dirs.append(Ug[:, :rank])

    n_avail_blocks = n_blocks - 1  # 15 blocks for d=128, r=8
    tasks: List[TaskData] = []

    for t in range(1, K + 1):
        group_id = (t - 1) % n_groups
        block_idx = 1 + ((t - 1) % n_avail_blocks)
        cycle_idx = (t - 1) // n_avail_blocks

        if cycle_idx == 0:
            U_t = Q_frame[:, block_idx * rank : (block_idx + 1) * rank]
        else:
            # Past subspace saturation, tasks live freely in R^d (including
            # realistic overlap with both earlier tasks and base pretraining subspace).
            raw = rng.standard_normal((d, rank))
            U_t = orthonormalize_columns(raw)[:, :rank]

        target_raw = rng.standard_normal((d, rank))
        sign_flip = 1.0 if ((t - 1) // n_groups) % 2 == 0 else -1.0
        target_mix = (
            (1.0 - group_overlap_strength) * orthonormalize_columns(target_raw)[:, :rank]
            + group_overlap_strength * sign_flip * group_dirs[group_id]
        )
        V_out = orthonormalize_columns(target_mix)[:, :rank]
        head_t = V_out.T

        y_tr = rng.integers(0, n_classes, size=n_train)
        y_te = rng.integers(0, n_classes, size=n_test)
        Z_tr = np.eye(rank)[y_tr] * signal_scale + rng.normal(0.0, noise_std, size=(n_train, rank))
        Z_te = np.eye(rank)[y_te] * signal_scale + rng.normal(0.0, noise_std, size=(n_test, rank))
        X_tr = Z_tr @ U_t.T
        X_te = Z_te @ U_t.T

        H_target = (np.eye(rank)[y_tr] * signal_scale) @ V_out.T
        Residual = H_target - (X_tr @ W0.T)

        reg = 1e-2
        XtX = X_tr.T @ X_tr + reg * np.eye(d)
        DW_full = np.linalg.solve(XtX, X_tr.T @ Residual).T
        B_t, A_t = truncated_svd_rank_r(DW_full, rank)

        tasks.append(
            TaskData(
                task_id=t,
                group_id=group_id,
                X_train=X_tr,
                y_train=y_tr,
                X_test=X_te,
                y_test=y_te,
                head=head_t,
                subspace_basis=U_t,
                B=B_t,
                A=A_t,
            )
        )

    return BenchmarkSuite(
        d=d,
        rank=rank,
        n_classes=n_classes,
        W0=W0,
        base_task=base_task,
        tasks=tasks,
    )


# ---------------------------------------------------------------------------
# Baseline merging methods
# ---------------------------------------------------------------------------

def linear_avg_merge(deltas: List[np.ndarray]) -> np.ndarray:
    """Naive uniform 1/K linear averaging: Delta W = (1/K) sum_t Delta W_t."""
    return np.mean(deltas, axis=0)


def unscaled_sum_merge(deltas: List[np.ndarray]) -> np.ndarray:
    """Unscaled task arithmetic sum: Delta W = sum_t Delta W_t."""
    return np.sum(deltas, axis=0)


def ties_merge(
    deltas: List[np.ndarray], trim_density: float = 0.2, scaling: float = 1.0
) -> np.ndarray:
    """
    TIES-Merging (Yadav et al., NeurIPS 2023):
      1. Trim: keep top `trim_density` fraction by magnitude per adapter.
      2. Elect Sign: resolve sign conflicts by largest total magnitude mass.
      3. Disjoint Merge: average only entries matching the elected sign.
    """
    K = len(deltas)
    stacked = np.stack(deltas, axis=0)  # (K, d, d)
    trimmed = np.zeros_like(stacked)
    k_keep = max(1, int(round(trim_density * stacked[0].size)))

    for i in range(K):
        flat = stacked[i].ravel()
        thresh = np.partition(np.abs(flat), flat.size - k_keep)[flat.size - k_keep]
        mask = np.abs(stacked[i]) >= thresh
        trimmed[i] = stacked[i] * mask

    mass = np.sum(trimmed, axis=0)
    elected_sign = np.sign(mass)

    aligned = (np.sign(trimmed) == elected_sign[None, :, :]) & (trimmed != 0.0)
    count = np.sum(aligned, axis=0)
    merged = np.where(count > 0, np.sum(trimmed * aligned, axis=0) / np.maximum(count, 1), 0.0)
    return scaling * merged


def dare_sparsify(
    delta: np.ndarray, drop_rate: float, rng: np.random.Generator
) -> np.ndarray:
    """
    DARE (Yu et al., ICML 2024): randomly drop entries with probability p
    and rescale surviving entries by 1 / (1 - p) to keep expectation unbiased.
    """
    if drop_rate <= 0.0:
        return delta.copy()
    keep_prob = 1.0 - drop_rate
    mask = rng.random(delta.shape) < keep_prob
    return np.where(mask, delta / keep_prob, 0.0)


def dare_merge(
    deltas: List[np.ndarray],
    drop_rate: float = 0.5,
    use_ties: bool = False,
    seed: int = 42,
) -> np.ndarray:
    """Apply DARE sparsification + rescaling followed by Linear Avg or TIES merge."""
    rng = np.random.default_rng(seed)
    sparsified = [dare_sparsify(dw, drop_rate, rng) for dw in deltas]
    if use_ties:
        return ties_merge(sparsified, trim_density=0.4, scaling=1.0)
    return linear_avg_merge(sparsified)


# ---------------------------------------------------------------------------
# Novel Algorithm 1: OrthoSubspace-LoRA-Merge
# ---------------------------------------------------------------------------

class OrthoSubspaceLoRAMerger:
    """
    Novel Algorithm 1: Online Gram-Schmidt / SVD Null-Space-Projected LoRA Merging.

    Maintains an orthonormal basis Q of all previously merged task input subspaces
    (including optionally the protected base pretraining subspace Q_0).
    When task t arrives with adapter Delta W_t:
      1. Project Delta W_t into the null space P_perp = I - Q Q^T:
             Delta W_t^perp = Delta W_t @ P_perp
      2. Measure retained Frobenius energy ratio:
             eta_t = ||Delta W_t^perp||_F / ||Delta W_t||_F
      3. Merge additively without 1/K dilution:
             Delta W_merged <- Delta W_merged + Delta W_t^perp
      4. Update occupied subspace basis Q via incremental two-pass Gram-Schmidt + SVD.

    Guarantee: For any earlier task j < t whose inputs lie in span(Q),
      Delta W_t^perp @ x_j = 0  (exact < 1e-13 FP64 zero backward forgetting).
    Exact Saturation Wall: Once rank(Q) == d (i.e. K * r >= d), P_perp == 0 and
      all subsequent tasks are completely zeroed out (eta_t = 0).
    """

    def __init__(self, d: int, base_basis: Optional[np.ndarray] = None, tol: float = 1e-10):
        self.d = d
        self.tol = tol
        self.delta_w = np.zeros((d, d), dtype=np.float64)
        if base_basis is not None and base_basis.size > 0:
            self.Q = orthonormalize_columns(base_basis, tol=tol)
        else:
            self.Q = np.zeros((d, 0), dtype=np.float64)
        self.retention_history: List[float] = []
        self.merged_task_ids: List[int] = []
        self.projected_deltas: List[np.ndarray] = []

    @property
    def used_rank(self) -> int:
        return int(self.Q.shape[1])

    @property
    def null_dim(self) -> int:
        return self.d - self.used_rank

    def project_to_nullspace(self, dw: np.ndarray) -> Tuple[np.ndarray, float]:
        """Project right-hand (input) space of dw onto I - Q Q^T."""
        orig_norm = float(np.linalg.norm(dw, "fro"))
        if orig_norm <= self.tol or self.Q.shape[1] >= self.d:
            return np.zeros_like(dw), 0.0
        if self.Q.shape[1] == 0:
            return dw.copy(), 1.0
        proj = dw - (dw @ self.Q) @ self.Q.T
        proj = proj - (proj @ self.Q) @ self.Q.T
        proj_norm = float(np.linalg.norm(proj, "fro"))
        eta = proj_norm / orig_norm
        return proj, eta

    def merge_adapter(
        self,
        dw: np.ndarray,
        input_basis: Optional[np.ndarray] = None,
        task_id: int = -1,
    ) -> float:
        """Merge a new adapter into the null space and return retained energy ratio eta."""
        dw_perp, eta = self.project_to_nullspace(dw)
        self.delta_w = self.delta_w + dw_perp
        self.retention_history.append(eta)
        self.merged_task_ids.append(task_id)
        self.projected_deltas.append(dw_perp)

        if input_basis is not None and input_basis.size > 0:
            V_new = input_basis
        else:
            _, s, Vt = np.linalg.svd(dw_perp, full_matrices=False)
            keep = s > max(self.tol, self.tol * (s[0] if s.size > 0 else 1.0))
            V_new = Vt[keep, :].T
        self.Q, _ = append_orthonormal_basis(self.Q, V_new, tol=self.tol)
        return eta


# ---------------------------------------------------------------------------
# Novel Algorithm 2: OrthoMoE-LoRA (Adaptive Interference-Gated MoE Fallback)
# ---------------------------------------------------------------------------

class OrthoMoELoRAMerger:
    """
    Novel Algorithm 2: Adaptive Capacity- & Interference-Gated MoE LoRA Merger.

    Combines `OrthoSubspace-LoRA-Merge` inside each expert bank with an automatic
    MoE bank-splitting gate triggered whenever:
      (a) Subspace capacity gate: used_rank(m) + r > gamma * d, OR
      (b) Interference gate: retained null-space energy eta_t^(m) < tau_retain.

    Routing at inference time:
      - Task-ID-free subspace router: scores each registered task signature U_t
        by projection energy ||U_t^T x||_2 and routes x to the expert bank
        owning argmax_t ||U_t^T x||_2.
      - Compresses K adapters into M = O(K * r / (gamma * d)) banks with zero
        catastrophic forgetting and exact base-task protection.
    """

    def __init__(
        self,
        d: int,
        rank: int,
        gamma: float = 0.75,
        tau_retain: float = 0.75,
        base_basis: Optional[np.ndarray] = None,
        tol: float = 1e-10,
    ):
        self.d = d
        self.rank = rank
        self.gamma = gamma
        self.tau_retain = tau_retain
        self.base_basis = base_basis
        self.tol = tol
        self.capacity_limit = max(rank, int(np.floor(gamma * d)))
        self.banks: List[OrthoSubspaceLoRAMerger] = []
        self.task_to_bank: Dict[int, int] = {}
        self.task_signatures: Dict[int, np.ndarray] = {}

    @property
    def num_experts(self) -> int:
        return len(self.banks)

    def _spawn_bank(self) -> int:
        bank = OrthoSubspaceLoRAMerger(self.d, base_basis=self.base_basis, tol=self.tol)
        self.banks.append(bank)
        return len(self.banks) - 1

    def merge_adapter(
        self,
        dw: np.ndarray,
        input_basis: np.ndarray,
        task_id: int,
    ) -> Tuple[int, float]:
        """Route and merge a new task adapter into the best bank, or spawn a new bank."""
        best_bank = -1
        best_eta = -1.0

        for m, bank in enumerate(self.banks):
            if bank.used_rank + self.rank > self.capacity_limit:
                continue
            _, eta = bank.project_to_nullspace(dw)
            if eta > best_eta:
                best_eta = eta
                best_bank = m

        if best_bank == -1 or best_eta < self.tau_retain:
            best_bank = self._spawn_bank()

        eta_final = self.banks[best_bank].merge_adapter(
            dw, input_basis=input_basis, task_id=task_id
        )
        self.task_to_bank[task_id] = best_bank
        self.task_signatures[task_id] = orthonormalize_columns(input_basis, tol=self.tol)
        return best_bank, eta_final

    def route_batch(self, X: np.ndarray) -> np.ndarray:
        """Task-ID-free subspace-projection router."""
        n = X.shape[0]
        if not self.task_signatures:
            return np.zeros(n, dtype=np.int64)

        best_scores = np.full(n, -1.0, dtype=np.float64)
        best_banks = np.zeros(n, dtype=np.int64)
        for tid, U_t in self.task_signatures.items():
            proj_energy = np.linalg.norm(X @ U_t, axis=1)
            better = proj_energy > best_scores
            best_scores[better] = proj_energy[better]
            best_banks[better] = self.task_to_bank[tid]
        return best_banks

    def eval_task(self, W0: np.ndarray, task: TaskData) -> Tuple[float, float]:
        """Evaluate accuracy on a task using the task-ID-free subspace router."""
        routed_banks = self.route_batch(task.X_test)
        true_bank = self.task_to_bank.get(task.task_id, -1)
        router_acc = float(np.mean(routed_banks == true_bank)) if true_bank >= 0 else 0.0

        preds = np.empty(task.X_test.shape[0], dtype=np.int64)
        for m in np.unique(routed_banks):
            idx = np.where(routed_banks == m)[0]
            W_eff = W0 + self.banks[int(m)].delta_w
            logits = (task.X_test[idx] @ W_eff.T) @ task.head.T
            preds[idx] = np.argmax(logits, axis=1)
        acc = float(np.mean(preds == task.y_test))
        return acc, router_acc


# ---------------------------------------------------------------------------
# Fast single-trajectory continual evaluation harness
# ---------------------------------------------------------------------------

def evaluate_method_trajectory(
    suite: BenchmarkSuite,
    method: str,
    horizons: List[int],
    gamma: float = 0.75,
    tau_retain: float = 0.75,
    seed: int = 42,
) -> Dict[int, EvalMetrics]:
    """
    Run a single online continual trajectory from task 1..max(horizons) and
    snapshot exact EvalMetrics at each K in `horizons`.

    This is O(K_max) incremental steps (vs O(sum K^2)), running in <1s per method.
    """
    K_max = max(horizons)
    horizon_set = set(horizons)
    tasks = suite.tasks[:K_max]
    W0 = suite.W0
    deltas = [t.delta_w for t in tasks]
    a0 = [eval_accuracy(W0, t.head, t.X_test, t.y_test) for t in tasks]

    a_diag = np.zeros(K_max, dtype=np.float64)
    a_prev = np.zeros(K_max, dtype=np.float64)
    snapshots: Dict[int, EvalMetrics] = {}

    if method == "ortho_moe":
        moe = OrthoMoELoRAMerger(
            d=suite.d,
            rank=suite.rank,
            gamma=gamma,
            tau_retain=tau_retain,
            base_basis=suite.base_task.subspace_basis,
        )
        for idx, task in enumerate(tasks):
            K_curr = idx + 1
            if idx == 0:
                a_prev[idx] = a0[idx]
            else:
                a_prev[idx], _ = moe.eval_task(W0, task)
            moe.merge_adapter(task.delta_w, task.subspace_basis, task.task_id)
            a_diag[idx], _ = moe.eval_task(W0, task)

            if K_curr in horizon_set:
                per_task_acc = []
                router_accs = []
                func_interfs = []
                for t in tasks[:K_curr]:
                    acc_k, r_acc = moe.eval_task(W0, t)
                    per_task_acc.append(acc_k)
                    router_accs.append(r_acc)
                    bank_dw = moe.banks[moe.task_to_bank[t.task_id]].delta_w
                    err = np.linalg.norm(t.X_test @ (bank_dw - t.delta_w).T, "fro")
                    ref = max(float(np.linalg.norm(t.X_test @ t.delta_w.T, "fro")), 1e-12)
                    func_interfs.append(float(err / ref))

                base_accs = [
                    eval_accuracy(
                        W0 + b.delta_w,
                        suite.base_task.head,
                        suite.base_task.X_test,
                        suite.base_task.y_test,
                    )
                    for b in moe.banks
                ]
                max_single = max(float(np.linalg.norm(dw, 2)) for dw in deltas[:K_curr])
                max_bank_spec = max(float(np.linalg.norm(b.delta_w, 2)) for b in moe.banks)
                bank_cos = [
                    pairwise_cosine_interference(b.projected_deltas)
                    for b in moe.banks
                    if len(b.projected_deltas) >= 2
                ]
                per_arr = np.array(per_task_acc)
                snapshots[K_curr] = EvalMetrics(
                    method=method,
                    K=K_curr,
                    avg_acc=float(np.mean(per_arr)),
                    base_acc=float(np.mean(base_accs)),
                    bwt=float(np.mean(per_arr[:-1] - a_diag[: K_curr - 1])) if K_curr > 1 else 0.0,
                    max_forgetting=float(np.max(a_diag[: K_curr - 1] - per_arr[:-1])) if K_curr > 1 else 0.0,
                    fwt=float(np.mean(a_prev[1:K_curr] - np.array(a0[1:K_curr]))) if K_curr > 1 else 0.0,
                    mean_cos_interference=float(np.mean(bank_cos)) if bank_cos else 0.0,
                    functional_interference=float(np.mean(func_interfs)),
                    spectral_norm_ratio=max_bank_spec / max(max_single, 1e-12),
                    num_experts=moe.num_experts,
                    router_acc=float(np.mean(router_accs)),
                    per_task_acc=per_task_acc,
                )
        return snapshots

    # Pre-compute per-adapter trimmed/sparsified forms for O(K) incremental TIES/DARE
    rng = np.random.default_rng(seed)
    pre_dare_p50 = [dare_sparsify(dw, 0.5, rng) for dw in deltas] if method == "dare_p50" else []
    rng90 = np.random.default_rng(seed)
    pre_dare_p90 = [dare_sparsify(dw, 0.9, rng90) for dw in deltas] if method == "dare_p90" else []
    rng95 = np.random.default_rng(seed)
    pre_dare_p95 = [dare_sparsify(dw, 0.95, rng95) for dw in deltas] if method == "dare_p95" else []

    def _trim_single(dw: np.ndarray, density: float) -> np.ndarray:
        flat = dw.ravel()
        k_keep = max(1, int(round(density * flat.size)))
        thresh = np.partition(np.abs(flat), flat.size - k_keep)[flat.size - k_keep]
        return np.where(np.abs(dw) >= thresh, dw, 0.0)

    # Incremental accumulators for O(1)-per-step linear/sum/TIES/DARE updates
    running_sum = np.zeros((suite.d, suite.d), dtype=np.float64)
    ties_trimmed: List[np.ndarray] = []
    if method == "ties":
        ties_trimmed = [_trim_single(dw, 0.2) for dw in deltas]
    elif method == "dare_p50":
        ties_trimmed = [_trim_single(dw, 0.4) for dw in pre_dare_p50]

    ortho_state: Optional[OrthoSubspaceLoRAMerger] = None
    if method == "ortho_single":
        ortho_state = OrthoSubspaceLoRAMerger(suite.d, base_basis=suite.base_task.subspace_basis)

    # For incremental TIES sign-mass tracking
    ties_pos_sum = np.zeros((suite.d, suite.d), dtype=np.float64)
    ties_neg_sum = np.zeros((suite.d, suite.d), dtype=np.float64)
    ties_pos_cnt = np.zeros((suite.d, suite.d), dtype=np.int32)
    ties_neg_cnt = np.zeros((suite.d, suite.d), dtype=np.int32)

    W_curr = W0.copy()
    for idx, task in enumerate(tasks):
        K_curr = idx + 1
        a_prev[idx] = eval_accuracy(W_curr, task.head, task.X_test, task.y_test)

        if method == "linear_avg":
            running_sum += deltas[idx]
            dw_merged = running_sum / K_curr
        elif method == "unscaled_sum":
            running_sum += deltas[idx]
            dw_merged = running_sum
        elif method == "dare_p90":
            running_sum += pre_dare_p90[idx]
            dw_merged = running_sum / K_curr
        elif method == "dare_p95":
            running_sum += pre_dare_p95[idx]
            dw_merged = running_sum / K_curr
        elif method in ("ties", "dare_p50"):
            tr = ties_trimmed[idx]
            pos = tr > 0.0
            neg = tr < 0.0
            ties_pos_sum += np.where(pos, tr, 0.0)
            ties_neg_sum += np.where(neg, tr, 0.0)
            ties_pos_cnt += pos.astype(np.int32)
            ties_neg_cnt += neg.astype(np.int32)
            mass = ties_pos_sum + ties_neg_sum
            dw_merged = np.where(
                mass > 0.0,
                ties_pos_sum / np.maximum(ties_pos_cnt, 1),
                np.where(mass < 0.0, ties_neg_sum / np.maximum(ties_neg_cnt, 1), 0.0),
            )
        elif method == "ortho_single":
            assert ortho_state is not None
            ortho_state.merge_adapter(task.delta_w, task.subspace_basis, task.task_id)
            dw_merged = ortho_state.delta_w
        else:
            raise ValueError(f"Unknown method: {method}")

        W_curr = W0 + dw_merged
        a_diag[idx] = eval_accuracy(W_curr, task.head, task.X_test, task.y_test)

        if K_curr in horizon_set:
            per_task_acc = [
                eval_accuracy(W_curr, t.head, t.X_test, t.y_test) for t in tasks[:K_curr]
            ]
            base_acc = eval_accuracy(
                W_curr, suite.base_task.head, suite.base_task.X_test, suite.base_task.y_test
            )
            max_single = max(float(np.linalg.norm(dw, 2)) for dw in deltas[:K_curr])
            spec_ratio = float(np.linalg.norm(dw_merged, 2)) / max(max_single, 1e-12)
            func_interfs = []
            for t in tasks[:K_curr]:
                err = np.linalg.norm(t.X_test @ (dw_merged - t.delta_w).T, "fro")
                ref = max(float(np.linalg.norm(t.X_test @ t.delta_w.T, "fro")), 1e-12)
                func_interfs.append(float(err / ref))

            if method == "ortho_single":
                assert ortho_state is not None
                nz = [p for p in ortho_state.projected_deltas if np.linalg.norm(p, "fro") > 1e-10]
                cos_interf = pairwise_cosine_interference(nz)
            else:
                cos_interf = pairwise_cosine_interference(deltas[:K_curr])

            per_arr = np.array(per_task_acc)
            snapshots[K_curr] = EvalMetrics(
                method=method,
                K=K_curr,
                avg_acc=float(np.mean(per_arr)),
                base_acc=base_acc,
                bwt=float(np.mean(per_arr[:-1] - a_diag[: K_curr - 1])) if K_curr > 1 else 0.0,
                max_forgetting=float(np.max(a_diag[: K_curr - 1] - per_arr[:-1])) if K_curr > 1 else 0.0,
                fwt=float(np.mean(a_prev[1:K_curr] - np.array(a0[1:K_curr]))) if K_curr > 1 else 0.0,
                mean_cos_interference=cos_interf,
                functional_interference=float(np.mean(func_interfs)),
                spectral_norm_ratio=spec_ratio,
                num_experts=1,
                router_acc=1.0,
                per_task_acc=per_task_acc,
            )

    return snapshots


def evaluate_method_continual(
    suite: BenchmarkSuite,
    method: str,
    K: int,
    gamma: float = 0.75,
    tau_retain: float = 0.75,
    seed: int = 42,
) -> EvalMetrics:
    """Convenience wrapper evaluating a single horizon K."""
    return evaluate_method_trajectory(
        suite, method=method, horizons=[K], gamma=gamma, tau_retain=tau_retain, seed=seed
    )[K]
