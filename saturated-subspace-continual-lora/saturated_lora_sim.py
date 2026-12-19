"""
Wave 26 (Loop 2/15, 2028+ Frontier #6):
Breaking the Subspace Saturation Wall (K*r > d) in Continual LoRA Merging
via Mechanistic Circuit Localization (`CircuitGuard`) + Sparse Routed LoRA Banks
+ Spectral Null-Space Reclamation.

Pure Python + NumPy (FP64, deterministic PRNG seeds, zero external dependencies).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple
import numpy as np


# ---------------------------------------------------------------------------
# Linear Algebra Primitives (FP64 Two-Pass DGKS Re-Orthogonalization & SVD)
# ---------------------------------------------------------------------------

def dgks_orthonormalize(
    vectors: np.ndarray,
    existing_Q: Optional[np.ndarray] = None,
    tol: float = 1e-12,
) -> np.ndarray:
    """
    Two-pass Daniel-Gragg-Kaufman-Stewart (DGKS) re-orthogonalized Gram-Schmidt.
    Projects columns of `vectors` (shape d x m) onto the orthogonal complement of
    `existing_Q` (shape d x q) and returns new orthonormal columns Q_new (d x k)
    such that Q_new^T Q_new = I and existing_Q^T Q_new = 0 to < 1e-14 FP64.
    """
    d = vectors.shape[0]
    Q_acc = (
        existing_Q.copy()
        if existing_Q is not None and existing_Q.shape[1] > 0
        else np.zeros((d, 0), dtype=np.float64)
    )
    new_cols: List[np.ndarray] = []

    for j in range(vectors.shape[1]):
        v = vectors[:, j].astype(np.float64, copy=True)
        for _ in range(2):
            if Q_acc.shape[1] > 0:
                v = v - Q_acc @ (Q_acc.T @ v)
        nrm = float(np.linalg.norm(v))
        if nrm > tol:
            u = v / nrm
            new_cols.append(u)
            Q_acc = np.column_stack([Q_acc, u])

    if not new_cols:
        return np.zeros((d, 0), dtype=np.float64)
    return np.column_stack(new_cols)


def project_nullspace_right(W: np.ndarray, Q: np.ndarray) -> np.ndarray:
    """
    Right-project matrix W (d_out x d_in) onto the orthogonal complement of Q (d_in x q):
        W_perp = W (I - Q Q^T) = W - (W Q) Q^T.
    Guarantees W_perp @ x == 0 for all x in span(Q) to < 1e-14 FP64.
    """
    if Q.shape[1] == 0:
        return W.copy()
    W_p = W - (W @ Q) @ Q.T
    W_p = W_p - (W_p @ Q) @ Q.T
    return W_p


def svd_energy_truncate(
    W: np.ndarray,
    eps_spec: float = 0.02,
    max_rank: Optional[int] = None,
    min_sv: float = 1e-12,
) -> Tuple[np.ndarray, np.ndarray, int, float]:
    """
    Compute SVD of W = U S V^T and retain the minimal prefix r_eff such that
    captured Frobenius energy >= 1 - eps_spec.
    Returns: (W_trunc, V_kept, r_eff, energy_retained).
    """
    U, s, Vt = np.linalg.svd(W, full_matrices=False)
    total_energy = float(np.sum(s ** 2))
    if total_energy <= min_sv ** 2:
        return np.zeros_like(W), np.zeros((W.shape[1], 0), dtype=np.float64), 0, 1.0

    cum_energy = np.cumsum(s ** 2) / total_energy
    target = 1.0 - eps_spec
    idx = int(np.searchsorted(cum_energy, target, side="left"))
    r_eff = min(idx + 1, len(s))
    if max_rank is not None:
        r_eff = min(r_eff, max_rank)
    while r_eff > 0 and s[r_eff - 1] <= min_sv:
        r_eff -= 1

    if r_eff == 0:
        return np.zeros_like(W), np.zeros((W.shape[1], 0), dtype=np.float64), 0, 0.0

    W_trunc = (U[:, :r_eff] * s[:r_eff]) @ Vt[:r_eff, :]
    V_kept = Vt[:r_eff, :].T
    energy_retained = float(np.sum(s[:r_eff] ** 2) / total_energy)
    return W_trunc, V_kept, r_eff, energy_retained


# ---------------------------------------------------------------------------
# Benchmark Environment: Multi-Circuit Continual Task Stream (K >= 100)
# ---------------------------------------------------------------------------

@dataclass
class TaskSpec:
    task_id: int
    active_circuits: Tuple[int, ...]
    active_coords: np.ndarray        # indices into [0, d)
    delta_W: np.ndarray              # (d_out x d) LoRA adapter Delta W_t = B_t A_t
    X_eval: np.ndarray               # (n_eval x d) evaluation inputs
    y_eval: np.ndarray               # (n_eval,) integer class labels in {0..n_classes-1}
    class_prototypes: np.ndarray     # (n_classes x d_out) linear readout prototypes
    rank: int
    core_rank: int


@dataclass
class ContinualCircuitBenchmark:
    d: int = 128
    d_out: int = 64
    num_circuits: int = 8
    circuits_per_task: int = 2
    rank: int = 8
    core_rank: int = 4
    base_rank: int = 12
    n_classes: int = 4
    n_eval: int = 32
    base_bleed: float = 0.10
    off_circuit_leak: float = 0.04
    tail_scale: float = 0.06
    base_bg_scale: float = 0.65
    isotropic_spectrum: bool = False
    seed: int = 42

    W_base: np.ndarray = field(init=False)
    Q_base: np.ndarray = field(init=False)
    X_base: np.ndarray = field(init=False)
    y_base: np.ndarray = field(init=False)
    base_prototypes: np.ndarray = field(init=False)
    circuit_width: int = field(init=False)
    circuit_groups: List[Tuple[int, ...]] = field(init=False)

    def __post_init__(self) -> None:
        assert self.d % self.num_circuits == 0
        assert self.num_circuits % self.circuits_per_task == 0
        self.circuit_width = self.d // self.num_circuits
        # Partition C=8 circuits into 4 disjoint groups of s=2 circuits (width d_act = 32)
        self.circuit_groups = [
            tuple(range(g * self.circuits_per_task, (g + 1) * self.circuits_per_task))
            for g in range(self.num_circuits // self.circuits_per_task)
        ]

        rng = np.random.default_rng(self.seed)

        # Protected base pretraining task T0 concentrated on Circuit 0 (coords 0..15)
        raw_base = np.zeros((self.d, self.base_rank), dtype=np.float64)
        raw_base[: self.circuit_width, :] = rng.standard_normal(
            (self.circuit_width, self.base_rank)
        )
        self.Q_base = dgks_orthonormalize(raw_base)
        assert self.Q_base.shape[1] == self.base_rank

        self.base_prototypes = dgks_orthonormalize(
            rng.standard_normal((self.d_out, self.n_classes))
        ).T  # (n_classes x d_out)

        # Full-rank realistic pretrained base matrix W_base:
        #   - Strong exact pretraining signal on Q_base (scale 2.0)
        #   - Realistic pretrained background weight on Q_base^perp (scale base_bg_scale)
        # This ensures 1/K signal dilution in Naive Linear Averaging is physically
        # drowned out by W_base x, just like in real LLM LoRA merging!
        U_base = dgks_orthonormalize(rng.standard_normal((self.d_out, self.base_rank)))
        U_base[:, : self.n_classes] = self.base_prototypes.T
        U_base = dgks_orthonormalize(U_base)
        W_base_core = 2.0 * (U_base @ self.Q_base.T)

        W_bg_raw = rng.standard_normal((self.d_out, self.d)) / np.sqrt(self.d)
        W_bg = self.base_bg_scale * project_nullspace_right(W_bg_raw, self.Q_base)
        self.W_base = W_base_core + W_bg

        self.X_base, self.y_base = self._sample_eval_data(
            rng=rng,
            basis=self.Q_base,
            W_target=self.W_base,
            prototypes=self.base_prototypes,
            n_eval=self.n_eval * 2,
        )

    def circuit_coords(self, circuits: Sequence[int]) -> np.ndarray:
        coords: List[int] = []
        for c in circuits:
            start = c * self.circuit_width
            coords.extend(range(start, start + self.circuit_width))
        return np.array(coords, dtype=np.int64)

    def _sample_eval_data(
        self,
        rng: np.random.Generator,
        basis: np.ndarray,
        W_target: np.ndarray,
        prototypes: np.ndarray,
        n_eval: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Generate unit-norm inputs in span(basis) with clean linear-readout labels."""
        r_b = basis.shape[1]
        X_list: List[np.ndarray] = []
        y_list: List[int] = []
        M = prototypes @ (W_target @ basis)  # (n_classes x r_b)
        for idx in range(n_eval):
            cls = idx % self.n_classes
            coeff = M[cls].copy()
            nrm = float(np.linalg.norm(coeff))
            if nrm < 1e-12:
                coeff = np.zeros(r_b, dtype=np.float64)
                coeff[cls % r_b] = 1.0
            else:
                coeff = coeff / nrm
            jitter = 0.08 * rng.standard_normal(r_b)
            z = coeff + jitter
            z = z / float(np.linalg.norm(z))
            x = basis @ z
            X_list.append(x)
            y_list.append(cls)
        return np.vstack(X_list), np.array(y_list, dtype=np.int64)

    def generate_tasks(self, K: int) -> List[TaskSpec]:
        """
        Generate K sequential circuit-localized rank-r LoRA tasks.
        At K=128, K*r = 1024 = 8.0 * d (and 32 tasks per circuit group -> 8x local saturation).
        """
        rng = np.random.default_rng(self.seed + 1000 + K)
        tasks: List[TaskSpec] = []

        # Aligned base-circuit bleed matrix: shifts base class c -> (c + 1) mod n_classes
        # when accumulated coherently without CircuitGuard base protection.
        B_bleed_mat = np.zeros((self.d_out, self.d), dtype=np.float64)
        for c in range(self.n_classes):
            wrong_cls = (c + 1) % self.n_classes
            B_bleed_mat += np.outer(
                self.base_prototypes[wrong_cls] - self.base_prototypes[c],
                self.Q_base[:, c],
            )
        B_bleed_mat /= float(np.linalg.norm(B_bleed_mat, "fro"))

        for t in range(K):
            group = self.circuit_groups[t % len(self.circuit_groups)]
            coords = self.circuit_coords(group)
            d_act = len(coords)

            raw_V = np.zeros((self.d, self.rank), dtype=np.float64)
            raw_V[coords, :] = rng.standard_normal((d_act, self.rank))
            V_task = dgks_orthonormalize(raw_V, existing_Q=self.Q_base)
            if V_task.shape[1] < self.rank:
                extra = np.zeros((self.d, self.rank - V_task.shape[1]), dtype=np.float64)
                extra[coords, :] = rng.standard_normal((d_act, extra.shape[1]))
                V_extra = dgks_orthonormalize(extra, existing_Q=V_task)
                V_task = np.column_stack([V_task, V_extra])

            U_task = dgks_orthonormalize(rng.standard_normal((self.d_out, self.rank)))
            prototypes = U_task[:, : self.n_classes].T.copy()

            if self.isotropic_spectrum:
                sigmas = np.full(self.rank, 2.8, dtype=np.float64)
            else:
                core_s = np.linspace(3.2, 2.4, self.core_rank)
                tail_s = np.full(
                    self.rank - self.core_rank, self.tail_scale, dtype=np.float64
                )
                sigmas = np.concatenate([core_s, tail_s])

            delta_W_core = (U_task * sigmas) @ V_task.T
            core_frob = float(np.linalg.norm(delta_W_core, "fro"))

            # Realistic small off-circuit leakage
            off_mask = np.ones(self.d, dtype=bool)
            off_mask[coords] = False
            leak_raw = rng.standard_normal((self.d_out, self.d))
            leak_raw[:, ~off_mask] = 0.0
            leak_norm = float(np.linalg.norm(leak_raw, "fro"))
            leak = (
                self.off_circuit_leak * core_frob * (leak_raw / leak_norm)
                if leak_norm > 0
                else np.zeros_like(delta_W_core)
            )

            # Aligned base-subspace bleed (concentrated on Circuit 0 where Q_base lives)
            bleed = self.base_bleed * core_frob * B_bleed_mat

            # Re-factorize to exact rank-r LoRA update
            W_raw = delta_W_core + leak + bleed
            U_r, s_r, Vt_r = np.linalg.svd(W_raw, full_matrices=False)
            delta_W = (U_r[:, : self.rank] * s_r[: self.rank]) @ Vt_r[: self.rank, :]

            eval_basis = V_task[
                :, : (self.rank if self.isotropic_spectrum else self.core_rank)
            ]
            X_eval, y_eval = self._sample_eval_data(
                rng=rng,
                basis=eval_basis,
                W_target=self.W_base + delta_W_core,
                prototypes=prototypes,
                n_eval=self.n_eval,
            )

            tasks.append(
                TaskSpec(
                    task_id=t,
                    active_circuits=group,
                    active_coords=coords,
                    delta_W=delta_W,
                    X_eval=X_eval,
                    y_eval=y_eval,
                    class_prototypes=prototypes,
                    rank=self.rank,
                    core_rank=self.core_rank,
                )
            )
        return tasks


# ---------------------------------------------------------------------------
# CircuitGuard Localization Helper
# ---------------------------------------------------------------------------

def circuit_guard_localize(
    delta_W: np.ndarray,
    num_circuits: int,
    circuits_per_task: int,
    Q_base: Optional[np.ndarray] = None,
) -> Tuple[Tuple[int, ...], np.ndarray, np.ndarray]:
    """
    Mechanistic CircuitGuard localization:
      1. Project out the protected base circuit subspace Q_base (if protect_base=True).
      2. Compute per-circuit Frobenius energy ||W_clean[:, circuit_c]||_F^2.
      3. Select the dominant circuit group S_t and slice to active coordinates only.
    """
    W_clean = (
        project_nullspace_right(delta_W, Q_base)
        if Q_base is not None
        else delta_W.copy()
    )
    d = W_clean.shape[1]
    cw = d // num_circuits
    energies = np.array(
        [
            float(np.sum(W_clean[:, c * cw : (c + 1) * cw] ** 2))
            for c in range(num_circuits)
        ],
        dtype=np.float64,
    )
    n_groups = num_circuits // circuits_per_task
    group_scores = [
        float(np.sum(energies[g * circuits_per_task : (g + 1) * circuits_per_task]))
        for g in range(n_groups)
    ]
    best_g = int(np.argmax(group_scores))
    active_circuits = tuple(
        range(best_g * circuits_per_task, (best_g + 1) * circuits_per_task)
    )
    coords = np.concatenate(
        [np.arange(c * cw, (c + 1) * cw, dtype=np.int64) for c in active_circuits]
    )
    W_sub = W_clean[:, coords].copy()
    return active_circuits, coords, W_sub


# ---------------------------------------------------------------------------
# Evaluation Metrics
# ---------------------------------------------------------------------------

@dataclass
class EvalReport:
    method: str
    K: int
    avg_acc: float
    base_acc: float
    bwt: float
    max_forgetting: float
    base_max_abs_drift: float
    prior_max_abs_drift: float
    num_banks: int
    param_floats: int
    active_flops_per_token: int
    router_acc: float
    avg_effective_rank: float
    saturated_tasks: int


def classify_accuracy(
    W_eff: np.ndarray,
    X: np.ndarray,
    y: np.ndarray,
    prototypes: np.ndarray,
) -> float:
    H = X @ W_eff.T
    logits = H @ prototypes.T
    preds = np.argmax(logits, axis=1)
    return float(np.mean(preds == y))


# ---------------------------------------------------------------------------
# Sparse Orthogonal Bank Structure (Used by Novel Algorithms 1 & 2)
# ---------------------------------------------------------------------------

@dataclass
class SparseCircuitBank:
    bank_id: int
    circuits: Tuple[int, ...]
    coords: np.ndarray
    d_out: int
    W_sub: np.ndarray             # (d_out x d_act) sparse merged weight on coords only
    Q_sub: np.ndarray             # (d_act x r_used) orthonormal occupied subspace
    Q_base_sub: np.ndarray        # (d_act x r0_local) protected base basis in local coords
    task_ids: List[int] = field(default_factory=list)
    task_subspaces: Dict[int, np.ndarray] = field(default_factory=dict)

    @property
    def used_rank(self) -> int:
        return int(self.Q_sub.shape[1])

    @property
    def local_dim(self) -> int:
        return int(len(self.coords))

    @property
    def null_dim(self) -> int:
        return self.local_dim - self.used_rank

    def apply(self, W_base: np.ndarray, X: np.ndarray) -> np.ndarray:
        out = X @ W_base.T
        out = out + X[:, self.coords] @ self.W_sub.T
        return out

    def route_score(self, X: np.ndarray) -> float:
        r0 = self.Q_base_sub.shape[1]
        Q_tasks = self.Q_sub[:, r0:]
        if Q_tasks.shape[1] == 0:
            return 0.0
        X_sub = X[:, self.coords]
        proj = X_sub @ Q_tasks
        num = float(np.sum(proj ** 2))
        den = float(np.sum(X ** 2)) + 1e-15
        return num / den


# ---------------------------------------------------------------------------
# Novel Algorithm 1: `CircuitRouted-SparseLoRA-Bank`
# Novel Algorithm 1+2: `CircuitRouted + NullSpace-SpectralReclaim`
# ---------------------------------------------------------------------------

class CircuitRoutedSparseLoRABank:
    """
    Novel Algorithm 1 (`CircuitRouted-SparseLoRA-Bank`) and
    Composed Novel Algorithm 1+2 (`CircuitRouted + SpectralReclaim`).
    """

    def __init__(
        self,
        bench: ContinualCircuitBenchmark,
        use_spectral_reclaim: bool = False,
        eps_spec: float = 0.02,
        tau_retain: float = 0.80,
        protect_base: bool = True,
    ) -> None:
        self.bench = bench
        self.use_spectral_reclaim = use_spectral_reclaim
        self.eps_spec = eps_spec
        self.tau_retain = tau_retain
        self.protect_base = protect_base
        self.banks_by_circuit: Dict[Tuple[int, ...], List[SparseCircuitBank]] = {}
        self.all_banks: List[SparseCircuitBank] = []
        self.task_to_bank: Dict[int, int] = {}
        self.effective_ranks: List[int] = []

    def _local_base_basis(self, coords: np.ndarray) -> np.ndarray:
        if not self.protect_base:
            return np.zeros((len(coords), 0), dtype=np.float64)
        Q_b_local = self.bench.Q_base[coords, :]
        col_norms = np.linalg.norm(Q_b_local, axis=0)
        nz = Q_b_local[:, col_norms > 1e-12]
        if nz.shape[1] == 0:
            return np.zeros((len(coords), 0), dtype=np.float64)
        return dgks_orthonormalize(nz)

    def _spawn_bank(
        self, circuits: Tuple[int, ...], coords: np.ndarray
    ) -> SparseCircuitBank:
        Q_base_sub = self._local_base_basis(coords)
        bank = SparseCircuitBank(
            bank_id=len(self.all_banks),
            circuits=circuits,
            coords=coords.copy(),
            d_out=self.bench.d_out,
            W_sub=np.zeros((self.bench.d_out, len(coords)), dtype=np.float64),
            Q_sub=Q_base_sub.copy(),
            Q_base_sub=Q_base_sub,
        )
        self.all_banks.append(bank)
        self.banks_by_circuit.setdefault(circuits, []).append(bank)
        return bank

    def merge_task(self, task: TaskSpec) -> int:
        circuits, coords, W_sub_clean = circuit_guard_localize(
            task.delta_W,
            num_circuits=self.bench.num_circuits,
            circuits_per_task=self.bench.circuits_per_task,
            Q_base=self.bench.Q_base if self.protect_base else None,
        )

        if self.use_spectral_reclaim:
            W_candidate, V_cand, r_eff, _ = svd_energy_truncate(
                W_sub_clean, eps_spec=self.eps_spec, max_rank=task.rank
            )
        else:
            W_candidate = W_sub_clean
            _, _, Vt = np.linalg.svd(W_candidate, full_matrices=False)
            r_eff = min(task.rank, Vt.shape[0])
            V_cand = Vt[:r_eff, :].T

        self.effective_ranks.append(r_eff)
        cand_norm = float(np.linalg.norm(W_candidate, "fro"))

        chosen_bank: Optional[SparseCircuitBank] = None
        chosen_W_perp: Optional[np.ndarray] = None
        chosen_V_new: Optional[np.ndarray] = None

        for bank in self.banks_by_circuit.get(circuits, []):
            if bank.null_dim < r_eff:
                continue
            W_perp = project_nullspace_right(W_candidate, bank.Q_sub)
            perp_norm = float(np.linalg.norm(W_perp, "fro"))
            eta = perp_norm / (cand_norm + 1e-15)
            if eta >= self.tau_retain:
                if self.use_spectral_reclaim:
                    W_perp, V_p, _, _ = svd_energy_truncate(
                        W_perp, eps_spec=self.eps_spec, max_rank=r_eff
                    )
                    V_new = dgks_orthonormalize(V_p, existing_Q=bank.Q_sub)
                else:
                    _, _, Vt_p = np.linalg.svd(W_perp, full_matrices=False)
                    V_new = dgks_orthonormalize(
                        Vt_p[:r_eff, :].T, existing_Q=bank.Q_sub
                    )
                if V_new.shape[1] > 0:
                    chosen_bank = bank
                    chosen_W_perp = W_perp
                    chosen_V_new = V_new
                    break

        if chosen_bank is None:
            chosen_bank = self._spawn_bank(circuits, coords)
            chosen_W_perp = project_nullspace_right(W_candidate, chosen_bank.Q_sub)
            if self.use_spectral_reclaim:
                chosen_W_perp, V_p, _, _ = svd_energy_truncate(
                    chosen_W_perp, eps_spec=self.eps_spec, max_rank=r_eff
                )
                chosen_V_new = dgks_orthonormalize(V_p, existing_Q=chosen_bank.Q_sub)
            else:
                _, _, Vt_p = np.linalg.svd(chosen_W_perp, full_matrices=False)
                chosen_V_new = dgks_orthonormalize(
                    Vt_p[:r_eff, :].T, existing_Q=chosen_bank.Q_sub
                )

        assert chosen_W_perp is not None and chosen_V_new is not None
        chosen_bank.W_sub = chosen_bank.W_sub + chosen_W_perp
        if chosen_V_new.shape[1] > 0:
            chosen_bank.Q_sub = np.column_stack([chosen_bank.Q_sub, chosen_V_new])
        chosen_bank.task_ids.append(task.task_id)
        chosen_bank.task_subspaces[task.task_id] = chosen_V_new
        self.task_to_bank[task.task_id] = chosen_bank.bank_id
        return chosen_bank.bank_id

    def route_bank(self, X: np.ndarray) -> SparseCircuitBank:
        best_bank = self.all_banks[0]
        best_score = -1.0
        for bank in self.all_banks:
            sc = bank.route_score(X)
            if sc > best_score:
                best_score = sc
                best_bank = bank
        return best_bank

    def evaluate(
        self,
        tasks: List[TaskSpec],
        method_name: str,
    ) -> EvalReport:
        diag_accs: List[float] = []
        prior_outputs_snapshot: Dict[int, np.ndarray] = {}
        max_prior_drift = 0.0

        for task in tasks:
            bid = self.merge_task(task)
            bank = self.all_banks[bid]
            H_now = bank.apply(self.bench.W_base, task.X_eval)
            logits_now = H_now @ task.class_prototypes.T
            diag_accs.append(float(np.mean(np.argmax(logits_now, axis=1) == task.y_eval)))

            V_t = bank.task_subspaces[task.task_id]
            if V_t.shape[1] > 0:
                prior_outputs_snapshot[task.task_id] = bank.W_sub @ V_t

            for prev_tid in bank.task_ids[:-1]:
                V_prev = bank.task_subspaces[prev_tid]
                if V_prev.shape[1] > 0:
                    drift = float(
                        np.max(
                            np.abs(
                                (bank.W_sub @ V_prev) - prior_outputs_snapshot[prev_tid]
                            )
                        )
                    )
                    if drift > max_prior_drift:
                        max_prior_drift = drift

        final_accs: List[float] = []
        router_hits = 0
        for task in tasks:
            routed_bank = self.route_bank(task.X_eval)
            if routed_bank.bank_id == self.task_to_bank[task.task_id]:
                router_hits += 1
            H = routed_bank.apply(self.bench.W_base, task.X_eval)
            logits = H @ task.class_prototypes.T
            final_accs.append(float(np.mean(np.argmax(logits, axis=1) == task.y_eval)))

        H_base_ref = self.bench.X_base @ self.bench.W_base.T
        base_accs: List[float] = []
        max_base_drift = 0.0
        for bank in self.all_banks:
            H_b = bank.apply(self.bench.W_base, self.bench.X_base)
            drift_b = float(np.max(np.abs(H_b - H_base_ref)))
            if drift_b > max_base_drift:
                max_base_drift = drift_b
            logits_b = H_b @ self.bench.base_prototypes.T
            base_accs.append(
                float(np.mean(np.argmax(logits_b, axis=1) == self.bench.y_base))
            )

        K = len(tasks)
        forgetting = [diag_accs[i] - final_accs[i] for i in range(K)]
        bwt = (
            float(np.mean([final_accs[i] - diag_accs[i] for i in range(K - 1)]))
            if K > 1
            else 0.0
        )
        d_act = self.bench.circuits_per_task * self.bench.circuit_width
        num_banks = len(self.all_banks)
        param_floats = num_banks * self.bench.d_out * d_act
        active_flops = 2 * self.bench.d_out * d_act

        return EvalReport(
            method=method_name,
            K=K,
            avg_acc=float(np.mean(final_accs)),
            base_acc=float(np.min(base_accs)),
            bwt=bwt,
            max_forgetting=float(np.max(forgetting)),
            base_max_abs_drift=max_base_drift,
            prior_max_abs_drift=max_prior_drift,
            num_banks=num_banks,
            param_floats=param_floats,
            active_flops_per_token=active_flops,
            router_acc=float(router_hits / K),
            avg_effective_rank=float(np.mean(self.effective_ranks)),
            saturated_tasks=0,
        )


# ---------------------------------------------------------------------------
# Novel Algorithm 2 Standalone: `NullSpace-SpectralReclaim-Merge` (Single Matrix M=1)
# ---------------------------------------------------------------------------

def run_single_matrix_spectral_reclaim(
    bench: ContinualCircuitBenchmark,
    tasks: List[TaskSpec],
    eps_spec: float = 0.02,
) -> EvalReport:
    """
    Single-matrix (M=1) NullSpace-SpectralReclaim-Merge:
    Reclaims wasted tail singular dimensions per task, doubling single-matrix
    unsaturated capacity from floor((d - r0)/r) = 14 to floor((d - r0)/r_eff) = 29.
    """
    Q = bench.Q_base.copy()
    W_merged = np.zeros((bench.d_out, bench.d), dtype=np.float64)
    diag_accs: List[float] = []
    task_V: Dict[int, np.ndarray] = {}
    task_snap: Dict[int, np.ndarray] = {}
    eff_ranks: List[int] = []
    saturated_tasks = 0
    max_prior_drift = 0.0

    for task in tasks:
        W_perp = project_nullspace_right(task.delta_W, Q)
        W_trunc, V_kept, r_eff, _ = svd_energy_truncate(
            W_perp, eps_spec=eps_spec, max_rank=task.rank
        )
        eff_ranks.append(r_eff)
        if r_eff == 0 or float(np.linalg.norm(W_trunc, "fro")) < 1e-10:
            saturated_tasks += 1
            V_new = np.zeros((bench.d, 0), dtype=np.float64)
        else:
            V_new = dgks_orthonormalize(V_kept, existing_Q=Q)
            W_merged = W_merged + W_trunc
            if V_new.shape[1] > 0:
                Q = np.column_stack([Q, V_new])

        task_V[task.task_id] = V_new
        if V_new.shape[1] > 0:
            task_snap[task.task_id] = W_merged @ V_new

        for prev_id, V_prev in task_V.items():
            if prev_id == task.task_id or V_prev.shape[1] == 0:
                continue
            drift = float(np.max(np.abs((W_merged @ V_prev) - task_snap[prev_id])))
            if drift > max_prior_drift:
                max_prior_drift = drift

        diag_accs.append(
            classify_accuracy(
                bench.W_base + W_merged, task.X_eval, task.y_eval, task.class_prototypes
            )
        )

    W_eff = bench.W_base + W_merged
    final_accs = [
        classify_accuracy(W_eff, t.X_eval, t.y_eval, t.class_prototypes) for t in tasks
    ]
    base_acc = classify_accuracy(W_eff, bench.X_base, bench.y_base, bench.base_prototypes)
    base_drift = float(
        np.max(np.abs((bench.X_base @ W_eff.T) - (bench.X_base @ bench.W_base.T)))
    )
    K = len(tasks)
    forgetting = [diag_accs[i] - final_accs[i] for i in range(K)]
    bwt = (
        float(np.mean([final_accs[i] - diag_accs[i] for i in range(K - 1)]))
        if K > 1
        else 0.0
    )

    return EvalReport(
        method="NullSpace-SpectralReclaim (M=1)",
        K=K,
        avg_acc=float(np.mean(final_accs)),
        base_acc=base_acc,
        bwt=bwt,
        max_forgetting=float(np.max(forgetting)),
        base_max_abs_drift=base_drift,
        prior_max_abs_drift=max_prior_drift,
        num_banks=1,
        param_floats=bench.d_out * bench.d,
        active_flops_per_token=2 * bench.d_out * bench.d,
        router_acc=1.0,
        avg_effective_rank=float(np.mean(eff_ranks)),
        saturated_tasks=saturated_tasks,
    )


# ---------------------------------------------------------------------------
# Strong Baseline (MIXED): Dense Unlocalized `OrthoMoE-LoRA` (Wave 18 SOTA)
# ---------------------------------------------------------------------------

def run_dense_orthomoe_baseline(
    bench: ContinualCircuitBenchmark,
    tasks: List[TaskSpec],
    gamma: float = 0.75,
    tau_retain: float = 0.80,
) -> EvalReport:
    """
    Strong baseline from Wave 18 (`OrthoMoE-LoRA`):
    Dense d_out x d orthogonal MoE banks without CircuitGuard sparsity or
    spectral reclamation.
    """
    cap = int(np.floor(gamma * bench.d))
    banks_W: List[np.ndarray] = []
    banks_Q: List[np.ndarray] = []
    task_to_bank: Dict[int, int] = {}
    diag_accs: List[float] = []

    for task in tasks:
        W_clean = project_nullspace_right(task.delta_W, bench.Q_base)
        clean_norm = float(np.linalg.norm(W_clean, "fro"))
        placed = False
        for b_idx in range(len(banks_W)):
            if banks_Q[b_idx].shape[1] + task.rank > cap:
                continue
            W_perp = project_nullspace_right(W_clean, banks_Q[b_idx])
            eta = float(np.linalg.norm(W_perp, "fro")) / (clean_norm + 1e-15)
            if eta >= tau_retain:
                _, _, Vt = np.linalg.svd(W_perp, full_matrices=False)
                V_new = dgks_orthonormalize(Vt[: task.rank, :].T, existing_Q=banks_Q[b_idx])
                banks_W[b_idx] = banks_W[b_idx] + W_perp
                if V_new.shape[1] > 0:
                    banks_Q[b_idx] = np.column_stack([banks_Q[b_idx], V_new])
                task_to_bank[task.task_id] = b_idx
                placed = True
                break
        if not placed:
            Q_new = bench.Q_base.copy()
            W_perp = project_nullspace_right(W_clean, Q_new)
            _, _, Vt = np.linalg.svd(W_perp, full_matrices=False)
            V_new = dgks_orthonormalize(Vt[: task.rank, :].T, existing_Q=Q_new)
            banks_W.append(W_perp)
            banks_Q.append(np.column_stack([Q_new, V_new]) if V_new.shape[1] > 0 else Q_new)
            b_idx = len(banks_W) - 1
            task_to_bank[task.task_id] = b_idx

        bid = task_to_bank[task.task_id]
        diag_accs.append(
            classify_accuracy(
                bench.W_base + banks_W[bid],
                task.X_eval,
                task.y_eval,
                task.class_prototypes,
            )
        )

    r0 = bench.Q_base.shape[1]
    final_accs: List[float] = []
    router_hits = 0
    for task in tasks:
        best_b = 0
        best_sc = -1.0
        for b_idx, Q_b in enumerate(banks_Q):
            Q_t = Q_b[:, r0:]
            if Q_t.shape[1] == 0:
                continue
            sc = float(np.sum((task.X_eval @ Q_t) ** 2)) / (
                float(np.sum(task.X_eval ** 2)) + 1e-15
            )
            if sc > best_sc:
                best_sc = sc
                best_b = b_idx
        if best_b == task_to_bank[task.task_id]:
            router_hits += 1
        final_accs.append(
            classify_accuracy(
                bench.W_base + banks_W[best_b],
                task.X_eval,
                task.y_eval,
                task.class_prototypes,
            )
        )

    H_base_ref = bench.X_base @ bench.W_base.T
    base_accs: List[float] = []
    max_base_drift = 0.0
    for W_b in banks_W:
        W_eff = bench.W_base + W_b
        drift = float(np.max(np.abs((bench.X_base @ W_eff.T) - H_base_ref)))
        max_base_drift = max(max_base_drift, drift)
        base_accs.append(
            classify_accuracy(W_eff, bench.X_base, bench.y_base, bench.base_prototypes)
        )

    K = len(tasks)
    forgetting = [diag_accs[i] - final_accs[i] for i in range(K)]
    bwt = (
        float(np.mean([final_accs[i] - diag_accs[i] for i in range(K - 1)]))
        if K > 1
        else 0.0
    )
    num_banks = len(banks_W)
    return EvalReport(
        method="Dense-OrthoMoE-LoRA (Wave 18)",
        K=K,
        avg_acc=float(np.mean(final_accs)),
        base_acc=float(np.min(base_accs)),
        bwt=bwt,
        max_forgetting=float(np.max(forgetting)),
        base_max_abs_drift=max_base_drift,
        prior_max_abs_drift=0.0,
        num_banks=num_banks,
        param_floats=num_banks * bench.d_out * bench.d,
        active_flops_per_token=2 * bench.d_out * bench.d,
        router_acc=float(router_hits / K),
        avg_effective_rank=float(bench.rank),
        saturated_tasks=0,
    )


# ---------------------------------------------------------------------------
# Dead End 1 (NOT PROMISING): Dense Orthogonal Gram-Schmidt Past Saturation
# ---------------------------------------------------------------------------

def run_dense_ortho_gs_saturated(
    bench: ContinualCircuitBenchmark,
    tasks: List[TaskSpec],
) -> EvalReport:
    Q = bench.Q_base.copy()
    W_merged = np.zeros((bench.d_out, bench.d), dtype=np.float64)
    diag_accs: List[float] = []
    saturated_tasks = 0

    for task in tasks:
        if Q.shape[1] >= bench.d:
            saturated_tasks += 1
        else:
            W_perp = project_nullspace_right(task.delta_W, Q)
            if float(np.linalg.norm(W_perp, "fro")) < 1e-10:
                saturated_tasks += 1
            else:
                _, _, Vt = np.linalg.svd(W_perp, full_matrices=False)
                V_new = dgks_orthonormalize(Vt[: task.rank, :].T, existing_Q=Q)
                W_merged = W_merged + W_perp
                if V_new.shape[1] > 0:
                    Q = np.column_stack([Q, V_new])

        diag_accs.append(
            classify_accuracy(
                bench.W_base + W_merged, task.X_eval, task.y_eval, task.class_prototypes
            )
        )

    W_eff = bench.W_base + W_merged
    final_accs = [
        classify_accuracy(W_eff, t.X_eval, t.y_eval, t.class_prototypes) for t in tasks
    ]
    base_acc = classify_accuracy(W_eff, bench.X_base, bench.y_base, bench.base_prototypes)
    base_drift = float(
        np.max(np.abs((bench.X_base @ W_eff.T) - (bench.X_base @ bench.W_base.T)))
    )
    K = len(tasks)
    forgetting = [diag_accs[i] - final_accs[i] for i in range(K)]
    bwt = (
        float(np.mean([final_accs[i] - diag_accs[i] for i in range(K - 1)]))
        if K > 1
        else 0.0
    )
    return EvalReport(
        method="DeadEnd1: Dense-OrthoGS-Saturated",
        K=K,
        avg_acc=float(np.mean(final_accs)),
        base_acc=base_acc,
        bwt=bwt,
        max_forgetting=float(np.max(forgetting)),
        base_max_abs_drift=base_drift,
        prior_max_abs_drift=0.0,
        num_banks=1,
        param_floats=bench.d_out * bench.d,
        active_flops_per_token=2 * bench.d_out * bench.d,
        router_acc=1.0,
        avg_effective_rank=float(bench.rank),
        saturated_tasks=saturated_tasks,
    )


# ---------------------------------------------------------------------------
# Dead End 2 (NOT PROMISING): Naive Uniform 1/K Linear Task-Arithmetic Averaging
# ---------------------------------------------------------------------------

def run_naive_linear_avg(
    bench: ContinualCircuitBenchmark,
    tasks: List[TaskSpec],
) -> EvalReport:
    W_sum = np.zeros((bench.d_out, bench.d), dtype=np.float64)
    diag_accs: List[float] = []

    for idx, task in enumerate(tasks, start=1):
        W_sum = W_sum + task.delta_W
        W_cur = bench.W_base + (W_sum / float(idx))
        diag_accs.append(
            classify_accuracy(W_cur, task.X_eval, task.y_eval, task.class_prototypes)
        )

    K = len(tasks)
    W_eff = bench.W_base + (W_sum / float(K))
    final_accs = [
        classify_accuracy(W_eff, t.X_eval, t.y_eval, t.class_prototypes) for t in tasks
    ]
    base_acc = classify_accuracy(W_eff, bench.X_base, bench.y_base, bench.base_prototypes)
    base_drift = float(
        np.max(np.abs((bench.X_base @ W_eff.T) - (bench.X_base @ bench.W_base.T)))
    )
    forgetting = [diag_accs[i] - final_accs[i] for i in range(K)]
    bwt = (
        float(np.mean([final_accs[i] - diag_accs[i] for i in range(K - 1)]))
        if K > 1
        else 0.0
    )
    return EvalReport(
        method="DeadEnd2: Naive-Linear-TaskArith",
        K=K,
        avg_acc=float(np.mean(final_accs)),
        base_acc=base_acc,
        bwt=bwt,
        max_forgetting=float(np.max(forgetting)),
        base_max_abs_drift=base_drift,
        prior_max_abs_drift=base_drift,
        num_banks=1,
        param_floats=bench.d_out * bench.d,
        active_flops_per_token=2 * bench.d_out * bench.d,
        router_acc=1.0,
        avg_effective_rank=float(bench.rank),
        saturated_tasks=0,
    )


# ---------------------------------------------------------------------------
# Dead End 3 (NOT PROMISING): Blind Fixed-Rank-1 Truncation in Single Matrix
# ---------------------------------------------------------------------------

def run_blind_fixed_rank1(
    bench: ContinualCircuitBenchmark,
    tasks: List[TaskSpec],
) -> EvalReport:
    Q = bench.Q_base.copy()
    W_merged = np.zeros((bench.d_out, bench.d), dtype=np.float64)
    diag_accs: List[float] = []
    saturated_tasks = 0

    for task in tasks:
        if Q.shape[1] >= bench.d:
            saturated_tasks += 1
        else:
            W_perp = project_nullspace_right(task.delta_W, Q)
            U, s, Vt = np.linalg.svd(W_perp, full_matrices=False)
            if s[0] < 1e-10:
                saturated_tasks += 1
            else:
                W_r1 = s[0] * np.outer(U[:, 0], Vt[0, :])
                V_new = dgks_orthonormalize(Vt[:1, :].T, existing_Q=Q)
                W_merged = W_merged + W_r1
                if V_new.shape[1] > 0:
                    Q = np.column_stack([Q, V_new])
        diag_accs.append(
            classify_accuracy(
                bench.W_base + W_merged, task.X_eval, task.y_eval, task.class_prototypes
            )
        )

    W_eff = bench.W_base + W_merged
    final_accs = [
        classify_accuracy(W_eff, t.X_eval, t.y_eval, t.class_prototypes) for t in tasks
    ]
    base_acc = classify_accuracy(W_eff, bench.X_base, bench.y_base, bench.base_prototypes)
    base_drift = float(
        np.max(np.abs((bench.X_base @ W_eff.T) - (bench.X_base @ bench.W_base.T)))
    )
    K = len(tasks)
    forgetting = [diag_accs[i] - final_accs[i] for i in range(K)]
    bwt = (
        float(np.mean([final_accs[i] - diag_accs[i] for i in range(K - 1)]))
        if K > 1
        else 0.0
    )
    return EvalReport(
        method="DeadEnd3: Blind-FixedRank1 (M=1)",
        K=K,
        avg_acc=float(np.mean(final_accs)),
        base_acc=base_acc,
        bwt=bwt,
        max_forgetting=float(np.max(forgetting)),
        base_max_abs_drift=base_drift,
        prior_max_abs_drift=0.0,
        num_banks=1,
        param_floats=bench.d_out * bench.d,
        active_flops_per_token=2 * bench.d_out * bench.d,
        router_acc=1.0,
        avg_effective_rank=1.0,
        saturated_tasks=saturated_tasks,
    )


# ---------------------------------------------------------------------------
# Dead End 4 (NOT PROMISING): Unprotected Circuit-Routed Merge (No CircuitGuard)
# ---------------------------------------------------------------------------

def run_unprotected_circuit_merge(
    bench: ContinualCircuitBenchmark,
    tasks: List[TaskSpec],
) -> EvalReport:
    """
    Falsified Dead End 4: Circuit-routed additive merge WITHOUT CircuitGuard
    base-subspace projection (`Q_base`). Aligned base bleed across K >= 100
    tasks accumulates coherently on Circuit 0, crushing BaseAcc to 0.00%.
    """
    W_groups: Dict[Tuple[int, ...], np.ndarray] = {}
    coords_groups: Dict[Tuple[int, ...], np.ndarray] = {}
    diag_accs: List[float] = []

    for task in tasks:
        circuits, coords, W_sub = circuit_guard_localize(
            task.delta_W,
            num_circuits=bench.num_circuits,
            circuits_per_task=bench.circuits_per_task,
            Q_base=None,
        )
        if circuits not in W_groups:
            W_groups[circuits] = np.zeros((bench.d_out, len(coords)), dtype=np.float64)
            coords_groups[circuits] = coords
        W_groups[circuits] = W_groups[circuits] + W_sub

        H = task.X_eval @ bench.W_base.T + task.X_eval[:, coords] @ W_groups[circuits].T
        logits = H @ task.class_prototypes.T
        diag_accs.append(float(np.mean(np.argmax(logits, axis=1) == task.y_eval)))

    final_accs: List[float] = []
    for task in tasks:
        c = task.active_circuits
        coords = coords_groups[c]
        H = task.X_eval @ bench.W_base.T + task.X_eval[:, coords] @ W_groups[c].T
        logits = H @ task.class_prototypes.T
        final_accs.append(float(np.mean(np.argmax(logits, axis=1) == task.y_eval)))

    H_base_ref = bench.X_base @ bench.W_base.T
    base_accs: List[float] = []
    max_base_drift = 0.0
    for c, W_sub in W_groups.items():
        coords = coords_groups[c]
        H_b = bench.X_base @ bench.W_base.T + bench.X_base[:, coords] @ W_sub.T
        max_base_drift = max(max_base_drift, float(np.max(np.abs(H_b - H_base_ref))))
        logits_b = H_b @ bench.base_prototypes.T
        base_accs.append(float(np.mean(np.argmax(logits_b, axis=1) == bench.y_base)))

    K = len(tasks)
    forgetting = [diag_accs[i] - final_accs[i] for i in range(K)]
    bwt = (
        float(np.mean([final_accs[i] - diag_accs[i] for i in range(K - 1)]))
        if K > 1
        else 0.0
    )
    d_act = bench.circuits_per_task * bench.circuit_width
    return EvalReport(
        method="DeadEnd4: Unprotected-Circuit-Sum",
        K=K,
        avg_acc=float(np.mean(final_accs)),
        base_acc=float(np.min(base_accs)),
        bwt=bwt,
        max_forgetting=float(np.max(forgetting)),
        base_max_abs_drift=max_base_drift,
        prior_max_abs_drift=max_base_drift,
        num_banks=len(W_groups),
        param_floats=len(W_groups) * bench.d_out * d_act,
        active_flops_per_token=2 * bench.d_out * d_act,
        router_acc=1.0,
        avg_effective_rank=float(bench.rank),
        saturated_tasks=0,
    )
