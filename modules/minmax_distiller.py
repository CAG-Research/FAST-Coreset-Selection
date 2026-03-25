from __future__ import annotations

import logging
import os
import time
from collections import deque
from typing import Any, Dict, Optional, Tuple

import numpy as np
import scipy.sparse as sp
from sklearn.neighbors import NearestNeighbors

from .align import ProcrustesTransform, apply_transform, procrustes_align
from .frequency_selector import DiscriminativeFrequencySelector
from .optim import AdamOptimizer
from .umap_spectral import RFFBank


class MinMaxDistiller:
    def __init__(
        self,
        rff: RFFBank,
        n_select: int = 1000,
        align_every: int = 10,
        is_gamma: float = 1.1,
        mmd_lambda: float = 0.0,
        lr: float = 1e-2,
        steps: int = 200,
        verbose: bool = True,
        align_mode: str = "rigid",
        freq_sampling: str = "uniform",
        lowpass_tau: Optional[float] = None,
        lowpass_tau_min: Optional[float] = None,
        lowpass_tau_max: Optional[float] = None,
        tau_sched: Optional[str] = "cosine",
        top_p: float = 0.5,
        nonrigid_anneal: float = 0.0,
        nonrigid_k: int = 10,
        fisher_alpha: float = 1.0,
        robust_q: float = 4.0,
        diversity_eta: float = 0.5,
        phase_lambda: float = 0.3,
        diversity_mem: int = 256,
        use_dpp: bool = False,
        lambda_div: float = 1e-3,
        dpp_delta: float = 1e-3,
        dpp_every: Optional[int] = None,
        use_gunn: bool = False,
        lambda_match: float = 1e-2,
        pair_neg_freqs: bool = True,
        use_adam: bool = True,
        adam_beta1: float = 0.85,
        adam_beta2: float = 0.999,
        adam_eps: float = 1e-8,
        adam_warmup_ratio: float = 0.1,
        adam_max_grad_norm: float = 1.0,
        adam_min_lr_ratio: float = 0.01,
        adam_use_cosine_schedule: bool = True,
        adam_verbose: bool = False,
        early_stopping: bool = True,
        early_stopping_patience: int = 50,
        early_stopping_min_delta: float = 1e-6,
        use_graph_constraint: bool = False,
        graph_lambda: float = 1e-3,
        A: Optional[sp.csr_matrix] = None,
        L: Optional[sp.csr_matrix] = None,
        X_original: Optional[np.ndarray] = None,
        use_graph_aware_init: bool = False,
        match_second_order: bool = False,
        second_order_lambda: float = 0.1,
        match_covariance: bool = False,
        covariance_lambda: float = 0.01,
    ):
        self.rff = rff
        self.n_select = n_select
        self.align_every = align_every
        self.is_gamma = is_gamma
        self.mmd_lambda = mmd_lambda
        self.lr = lr
        self.steps = steps
        self.verbose = verbose
        self.align_mode = align_mode
        self.freq_sampling = freq_sampling
        self.top_p = top_p
        self.nonrigid_anneal = nonrigid_anneal
        self.nonrigid_k = nonrigid_k

        self.use_graph_constraint = use_graph_constraint
        self.graph_lambda = graph_lambda
        self.A = A
        self.L = L
        self.X_original = X_original
        self._L_nonrigid = None
        self.use_graph_aware_init = use_graph_aware_init
        self.match_second_order = match_second_order
        self.second_order_lambda = second_order_lambda
        self.match_covariance = match_covariance
        self.covariance_lambda = covariance_lambda
        self.lowpass_tau = lowpass_tau
        self.lowpass_tau_min = lowpass_tau_min
        self.lowpass_tau_max = lowpass_tau_max
        self.tau_sched = tau_sched  # "cosine" or "linear"

        self.fisher_alpha = float(fisher_alpha)  # Fisher
        self.robust_q = float("inf") if np.isinf(robust_q) else float(robust_q)
        self.diversity_eta = float(diversity_eta)
        self.phase_lambda = float(phase_lambda)
        self.diversity_mem = int(diversity_mem)
        self.last_omegas = deque(maxlen=self.diversity_mem)
        self._y_ref_cache = None
        self.use_dpp = bool(use_dpp)
        self.lambda_div = float(lambda_div)
        self.dpp_delta = float(dpp_delta)
        self.dpp_every = int(dpp_every) if dpp_every is not None else None
        self.use_gunn = bool(use_gunn)
        self.lambda_match = float(lambda_match)
        self.pair_neg_freqs = bool(pair_neg_freqs)
        self._neg_map = self._build_neg_map(self.rff.omegas)
        self.early_stopping = early_stopping
        self.early_stopping_patience = early_stopping_patience
        self.early_stopping_min_delta = early_stopping_min_delta
        self.adam_optimizer = AdamOptimizer(
            beta1=adam_beta1,
            beta2=adam_beta2,
            eps=adam_eps,
            warmup_ratio=adam_warmup_ratio,
            max_grad_norm=adam_max_grad_norm,
            use_adam=use_adam,
            min_lr_ratio=adam_min_lr_ratio,
            use_cosine_schedule=adam_use_cosine_schedule,
            verbose=adam_verbose,
        )
        self.loss_history = {"spectral_loss": [], "mmd_loss": [], "total_loss": [], "iteration": []}
        self.class_loss_history = {}
        self.viz_manager = None

        self.gunn_stats = {"match_frequency_used": [], "match_k_used": [], "iteration": []}
        self._current_pi = None
        self._current_L_sub = None

    def _record_loss(
        self,
        iteration: int,
        spectral_loss: float,
        mmd_loss: float,
        class_id: Optional[int] = None,
        y_ref: Optional[np.ndarray] = None,
    ):
        total_loss = spectral_loss + self.mmd_lambda * mmd_loss
        self.loss_history["spectral_loss"].append(spectral_loss)
        self.loss_history["mmd_loss"].append(mmd_loss)
        self.loss_history["total_loss"].append(total_loss)
        self.loss_history["iteration"].append(iteration)

        if class_id is not None:
            if class_id not in self.class_loss_history:
                self.class_loss_history[class_id] = {
                    "spectral_loss": [],
                    "mmd_loss": [],
                    "total_loss": [],
                    "iteration": [],
                }
            self.class_loss_history[class_id]["spectral_loss"].append(spectral_loss)
            self.class_loss_history[class_id]["mmd_loss"].append(mmd_loss)
            self.class_loss_history[class_id]["total_loss"].append(total_loss)
            self.class_loss_history[class_id]["iteration"].append(iteration)

    def set_visualization_manager(self, viz_manager):
        self.viz_manager = viz_manager

    def _build_neg_map(self, omegas: np.ndarray, tol: float = 1e-6) -> dict:
        """find the index of i closest to -ω_i using 6-decimal rounding."""

        def key(v):
            return tuple(np.round(v.astype(np.float64), 6))

        table, idx_map = {}, {}
        for i, w in enumerate(omegas):
            idx_map.setdefault(key(w), []).append(i)
        for i, w in enumerate(omegas):
            kneg = key(-w)
            table[i] = idx_map[kneg][0] if kneg in idx_map else i
        return table

    def _apply_neg_pairing(self, idx_f: np.ndarray) -> np.ndarray:
        if not self.pair_neg_freqs or idx_f.size == 0:
            return idx_f
        neg_idx = [self._neg_map.get(int(i), int(i)) for i in idx_f.tolist()]
        return np.unique(
            np.concatenate([idx_f.astype(np.int64), np.asarray(neg_idx, dtype=np.int64)])
        )

    def _dpp_diversity_grad(self, Y_tilde: np.ndarray, omegas_sub: np.ndarray) -> np.ndarray:
        if omegas_sub.size == 0:
            return np.zeros_like(Y_tilde)
        proj = Y_tilde @ omegas_sub.T
        C = np.cos(proj)
        S = np.sin(proj)
        Psi = np.concatenate([C, S], axis=1)
        Kdim = max(1, Psi.shape[1])
        G = (Psi @ Psi.T) / Kdim + self.dpp_delta * np.eye(Psi.shape[0], dtype=Psi.dtype)
        try:
            H = np.linalg.solve(G, Psi)
        except np.linalg.LinAlgError:
            G = G + 1e-6 * np.eye(G.shape[0], dtype=G.dtype)
            H = np.linalg.solve(G, Psi)
        dPsi = -H
        dproj = (-np.sin(proj)) * dPsi[:, : omegas_sub.shape[0]] + (np.cos(proj)) * dPsi[:, omegas_sub.shape[0] :]
        G_div = dproj @ omegas_sub
        return self.lambda_div * G_div

    def _compute_graph_regularization_grad(self, Y_tilde: np.ndarray, pi: np.ndarray) -> np.ndarray:
        if not self.use_graph_constraint or self.L is None:
            return np.zeros_like(Y_tilde)
        L_sub = (
            self.L[np.ix_(pi, pi)].toarray()
            if hasattr(self.L[np.ix_(pi, pi)], "toarray")
            else self.L[np.ix_(pi, pi)]
        )
        G_graph = 2.0 * (L_sub @ Y_tilde)
        self._current_L_sub = L_sub
        return self.graph_lambda * G_graph

    def _compute_second_order_moments(self, Y: np.ndarray, omegas: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        proj = Y @ omegas.T
        cos_feat = np.cos(proj)
        sin_feat = np.sin(proj)
        var_cos = cos_feat.var(axis=0, ddof=0)
        var_sin = sin_feat.var(axis=0, ddof=0)
        return var_cos, var_sin

    def _compute_covariance_features(self, Y: np.ndarray, omegas: np.ndarray, max_pairs: int = 100) -> np.ndarray:
        proj = Y @ omegas.T
        cos_feat = np.cos(proj)
        K = omegas.shape[0]
        if K > max_pairs:
            indices = np.random.choice(K, size=max_pairs, replace=False)
            cos_feat_sub = cos_feat[:, indices]
        else:
            cos_feat_sub = cos_feat
        cov_matrix = np.cov(cos_feat_sub.T)
        return cov_matrix

    def _compute_second_order_grad(
        self, Y_tilde: np.ndarray, omegas: np.ndarray, var_cos_ref: np.ndarray, var_sin_ref: np.ndarray
    ) -> np.ndarray:
        n = Y_tilde.shape[0]
        proj = Y_tilde @ omegas.T
        cos_feat = np.cos(proj)
        sin_feat = np.sin(proj)

        var_cos, var_sin = self._compute_second_order_moments(Y_tilde, omegas)
        err_var_cos = var_cos - var_cos_ref
        err_var_sin = var_sin - var_sin_ref

        mean_cos = cos_feat.mean(axis=0)
        mean_sin = sin_feat.mean(axis=0)

        grad = np.zeros_like(Y_tilde)
        for k in range(omegas.shape[0]):
            omega_k = omegas[k]
            if abs(err_var_cos[k]) > 1e-10:
                cos_centered = cos_feat[:, k] - mean_cos[k]
                grad_cos_k = (
                    -2.0 / np.sqrt(n) * (cos_centered * sin_feat[:, k])[:, None] * omega_k[None, :]
                )
                grad += 2.0 * err_var_cos[k] * grad_cos_k
            if abs(err_var_sin[k]) > 1e-10:
                sin_centered = sin_feat[:, k] - mean_sin[k]
                grad_sin_k = (
                    2.0 / np.sqrt(n) * (sin_centered * cos_feat[:, k])[:, None] * omega_k[None, :]
                )
                grad += 2.0 * err_var_sin[k] * grad_sin_k
        return grad

    def _unified_graph_aware_matching(self, Y_tilde: np.ndarray, Y_ref: np.ndarray, k: int = 64) -> np.ndarray:
        from scipy.optimize import linear_sum_assignment

        n_sel, N = Y_tilde.shape[0], Y_ref.shape[0]

        if not hasattr(self, "_hungarian_first_call"):
            self._hungarian_first_call = True
            print("[Hungarian] Hungarian algorithm to implement global optimal one-to-one matching")
            print(f"  n_sel={n_sel}, N={N}, k={k}")
            print(f"  mode: {'sparse (k<N)' if k < N else 'full matrix'}")
            if self.use_graph_constraint and self.A is not None:
                print("  graph-aware: enabled")
            else:
                print("  graph-aware: disabled")

        D = ((Y_tilde[:, None, :] - Y_ref[None, :, :]) ** 2).sum(axis=2)
        use_graph = self.use_graph_constraint and self.A is not None
        k_actual = min(k, N)

        if k_actual < N:
            cost_matrix = np.full((n_sel, N), np.inf, dtype=np.float64)
            for i in range(n_sel):
                topk_indices = np.argpartition(D[i], k_actual - 1)[:k_actual]
                cost_matrix[i, topk_indices] = D[i, topk_indices]
        else:
            cost_matrix = D.copy()

        if use_graph:
            degrees = np.array(self.A.sum(axis=1)).ravel()
            finite_mask = np.isfinite(cost_matrix)
            cost_matrix[finite_mask] = cost_matrix[finite_mask] / (degrees[None, :][finite_mask] + 1e-8)

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        pi = col_ind.astype(np.int64)

        if len(pi) != n_sel:
            print(
                f"[Warning] Hungarian algorithm returned {len(pi)} matches, not equal to the number of samples {n_sel}"
            )
        if len(np.unique(pi)) < len(pi):
            duplicates = len(pi) - len(np.unique(pi))
            print(f"[Warning] there are {duplicates} duplicate assignments (this should not happen)")
        return pi

    def _graph_aware_mapping(self, Y_tilde: np.ndarray, Y_ref: np.ndarray, topk: int = 128) -> np.ndarray:
        n_sel, N = Y_tilde.shape[0], Y_ref.shape[0]
        D = ((Y_tilde[:, None, :] - Y_ref[None, :, :]) ** 2).sum(axis=2)
        k = min(topk, N)

        if k < N:
            idx_part = np.argpartition(D, kth=k - 1, axis=1)[:, :k]
            row = np.arange(n_sel)[:, None]
            Dk = D[row, idx_part]
            pairs = [(int(t), int(idx_part[t, r]), float(Dk[t, r])) for t in range(n_sel) for r in range(k)]
        else:
            pairs = [(int(t), int(j), float(D[t, j])) for t in range(n_sel) for j in range(N)]

        pairs.sort(key=lambda x: x[2])
        taken = np.zeros(N, dtype=bool)
        pi = -np.ones(n_sel, dtype=np.int64)

        for t, j, dist in pairs:
            if pi[t] == -1 and not taken[j]:
                graph_weight = self._compute_graph_weight(j)
                combined_score = 1.0 / (dist + 1e-8) * graph_weight
                if pi[t] == -1:
                    pi[t] = j
                    taken[j] = True
                else:
                    current_j = pi[t]
                    current_dist = D[t, current_j]
                    current_weight = self._compute_graph_weight(current_j)
                    current_score = 1.0 / (current_dist + 1e-8) * current_weight
                    if combined_score > current_score:
                        taken[current_j] = False
                        pi[t] = j
                        taken[j] = True

        if (pi == -1).any():
            nn = D.argmin(axis=1)
            pi[pi == -1] = nn[pi == -1]
        return pi

    def _compute_graph_weight(self, node_idx: int) -> float:
        if self.A is None:
            return 1.0
        degree = self.A[node_idx].sum()
        return float(degree) + 1e-8

    def _graph_aware_initialization(self, Y_ref: np.ndarray) -> np.ndarray:
        N = Y_ref.shape[0]
        n_select = self.n_select

        if self.A is None:
            idx0 = np.random.choice(N, size=n_select, replace=False)
            return Y_ref[idx0].copy()

        degrees = np.array(self.A.sum(axis=1)).ravel()
        try:
            eigenvals, eigenvecs = sp.linalg.eigsh(self.L, k=min(10, N - 1), which="SM")
            from sklearn.cluster import KMeans

            kmeans = KMeans(n_clusters=n_select, random_state=0, n_init=10)
            cluster_labels = kmeans.fit_predict(eigenvecs[:, : min(5, eigenvecs.shape[1])])

            selected_indices = []
            for cluster_id in range(n_select):
                cluster_mask = cluster_labels == cluster_id
                if np.any(cluster_mask):
                    cluster_degrees = degrees[cluster_mask]
                    cluster_indices = np.where(cluster_mask)[0]
                    best_idx = cluster_indices[np.argmax(cluster_degrees)]
                    selected_indices.append(best_idx)
                else:
                    remaining_indices = np.setdiff1d(np.arange(N), selected_indices)
                    if len(remaining_indices) > 0:
                        selected_indices.append(np.random.choice(remaining_indices))

            while len(selected_indices) < n_select:
                remaining_indices = np.setdiff1d(np.arange(N), selected_indices)
                if len(remaining_indices) == 0:
                    break
                remaining_degrees = degrees[remaining_indices]
                best_remaining_idx = remaining_indices[np.argmax(remaining_degrees)]
                selected_indices.append(best_remaining_idx)

            selected_indices = np.array(selected_indices[:n_select])
            return Y_ref[selected_indices].copy()
        except Exception as e:
            print(f"[GraphAwareInit] Eigenvalue decomposition failed: {e}, falling back to degree centrality")
            top_degree_indices = np.argsort(degrees)[-n_select:]
            return Y_ref[top_degree_indices].copy()

    def _final_unique_assignment(self, Y_tilde: np.ndarray, Y_ref: np.ndarray, topk: int = 128) -> np.ndarray:
        n_sel, N = Y_tilde.shape[0], Y_ref.shape[0]
        D = ((Y_tilde[:, None, :] - Y_ref[None, :, :]) ** 2).sum(axis=2)
        k = min(topk, N)
        if k < N:
            idx_part = np.argpartition(D, kth=k - 1, axis=1)[:, :k]
            row = np.arange(n_sel)[:, None]
            Dk = D[row, idx_part]
            pairs = [(int(t), int(idx_part[t, r]), float(Dk[t, r])) for t in range(n_sel) for r in range(k)]
        else:
            pairs = [(int(t), int(j), float(D[t, j])) for t in range(n_sel) for j in range(N)]
        pairs.sort(key=lambda x: x[2])

        taken = np.zeros(N, dtype=bool)
        pi = -np.ones(n_sel, dtype=np.int64)
        for t, j, _ in pairs:
            if pi[t] == -1 and not taken[j]:
                pi[t] = j
                taken[j] = True
            if (pi != -1).all():
                break
        if (pi == -1).any():
            nn = D.argmin(axis=1)
            pi[pi == -1] = nn[pi == -1]
        return pi

    @staticmethod
    def _select_nearest(Y_ref: np.ndarray, Y_tilde: np.ndarray, topk: int = 1) -> np.ndarray:
        nn = NearestNeighbors(n_neighbors=topk, metric="euclidean").fit(Y_ref)
        _, idx = nn.kneighbors(Y_tilde, n_neighbors=topk, return_distance=True)
        return idx[:, 0]

    def run(
        self,
        Y_ref: np.ndarray,
        Y_init: Optional[np.ndarray] = None,
        align_to_ref: bool = True,
        y_ref: Optional[np.ndarray] = None,
        save_freq_indices: bool = False,
        outdir: Optional[str] = None,
        stage_name: Optional[str] = None,
        enable_visualization: bool = False,
    ) -> Dict[str, Any]:
        y_ref_local = None if (y_ref is None) else np.asarray(y_ref, dtype=np.int64)
        rs = np.random.RandomState(0)
        N, d = Y_ref.shape
        if Y_init is None:
            if self.use_graph_aware_init and self.A is not None:
                logging.info("Using graph-aware initialization")
                Y_tilde = self._graph_aware_initialization(Y_ref)
            else:
                logging.info("Using random initialization")
                idx0 = rs.choice(N, size=self.n_select, replace=False)
                Y_tilde = Y_ref[idx0].copy()
        else:
            Y_tilde = Y_init.copy()

        rff = self.rff
        Cr_ref, Sr_ref = rff.complex_moments(Y_ref)
        mu_ref = rff.mean_feature(Y_ref)

        var_cos_ref_full, var_sin_ref_full = None, None
        if self.match_second_order:
            var_cos_ref_full, var_sin_ref_full = self._compute_second_order_moments(Y_ref, rff.omegas)
            if self.verbose:
                print("[SecondOrder] Computing reference second-order moments")
                print(f"  Var[cos] range: [{var_cos_ref_full.min():.6f}, {var_cos_ref_full.max():.6f}]")
                print(f"  Var[sin] range: [{var_sin_ref_full.min():.6f}, {var_sin_ref_full.max():.6f}]")

        all_freq_indices = set() if save_freq_indices else None

        minmax_start_time = time.time()
        step_times = []

        self._current_selected_indices = None
        best_loss = float("inf")
        best_Y_tilde = Y_tilde.copy()
        no_improve_count = 0
        early_stopped = False

        if hasattr(self.adam_optimizer, "reset"):
            self.adam_optimizer.reset()

        for it in range(self.steps):
            step_start_time = time.time()
            if align_to_ref and (it % self.align_every == 0):
                if self.align_mode == "rigid":
                    Y_aligned, T = procrustes_align(Y_tilde, Y_ref)
                    T = ProcrustesTransform(
                        R=T.R,
                        s=1.0,
                        t=(Y_ref.mean(axis=0, keepdims=True) - Y_tilde.mean(axis=0, keepdims=True) @ T.R).ravel(),
                    )
                    Y_tilde = apply_transform(Y_tilde, T)
                elif self.align_mode == "rigid_scale":
                    Y_tilde, T = procrustes_align(Y_tilde, Y_ref)

            Cr, Sr = rff.complex_moments(Y_tilde)
            mu_t = rff.mean_feature(Y_tilde)
            gk = (Cr - Cr_ref) ** 2 + (Sr - Sr_ref) ** 2

            tfrac = (it + 1) / float(self.steps)
            if (self.lowpass_tau_min is not None) and (self.lowpass_tau_max is not None):
                if self.tau_sched.lower() == "cosine":
                    tau_t = self.lowpass_tau_min + 0.5 * (self.lowpass_tau_max - self.lowpass_tau_min) * (
                        1.0 - np.cos(np.pi * tfrac)
                    )
                elif self.tau_sched.lower() == "linear":
                    tau_t = self.lowpass_tau_min + (self.lowpass_tau_max - self.lowpass_tau_min) * tfrac
                else:
                    tau_t = self.lowpass_tau
            else:
                tau_t = self.lowpass_tau

            omega_norm = np.linalg.norm(rff.omegas, axis=1)
            pool = np.where(omega_norm <= float(tau_t))[0]

            if pool.size == 0:
                pool = np.arange(getattr(rff, "n_freq", len(omega_norm)))
                print(f"    ⚠️ Empty pool at step {it}, using all {pool.size} frequencies...")

            mode = self.freq_sampling.lower()
            if mode == "uniform":
                p = None
                cand = pool
            elif mode == "energy":
                energy = Cr_ref**2 + Sr_ref**2
                p = energy[pool].astype(np.float64) + 1e-12
                p = p / p.sum()
                cand = pool
            elif mode in ("discrepancy", "is"):
                resid = gk[pool]
                k_top = max(1, int(self.top_p * pool.size))
                top_idx_local = np.argsort(resid)[-k_top:]
                cand = pool[top_idx_local]
                omegas_cand = rff.omegas[cand]
                lastW = None
                if len(self.last_omegas) > 0:
                    lastW = np.stack(list(self.last_omegas), axis=0)

                tfrac = (it + 1) / float(self.steps)
                freq_selector = DiscriminativeFrequencySelector(verbose=False)
                scores = freq_selector.compute_discriminative_scores(
                    Y_ref=Y_ref,
                    Y_tilde=Y_tilde,
                    omegas_batch=omegas_cand,
                    y_ref=y_ref_local,
                    fisher_alpha=self.fisher_alpha,
                    robust_q=self.robust_q,
                    phase_lambda=self.phase_lambda,
                    last_omegas=lastW,
                    diversity_eta=self.diversity_eta,
                    tfrac=tfrac,
                    include_second_order=self.match_second_order,
                    second_order_weight=0.5,
                )
                Kb = min(64, cand.size)
                idx_f = freq_selector.pick_frequencies(
                    scores=scores,
                    pool_idx=cand,
                    top_p=self.top_p,
                    is_gamma=self.is_gamma,
                    batch_freq=Kb,
                    rff_omegas=rff.omegas,
                    last_omegas_deque=self.last_omegas,
                    apply_top_p=False,
                )
            else:
                p = None
                cand = pool

            if mode not in ("discrepancy", "is"):
                Kb = min(64, cand.size)
                idx_f = rs.choice(cand, size=Kb, replace=False, p=p if Kb < cand.size else None)

            if it % 50 == 0 or it < 3:
                selected_omega_norm = omega_norm[idx_f]
                print(
                    f"    → Cand: {cand.size:4d} | Selected: {idx_f.size:3d} | ||ω|| 范围: [{selected_omega_norm.min():.3f}, {selected_omega_norm.max():.3f}]",
                    end="",
                )

            if self.pair_neg_freqs:
                idx_f = self._apply_neg_pairing(idx_f)

            if save_freq_indices and all_freq_indices is not None:
                all_freq_indices.update(idx_f)

            Omegas = rff.omegas[idx_f]
            proj = Y_tilde @ Omegas.T
            cosP = np.cos(proj)
            sinP = np.sin(proj)
            Cr_b = Cr[idx_f]
            Sr_b = Sr[idx_f]
            Cr_ref_b = Cr_ref[idx_f]
            Sr_ref_b = Sr_ref[idx_f]
            nsel = Y_tilde.shape[0]
            err_cr = 2.0 * (Cr_b - Cr_ref_b) / nsel
            err_sr = 2.0 * (Sr_b - Sr_ref_b) / nsel
            G = (-sinP * err_cr[None, :]) @ Omegas + (cosP * err_sr[None, :]) @ Omegas

            proj_b = Y_tilde @ rff.omegas[idx_f].T + rff.bias[idx_f][None, :]
            mu_t_b = np.cos(proj_b).mean(axis=0)
            dmu_b = (mu_t_b - mu_ref[idx_f]) / nsel
            G += self.mmd_lambda * (-(np.sin(proj_b) * dmu_b[None, :]) @ Omegas)

            if self.match_second_order and var_cos_ref_full is not None:
                var_cos_ref_b = var_cos_ref_full[idx_f]
                var_sin_ref_b = var_sin_ref_full[idx_f]
                G_second_order = self._compute_second_order_grad(Y_tilde, Omegas, var_cos_ref_b, var_sin_ref_b)
                G += self.second_order_lambda * G_second_order

            if self.use_dpp:
                if it == 0:
                    print("Running DPP...")
                omegas_sub = self.rff.omegas[idx_f]
                G += self._dpp_diversity_grad(Y_tilde, omegas_sub)

            if self.use_gunn:
                tfrac = (it + 1) / float(self.steps)
                n_sel = Y_tilde.shape[0]
                N = Y_ref.shape[0]

                if tfrac < 0.3:
                    _every_match = 15
                elif tfrac < 0.7:
                    _every_match = 30
                else:
                    _every_match = 10

                if tfrac < 0.3:
                    adaptive_match_k = min(int(N * 0.2), max(64, int(n_sel * 1.5)))
                elif tfrac < 0.7:
                    adaptive_match_k = min(int(N * 0.1), max(32, int(n_sel * 1.2)))
                else:
                    adaptive_match_k = min(int(N * 0.05), max(16, int(n_sel * 0.8)))
                adaptive_match_k = min(adaptive_match_k, N)

                self.gunn_stats["match_frequency_used"].append(_every_match)
                self.gunn_stats["match_k_used"].append(adaptive_match_k)
                self.gunn_stats["iteration"].append(it)

                pi = self._unified_graph_aware_matching(Y_tilde, Y_ref, k=adaptive_match_k)
                self._current_pi = pi

                G += (self.lambda_match * 2.0 / max(1, Y_tilde.shape[0])) * (Y_tilde - Y_ref[pi])
                if self.use_graph_constraint:
                    G_graph = self._compute_graph_regularization_grad(Y_tilde, pi)
                    G += G_graph

            if self.nonrigid_anneal > 0.0:
                tfrac = (it + 1) / float(self.steps)
                lam = float(self.nonrigid_anneal) * tfrac
                if (self._L_nonrigid is None) or ((it % self.align_every) == 0):
                    knn = NearestNeighbors(
                        n_neighbors=max(2, self.nonrigid_k), metric="euclidean"
                    ).fit(Y_tilde)
                    dists, idxs = knn.kneighbors(Y_tilde, return_distance=True)
                    rows = np.repeat(np.arange(Y_tilde.shape[0]), idxs.shape[1] - 1)
                    cols = idxs[:, 1:].ravel()
                    sig = np.maximum(1e-6, np.median(dists[:, 1:]))
                    vals = np.exp(-(dists[:, 1:].ravel() ** 2) / (sig**2 + 1e-12))
                    W = sp.csr_matrix(
                        (vals, (rows, cols)),
                        shape=(Y_tilde.shape[0], Y_tilde.shape[0]),
                    )
                    W = 0.5 * (W + W.transpose())
                    d = np.array(W.sum(axis=1)).ravel()
                    self._L_nonrigid = sp.diags(d) - W
                G += lam * (2.0 * (self._L_nonrigid @ Y_tilde))

            Y_tilde, actual_lr = self.adam_optimizer.update(
                params=Y_tilde,
                grad=G,
                base_lr=self.lr,
                current_step=it,
                total_steps=self.steps,
            )

            loss_spec = float(gk.mean())
            loss_mmd = float(((mu_t - mu_ref) ** 2).mean())

            loss_second_order = 0.0
            if self.match_second_order and var_cos_ref_full is not None:
                var_cos_tilde, var_sin_tilde = self._compute_second_order_moments(Y_tilde, rff.omegas)
                loss_var_cos = float(((var_cos_tilde - var_cos_ref_full) ** 2).mean())
                loss_var_sin = float(((var_sin_tilde - var_sin_ref_full) ** 2).mean())
                loss_second_order = loss_var_cos + loss_var_sin

            current_loss = loss_spec + self.mmd_lambda * loss_mmd + self.second_order_lambda * loss_second_order

            if self.early_stopping:
                if current_loss < best_loss - self.early_stopping_min_delta:
                    best_loss = current_loss
                    best_Y_tilde = Y_tilde.copy()
                    no_improve_count = 0
                else:
                    no_improve_count += 1
                if no_improve_count >= self.early_stopping_patience:
                    print(
                        f"\n[EarlyStop] No improvement for {self.early_stopping_patience} steps at iter {it+1}"
                    )
                    print(f"[EarlyStop] Best loss: {best_loss:.6e}, Current loss: {current_loss:.6e}")
                    print("[EarlyStop] Restoring best parameters and stopping optimization")
                    Y_tilde = best_Y_tilde
                    early_stopped = True

            if enable_visualization:
                class_id = None
                if y_ref_local is not None and len(y_ref_local) > 0:
                    if hasattr(self, "_current_selected_indices") and self._current_selected_indices is not None:
                        selected_labels = y_ref_local[self._current_selected_indices]
                        class_id = int(np.bincount(selected_labels).argmax())
                    else:
                        class_id = int(np.bincount(y_ref_local).argmax())
                self._record_loss(it + 1, loss_spec, loss_mmd, class_id, y_ref_local)

            step_end_time = time.time()
            step_duration = step_end_time - step_start_time
            step_times.append(step_duration)

            if self.verbose and (it + 1) % 50 == 0:
                avg_step_time = np.mean(step_times[-50:]) if len(step_times) >= 50 else np.mean(step_times)
                log_msg = (
                    f"[NCFD] it {it+1}/{self.steps}  lr={actual_lr:.6f}  spec={loss_spec:.4e}  mmd={loss_mmd:.4e}"
                )
                if self.match_second_order:
                    log_msg += f"  2nd={loss_second_order:.4e}"
                if self.early_stopping:
                    log_msg += f"  best={best_loss:.4e}  no_imp={no_improve_count}/{self.early_stopping_patience}"
                log_msg += f"  step_time={step_duration:.4f}s  avg={avg_step_time:.4f}s"
                print(log_msg)

            if early_stopped:
                break

        if self.use_gunn:
            n_sel = Y_tilde.shape[0]
            N = Y_ref.shape[0]
            final_k = min(int(N * 0.05), max(16, int(n_sel * 0.8)))
            final_k = min(final_k, N)
        else:
            final_k = 128

        sel_idx = self._unified_graph_aware_matching(Y_tilde, Y_ref, k=final_k)
        self._current_selected_indices = sel_idx

        if save_freq_indices and all_freq_indices is not None and outdir is not None and stage_name is not None:
            freq_indices = np.array(sorted(all_freq_indices), dtype=np.int64)
            freq_idx_path = os.path.join(outdir, f"{stage_name}_freq_idx.npy")
            np.save(freq_idx_path, freq_indices)
            if self.verbose:
                print(f"[MinMaxDistiller] Saved {len(freq_indices)} frequency indices to {freq_idx_path}")

        if enable_visualization and outdir and self.viz_manager is not None:
            self.viz_manager.plot_loss_curves(self.loss_history, outdir, stage_name=stage_name)
            if len(self.class_loss_history) > 1:
                self.viz_manager.plot_class_comparison(self.class_loss_history, outdir, stage_name)
            self.viz_manager.plot_optimal_iteration_analysis(self.loss_history, outdir, stage_name)
            self.viz_manager.save_loss_history(self.loss_history, self.class_loss_history, outdir, stage_name)

        return dict(Y_tilde=Y_tilde, indices=sel_idx)

    def reset_loss_history(self):
        self.loss_history = {"spectral_loss": [], "mmd_loss": [], "total_loss": [], "iteration": []}
        self.class_loss_history = {}
        self.gunn_stats = {"match_frequency_used": [], "match_k_used": [], "iteration": []}

    def get_loss_history(self):
        return {
            "loss_history": self.loss_history,
            "class_loss_history": self.class_loss_history,
            "gunn_stats": self.gunn_stats,
        }

