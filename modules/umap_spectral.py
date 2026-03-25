from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from sklearn.metrics import pairwise_distances
from sklearn.neighbors import NearestNeighbors
from sklearn.utils.extmath import randomized_svd

from .optim import AdamOptimizer
from .utils import l2_normalize_rows, rescale01_sparse


class GraphConstructor:
    """
    Graph constructor class, responsible for UMAP-style graph construction and related operations.
    Contains static method set, can be used without instantiation.
    """

    @staticmethod
    def _smooth_knn_dist(
        dists: np.ndarray,
        k: int,
        local_connectivity: float = 1.0,
        n_iter: int = 64,
        tol: float = 1e-5,
    ) -> Tuple[float, float]:
        if local_connectivity <= 1.0:
            rho = float(dists[1])
        else:
            li = int(np.floor(local_connectivity))
            rho = float(dists[min(li, len(dists) - 1)])
        target = np.log2(k)
        lo, hi = 1e-3, 1e3
        sigma = 1.0
        for _ in range(n_iter):
            psum = 0.0
            for dj in dists[1:]:
                psum += np.exp(-(max(0, dj - rho)) / sigma)
            diff = psum - target
            if abs(diff) < tol:
                break
            if diff > 0:
                hi = sigma
                sigma = (lo + sigma) / 2.0
            else:
                lo = sigma
                sigma = (sigma + hi) / 2.0
        return rho, float(sigma)

    @staticmethod
    def build_umap_graph_multi_k(
        X: np.ndarray,
        k_list: List[int],
        metric: str = "cosine",
        andor_lambda: float = 0.15,
        use_mutual: bool = True,
        use_jaccard: bool = True,
        jaccard_max_edges: int = 5_000_000,
    ) -> sp.csr_matrix:
        N = X.shape[0]
        graphs = []
        for k in k_list:
            nn = NearestNeighbors(n_neighbors=k, metric=metric)
            nn.fit(X)
            dists, idxs = nn.kneighbors(X, return_distance=True)
            rhos = np.zeros(N, dtype=np.float32)
            sigmas = np.zeros(N, dtype=np.float32)
            for i in range(N):
                rho_i, sigma_i = GraphConstructor._smooth_knn_dist(dists[i], k)
                rhos[i], sigmas[i] = rho_i, sigma_i
            rows, cols, vals = [], [], []
            for i in range(N):
                for t in range(k):
                    j = int(idxs[i, t])
                    if i == j:
                        continue
                    w_ji = np.exp(-(max(0.0, dists[i, t] - rhos[i])) / (sigmas[i] + 1e-12))
                    rows.append(i)
                    cols.append(j)
                    vals.append(w_ji)
            V_dir = sp.coo_matrix((vals, (rows, cols)), shape=(N, N)).tocsr()

            VT = V_dir.transpose().tocsr()
            prod = V_dir.multiply(VT)
            fuzzy_or = V_dir + VT - prod
            V_sym = (1.0 - andor_lambda) * fuzzy_or + andor_lambda * prod
            V_sym.eliminate_zeros()
            graphs.append(V_sym)

        A = None
        for G in graphs:
            if A is None:
                A = G.copy()
            else:
                A = A + G - A.multiply(G)
            A.eliminate_zeros()

        if use_mutual:
            AT = A.transpose().tocsr()
            Wmut = A.multiply(AT)
            A = 0.5 * A + 0.5 * Wmut
            A.eliminate_zeros()

        if use_jaccard and A.nnz <= jaccard_max_edges:
            A_bin = A.copy()
            A_bin.data[:] = 1.0
            inter = A_bin.dot(A_bin.transpose()).tocsr()
            deg = np.array(A_bin.sum(axis=1)).ravel()
            rows, cols, vals = [], [], []
            Acoo = A.tocoo()
            for i, j, v in zip(Acoo.row, Acoo.col, Acoo.data):
                inter_ij = inter[i, j]
                uni = deg[i] + deg[j] - inter_ij + 1e-9
                rows.append(i)
                cols.append(j)
                vals.append(v * (inter_ij / uni))
            A = sp.coo_matrix((vals, (rows, cols)), shape=A.shape).tocsr()

        from scipy.sparse.csgraph import minimum_spanning_tree

        D = A.copy().tocsr()
        D.data = 1.0 - np.clip(D.data, 0.0, 1.0)
        MST = minimum_spanning_tree(D)
        MST = MST.maximum(MST.transpose())
        MST_sim = MST.copy()
        MST_sim.data = 1.0 - MST_sim.data
        A = A.maximum(MST_sim)

        return rescale01_sparse(A)

    @staticmethod
    def diffusion_denoise(
        A: sp.csr_matrix, t: float = 0.2, mode: str = "random_walk", steps: int = 2
    ) -> sp.csr_matrix:
        N = A.shape[0]
        A = (A + A.transpose()) * 0.5
        A.eliminate_zeros()
        deg = np.array(A.sum(axis=1)).ravel()
        deg[deg == 0.0] = 1.0
        if mode == "random_walk":
            D_inv = sp.diags(1.0 / deg)
            P = D_inv @ A
            Pk = P.copy()
            for _ in range(max(1, steps - 1)):
                Pk = Pk @ P
            Pk = (Pk + Pk.transpose()) * 0.5
            mask = A.copy()
            mask.data[:] = 1.0
            den = Pk.multiply(mask)
            return rescale01_sparse(den.tocsr())
        else:
            dinv_sqrt = sp.diags(1.0 / np.sqrt(deg))
            Lsym = sp.eye(N) - dinv_sqrt @ A @ dinv_sqrt
            I = sp.eye(N, format="csr")
            K = I - t * Lsym + (t * t / 2.0) * (Lsym @ Lsym)
            K = (K + K.transpose()) * 0.5
            mask = A.copy()
            mask.data[:] = 1.0
            den = K.multiply(mask)
            return rescale01_sparse(den.tocsr())

    @staticmethod
    def graph_laplacian(A: sp.csr_matrix, sym: bool = True) -> sp.csr_matrix:
        A = (A + A.transpose()) * 0.5
        d = np.array(A.sum(axis=1)).ravel()
        if sym:
            dinv_sqrt = sp.diags(1.0 / np.sqrt(np.maximum(d, 1e-12)))
            L = sp.eye(A.shape[0]) - dinv_sqrt @ A @ dinv_sqrt
        else:
            L = sp.diags(d) - A
        return L.tocsr()

    @staticmethod
    def spectral_init(A: sp.csr_matrix, n_components: int) -> np.ndarray:
        L = GraphConstructor.graph_laplacian(A, sym=True)
        k = min(n_components + 1, max(2, L.shape[0] - 1))
        try:
            vals, vecs = spla.eigsh(L, k=k, which="SM", tol=1e-3, maxiter=5000)
        except Exception:
            t0 = 0.3
            K = (sp.eye(L.shape[0]) - t0 * L).tocsr()
            U, S, Vt = randomized_svd(K, n_components=k, n_iter=2, random_state=0)
            vecs = U
        Y0 = vecs[:, 1 : (n_components + 1)]
        Y0 = Y0 - Y0.mean(axis=0, keepdims=True)
        Y0 /= (Y0.std(axis=0, keepdims=True) + 1e-8)
        return Y0.astype(np.float32)


def _find_ab_params(spread: float, min_dist: float) -> Tuple[float, float]:
    A_vals = np.geomspace(0.1, 10.0, 20)
    B_vals = np.geomspace(0.1, 4.0, 20)
    xs = np.linspace(0, spread * 3, 200)
    target = np.zeros_like(xs)
    target[xs < min_dist] = 1.0
    best = (a := 1.0, b := 1.0, 1e9)
    for a in A_vals:
        for b in B_vals:
            pred = 1.0 / (1.0 + a * xs ** (2 * b))
            loss = np.mean((pred - target) ** 2)
            if loss < best[2]:
                best = (a, b, loss)
    return float(best[0]), float(best[1])


@dataclass
class RFFBank:
    d: int
    n_freq: int
    sigma: float = 1.0
    seed: int = 0

    def __post_init__(self):
        rs = np.random.RandomState(self.seed)
        self.omegas = rs.normal(
            0.0, 1.0 / (self.sigma + 1e-12), size=(self.n_freq, self.d)
        ).astype(np.float32)
        self.bias = rs.uniform(0, 2 * np.pi, size=(self.n_freq,)).astype(np.float32)

    def features(self, Y: np.ndarray) -> np.ndarray:
        proj = Y @ self.omegas.T + self.bias[None, :]
        return np.cos(proj)

    def mean_feature(self, Y: np.ndarray) -> np.ndarray:
        return self.features(Y).mean(axis=0)

    def complex_moments(self, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        proj = Y @ self.omegas.T
        Cr = np.cos(proj).mean(axis=0)
        Sr = np.sin(proj).mean(axis=0)
        return Cr, Sr


@dataclass
class RFFMix:
    sigmas: List[float]
    banks: List[RFFBank]

    def __init__(self, d: int, n_freq: int, sigmas: List[float], seed: int = 0):
        self.sigmas = [float(s) for s in sigmas if float(s) > 0]
        n_per = max(1, int(np.ceil(n_freq / max(1, len(self.sigmas)))))
        self.banks = []
        rs = np.random.RandomState(seed)
        for s in self.sigmas:
            b = RFFBank(d=d, n_freq=n_per, sigma=s, seed=int(rs.randint(0, 10**6)))
            self.banks.append(b)
        self.omegas = np.concatenate([b.omegas for b in self.banks], axis=0)
        self.bias = np.concatenate([b.bias for b in self.banks], axis=0)
        self.sigma_per = np.concatenate(
            [np.full(b.n_freq, b.sigma, dtype=np.float32) for b in self.banks], axis=0
        )
        self.sigma = float(np.median(self.sigma_per))

    def features(self, Y: np.ndarray) -> np.ndarray:
        proj = Y @ self.omegas.T + self.bias[None, :]
        return np.cos(proj)

    def mean_feature(self, Y: np.ndarray) -> np.ndarray:
        return self.features(Y).mean(axis=0)

    def complex_moments(self, Y: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        proj = Y @ self.omegas.T
        Cr = np.cos(proj).mean(axis=0)
        Sr = np.sin(proj).mean(axis=0)
        return Cr, Sr


class UMAPSpectral:
    def __init__(
        self,
        n_components: int = 32,
        k_list: List[int] = [15, 50],
        metric: str = "cosine",
        andor_lambda: float = 0.15,
        enable_diffusion: bool = True,
        diffusion_t: float = 0.2,
        diffusion_mode: str = "random_walk",
        diffusion_steps: int = 2,
        min_dist: float = 0.1,
        spread: float = 1.0,
        negative_sample_rate: int = 5,
        n_epochs: int = 200,
        lr: float = 2e-3,
        random_state: int = 0,
        use_mutual: bool = True,
        use_jaccard: bool = True,
        jaccard_max_edges: int = 5_000_000,
        verbose: bool = True,
        graph_reg_lambda: float = 0.0,
        graph_reg_mode: str = "smooth",
        graph_reg_t: float = 0.0,
        mmd_lambda: float = 0.0,
        mmd_start_epoch: Optional[int] = None,
        rff_mmd_nfreq: int = 512,
        rff_mmd_sigma: Optional[float] = None,
        rff_mmd_batch: int = 128,
        rff_lowpass_c: float = 2.0,
        rff_mmd_sigmas: Optional[List[float]] = None,
        use_adam: bool = False,
        adam_beta1: float = 0.9,
        adam_beta2: float = 0.999,
        adam_eps: float = 1e-8,
        adam_warmup_ratio: float = 0.1,
    ):
        self.n_components = n_components
        self.k_list = k_list
        self.metric = metric
        self.andor_lambda = andor_lambda
        self.enable_diffusion = enable_diffusion
        self.diffusion_t = diffusion_t
        self.diffusion_mode = diffusion_mode
        self.diffusion_steps = diffusion_steps
        self.min_dist = min_dist
        self.spread = spread
        self.negative_sample_rate = negative_sample_rate
        self.n_epochs = n_epochs
        self.lr = lr
        self.rs = np.random.RandomState(random_state)
        self.use_mutual = use_mutual
        self.use_jaccard = use_jaccard
        self.jaccard_max_edges = jaccard_max_edges
        self.verbose = verbose

        self.A_: Optional[sp.csr_matrix] = None
        self.Y_: Optional[np.ndarray] = None
        self.X_: Optional[np.ndarray] = None
        self.nn_index_: Optional[NearestNeighbors] = None
        self.a_, self.b_ = _find_ab_params(spread=spread, min_dist=min_dist)

        self.graph_reg_lambda = graph_reg_lambda
        self.graph_reg_mode = graph_reg_mode
        self.graph_reg_t = graph_reg_t
        self.mmd_lambda = mmd_lambda
        self.mmd_start_epoch = mmd_start_epoch
        self.rff_mmd_nfreq = rff_mmd_nfreq
        self.rff_mmd_sigma = rff_mmd_sigma
        self.rff_mmd_batch = rff_mmd_batch
        self.rff_lowpass_c = rff_lowpass_c
        self.rff_mmd_sigmas = rff_mmd_sigmas
        self.adam_optimizer = AdamOptimizer(
            beta1=adam_beta1,
            beta2=adam_beta2,
            eps=adam_eps,
            warmup_ratio=adam_warmup_ratio,
            use_adam=use_adam,
            verbose=False,
        )

        self.L_: Optional[sp.csr_matrix] = None
        self.rff_mmd_: Optional[RFFBank] = None
        self.Y_ref_: Optional[np.ndarray] = None
        self.mu_ref_: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray):
        X = np.ascontiguousarray(X, dtype=np.float32)
        if self.metric == "cosine":
            X = l2_normalize_rows(X)
        self.X_ = X

        umap_start_time = time.time()

        if self.verbose:
            print("[UMAP-S] Building multi-k graph...")
        A0 = GraphConstructor.build_umap_graph_multi_k(
            X,
            self.k_list,
            metric=self.metric,
            andor_lambda=self.andor_lambda,
            use_mutual=self.use_mutual,
            use_jaccard=self.use_jaccard,
            jaccard_max_edges=self.jaccard_max_edges,
        )
        if self.verbose:
            print(f"[UMAP-S] Graph nnz: {A0.nnz}")

        if self.enable_diffusion:
            if self.verbose:
                print("[UMAP-S] Diffusion denoise...")
            A = GraphConstructor.diffusion_denoise(
                A0, t=self.diffusion_t, mode=self.diffusion_mode, steps=self.diffusion_steps
            )
        else:
            A = A0
        self.A_ = A
        self.L_ = GraphConstructor.graph_laplacian(A, sym=True)

        if self.verbose:
            print("[UMAP-S] Spectral init...")
        Y0 = GraphConstructor.spectral_init(A, n_components=self.n_components)
        self.Y_ = Y0.copy()

        self.nn_index_ = NearestNeighbors(n_neighbors=max(self.k_list), metric=self.metric).fit(X)

        if self.mmd_lambda > 0.0:
            if self.rff_mmd_sigma is None:
                rs_local = np.random.RandomState(self.rs.randint(0, 10**6))
                sub = rs_local.choice(Y0.shape[0], size=min(4000, Y0.shape[0]), replace=False)
                med = float(np.median(pairwise_distances(Y0[sub], metric="euclidean")))
                self.rff_mmd_sigma = max(1e-6, med / np.sqrt(Y0.shape[1]))
            if (self.rff_mmd_sigmas is not None) and (len(self.rff_mmd_sigmas) > 0):
                self.rff_mmd_ = RFFMix(
                    d=Y0.shape[1], n_freq=self.rff_mmd_nfreq, sigmas=self.rff_mmd_sigmas, seed=0
                )
            else:
                self.rff_mmd_ = RFFBank(d=Y0.shape[1], n_freq=self.rff_mmd_nfreq, sigma=self.rff_mmd_sigma, seed=0)
            self.Y_ref_ = Y0.copy()
            self.mu_ref_ = self.rff_mmd_.mean_feature(self.Y_ref_)
            if self.mmd_start_epoch is None:
                self.mmd_start_epoch = int(0.4 * self.n_epochs)

        if self.verbose:
            print("[UMAP-S] Graph construction completed, Running FCD...")

        umap_end_time = time.time()
        umap_duration = umap_end_time - umap_start_time
        print(
            f"[UMAP-S] UMAP dimensionality reduction completed, total time: {umap_duration:.4f} seconds"
        )
        return self

