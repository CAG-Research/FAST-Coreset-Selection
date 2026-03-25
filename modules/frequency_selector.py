from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np

from .utils import _safe_mean, _wrap_to_pi


class DiscriminativeFrequencySelector:
    """
    Discriminative Frequency Selector Class
    Used to select the most discriminative frequencies in the MinMax distillation process.
    """

    def __init__(self, verbose: bool = False):
        self.verbose = verbose

    def _log(self, msg: str):
        if self.verbose:
            print(f"[FreqSelector] {msg}")

    def compute_discriminative_scores(
        self,
        Y_ref: np.ndarray,
        Y_tilde: np.ndarray,
        omegas_batch: np.ndarray,
        y_ref: Optional[np.ndarray] = None,
        fisher_alpha: float = 1.0,
        robust_q: float = 4.0,
        phase_lambda: float = 0.3,
        last_omegas: Optional[np.ndarray] = None,
        diversity_eta: float = 0.5,
        tfrac: Optional[float] = None,
        include_second_order: bool = False,
        second_order_weight: float = 0.5,
    ) -> np.ndarray:
        """
        Compute the weighted scores of each candidate frequency based on
        "discriminative + phase + diversity + second order".
        """
        W = omegas_batch.astype(np.float32)  # [K, d]
        Zr = Y_ref.astype(np.float32)
        Zs = Y_tilde.astype(np.float32)

        Phi_r = Zr @ W.T  # [N_ref, K]
        Phi_s = Zs @ W.T  # [n_sel, K]
        C_ref = np.cos(Phi_r).mean(axis=0)  # [K]
        S_ref = np.sin(Phi_r).mean(axis=0)
        C_sel = np.cos(Phi_s).mean(axis=0)
        S_sel = np.sin(Phi_s).mean(axis=0)

        theta_ref = np.arctan2(S_ref, C_ref)
        theta_sel = np.arctan2(S_sel, C_sel)
        dtheta = _wrap_to_pi(theta_sel - theta_ref)

        base_amp = (C_sel - C_ref) ** 2 + (S_sel - S_ref) ** 2
        base_phase = dtheta**2
        g_base = base_amp + phase_lambda * base_phase  # [K]

        if include_second_order:
            cos_feat_ref = np.cos(Phi_r)  # [N_ref, K]
            sin_feat_ref = np.sin(Phi_r)
            cos_feat_sel = np.cos(Phi_s)  # [n_sel, K]
            sin_feat_sel = np.sin(Phi_s)

            var_cos_ref = cos_feat_ref.var(axis=0, ddof=0)  # [K]
            var_sin_ref = sin_feat_ref.var(axis=0, ddof=0)
            var_cos_sel = cos_feat_sel.var(axis=0, ddof=0)
            var_sin_sel = sin_feat_sel.var(axis=0, ddof=0)

            second_order_diff = (var_cos_sel - var_cos_ref) ** 2 + (var_sin_sel - var_sin_ref) ** 2
            g_base = g_base + second_order_weight * second_order_diff

        if y_ref is None:
            score = g_base.copy()
        else:
            y = y_ref.astype(np.int64)
            classes = np.unique(y)

            nn_idx = np.argmin(((Zs[:, None, :] - Zr[None, :, :]) ** 2).sum(axis=2), axis=1)
            y_s = y[nn_idx]

            C_ref_c, S_ref_c, C_sel_c, S_sel_c, pi_c = [], [], [], [], []
            for c in classes:
                m_r = y == c
                m_s = y_s == c
                pi_c.append(m_r.mean() + 1e-8)
                C_ref_c.append(_safe_mean(np.cos(Phi_r[m_r]), axis=0))
                S_ref_c.append(_safe_mean(np.sin(Phi_r[m_r]), axis=0))
                C_sel_c.append(_safe_mean(np.cos(Phi_s[m_s]), axis=0))
                S_sel_c.append(_safe_mean(np.sin(Phi_s[m_s]), axis=0))

            pi_c = np.asarray(pi_c, dtype=np.float32)  # [C]
            C_ref_c = np.stack(C_ref_c, axis=0)  # [C, K]
            S_ref_c = np.stack(S_ref_c, axis=0)
            C_sel_c = np.stack(C_sel_c, axis=0)
            S_sel_c = np.stack(S_sel_c, axis=0)

            mu_ref = np.stack([C_ref_c, S_ref_c], axis=-1)  # [C, K, 2]
            mu_bar = (pi_c[:, None, None] * mu_ref).sum(axis=0)  # [K, 2]
            between = (pi_c[:, None] * ((mu_ref - mu_bar[None, :, :]) ** 2).sum(axis=-1)).sum(axis=0)  # [K]
            mu_norm2 = (mu_ref**2).sum(axis=-1)  # [C, K]
            within = (pi_c[:, None] * (1.0 - np.clip(mu_norm2, 0.0, 1.0))).sum(axis=0) + 1e-8
            fisher = between / within  # [K]

            theta_ref_c = np.arctan2(S_ref_c, C_ref_c)  # [C, K]
            theta_sel_c = np.arctan2(S_sel_c, C_sel_c)
            dtheta_c = _wrap_to_pi(theta_sel_c - theta_ref_c)

            amp_c = (C_sel_c - C_ref_c) ** 2 + (S_sel_c - S_ref_c) ** 2  # [C, K]
            phase_c = dtheta_c**2
            gc = amp_c + phase_lambda * phase_c  # [C, K]

            if np.isinf(robust_q):
                G = gc.max(axis=0)  # [K]
            else:
                q = float(robust_q)
                G = (np.power(gc + 1e-12, q).sum(axis=0)) ** (1.0 / q)

            score = G * np.power(np.clip(fisher, 1e-8, 1e8), float(fisher_alpha))

        if last_omegas is not None and last_omegas.size > 0:
            Wn = W / (np.linalg.norm(W, axis=1, keepdims=True) + 1e-8)
            Mn = last_omegas / (np.linalg.norm(last_omegas, axis=1, keepdims=True) + 1e-8)
            coh = np.abs(Wn @ Mn.T).max(axis=1)  # [K]
            diversity = np.clip(1.0 - coh, 1e-3, 1.0)
            used_eta = diversity_eta
            if tfrac is not None:
                used_eta = diversity_eta * max(0.0, 1.0 - float(tfrac))
            score = score * np.power(diversity, float(used_eta))

        return score.astype(np.float32)

    def pick_frequencies(
        self,
        scores: np.ndarray,
        pool_idx: np.ndarray,
        top_p: float,
        is_gamma: float,
        batch_freq: int,
        rff_omegas: Optional[np.ndarray] = None,
        last_omegas_deque: Optional["deque"] = None,
        apply_top_p: bool = False,
    ) -> np.ndarray:
        """
        Perform top-p truncation + probability sampling based on scores, output the final frequency index set.
        """
        K = scores.shape[0]
        if apply_top_p:
            k_top = max(1, int(top_p * K))
            idx_sorted = np.argsort(-scores)[:k_top]
            cand = pool_idx[idx_sorted]
            cand_score = np.clip(scores[idx_sorted], 1e-8, None)
        else:
            cand = pool_idx
            cand_score = np.clip(scores, 1e-8, None)

        prob = np.power(cand_score / cand_score.sum(), float(is_gamma))
        prob = prob / prob.sum()
        m = min(int(batch_freq), cand.size)
        chosen = np.random.choice(cand, size=m, replace=False, p=prob)

        if (rff_omegas is not None) and (last_omegas_deque is not None):
            for g in chosen:
                last_omegas_deque.append(np.array(rff_omegas[int(g)], copy=True))
        return chosen.astype(np.int64)

