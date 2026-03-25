from __future__ import annotations

import os
import shutil
from typing import Any, Dict, Optional, Tuple, TYPE_CHECKING

import numpy as np
import scipy.sparse as sp
from sklearn.metrics import pairwise_distances

if TYPE_CHECKING:
    from visualization_stats import VisualizationStatsManager

from .align import farthest_point_sampling
from .minmax_distiller import MinMaxDistiller
from .umap_spectral import RFFBank, UMAPSpectral


def run_per_class_selection(
    X: np.ndarray,
    y_all: np.ndarray,
    retain_ratio: float,
    method: str = "minmax",
    rff: Optional[RFFBank] = None,
    stage2_mmd: float = 1e-3,
    umap_cfg: Optional[Dict[str, Any]] = None,
    minmax_cfg: Optional[Dict[str, Any]] = None,
    per_class_retain_ratio: Optional[float] = None,
    min_samples_per_class: int = 1,
    outdir: Optional[str] = None,
    save_stage_files: bool = False,
    verbose: bool = True,
    viz_manager: Optional[VisualizationStatsManager] = None,
    graph_lambda: float = 0.1,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    if verbose:
        print(f"[PerClassSelection] Starting per-class selection with method={method}")

    if umap_cfg is None:
        umap_cfg = {
            "n_components": 32,
            "k_list": [15, 50],
            "andor_lambda": 0.15,
            "use_mutual": True,
            "enable_diffusion": True,
            "diffusion_t": 0.05,
            "diffusion_mode": "random_walk",
            "diffusion_steps": 2,
            "n_epochs": 100,
            "use_jaccard": True,
            "jaccard_max_edges": 5_000_000,
            "rff_lowpass_c": 3.0,
        }

    if minmax_cfg is None:
        minmax_cfg = {
            "steps": 80,
            "lr": 0.05,
            "align_every": 10,
            "align_mode": "rigid",
            "freq_sampling": "discrepancy",
            "top_p": 0.5,
            "nonrigid_anneal": 0.0,
            "nonrigid_k": 10,
        }

    classes = np.unique(y_all)
    n_classes = len(classes)
    if verbose:
        print(f"[PerClassSelection] Found {n_classes} classes: {classes}")

    class_counts = {c: np.sum(y_all == c) for c in classes}
    if verbose:
        print(f"[PerClassSelection] Class counts: {class_counts}")

    if per_class_retain_ratio is None:
        per_class_retain_ratio = retain_ratio

    all_indices = []
    all_embeddings = []
    class_info = {}

    for i, class_id in enumerate(classes):
        if verbose:
            print(f"\n[PerClassSelection] Processing class {class_id} ({i+1}/{n_classes})")

        class_mask = y_all == class_id
        X_class = X[class_mask]
        class_indices = np.where(class_mask)[0]

        n_class_samples = X_class.shape[0]
        n_sel_class = int(n_class_samples * per_class_retain_ratio)
        n_sel_class = max(min_samples_per_class, n_sel_class)

        if verbose:
            print(f"[PerClassSelection] Class {class_id}: {n_class_samples} samples -> {n_sel_class} selected")

        if n_sel_class >= n_class_samples:
            selected_class_indices = np.arange(n_class_samples)
            selected_global_indices = class_indices[selected_class_indices]
            Y_class = X_class
        else:
            if verbose:
                print(f"[PerClassSelection] Building UMAP graph for class {class_id}")

            umap = UMAPSpectral(**umap_cfg, verbose=False)
            umap.fit(X_class)
            A_class = umap.A_
            L_class = umap.L_
            Y_class = umap.Y_

            if method == "kcenter":
                selected_class_indices = farthest_point_sampling(Y_class, n_sel_class, seed=0)
            elif method == "minmax":
                if rff is None:
                    rs_local = np.random.RandomState(0)
                    sub = rs_local.choice(Y_class.shape[0], size=min(4000, Y_class.shape[0]), replace=False)
                    med = float(np.median(pairwise_distances(Y_class[sub], metric="euclidean")))
                    sigma_adapt = max(1e-6, med / np.sqrt(Y_class.shape[1]))
                    rff_class = RFFBank(d=Y_class.shape[1], n_freq=2048, sigma=sigma_adapt, seed=0)
                else:
                    rff_class = rff

                selected_class_indices, _ = umap_select_indices_perclass(
                    Y_low=Y_class,
                    retain_ratio=per_class_retain_ratio,
                    method="minmax",
                    rff=rff_class,
                    n_sel=n_sel_class,
                    stage2_mmd=stage2_mmd,
                    y_all=None,
                    outdir=outdir,
                    save_stage_files=save_stage_files,
                    stage_prefix=f"class_{class_id}",
                    viz_manager=viz_manager,
                    A=A_class,
                    L=L_class,
                    X_original=X_class,
                    graph_lambda=graph_lambda,
                )
            else:
                raise ValueError("method must be kcenter|minmax")

            selected_global_indices = class_indices[selected_class_indices]

        all_indices.extend(selected_global_indices.tolist())
        all_embeddings.append(Y_class[selected_class_indices])

        class_info[class_id] = {
            "n_total": n_class_samples,
            "n_selected": len(selected_global_indices),
            "selected_indices": selected_global_indices,
            "embeddings": Y_class[selected_class_indices],
            "retain_ratio": len(selected_global_indices) / n_class_samples,
        }

        if verbose:
            print(f"[PerClassSelection] Class {class_id} completed: {len(selected_global_indices)} samples selected")

    all_indices = np.array(all_indices, dtype=int)
    all_embeddings = np.vstack(all_embeddings)

    if verbose:
        print("\n[PerClassSelection] Total distillation completed:")
        print(f"[PerClassSelection] Total samples: {len(all_indices)}")
        print(f"[PerClassSelection] Per-class counts: {[class_info[c]['n_selected'] for c in classes]}")

    return all_indices, all_embeddings, class_info


def umap_select_indices_perclass(
    Y_low: np.ndarray,
    retain_ratio: float,
    method: str,
    rff: Optional[RFFBank],
    n_sel: int,
    stage2_mmd: float = 0.0,
    y_all: Optional[np.ndarray] = None,
    outdir: Optional[str] = None,
    save_stage_files: bool = False,
    stage_prefix: str = "stage",
    viz_manager: Optional[VisualizationStatsManager] = None,
    A: Optional[sp.csr_matrix] = None,
    L: Optional[sp.csr_matrix] = None,
    X_original: Optional[np.ndarray] = None,
    graph_lambda: float = 1e-3,
) -> Tuple[np.ndarray, np.ndarray]:
    if method == "kcenter":
        idx = farthest_point_sampling(Y_low, n_sel, seed=0)
        return idx, Y_low[idx]
    if method != "minmax":
        raise ValueError("method must be kcenter|minmax")

    assert rff is not None, "RFF bank required for minmax"
    tau = 2.0 / (rff.sigma + 1e-12)

    omega_norm = np.linalg.norm(rff.omegas, axis=1)
    tau_p20 = float(np.percentile(omega_norm, 20))
    tau_p40 = float(np.percentile(omega_norm, 40))
    tau_p50 = float(np.percentile(omega_norm, 50))
    tau_p60 = float(np.percentile(omega_norm, 60))
    tau_p75 = float(np.percentile(omega_norm, 75))
    tau_p95 = float(np.percentile(omega_norm, 95))

    # Stage-1: uniform (low frequency)
    print(f"\n{'='*80}")
    print(f"[Stage-1] Uniform Sampling | Low-frequency course (tau: {tau_p20:.3f} → {tau_p50:.3f})")
    print(f"{'='*80}")
    distA = MinMaxDistiller(
        rff=rff,
        n_select=n_sel,
        steps=300,
        lr=0.005,
        align_every=100000,
        align_mode="rigid",
        freq_sampling="uniform",
        lowpass_tau=tau,
        lowpass_tau_min=tau_p20,
        lowpass_tau_max=tau_p50,
        tau_sched="cosine",
        mmd_lambda=0.0,
        verbose=False,
        pair_neg_freqs=True,
        use_gunn=True,
        lambda_match=5e-2,
        use_dpp=True,
        lambda_div=1e-3,
        dpp_delta=5e-3,
        dpp_every=30,
        use_graph_constraint=True,
        graph_lambda=graph_lambda,
        A=A,
        L=L,
        X_original=X_original,
        use_graph_aware_init=False,
        match_second_order=False,
        second_order_lambda=0.0,
    )
    if viz_manager is not None:
        distA.set_visualization_manager(viz_manager)
    tmpA = distA.run(
        Y_ref=Y_low,
        Y_init=None,
        save_freq_indices=save_stage_files,
        outdir=outdir,
        stage_name=f"{stage_prefix}_1",
        enable_visualization=(viz_manager is not None),
    )
    print(f"[Stage-1] Finished | Selected {len(tmpA['indices'])} samples")

    # Stage-2: energy (mid frequency)
    print(f"\n{'='*80}")
    print(f"[Stage-2] Energy Sampling | Medium-frequency course (tau: {tau_p40:.3f} → {tau_p75:.3f})")
    print(f"{'='*80}")
    distB = MinMaxDistiller(
        rff=rff,
        n_select=n_sel,
        steps=400,
        lr=0.003,
        align_every=100000,
        align_mode="rigid",
        freq_sampling="energy",
        lowpass_tau=tau,
        lowpass_tau_min=tau_p40,
        lowpass_tau_max=tau_p75,
        tau_sched="cosine",
        mmd_lambda=0.0,
        verbose=False,
        pair_neg_freqs=True,
        use_gunn=True,
        lambda_match=5e-2,
        use_dpp=True,
        lambda_div=1e-3,
        dpp_delta=5e-3,
        dpp_every=30,
        use_graph_constraint=True,
        graph_lambda=graph_lambda,
        A=A,
        L=L,
        X_original=X_original,
        use_graph_aware_init=False,
        match_second_order=False,
        second_order_lambda=0.0,
    )
    if viz_manager is not None:
        distB.set_visualization_manager(viz_manager)
    Y_init_B = Y_low[np.array(tmpA["indices"], dtype=int)]
    tmpB = distB.run(
        Y_ref=Y_low,
        Y_init=Y_init_B,
        save_freq_indices=save_stage_files,
        outdir=outdir,
        stage_name=f"{stage_prefix}_2",
        enable_visualization=(viz_manager is not None),
    )
    print(f"[Stage-2] Finished | Selected {len(tmpB['indices'])} samples")

    # Stage-3: discrepancy (full frequency)
    print(f"\n{'='*80}")
    print(f"[Stage-3] Discrepancy Sampling | High-frequency course (tau: {tau_p60:.3f} → {tau_p95:.3f})")
    print(f"{'='*80}")
    distC = MinMaxDistiller(
        rff=rff,
        n_select=n_sel,
        steps=300,
        lr=0.001,
        align_every=100000,
        align_mode="rigid",
        freq_sampling="discrepancy",
        lowpass_tau=tau,
        lowpass_tau_min=tau_p60,
        lowpass_tau_max=tau_p95,
        tau_sched="cosine",
        top_p=0.7,
        nonrigid_anneal=0.0,
        nonrigid_k=10,
        mmd_lambda=stage2_mmd,
        verbose=False,
        pair_neg_freqs=True,
        use_gunn=True,
        lambda_match=1e-1,
        use_dpp=True,
        lambda_div=1e-1,
        dpp_delta=1e-3,
        dpp_every=30,
        use_graph_constraint=False,
        graph_lambda=graph_lambda,
        A=A,
        L=L,
        X_original=X_original,
        use_graph_aware_init=False,
        match_second_order=False,
        second_order_lambda=1.0,
    )
    if viz_manager is not None:
        distC.set_visualization_manager(viz_manager)
    res = distC.run(
        Y_ref=Y_low,
        Y_init=None,
        y_ref=None,
        save_freq_indices=save_stage_files,
        outdir=outdir,
        stage_name=f"{stage_prefix}_3",
        enable_visualization=(viz_manager is not None),
    )
    print(f"[Stage-3] Finished | Selected {len(res['indices'])} samples")
    print(f"{'='*80}\n")

    if outdir is not None:
        selected_freq_dir = os.path.join(outdir, "selected_frequency")
        os.makedirs(selected_freq_dir, exist_ok=True)

        stage3_freq_path = os.path.join(outdir, f"{stage_prefix}_3_freq_idx.npy")
        if os.path.exists(stage3_freq_path):
            selected_freq_idx_path = os.path.join(selected_freq_dir, f"{stage_prefix}_discrepancy_freq_idx.npy")
            shutil.copy2(stage3_freq_path, selected_freq_idx_path)
            print(f"[PerClassSelection] Saved discrepancy frequency indices to {selected_freq_idx_path}")

        np.save(os.path.join(selected_freq_dir, f"{stage_prefix}_rff_bank.npy"), rff.omegas)
        np.save(os.path.join(selected_freq_dir, f"{stage_prefix}_rff_bias.npy"), rff.bias)
        np.save(os.path.join(selected_freq_dir, f"{stage_prefix}_rff_sigma.npy"), np.array([rff.sigma]))
        print(f"[PerClassSelection] Saved RFF bank for {stage_prefix} to {selected_freq_dir}")

    return res["indices"], res["Y_tilde"]

