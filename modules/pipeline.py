from __future__ import annotations

import json
import os
from typing import Optional

import numpy as np
import torch

from .per_class import run_per_class_selection


def run(
    dataset: str = "cifar10",
    retain: float = 0.05,
    outdir: str = "./ablation_outputs",
    gpu_ids: str = "0,1,2,3",
    umap_graph_reg: float = 0.0,
    umap_mmd: float = 0.0,
    mm_stageC_mmd: float = 0.0,
    viz: bool = False,
    x_source: str = "pixels",
    x_batch_size: int = 256,
    cifar_stem: bool = False,
    resize_224: bool = False,
    two_stage_align: int = 0,
    stage0_retain: float = 0.2,
    save_distilled_dir: str = "",
    save_img_format: str = "png",
    save_symlink: int = 0,
    resnet_ckpt: str = None,
    resnet_dataset: str = "cifar10",
    resnet_model_type: str = "resnet50",
    per_class_distill: bool = False,
    per_class_retain_ratio: Optional[float] = None,
    min_samples_per_class: int = 1,
):
    # Delayed imports: these modules may live in other folders in your workspace.
    # Keeping them inside the function avoids import-time failures when users only
    # want to import algorithmic components.
    from dataset_training_manager import DatasetManager
    from export_distilled_dataset import export_distilled_dataset
    from visualization_stats import VisualizationStatsManager

    os.makedirs(outdir, exist_ok=True)
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_ids
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    viz_manager = VisualizationStatsManager(verbose=True)

    dataset_manager = DatasetManager(verbose=True)
    X, y_all = (
        dataset_manager.build_X_matrix_two_stage(
            dataset,
            "last_stage",
            cifar_stem,
            resize_224,
            5e-2,
            0.1,
            0.2,
            stage0_epochs=two_stage_align,
            stage0_retain=stage0_retain,
            device=device,
        )
        if (two_stage_align > 0)
        else dataset_manager.build_X_matrix(
            dataset,
            x_source=x_source,
            x_batch_size=x_batch_size,
            resnet_ckpt=resnet_ckpt,
            resnet_dataset=resnet_dataset,
            resnet_model_type=resnet_model_type,
            cifar_stem=bool(cifar_stem),
            resize_224=bool(resize_224),
            device=device,
        )
    )
    classes = dataset_manager.get_class_names(dataset)

    if per_class_distill:
        print("[Ablation] Using per-class distillation mode")
        print(
            f"[Ablation] Per-class retain ratio: {per_class_retain_ratio if per_class_retain_ratio is not None else retain}"
        )
        print(f"[Ablation] Min samples per class: {min_samples_per_class}")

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
            "graph_reg_lambda": umap_graph_reg,
            "mmd_lambda": umap_mmd,
        }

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

        idx_sel, Y_tilde, class_info = run_per_class_selection(
            X=X,
            y_all=y_all,
            retain_ratio=retain,
            method="minmax",
            rff=None,
            stage2_mmd=mm_stageC_mmd,
            umap_cfg=umap_cfg,
            minmax_cfg=minmax_cfg,
            per_class_retain_ratio=per_class_retain_ratio,
            min_samples_per_class=min_samples_per_class,
            outdir=outdir,
            save_stage_files=True,
            verbose=True,
            viz_manager=viz_manager,
        )

        tag = "per_class_distill"
        out_path = os.path.join(outdir, f"{dataset}_{tag}")
        os.makedirs(out_path, exist_ok=True)

        with open(os.path.join(out_path, "class_info.json"), "w") as f:
            class_info_serializable = {}
            for c, info in class_info.items():
                class_info_serializable[str(c)] = {
                    "n_total": int(info["n_total"]),
                    "n_selected": int(info["n_selected"]),
                    "selected_indices": info["selected_indices"].tolist(),
                    "retain_ratio": float(info["retain_ratio"]),
                }
            json.dump(class_info_serializable, f, indent=2)

        print("[Ablation] Per-class distillation completed")
        print(f"[Ablation] Total selected samples: {len(idx_sel)}")

        viz_manager.save_class_counts(idx_sel, y_all, classes, out_path)
        np.save(os.path.join(out_path, "selected_indices.npy"), idx_sel)

        if viz:
            try:
                viz_manager.run_full_visualization(
                    Y=Y_tilde,
                    y_all=y_all,
                    idx_sel=idx_sel,
                    classes=classes,
                    out_dir=out_path,
                    tag=tag,
                    stage_selection_log={},
                )
            except Exception as e:
                print("[Viz] Skipped due to error:", e)

        if save_distilled_dir:
            export_dir = os.path.join(save_distilled_dir, f"{dataset}_{tag}")
            os.makedirs(export_dir, exist_ok=True)
            export_distilled_dataset(
                dataset=dataset,
                indices=idx_sel,
                y_all=y_all,
                classes=classes,
                out_dir=export_dir,
                tag=tag,
                img_format=save_img_format,
                symlink_ok=bool(save_symlink),
            )

        with open(os.path.join(out_path, "distillation_info.json"), "w") as f:
            json.dump(
                {
                    "n_selected": int(len(idx_sel)),
                    "per_class_distill": True,
                    "per_class_retain_ratio": per_class_retain_ratio,
                    "min_samples_per_class": min_samples_per_class,
                    "x_source": x_source,
                    "cifar_stem": int(cifar_stem),
                    "resize_224": int(resize_224),
                    "dataset": dataset,
                    "tag": tag,
                },
                f,
                indent=2,
            )

    print("[Ablation] Done. Results saved to", outdir)

