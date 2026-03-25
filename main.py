from __future__ import annotations

import argparse


from FAST.fsm.pipeline import run


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="UMAP-Spectral + MinMax (split-modules CLI wrapper)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="cifar100",
        choices=[
            "cifar10",
            "cifar100",
            "cinic10",
            "svhn",
            "dtd",
            "minc",
            "eurosat",
            "ucmerced",
            "kth_tips2b",
            "resisc45",
        ],
    )
    parser.add_argument("--retain", type=float, default=0.05)
    parser.add_argument("--outdir", type=str, default="./ablation_outputs")
    parser.add_argument("--gpus", type=str, default="0,1,2,3")
    parser.add_argument("--umap_graph_reg", type=float, default=0.0)
    parser.add_argument("--umap_mmd", type=float, default=0.0)
    parser.add_argument("--mm_stageC_mmd", type=float, default=0.0)

    parser.add_argument("--per_class_distill", action="store_true")
    parser.add_argument("--per_class_retain_ratio", type=float, default=None)
    parser.add_argument("--min_samples_per_class", type=int, default=1)

    parser.add_argument("--viz", action="store_true")
    parser.add_argument(
        "--x_source",
        type=str,
        default="pixels",
        choices=["pixels", "resnet50", "resnet50_custom"],
    )
    parser.add_argument("--x_batch_size", type=int, default=256)
    parser.add_argument("--two_stage_align", type=int, default=0)
    parser.add_argument("--stage0_retain", type=float, default=0.2)
    parser.add_argument("--cifar_stem", type=int, default=0)
    parser.add_argument("--resize_224", type=int, default=0)
    parser.add_argument("--save_distilled_dir", type=str, default="")
    parser.add_argument("--save_img_format", type=str, default="png", choices=["png", "jpg", "jpeg"])
    parser.add_argument("--save_symlink", type=int, default=0)

    parser.add_argument("--resnet_ckpt", type=str, default=None)
    parser.add_argument(
        "--resnet_dataset",
        type=str,
        default="imagenet",
        choices=[
            "cifar10",
            "cifar100",
            "svhn",
            "imagenet",
            "dtd",
            "eurosat",
            "minc",
            "ucmerced",
            "kth_tips2b",
            "resisc45",
        ],
    )
    parser.add_argument(
        "--resnet_model_type",
        type=str,
        default="resnet50",
        choices=["resnet18", "resnet50"],
    )

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    run(
        dataset=args.dataset,
        retain=args.retain,
        outdir=args.outdir,
        gpu_ids=args.gpus,
        umap_graph_reg=args.umap_graph_reg,
        umap_mmd=args.umap_mmd,
        mm_stageC_mmd=args.mm_stageC_mmd,
        viz=args.viz,
        x_source=args.x_source,
        x_batch_size=args.x_batch_size,
        two_stage_align=int(args.two_stage_align),
        stage0_retain=args.stage0_retain,
        cifar_stem=bool(args.cifar_stem),
        resize_224=bool(args.resize_224),
        save_distilled_dir=args.save_distilled_dir,
        save_img_format=args.save_img_format,
        save_symlink=args.save_symlink,
        resnet_ckpt=args.resnet_ckpt,
        resnet_dataset=args.resnet_dataset,
        resnet_model_type=args.resnet_model_type,
        per_class_distill=args.per_class_distill,
        per_class_retain_ratio=args.per_class_retain_ratio,
        min_samples_per_class=args.min_samples_per_class,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

