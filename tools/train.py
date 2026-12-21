"""Train and test one model on an ImageFolder dataset.

Example
-------
python tools/train.py --config configs/routegraph_mona/minetv2_swin_b.yaml \
    --data-dir data/clean_exact_hash/MinetV2/imagefolder --seed 0

Every key of the YAML config is a default for the matching command-line flag
(``label_smoothing`` -> ``--label-smoothing``); flags given on the command line
win.  The run directory receives ``best_model.pth``, ``history.csv``,
``config.yaml`` and ``summary.json`` (with val/test accuracy, mA, wF1, mF1).
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.optim as optim
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rgmona.data import build_dataloaders  # noqa: E402
from rgmona.engine import train_one_epoch  # noqa: E402
from rgmona.models import METHODS, build_model  # noqa: E402
from rgmona.utils import count_parameters, evaluate, load_weights, setup_seed  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="YAML file with defaults for any of the flags below.")

    g = p.add_argument_group("data")
    g.add_argument("--data-dir", required=False, help="ImageFolder root (one sub-directory per class).")
    g.add_argument("--dataset-name", default=None, help="Name used in the run directory (default: data-dir name).")
    g.add_argument("--train-ratio", type=float, default=0.6)
    g.add_argument("--val-ratio", type=float, default=0.2)
    g.add_argument("--split-grouping", default="exact-hash", choices=["exact-hash", "none"],
                   help="exact-hash keeps byte-identical images in the same split.")
    g.add_argument("--augmentation", default="standard", choices=["standard", "light", "none"])
    g.add_argument("--batch-size", type=int, default=32)
    g.add_argument("--num-workers", type=int, default=4)
    g.add_argument("--val-workers", type=int, default=2)

    g = p.add_argument_group("model")
    g.add_argument("--method", default="routegraph_mona", choices=METHODS)
    g.add_argument("--backbone", default="swin_b", choices=["vit_b_16", "swin_b"])
    g.add_argument("--no-pretrained", action="store_true", help="Do not load ImageNet weights.")
    g.add_argument("--adapter-dim", type=int, default=96, help="Bottleneck width of Mona / Adapter.")
    g.add_argument("--router-dim", type=int, default=32, help="Context width of the scale router.")
    g.add_argument("--lora-rank", type=int, default=8)

    g = p.add_argument_group("RouteGraph-Mona")
    g.add_argument("--num-anchors", type=int, default=1, help="Route anchors per class (K).")
    g.add_argument("--route-lambda", type=float, default=0.03, help="Weight of L_anchor + L_graph (lambda_m).")
    g.add_argument("--route-margin", type=float, default=0.05, help="Route margin (m_g).")
    g.add_argument("--route-scale", type=float, default=30.0, help="Scale of the route-anchor logits.")
    g.add_argument("--graph-momentum", type=float, default=0.95, help="EMA momentum of the confusion graph (beta).")
    g.add_argument("--graph-update", default="online", choices=["online", "uniform", "random"],
                   help="online: EMA of predictions; uniform/random: fixed graph (Tab. 5).")
    g.add_argument("--anchor-loss", action=argparse.BooleanOptionalAction, default=True, help="Use L_anchor.")
    g.add_argument("--graph-loss", action=argparse.BooleanOptionalAction, default=True, help="Use L_graph.")

    g = p.add_argument_group("optimisation")
    g.add_argument("--epochs", type=int, default=200, help="Max epochs (early stopping usually ends sooner).")
    g.add_argument("--lr", type=float, default=1e-4)
    g.add_argument("--weight-decay", type=float, default=1e-4)
    g.add_argument("--label-smoothing", type=float, default=0.1)
    g.add_argument("--grad-clip-norm", type=float, default=1.0)
    g.add_argument("--plateau-factor", type=float, default=0.1)
    g.add_argument("--plateau-patience", type=int, default=7)
    g.add_argument("--min-lr", type=float, default=1e-6)
    g.add_argument("--early-patience", type=int, default=15)
    g.add_argument("--early-delta", type=float, default=1e-3)
    g.add_argument("--selection-metric", default="loss", choices=["loss", "acc", "mF1"],
                   help="Validation metric for checkpoint selection and early stopping.")

    g = p.add_argument_group("run")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--output-dir", default="runs")
    g.add_argument("--run-dir", default=None, help="Write the run here instead of output-dir/<name>/...")
    g.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    return p


def parse_args(argv=None):
    parser = build_parser()
    pre, _ = parser.parse_known_args(argv)
    if pre.config:
        with open(pre.config) as f:
            cfg = yaml.safe_load(f) or {}
        known = {action.dest for action in parser._actions}
        unknown = sorted(set(cfg) - known)
        if unknown:
            parser.error(f"Unknown keys in {pre.config}: {unknown}")
        parser.set_defaults(**cfg)
    args = parser.parse_args(argv)
    if not args.data_dir:
        parser.error("--data-dir is required (on the command line or in the config).")
    if args.train_ratio <= 0 or args.val_ratio <= 0 or args.train_ratio + args.val_ratio >= 1:
        parser.error("Expected train_ratio > 0, val_ratio > 0 and train_ratio + val_ratio < 1.")
    return args


def choose_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return torch.device(name)


def model_kwargs(args) -> dict:
    return dict(
        method=args.method,
        backbone=args.backbone,
        pretrained=not args.no_pretrained,
        adapter_dim=args.adapter_dim,
        router_dim=args.router_dim,
        lora_rank=args.lora_rank,
        num_anchors=args.num_anchors,
        route_scale=args.route_scale,
        route_margin=args.route_margin,
        graph_momentum=args.graph_momentum,
        graph_update=args.graph_update,
    )


def main(argv=None):
    args = parse_args(argv)
    data_dir = Path(args.data_dir).expanduser().resolve()
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {data_dir}")

    setup_seed(args.seed)
    device = choose_device(args.device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    dataset_name = args.dataset_name or data_dir.name
    run_dir = Path(args.run_dir) if args.run_dir else (
        Path(args.output_dir) / dataset_name / args.method / args.backbone
        / f"seed{args.seed}-{time.strftime('%Y%m%d-%H%M%S')}"
    )
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {k: v for k, v in vars(args).items() if k not in {"config"}}
    with (run_dir / "config.yaml").open("w") as f:
        yaml.safe_dump(config, f, sort_keys=False)

    train_loader, val_loader, test_loader, num_classes, classes = build_dataloaders(
        data_dir=str(data_dir),
        seed=args.seed,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        val_workers=args.val_workers,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        augmentation=args.augmentation,
        split_grouping=args.split_grouping,
    )
    model = build_model(num_classes=num_classes, **model_kwargs(args)).to(device)
    total_params, trainable_params = count_parameters(model)

    criterion = nn.CrossEntropyLoss(label_smoothing=args.label_smoothing)
    optimizer = optim.AdamW((p for p in model.parameters() if p.requires_grad),
                            lr=args.lr, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=args.plateau_factor, patience=args.plateau_patience, min_lr=args.min_lr
    )

    split_sizes = {"train": len(train_loader.dataset), "val": len(val_loader.dataset), "test": len(test_loader.dataset)}
    print(f"Dataset    : {data_dir} ({num_classes} classes) splits {split_sizes}")
    print(f"Method     : {args.method} / {args.backbone}")
    print(f"Parameters : trainable {trainable_params:,} / total {total_params:,}")
    print(f"Run dir    : {run_dir}")

    best_path = run_dir / "best_model.pth"
    minimize = args.selection_metric == "loss"
    best_score = float("inf") if minimize else -float("inf")
    best_epoch, best_val, stale = 0, {}, 0
    history = []
    started = time.time()

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_stats = train_one_epoch(
            model, train_loader, criterion, optimizer, device, epoch,
            grad_clip_norm=args.grad_clip_norm,
            route_lambda=args.route_lambda,
            route_margin=args.route_margin,
            use_anchor_loss=args.anchor_loss,
            use_graph_loss=args.graph_loss,
        )
        val = evaluate(model, val_loader, criterion, device, num_classes)
        scheduler.step(val["loss"])

        row = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": train_stats["loss"],
            "train_ce_loss": train_stats["ce_loss"],
            "train_aux_loss": "" if train_stats["aux_loss"] is None else train_stats["aux_loss"],
            "train_acc": train_stats["acc"],
            **{f"val_{k}": v for k, v in val.items() if k != "confusion_matrix"},
            "epoch_time_sec": time.time() - t0,
        }
        history.append(row)
        with (run_dir / "history.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        print(
            f"Epoch {epoch:03d} | train loss {train_stats['loss']:.4f} acc {train_stats['acc']:.4f} | "
            f"val loss {val['loss']:.4f} acc {val['acc']:.4f} mF1 {val['mF1']:.4f} | {row['epoch_time_sec']:.1f}s"
        )

        score = val[args.selection_metric]
        improved = score < best_score - args.early_delta if minimize else score > best_score + args.early_delta
        if improved:
            best_score, best_epoch, stale = score, epoch, 0
            best_val = {k: v for k, v in val.items() if k != "confusion_matrix"}
            torch.save(model.state_dict(), best_path)
        else:
            stale += 1
            if stale >= args.early_patience:
                print(f"Early stopping at epoch {epoch}; best epoch {best_epoch}.")
                break

    model.load_state_dict(load_weights(best_path, map_location=device))
    test = evaluate(model, test_loader, criterion, device, num_classes)
    summary = {
        "dataset": dataset_name,
        "classes": classes,
        "split_sizes": split_sizes,
        "method": args.method,
        "backbone": args.backbone,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "selection_metric": args.selection_metric,
        "best_val": best_val,
        "test": test,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "train_time_sec": time.time() - started,
        "peak_cuda_memory_mb": (
            torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None
        ),
        "config": config,
    }
    with (run_dir / "summary.json").open("w") as f:
        json.dump(summary, f, indent=2)
    print(f"Test | acc {test['acc']:.4f} mA {test['mA']:.4f} wF1 {test['wF1']:.4f} mF1 {test['mF1']:.4f}")
    print(f"Saved {best_path} and {run_dir / 'summary.json'}")
    return summary


if __name__ == "__main__":
    main()
