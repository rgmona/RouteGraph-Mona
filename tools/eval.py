"""Evaluate a trained run on its test split (or any split / another dataset).

Examples
--------
# Re-evaluate the test split of a finished run (same seed, same split)
python tools/eval.py --run-dir runs/MinetV2/routegraph_mona/swin_b/seed0-...

# Cross-dataset: apply a model trained on MinetV2 to every image of Minet
python tools/eval.py --run-dir <run> --data-dir data/clean_exact_hash/Minet/imagefolder --split all

The model is rebuilt from ``<run-dir>/config.yaml`` and ``best_model.pth``.
For cross-dataset evaluation both datasets must have the same class folders.
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader
from torchvision import datasets

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from rgmona.data import build_dataloaders, build_transforms  # noqa: E402
from rgmona.models import build_model  # noqa: E402
from rgmona.utils import evaluate, load_weights  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import choose_device  # noqa: E402


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run-dir", required=True)
    p.add_argument("--checkpoint", default=None, help="Default: <run-dir>/best_model.pth")
    p.add_argument("--data-dir", default=None, help="Default: the dataset the run was trained on.")
    p.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=4)
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--output", default=None, help="Write metrics JSON here.")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    with (run_dir / "config.yaml").open() as f:
        cfg = yaml.safe_load(f)
    data_dir = args.data_dir or cfg["data_dir"]
    device = choose_device(args.device)

    if args.split == "all":
        _, test_tf = build_transforms(augmentation="none")
        full = datasets.ImageFolder(data_dir, transform=test_tf)
        classes, num_classes = full.classes, len(full.classes)
        loader = DataLoader(full, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    else:
        loaders = build_dataloaders(
            data_dir=data_dir,
            seed=cfg["seed"],
            batch_size=args.batch_size,
            num_workers=args.num_workers,
            val_workers=args.num_workers,
            train_ratio=cfg["train_ratio"],
            val_ratio=cfg["val_ratio"],
            augmentation="none",
            split_grouping=cfg["split_grouping"],
        )
        loader = loaders[{"train": 0, "val": 1, "test": 2}[args.split]]
        num_classes, classes = loaders[3], loaders[4]

    model = build_model(
        method=cfg["method"],
        backbone=cfg["backbone"],
        num_classes=num_classes,
        pretrained=False,
        adapter_dim=cfg["adapter_dim"],
        router_dim=cfg["router_dim"],
        lora_rank=cfg["lora_rank"],
        num_anchors=cfg["num_anchors"],
        route_scale=cfg["route_scale"],
        route_margin=cfg["route_margin"],
        graph_momentum=cfg["graph_momentum"],
        graph_update=cfg["graph_update"],
    )
    checkpoint = args.checkpoint or run_dir / "best_model.pth"
    model.load_state_dict(load_weights(checkpoint, map_location="cpu"))
    model.to(device)

    criterion = nn.CrossEntropyLoss(label_smoothing=cfg["label_smoothing"])
    metrics = evaluate(model, loader, criterion, device, num_classes)
    metrics.update({"data_dir": str(data_dir), "split": args.split, "classes": classes, "checkpoint": str(checkpoint)})
    print(json.dumps({k: v for k, v in metrics.items() if k != "confusion_matrix"}, indent=2))
    if args.output:
        Path(args.output).write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    with torch.no_grad():
        main()
