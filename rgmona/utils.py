import random

import numpy as np
import torch
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score


def setup_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_dataloader_generator(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def worker_init_fn(worker_id: int) -> None:
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
    torch.manual_seed(worker_seed)


def load_weights(path, map_location=None):
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:  # torch < 1.13
        return torch.load(path, map_location=map_location)


def count_parameters(model: torch.nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


@torch.no_grad()
def evaluate(model, loader, criterion, device, num_classes: int):
    """Returns a dict with loss, acc, mA (mean per-class accuracy), wF1 and mF1 (macro F1)."""
    model.eval()
    total_loss, preds, targets = 0.0, [], []
    for images, labels in loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        total_loss += criterion(outputs, labels).item() * images.size(0)
        preds.extend(outputs.argmax(1).cpu().numpy())
        targets.extend(labels.cpu().numpy())
    cm = confusion_matrix(targets, preds, labels=np.arange(num_classes))
    with np.errstate(divide="ignore", invalid="ignore"):
        per_class_acc = np.diag(cm) / (cm.sum(axis=1) + 1e-8)
    return {
        "loss": total_loss / len(loader.dataset),
        "acc": float(accuracy_score(targets, preds)),
        "mA": float(np.nanmean(per_class_acc)),
        "wF1": float(f1_score(targets, preds, average="weighted", zero_division=0)),
        "mF1": float(f1_score(targets, preds, average="macro", zero_division=0)),
        "confusion_matrix": cm.tolist(),
    }
