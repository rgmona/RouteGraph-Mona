from collections import Counter, defaultdict
import hashlib
import json
import os
import warnings
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from PIL import ImageFile
from torchvision import datasets
from .transforms import build_transforms
from ..utils import get_dataloader_generator, worker_init_fn


ImageFile.LOAD_TRUNCATED_IMAGES = True
warnings.filterwarnings("ignore", message="Image appears to be a malformed MPO file.*")


class TransformWrapper:
    def __init__(self, dataset, transform):
        self.dataset = dataset
        self.transform = transform

    def __getitem__(self, i):
        x, y = self.dataset[i]
        return (self.transform(x) if self.transform else x), y

    def __len__(self):
        return len(self.dataset)


def file_sha1(path: str) -> str:
    digest = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_hash_cache(cache_path: Path):
    if not cache_path.exists():
        return {}
    try:
        with cache_path.open() as f:
            return json.load(f)
    except (json.JSONDecodeError, OSError):
        return {}


def save_hash_cache(cache_path: Path, cache):
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = cache_path.with_suffix(f".{os.getpid()}.tmp")
    with tmp_path.open("w") as f:
        json.dump(cache, f)
    os.replace(tmp_path, cache_path)


def build_split_groups(samples, split_grouping: str, data_dir: str = None):
    if split_grouping == "none":
        return [f"sample:{index}" for index in range(len(samples))]
    if split_grouping == "exact-hash":
        if data_dir is None:
            return [file_sha1(path) for path, _ in samples]

        root = Path(data_dir).resolve()
        cache_path = root.parent / f".{root.name}_sha1_cache.json"
        cache = load_hash_cache(cache_path)
        updated = False
        groups = []
        for path, _ in samples:
            file_path = Path(path).resolve()
            try:
                key = str(file_path.relative_to(root))
            except ValueError:
                key = str(file_path)
            stat = file_path.stat()
            cached = cache.get(key)
            if (
                cached is None
                or cached.get("size") != stat.st_size
                or cached.get("mtime_ns") != stat.st_mtime_ns
            ):
                digest = file_sha1(str(file_path))
                cache[key] = {
                    "sha1": digest,
                    "size": stat.st_size,
                    "mtime_ns": stat.st_mtime_ns,
                }
                updated = True
            groups.append(cache[key]["sha1"])
        if updated:
            save_hash_cache(cache_path, cache)
        return groups
    raise ValueError(f"Unknown split grouping: {split_grouping}")


def stratified_split_indices(
    targets,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    groups=None,
):
    if groups is None:
        groups = [f"sample:{index}" for index in range(len(targets))]
    if len(groups) != len(targets):
        raise ValueError("Expected groups to have the same length as targets.")

    group_targets = defaultdict(set)
    for target, group in zip(targets, groups):
        group_targets[group].add(target)
    if any(len(target_set) > 1 for target_set in group_targets.values()):
        return global_grouped_stratified_split_indices(
            targets,
            seed=seed,
            train_ratio=train_ratio,
            val_ratio=val_ratio,
            groups=groups,
        )

    class_groups = defaultdict(lambda: defaultdict(list))
    for index, target in enumerate(targets):
        class_groups[target][groups[index]].append(index)

    generator = get_dataloader_generator(seed)
    train_indices, val_indices, test_indices = [], [], []
    for target in sorted(class_groups):
        grouped_indices = list(class_groups[target].values())
        order = torch.randperm(len(grouped_indices), generator=generator).tolist()
        shuffled_groups = [grouped_indices[i] for i in order]

        class_size = sum(len(group) for group in shuffled_groups)
        train_size = int(train_ratio * class_size)
        val_size = int(val_ratio * class_size)
        test_size = class_size - train_size - val_size
        if min(train_size, val_size, test_size) <= 0:
            raise ValueError(
                "Each class must have enough samples for a non-empty "
                "train/val/test split. Lower the split ratios or add data."
            )

        class_train, class_val, class_test = [], [], []
        for group in shuffled_groups:
            if len(class_train) < train_size:
                class_train.extend(group)
            elif len(class_val) < val_size:
                class_val.extend(group)
            else:
                class_test.extend(group)

        if min(len(class_train), len(class_val), len(class_test)) <= 0:
            raise ValueError(
                "A grouped split produced an empty class split. "
                "Use split_grouping='none' or add more non-duplicate data."
            )

        train_indices.extend(class_train)
        val_indices.extend(class_val)
        test_indices.extend(class_test)

    return train_indices, val_indices, test_indices


def global_grouped_stratified_split_indices(
    targets,
    seed: int,
    train_ratio: float,
    val_ratio: float,
    groups,
):
    group_indices = defaultdict(list)
    for index, group in enumerate(groups):
        group_indices[group].append(index)

    classes = sorted(set(targets))
    class_totals = Counter(targets)
    desired = {"train": {}, "val": {}, "test": {}}
    for target in classes:
        train_size = int(train_ratio * class_totals[target])
        val_size = int(val_ratio * class_totals[target])
        test_size = class_totals[target] - train_size - val_size
        if min(train_size, val_size, test_size) <= 0:
            raise ValueError(
                "Each class must have enough samples for a non-empty "
                "train/val/test split. Lower the split ratios or add data."
            )
        desired["train"][target] = train_size
        desired["val"][target] = val_size
        desired["test"][target] = test_size

    total_desired = {split: sum(counts.values()) for split, counts in desired.items()}
    generator = get_dataloader_generator(seed)
    items = list(group_indices.items())
    order = torch.randperm(len(items), generator=generator).tolist()
    records = []
    for random_order, item_index in enumerate(order):
        group, indices = items[item_index]
        counts = Counter(targets[index] for index in indices)
        records.append((random_order, group, indices, counts))

    records.sort(key=lambda item: (-len(item[2]), -len(item[3]), item[0]))

    split_counts = {"train": Counter(), "val": Counter(), "test": Counter()}
    split_indices = {"train": [], "val": [], "test": []}
    split_order = {"train": 0, "val": 1, "test": 2}

    for _, _, indices, counts in records:
        choices = []
        for split in ("train", "val", "test"):
            affected_ratios = [
                (split_counts[split][target] + count) / max(1, desired[split][target])
                for target, count in counts.items()
            ]
            max_ratio = max(affected_ratios)
            total_ratio = (len(split_indices[split]) + len(indices)) / max(1, total_desired[split])
            overflow = sum(
                max(0, split_counts[split][target] + count - desired[split][target])
                for target, count in counts.items()
            )
            choices.append((overflow, max_ratio, total_ratio, split_order[split], split))
        split = min(choices)[-1]
        split_indices[split].extend(indices)
        split_counts[split].update(counts)

    for split in ("train", "val", "test"):
        if min(split_counts[split][target] for target in classes) <= 0:
            raise ValueError(
                "A grouped split produced an empty class split. "
                "Use split_grouping='none' or add more non-duplicate data."
            )

    return split_indices["train"], split_indices["val"], split_indices["test"]


def stratified_train_subset_indices(train_indices, targets, seed: int, subset_ratio: float):
    if subset_ratio >= 1.0:
        return list(train_indices)
    if subset_ratio <= 0:
        raise ValueError("Expected train_subset_ratio > 0.")

    class_indices = defaultdict(list)
    for index in train_indices:
        class_indices[targets[index]].append(index)

    generator = get_dataloader_generator(seed + 1009)
    subset = []
    for target in sorted(class_indices):
        indices = class_indices[target]
        keep = max(1, int(round(len(indices) * subset_ratio)))
        order = torch.randperm(len(indices), generator=generator).tolist()
        subset.extend(indices[i] for i in order[:keep])
    return subset


def build_dataloaders(
    data_dir: str,
    seed: int,
    batch_size: int,
    num_workers: int,
    val_workers: int,
    train_ratio: float = 0.6,
    val_ratio: float = 0.2,
    train_subset_ratio: float = 1.0,
    augmentation: str = "standard",
    split_grouping: str = "exact-hash",
):
    train_tf, test_tf = build_transforms(augmentation=augmentation)
    full = datasets.ImageFolder(data_dir)
    classes = full.classes
    num_classes = len(classes)
    if num_classes < 2:
        raise ValueError(f"Expected at least two classes in {data_dir}.")

    groups = build_split_groups(full.samples, split_grouping=split_grouping, data_dir=data_dir)
    train_indices, val_indices, test_indices = stratified_split_indices(
        full.targets,
        seed=seed,
        train_ratio=train_ratio,
        val_ratio=val_ratio,
        groups=groups,
    )
    train_indices = stratified_train_subset_indices(
        train_indices,
        full.targets,
        seed=seed,
        subset_ratio=train_subset_ratio,
    )
    train_set = Subset(full, train_indices)
    val_set = Subset(full, val_indices)
    test_set = Subset(full, test_indices)

    train_set = TransformWrapper(train_set, train_tf)
    val_set = TransformWrapper(val_set, test_tf)
    test_set = TransformWrapper(test_set, test_tf)

    gen = get_dataloader_generator(seed)
    train_loader = DataLoader(
        train_set,
        batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        worker_init_fn=worker_init_fn,
        generator=gen,
    )
    val_loader = DataLoader(
        val_set,
        batch_size,
        shuffle=False,
        num_workers=val_workers,
        worker_init_fn=worker_init_fn,
        generator=gen,
    )
    test_loader = DataLoader(
        test_set,
        batch_size,
        shuffle=False,
        num_workers=val_workers,
        worker_init_fn=worker_init_fn,
        generator=gen,
    )

    return train_loader, val_loader, test_loader, num_classes, classes
