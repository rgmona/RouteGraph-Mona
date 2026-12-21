"""Copy an ImageFolder dataset, dropping byte-identical duplicate images (SHA-256).

python tools/dedup_exact_hash.py --src data/raw/MinetV2 --dst data/clean_exact_hash/MinetV2/imagefolder

The first file (in sorted path order) of each hash is kept.  An image whose hash
occurs in more than one class folder has a conflicting label and is dropped
entirely (all copies), as in the paper; use --keep-cross-class to keep one copy.  A manifest with the
removed files is written next to ``--dst``.
"""

import argparse
import hashlib
import json
import shutil
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", required=True, help="ImageFolder root: one sub-directory per class.")
    p.add_argument("--dst", required=True)
    p.add_argument("--keep-cross-class", action="store_true", help="Keep one copy of label-conflicting images.")
    args = p.parse_args()
    src, dst = Path(args.src), Path(args.dst)

    files = sorted(f for f in src.rglob("*") if f.is_file() and f.suffix.lower() in IMAGE_EXTS)
    by_hash = {}
    for f in files:
        by_hash.setdefault(sha256(f), []).append(f.relative_to(src))

    kept, removed, conflicts = [], [], []
    for h, rels in by_hash.items():
        if len({rel.parts[0] for rel in rels}) > 1:
            conflicts.append({"sha256": h, "files": [str(r) for r in rels]})
            if not args.keep_cross_class:
                removed.extend({"file": str(r), "reason": "label_conflict", "sha256": h} for r in rels)
                continue
        kept.append(rels[0])
        removed.extend({"file": str(r), "duplicate_of": str(rels[0]), "sha256": h} for r in rels[1:])

    for rel in kept:
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / rel, out)

    manifest = {"src": str(src), "kept": len(kept), "removed": removed, "label_conflicts": conflicts}
    (dst.parent / "dedup_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"kept {len(kept)} / {len(files)} images; removed {len(removed)}; {len(conflicts)} label-conflicting hashes")


if __name__ == "__main__":
    main()
