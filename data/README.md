# Data preparation

The paper uses three public mineral image datasets. We do not redistribute the
images; download them from their original sources and respect their licences.

| Dataset | Classes | Images (after dedup) |
|---|---|---|
| Minet | 7 | 955 |
| MinetV2 | 7 | 2091 |
| MineralPhotos | 15 | 39354 |

1. Download each dataset and arrange it as an ImageFolder (one sub-directory per class).
2. Remove byte-identical duplicates (SHA-256), as in the paper. One copy of each
   duplicate is kept; images that appear in more than one class folder
   (conflicting labels) are dropped entirely. On Minet and MinetV2 this reproduces
   the paper's image lists file for file.

```bash
python tools/dedup_exact_hash.py --src /path/to/Minet --dst data/clean_exact_hash/Minet/imagefolder
python tools/dedup_exact_hash.py --src /path/to/MinetV2 --dst data/clean_exact_hash/MinetV2/imagefolder
python tools/dedup_exact_hash.py --src /path/to/MineralPhotos --dst data/clean_exact_hash/MineralPhotos/imagefolder
```

Expected layout:

```
data/clean_exact_hash/
  Minet/imagefolder/<class>/*.jpg
  MinetV2/imagefolder/<class>/*.jpg
  MineralPhotos/imagefolder/<class>/*.jpg
```

## Splits

Splits are created on the fly by `rgmona/data/datasets.py`: stratified 60/20/20
train/val/test per class, with images grouped by file hash so that identical files
never end up in different splits. The split depends only on the seed (paper: 0, 666, 2026).
A SHA-1 cache `.imagefolder_sha1_cache.json` is written next to each `imagefolder`
directory to speed up later runs.
