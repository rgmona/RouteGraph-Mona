# RouteGraph-Mona

Official code for **RouteGraph-Mona: Confusion-Aware Routing Fine-Tuning for Mineral Image Classification** ([arXiv:2609.02282](https://arxiv.org/abs/2609.02282)).

RouteGraph-Mona fine-tunes a frozen ViT-B/16 or Swin-B backbone with Mona adapters and adds four components:

- **Scale router**: each Mona adapter predicts per-sample softmax weights over its 3×3, 5×5 and 7×7 depth-wise branches instead of averaging them.
- **Route signature**: the mean and standard deviation of the routing weights over all adapters, forming an L2-normalized 6-d vector.
- **Route anchors**: K learnable anchors per class, trained with a route cross-entropy loss and a margin loss (`L_anchor`).
- **Online confusion graph**: an exponential moving average (EMA, β = 0.95) of the model's own class confusions, used to weight the route margin towards the classes each class is most often confused with (`L_graph`).

The total loss is

$$
L=\mathrm{CE}+\lambda_m(L_{\mathrm{anchor}}+L_{\mathrm{graph}})
$$

Only the adapters, routers, anchors and classification head are trained. Inference is a plain forward pass.

## 1. Installation

```bash
git clone https://github.com/rgmona/RouteGraph-Mona.git
cd RouteGraph-Mona
pip install -r requirements.txt   # Python >= 3.10, PyTorch >= 2.0
```

ImageNet weights for ViT-B/16 and Swin-B are downloaded by torchvision on first use.

## 2. Data

See [data/README.md](data/README.md) for downloading Minet, MinetV2 and MineralPhotos and for removing exact duplicates.

## 3. Training and evaluation

Train one setting with one seed:

```bash
python tools/train.py --config configs/routegraph_mona/minetv2_swin_b.yaml --seed 0
```

Run all six main settings with seeds 0, 666 and 2026, followed by a mean ± std summary table:

```bash
bash scripts/reproduce_main.sh runs/main
```

Re-evaluate a finished run, or evaluate it on another dataset with the same classes:

```bash
python tools/eval.py --run-dir runs/main/minetv2_swin_b/seed_0
python tools/eval.py --run-dir runs/main/minetv2_swin_b/seed_0 --data-dir data/clean_exact_hash/Minet/imagefolder --split all
```

Each run directory contains:

| File | Content |
|---|---|
| `config.yaml` | Run configuration |
| `history.csv` | Training history |
| `best_model.pth` | Best checkpoint, selected on the validation set |
| `summary.json` | Test accuracy, mean per-class accuracy, weighted F1 and macro F1 |

### 3.1 Main options

| Flag | Meaning / values | Default |
|---|---|---|
| `--method` | `routegraph_mona`, `mona_router`, `mona`, `lora`, `adapter`, `linear`, `full` | `routegraph_mona` |
| `--backbone` | `vit_b_16`, `swin_b` | `swin_b` |
| `--num-anchors` | Anchors per class, K | 1 |
| `--route-lambda` | Route loss weight, λ<sub>m</sub> | 0.03 |
| `--route-margin` | Route margin, m<sub>g</sub> | 0.05 |
| `--graph-momentum` | EMA momentum, β | 0.95 |
| `--graph-update` | Confusion graph: `online` / `uniform` / `random` (Tab. 5) | `online` |
| `--no-anchor-loss`, `--no-graph-loss` | Ablations (Tab. 3) | Both losses on |

All experiments use the paper's default settings:

- 224 × 224 inputs
- AdamW optimizer
- Weight decay 1e-4
- Early-stopping patience 15
- One route anchor per class
- λ<sub>m</sub> = 0.03
- m<sub>g</sub> = 0.05
- β = 0.95
- The checkpoint with the lowest validation loss is selected

The per-setting learning rate, label smoothing and batch size are given in `configs/routegraph_mona/`.

### 3.2 Ablations (Tab. 3) and graph construction (Tab. 5), Swin-B

```bash
CFG=configs/routegraph_mona/minetv2_swin_b.yaml

# Tab. 3
python tools/train.py --config $CFG --method mona              # Mona baseline
python tools/train.py --config $CFG --method mona_router       # + adaptive routing
python tools/train.py --config $CFG --no-graph-loss            # + route anchor
python tools/train.py --config $CFG --no-anchor-loss           # + confusion margin
python tools/train.py --config $CFG                            # full RouteGraph-Mona

# Tab. 5
python tools/train.py --config $CFG --no-graph-loss            # no graph (same run as "+ route anchor" in Tab. 3)
python tools/train.py --config $CFG --graph-update uniform     # uniform graph
python tools/train.py --config $CFG --graph-update random      # random graph
python tools/train.py --config $CFG --graph-update online      # online confusion graph
```

Run all of the above with seeds 0, 666 and 2026:

```bash
bash scripts/reproduce_ablation.sh runs/ablation
```

## 4. Implementation notes

This repository is the code used for the results in the paper. A few implementation details are not spelled out by the equations in the paper:

- **Branch fusion (Eq. 1, 3).** The `mona` baseline sums the three branch outputs, and the routed adapter computes $3\sum_q \alpha_q B_q$. This differs from the average in Eq. 1 only by a constant factor of 3, and a uniform router reproduces the baseline exactly.
- **Route anchor loss (Eq. 8).** The route cross-entropy is a cosine-margin loss computed on $s\,(\rho - m_g\,\mathrm{onehot}(y))$ with $s = 30$ (`--route-scale`) and the same label smoothing as the classification loss. `L_anchor` is the mean of this term and the hinge term.
- **FiLM.** The routed adapter also contains a FiLM layer (`film_gen`, zero-initialized) driven by the router context. It applies a per-channel scale and shift to the fused branch output and is trained together with the router.

## 5. Citation

```bibtex
@article{li2026routegraphmona,
  title   = {RouteGraph-Mona: Confusion-Aware Routing Fine-Tuning for Mineral Image Classification},
  author  = {Li, Jierui and Qi, Zhiyuan and Zhu, Hao and Liu, Yufan and Liu, Jixian and Jiang, Shaojie and Wang, Jianda and Liu, Yaqi and Li, Xiaotong and Wang, Wei},
  journal = {arXiv preprint arXiv:2609.02282},
  year    = {2026}
}
```

## 6. Acknowledgements

Built on [Mona](https://github.com/Leiyi-Hu/mona) and torchvision. Released under the MIT License.
