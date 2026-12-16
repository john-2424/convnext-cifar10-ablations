# ConvNeXt-Tiny vs ResNet-18 on CIFAR-10: Architecture Ablations

A ConvNeXt-Tiny-style network built from scratch in PyTorch, trained from random initialization on CIFAR-10 against a torchvision ResNet-18 baseline, with one-factor ablations of the stem, depthwise kernel size, normalization and MLP ratio.

**Result:** ResNet-18 reached 84.95% vs ConvNeXt-Tiny 72.93% on CIFAR-10 (best validation accuracy, 50 epochs); a ResNet-style stem lifts ConvNeXt to 79.90%.

![Stem ablation: patchify vs ResNet-style stem](plots/ablation_stem_patchify_vs_resnet.png)

## What is in the model

`models/convnext.py` follows the ConvNeXt-Tiny layout (Liu et al., 2022):

- 4 stages, depths `[3, 3, 9, 3]`, widths `[96, 192, 384, 768]`
- block: norm, depthwise k x k conv, 1x1 conv expanding by the MLP ratio, GELU, 1x1 conv back, residual with stochastic depth (drop-path rate up to 0.1)
- 2x2 stride-2 downsampling between stages; global average pool, LayerNorm and a linear head

Ablation knobs (all exposed as command-line flags in `train_cifar10.py`):

| Knob | Values | Flag |
|---|---|---|
| Stem | patchify (4x4 conv, stride 4) / ResNet-style (7x7 conv, stride 2, + 3x3 max-pool) | `--stem-type patchify\|resnet` |
| Depthwise kernel | 7 / 3 | `--kernel-size` |
| Normalization | LayerNorm / BatchNorm | `--norm-layer ln\|bn` |
| MLP ratio | 2 / 4 / 6 | `--mlp-ratio` |

## Results

Each configuration was trained once for 50 epochs. "Best val acc" is the highest per-epoch accuracy on the CIFAR-10 10k test split (see Scope). Parameter counts are the trainable parameters of the 10-class models as built by this code.

| Configuration | Params (M) | Best val acc (%) | Best epoch |
|---|---|---|---|
| ResNet-18 (torchvision, from scratch) | 11.18 | **84.95** | 44 |
| ConvNeXt-Tiny, patchify stem, k=7, LN, MLP x4 (baseline) | 27.82 | 72.93 | 49 |
| ConvNeXt-Tiny, **ResNet-style stem**, k=7, LN, MLP x4 | 27.83 | **79.90** | 50 |
| ConvNeXt-Tiny, patchify, **k=3**, LN, MLP x4 | 27.56 | 73.18 | 50 |
| ConvNeXt-Tiny, patchify, k=7, **BN**, MLP x4 | 27.82 | 70.56 | 45 |
| ConvNeXt-Tiny, patchify, k=7, LN, **MLP x2** | 14.87 | 71.42 | 48 |
| ConvNeXt-Tiny, patchify, k=7, LN, **MLP x6** | 40.77 | 71.44 | 47 |

Per-epoch logs (train/val loss and accuracy) are in `results/`; learning curves are in `plots/`:

| Plot | Comparison |
|---|---|
| `plots/baseline_resnet_vs_convnext.png` | ResNet-18 vs ConvNeXt-Tiny |
| `plots/ablation_stem_patchify_vs_resnet.png` | patchify vs ResNet-style stem |
| `plots/ablation_kernel_k3_vs_k7.png` | depthwise kernel 3 vs 7 |
| `plots/ablation_norm_ln_vs_bn.png` | LayerNorm vs BatchNorm |
| `plots/ablation_mlp_ratio.png` | MLP ratio 2 / 4 / 6 |

### What the numbers say

- On small, low-resolution images trained from scratch, the smaller ResNet-18 beat the default ConvNeXt-Tiny by about 12 points.
- The stem was the largest single lever among the ablations: the overlapping ResNet-style stem closed more than half of that gap.
- Kernel size, normalization and MLP ratio each moved accuracy by less than 2.5 points (in these single runs LayerNorm was ahead of BatchNorm, and MLP x4 ahead of x2 and x6), which is close to run-to-run noise.
- Two runs (k=3 and the ResNet-style stem) peaked at the last epoch, so 50 epochs may undertrain them.

## How to run

Python 3.10; a CUDA GPU is recommended (mixed precision is on by default on CUDA).

```bash
pip install -r requirements.txt

# smoke test: one forward pass on a CIFAR-10-shaped batch
python -c "import torch; from models.convnext import convnext_tiny; print(convnext_tiny(num_classes=10)(torch.randn(2, 3, 32, 32)).shape)"

# one run (downloads CIFAR-10 into ./data on first use)
python train_cifar10.py --model convnext_tiny --kernel-size 7 --norm-layer ln --mlp-ratio 4 --stem-type patchify

# all seven configurations, then the plots
bash run_exps.sh
python plot_results.py
```

Training settings (defaults in `train_cifar10.py`): AdamW, learning rate 5e-4, weight decay 0.05, cosine schedule, batch size 128, 50 epochs, random crop (padding 4) and horizontal flip. Each run writes `results/<experiment>_log.csv` and keeps the best checkpoint in `checkpoints/` (not included in this repo).

## Repository layout

```text
models/convnext.py     ConvNeXt-Tiny-style model with ablation knobs
train_cifar10.py       training / evaluation loop, CSV logging, best checkpoint
run_exps.sh            the seven configurations reported above
plot_results.py        learning-curve plots from results/*.csv
results/               per-epoch CSV logs (7 runs)
plots/                 learning curves (5 PNGs)
```

## Scope and limits

- **Image classification on CIFAR-10 only** (32x32 images, 10 classes), trained from random initialization; no pretraining and no transfer to other datasets.
- **One run per configuration** (no repeated seeds), so differences of a point or two are within run-to-run noise and should not be read as a ranking.
- The "validation" accuracy is measured on the official CIFAR-10 test split, and the table reports the best epoch on that split, which is an optimistic estimate.
- The ResNet-18 baseline is torchvision's standard ResNet-18 (ImageNet-style stem), trained from scratch; the ConvNeXt ablation flags do not apply to it, although its log file name carries the default flag values.
- ConvNeXt-Tiny is about 2.5x the size of ResNet-18 here, so the comparison is not parameter-matched.

## Credits

- Z. Liu, H. Mao, C.-Y. Wu, C. Feichtenhofer, T. Darrell, S. Xie, "A ConvNet for the 2020s," CVPR 2022 (architecture).
- K. He, X. Zhang, S. Ren, J. Sun, "Deep Residual Learning for Image Recognition," CVPR 2016; ResNet-18 from torchvision.
- G. Huang, Y. Sun, Z. Liu, D. Sedra, K. Q. Weinberger, "Deep Networks with Stochastic Depth," ECCV 2016 (drop-path).
- A. Krizhevsky, "Learning Multiple Layers of Features from Tiny Images," 2009 (CIFAR-10).
- Built with PyTorch, torchvision and matplotlib.

Designed and led by Shrikrishna Rajule. Graduate course project, Fall 2025.

## License

Apache License 2.0; see `LICENSE`.
