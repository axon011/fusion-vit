# FUSION

**A Framework for Unified Sequential Token Adaptation in Vision Transformers**

Aravind Pradeep, Samira Nazari, Mahdi Taheri, Christian Herglotz
*Euromicro DSD 2026* · [paper on arXiv](https://arxiv.org/abs/2607.02612)

FUSION lets a Vision Transformer spend less computation on easy images and more on hard ones.
Token merging, early exit and token pruning each save compute on their own, but combine them
directly and they interfere. FUSION runs them in a fixed order inside every block, merge, then
exit check, then prune, and the three cooperate:

| ImageNet-1k, DeiT-S | top-1 | FLOPs saved |
|---|---|---|
| baseline | 79.85 | – |
| FUSION (balanced) | **79.76** | **31.8%** |
| FUSION (power-save) | 79.15 | 40.1% |

The three per-block merge routers cost 1,155 parameters. The two exit heads add about 2.13 M more
(2,131,281, counted by instantiating the model and from the checkpoint tensors), so the adaptive parts
together are about 2.16 M parameters, roughly 10% on top of the 22.05 M DeiT-S backbone. The checkpoint
also holds a 24,705-parameter `router.*` group that I did not trace. One trained checkpoint is meant to
cover a band of accuracy/compute trade-offs through inference-time profiles.

The table above is from the paper. This repository's script and notebook only run the balanced
profile on a ~3.5k-image subset (below); the power-save row and the full 50k-image numbers are paper
figures that nothing here regenerates.

## What is in this repository

| path | what |
|---|---|
| `src/adaptive_pruning/` | the model and components |
| `models/checkpoints/` | the trained DeiT-S checkpoint the paper's headline numbers come from |
| `scripts/demo_benchmark.py` | reproduces the ImageNet-1k benchmark on the validation set |
| `notebooks/fusion_demo.ipynb` | 6-cell walkthrough: code mapped to the paper, ends with the benchmark |
| `notebooks/fusion_tutorial.ipynb` | longer tutorial version of the same walkthrough |

## Setup

```bash
pip install -r requirements.txt
```

The benchmark scores the original ILSVRC-2012 validation set, fetched as parquet shards from
the gated `ILSVRC/imagenet-1k` dataset on Hugging Face. One shard (~480 MB, 3,572 images
spanning 974 classes) is enough for a small-sample run:

```python
from huggingface_hub import hf_hub_download
hf_hub_download('ILSVRC/imagenet-1k', 'data/validation-00000-of-00014.parquet',
                repo_type='dataset', local_dir='data/imagenet_val')
```

Access to `ILSVRC/imagenet-1k` requires accepting its terms on Hugging Face and a token.
Put it in a `.env` file as `HF_TOKEN=...` (the file is gitignored, never commit a token).

## Reproduce the benchmark

```bash
python scripts/demo_benchmark.py
```

The default is `--n 2000`. To match the committed notebook run, use `--n 3500`, which scores 3,520 images
(110 batches of 32, stopping once at least 3,500 are scored) out of the 3,572 in the shard.

```bash
python scripts/demo_benchmark.py --n 3500
```

What the committed notebook output (`fusion_demo.ipynb`, cell 5) shows for 3,520 images on an RTX 3050,
69 s for both models:

```
model                        top-1   FLOPs saved   early exit
Baseline DeiT-S              80.45             -            -
FUSION                       80.37         32.4%        65.9%
accuracy cost -0.09 pp on 3520 images (69 s total)
```

How to read it: the −0.09 pp gap is about 3 images out of 3,520. Top-1 itself has a standard error of
roughly 0.7 pp at this sample size (sqrt(0.8 × 0.2 / 3520)); the paired difference between two models on the
same images is tighter, but 3 images is well within noise. So this run is consistent with the paper's −0.09 pp
at 31.8% FLOPs saved (here 32.4%, with 65.9% early exits against about 63% in the paper), but it does not
confirm that figure to two decimals. Absolute top-1 is about half a point above the published 79.85/79.76
because this is a subset (the subset's classes cover 974 of 1000). The paper's numbers use all 50k images,
and no log of a full 50k run is committed here. The script prints extra columns (top-5, latency, img/s) and
needs a CUDA GPU; I did not re-run it for this edit.

Or open the notebook and run it cell by cell:

```bash
jupyter lab notebooks/fusion_demo.ipynb
```

## Checkpoint

`models/checkpoints/modtp_vit_deit_small_imagenet1k_job1366_long_p4.pth` (92 MB), DeiT-S,
trained with merge routers at blocks 3/5/7, exit heads at blocks 8/10, pruning at blocks 9/10.
The demo code loads it with exactly this configuration; pruning carries no parameters, so a
wrong `prune_layers` loads silently and produces wrong numbers.

## Citation

```bibtex
@inproceedings{pradeep2026fusion,
  title     = {FUSION: A Framework for Unified Sequential Token Adaptation in Vision Transformers},
  author    = {Pradeep, Aravind and Nazari, Samira and Taheri, Mahdi and Herglotz, Christian},
  booktitle = {Euromicro Conference on Digital System Design (DSD)},
  year      = {2026},
  eprint    = {2607.02612},
  archivePrefix = {arXiv}
}
```

## License

MIT. See [LICENSE](LICENSE).
