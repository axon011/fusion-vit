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

The adaptive machinery costs 1,155 parameters on a 22 M backbone, and one trained checkpoint
covers a band of accuracy/compute trade-offs through inference-time profiles.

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
spanning 974 classes) is enough to reproduce the paper's delta:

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

Expected on the 3,572-image shard (RTX 3050, ~70 s):

```
model                        top-1   FLOPs saved   early exit
Baseline DeiT-S              80.45             -            -
FUSION                       80.37         32.4%        65.9%
accuracy cost -0.09 pp
```

The accuracy cost of −0.09 pp matches the paper exactly. Absolute top-1 runs about half a
point above the published 79.85/79.76 because this scores 3.5k images and the paper scores
all 50k; the delta is the claim, and the delta reproduces.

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
