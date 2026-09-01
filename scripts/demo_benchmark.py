"""Live-demo benchmark: FUSION vs baseline DeiT-S on ImageNet-1k validation.

Self-contained runner for the ~10 min hands-on segment of the talk. Unlike
local_inference_benchmark.py it loads ONLY the validation split, so it works from a
cache that has no train shards (the usual local situation), and it takes CLI args so
the image count can be changed without editing the file.

Usage:
    python scripts/demo_benchmark.py                    # 2000 images, both models
    python scripts/demo_benchmark.py --n 5000           # match the paper-scale local run
    python scripts/demo_benchmark.py --n 500 --no-latency   # fast smoke check
"""
import argparse
import glob
import os
import sys
import time

import numpy as np
import torch
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from adaptive_pruning.models.modtp_vit import MoDTP_ViT
from adaptive_pruning.utils.data import HuggingFaceImageDataset
import timm
from torch.utils.data import DataLoader
from torchvision import transforms

DEFAULT_CKPT = 'models/checkpoints/modtp_vit_deit_small_imagenet1k_job1366_long_p4.pth'


DATASETS = {
    # key           (hf id,                                split, label)
    'ilsvrc':       ('ILSVRC/imagenet-1k',                  'validation',
                     'original ILSVRC-2012 validation (as used in the paper)'),
    'resized256':   ('evanarlian/imagenet_1k_resized_256',  'val',
                     'pre-resized redistribution (absolute top-1 not comparable to the paper)'),
}


def build_val_loader(batch_size, num_workers=0, seed=0, dataset='ilsvrc'):
    """Validation split only — never touches the train shards.

    The split is stored in class order, so a --n prefix would score only the first
    ~N/50 classes. Shuffling with a fixed seed makes any subset representative and
    still perfectly reproducible run to run.
    """
    from datasets import load_dataset

    transform_test = transforms.Compose([
        transforms.Resize(248, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    hf_id, split, note = DATASETS[dataset]

    # Prefer ILSVRC validation shards already on disk. Fetching them by name is the
    # only sane way to get this split -- load_dataset(..., split='validation')
    # resolves the whole 294-file data dir (~166 GB) before filtering.
    local = sorted(glob.glob(os.path.join(
        os.path.dirname(__file__), '..', 'data', 'imagenet_val', 'data',
        'validation-*.parquet')))
    if dataset == 'ilsvrc' and local:
        ds_val = load_dataset('parquet', data_files=local, split='train')
        note = ('original ILSVRC-2012 validation, %d local shard%s (as used in the paper)'
                % (len(local), 's' if len(local) > 1 else ''))
        hf_id = 'ILSVRC/imagenet-1k'
    else:
        ds_val = load_dataset(hf_id, split=split, token=os.environ.get('HF_TOKEN'))
    ds_val = ds_val.shuffle(seed=seed)
    val_dataset = HuggingFaceImageDataset(ds_val, transform=transform_test)
    print(f'[data] {hf_id} [{split}] — {note}')
    print(f'[data] ImageNet-1k val: {len(val_dataset)} images (shuffled, seed={seed})')
    return DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                      num_workers=num_workers, pin_memory=num_workers > 0)


def build_model(kind, ckpt_path, device):
    if kind == 'baseline':
        model = timm.create_model('deit_small_patch16_224', pretrained=True, num_classes=1000)
    else:
        sd = torch.load(ckpt_path, map_location='cpu', weights_only=False)
        if 'model_state_dict' in sd:
            sd = sd['model_state_dict']
        model = MoDTP_ViT(
            base_model_name='deit_small_patch16_224', num_classes=1000,
            device_mode='seq_balanced', early_exit_layers=[8, 10],
            prune_layers=[9, 10], merge_r=-1)   # job1366 trained with --prune_layers 9,10
        model.trajectory_blocks = [3, 5, 7]

        # Build the architecture the checkpoint actually expects. job1366 (canonical)
        # carries inline merge routers; job1032 does not. Guessing wrong loads with
        # plausible-looking accuracy but the wrong merge path.
        router_blocks = sorted({int(k.split('.')[1])
                                for k in sd if k.startswith('inline_merge_routers.')})
        if router_blocks:
            model.init_inline_merge_routers(router_blocks)
            print(f'[ckpt] inline merge routers at blocks {router_blocks}')

        missing, unexpected = model.load_state_dict(sd, strict=False)
        # guard against a silent checkpoint/architecture mismatch
        fusion_keys = [k for k in sd if k.startswith(('exit_heads.', 'inline_merge_routers.'))]
        print(f'[ckpt] fusion tensors in checkpoint: {len(fusion_keys)} | '
              f'missing: {len(missing)} | unexpected: {len(unexpected)}')
        if not fusion_keys:
            sys.exit('ABORT: checkpoint carries no exit heads — wrong file for a FUSION demo.')
        if unexpected:
            sys.exit(f'ABORT: {len(unexpected)} checkpoint tensors have no home in this model '
                     f'(first: {unexpected[:3]}) — architecture mismatch.')
        model.use_exit_conditioned_pruning = False
        model.use_merge_aware_exit = False
    return model.to(device).eval()


def evaluate(model, loader, n_images, is_baseline, device):
    correct = correct5 = total = 0
    flops_all, exit_count = [], 0
    t0 = time.perf_counter()
    with torch.no_grad():
        for inputs, labels in tqdm(loader, desc='eval', leave=False):
            if total >= n_images:
                break
            inputs, labels = inputs.to(device), labels.to(device)
            out = model(inputs)
            logits = out if is_baseline else out[0]
            if not is_baseline:
                info = out[1]
                flops_all.append(info.get('flops_saved_pct', 0.0))
                exit_count += info.get('num_early_exit_samples', 0)
            _, pred = logits.max(1)
            correct += pred.eq(labels).sum().item()
            _, pred5 = logits.topk(5, dim=1)
            correct5 += pred5.eq(labels.unsqueeze(1)).any(1).sum().item()
            total += labels.size(0)
    elapsed = time.perf_counter() - t0
    return {
        'images': total,
        'top1': 100.0 * correct / total,
        'top5': 100.0 * correct5 / total,
        'flops_saved': float(np.mean(flops_all)) if flops_all else 0.0,
        'exit_rate': 100.0 * exit_count / total if not is_baseline else 0.0,
        'eval_s': elapsed,
        'img_per_s': total / elapsed,
    }


def latency(model, device, batch=32, repeats=50, warmup=10):
    x = torch.randn(batch, 3, 224, 224, device=device)
    with torch.no_grad():
        for _ in range(warmup):
            model(x)
    torch.cuda.synchronize()
    s, e = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    times = []
    with torch.no_grad():
        for _ in range(repeats):
            s.record(); model(x); e.record(); torch.cuda.synchronize()
            times.append(s.elapsed_time(e))
    return float(np.mean(times))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', default=DEFAULT_CKPT)
    ap.add_argument('--n', type=int, default=2000, help='validation images to score')
    ap.add_argument('--batch-size', type=int, default=32)
    ap.add_argument('--num-workers', type=int, default=0)
    ap.add_argument('--seed', type=int, default=0, help='val shuffle seed')
    ap.add_argument('--dataset', choices=sorted(DATASETS), default='ilsvrc',
                    help='ilsvrc = original validation set (paper); '
                         'resized256 = pre-resized redistribution')
    ap.add_argument('--no-latency', action='store_true', help='skip the timing loops')
    args = ap.parse_args()

    if not torch.cuda.is_available():
        sys.exit('ABORT: no CUDA device.')
    device = torch.device('cuda')
    print(f'GPU: {torch.cuda.get_device_name(0)}')

    loader = build_val_loader(args.batch_size, args.num_workers, args.seed, args.dataset)

    rows = []
    for label, kind in [('Baseline DeiT-S', 'baseline'), ('FUSION (merge+exit+prune)', 'modtp')]:
        print(f'\n{"=" * 64}\n  {label}\n{"=" * 64}')
        model = build_model(kind, args.checkpoint, device)
        r = evaluate(model, loader, args.n, kind == 'baseline', device)
        r['name'] = label
        r['batch_lat_ms'] = None if args.no_latency else latency(model, device, args.batch_size)
        rows.append(r)
        del model
        torch.cuda.empty_cache()

    print(f'\n{"=" * 78}')
    print(f'{"model":<28}{"top-1":>8}{"top-5":>8}{"FLOPs-":>9}{"exit%":>8}{"lat ms":>9}{"img/s":>8}')
    print('-' * 78)
    for r in rows:
        lat = '-' if r['batch_lat_ms'] is None else f'{r["batch_lat_ms"]:.1f}'
        print(f'{r["name"]:<28}{r["top1"]:>8.2f}{r["top5"]:>8.2f}'
              f'{r["flops_saved"]:>9.1f}{r["exit_rate"]:>8.1f}{lat:>9}{r["img_per_s"]:>8.1f}')
    print('-' * 78)
    b, f = rows[0], rows[1]
    print(f'delta top-1: {f["top1"] - b["top1"]:+.2f} pp   '
          f'FLOPs saved: {f["flops_saved"]:.1f}%   '
          f'early exit: {f["exit_rate"]:.1f}% of images')
    print(f'scored {b["images"]} val images per model   '
          f'total eval time: {b["eval_s"] + f["eval_s"]:.1f} s')
    if args.dataset == 'resized256':
        print('note: pre-resized redistribution. Over the full 50k val it scores baseline '
              'DeiT-S at 77.19 vs 79.85 on original ILSVRC, so absolute top-1 is NOT '
              'comparable to the paper; the deltas are the claim.')
    else:
        print('note: original ILSVRC-2012 validation — the same data as the paper.')


if __name__ == '__main__':
    main()
