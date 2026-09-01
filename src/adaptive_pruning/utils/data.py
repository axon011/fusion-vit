import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import datasets, transforms
from torch.utils.data import DataLoader, Subset, Dataset
import time
import os
import numpy as np
import tarfile
from torchvision.datasets.utils import download_url
from torchvision.datasets import ImageFolder
from timm.data import Mixup
from timm.loss import SoftTargetCrossEntropy


class StreamingImageDataset(torch.utils.data.IterableDataset):
    """Wraps a HuggingFace streaming dataset for PyTorch DataLoader.
    Reads parquets one at a time — never loads full dataset into memory.
    Supports per-epoch reshuffling and multi-worker sharding by parquet files."""

    def __init__(self, hf_dataset_factory, transform=None, length=None, buffer_size=10000):
        self._factory = hf_dataset_factory  # callable(seed, worker_id, num_workers) -> streaming dataset
        self.transform = transform
        self._length = length
        self._buffer_size = buffer_size
        self._epoch = 0

    def set_epoch(self, epoch):
        """Set epoch for per-epoch reshuffling."""
        self._epoch = epoch

    def __iter__(self):
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            worker_id = worker_info.id
            num_workers = worker_info.num_workers
        else:
            worker_id = 0
            num_workers = 1

        ds = self._factory(seed=42 + self._epoch, worker_id=worker_id, num_workers=num_workers)
        for item in ds:
            image = item['image']
            if image.mode != 'RGB':
                image = image.convert('RGB')
            if self.transform:
                image = self.transform(image)
            yield image, item['label']

    def __len__(self):
        if self._length is not None:
            return self._length
        raise TypeError("Streaming dataset has no len(). Pass length= to constructor.")


class HuggingFaceImageDataset(Dataset):
    """Wraps a HuggingFace dataset split into a PyTorch Dataset with torchvision transforms."""

    def __init__(self, hf_dataset, transform=None):
        self.hf_dataset = hf_dataset
        self.transform = transform

    def __len__(self):
        return len(self.hf_dataset)

    def __getitem__(self, idx):
        item = self.hf_dataset[idx]
        image = item['image']
        label = item['label']
        # HF images are PIL — convert to RGB if needed
        if image.mode != 'RGB':
            image = image.convert('RGB')
        if self.transform:
            image = self.transform(image)
        return image, label


def get_data_loaders(dataset_name='imagewoof', batch_size=64, data_root='./data', subset_size=None, num_workers=0, use_aug=False, base_model=None):
    """
    Returns train and validation loaders.
    Args:
        dataset_name: 'imagenette', 'imagewoof', or 'imagenet100'
        use_aug (bool): If True, applies RandAugment to training data.
    """
    # Resolve model-specific normalization
    norm_mean, norm_std = None, None
    if base_model and 'vit_' in base_model and 'deit' not in base_model:
        norm_mean = [0.5, 0.5, 0.5]
        norm_std = [0.5, 0.5, 0.5]

    # CIFAR-100
    if dataset_name == 'cifar100':
        return _get_cifar100_loaders(batch_size=batch_size, subset_size=subset_size,
                                     num_workers=num_workers, use_aug=use_aug,
                                     norm_mean=norm_mean, norm_std=norm_std)

    # ImageNet-1k via HuggingFace datasets
    if dataset_name == 'imagenet1k':
        return _get_imagenet1k_loaders(batch_size=batch_size, subset_size=subset_size,
                                       num_workers=num_workers, use_aug=use_aug,
                                       norm_mean=norm_mean, norm_std=norm_std)

    # ImageNet-100 via HuggingFace datasets
    if dataset_name == 'imagenet100':
        return _get_imagenet100_loaders(batch_size=batch_size, subset_size=subset_size,
                                        num_workers=num_workers, use_aug=use_aug)

    # ImageNet-100 entropy-diverse 20-class subset (10 lowest + 10 highest entropy classes)
    if dataset_name == 'imagenet100-diverse':
        return _get_imagenet100_diverse_loaders(batch_size=batch_size, subset_size=subset_size,
                                                num_workers=num_workers, use_aug=use_aug)

    if dataset_name == 'imagenette':
        dataset_url = "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz"
        dataset_filename = "imagenette2-160.tgz"
        dataset_folder_name = "imagenette2-160"
    elif dataset_name == 'imagewoof':
        dataset_url = "https://s3.amazonaws.com/fast-ai-imageclas/imagewoof2-160.tgz"
        dataset_filename = "imagewoof2-160.tgz"
        dataset_folder_name = "imagewoof2-160"
    else:
        raise ValueError("dataset_name must be 'imagenette', 'imagewoof', or 'imagenet100'")

    root_dir = os.path.abspath(data_root)
    os.makedirs(root_dir, exist_ok=True)

    tgz_path = os.path.join(root_dir, dataset_filename)
    extract_path = os.path.join(root_dir, dataset_folder_name)

    if not os.path.exists(extract_path):
        print(f"Downloading {dataset_name} to {root_dir}...")
        download_url(dataset_url, root_dir, dataset_filename)
        print("Extracting...")
        with tarfile.open(tgz_path, 'r:gz') as tar:
            tar.extractall(path=root_dir)

    # Structure: train/ and val/ folders
    train_dir = os.path.join(extract_path, 'train')
    val_dir = os.path.join(extract_path, 'val')

    if use_aug:
        # Stronger augmentation for training
        print("Using RandAugment for training...")
        transform_train = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandAugment(num_ops=2, magnitude=9), # RandAugment
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    else:
        transform_train = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = ImageFolder(train_dir, transform=transform_train)
    val_dataset = ImageFolder(val_dir, transform=transform_test)

    if subset_size:
        indices = np.random.choice(len(train_dataset), subset_size, replace=False)
        train_dataset = Subset(train_dataset, indices)
        val_subset_size = max(subset_size // 5, 100)
        val_indices = np.random.choice(len(val_dataset), val_subset_size, replace=False)
        val_dataset = Subset(val_dataset, val_indices)
        print(f"Using subset: {len(train_dataset)} train, {len(val_dataset)} val")

    pin = num_workers > 0
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=True, pin_memory=pin, persistent_workers=pin)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin, persistent_workers=pin)

    return train_loader, val_loader


def _get_imagenet100_loaders(batch_size=64, subset_size=None, num_workers=0, use_aug=False):
    """Load ImageNet-100 from HuggingFace OR local ImageFolder if IMAGENET100_DIR is set.

    Local-folder branch is needed on Kaggle: the `datasets` library transitively imports
    scipy → numpy chain that hits an unfixable C-extension mixed-install in the running
    kernel (see reference_kaggle_setup.md). With ImageFolder we skip `datasets` entirely.
    """
    local_dir = os.environ.get('IMAGENET100_DIR')
    use_local = bool(local_dir and os.path.isdir(local_dir))

    if not use_local:
        from datasets import load_dataset
        print("[ImageNet-100] Loading from HuggingFace (clane9/imagenet-100)...")
        print("[ImageNet-100] First run will download ~6GB. Subsequent runs use cache.")
        ds = load_dataset("clane9/imagenet-100")
    else:
        print(f"[ImageNet-100] Loading from local ImageFolder: {local_dir}")

    if use_aug:
        print("Using RandAugment for training...")
        transform_train = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    else:
        transform_train = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    if use_local:
        train_dataset = ImageFolder(os.path.join(local_dir, 'train'), transform=transform_train)
        val_dataset = ImageFolder(os.path.join(local_dir, 'val'), transform=transform_test)
    else:
        train_dataset = HuggingFaceImageDataset(ds['train'], transform=transform_train)
        val_dataset = HuggingFaceImageDataset(ds['validation'], transform=transform_test)

    print(f"[ImageNet-100] Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    if subset_size:
        indices = np.random.choice(len(train_dataset), subset_size, replace=False)
        train_dataset = Subset(train_dataset, indices)
        val_subset_size = max(subset_size // 5, 100)
        val_indices = np.random.choice(len(val_dataset), val_subset_size, replace=False)
        val_dataset = Subset(val_dataset, val_indices)
        print(f"Using subset: {len(train_dataset)} train, {len(val_dataset)} val")

    pin = num_workers > 0
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, drop_last=True, pin_memory=pin, persistent_workers=pin)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin, persistent_workers=pin)

    return train_loader, val_loader


# 20-class entropy-diverse subset: 10 lowest + 10 highest entropy classes from ImageNet-100
# Selected via scripts/profile_class_entropy.py (Feb 15, 2026)
IMAGENET100_DIVERSE_CLASS_IDS = [4, 10, 18, 19, 22, 27, 36, 42, 46, 47,
                                  50, 55, 66, 67, 68, 69, 74, 80, 83, 88]


def _get_imagenet100_diverse_loaders(batch_size=64, subset_size=None, num_workers=0, use_aug=False):
    """Load entropy-diverse 20-class subset of ImageNet-100.

    Keeps original 100-class label indices so the existing imagenet100_baseline.pth
    head (Linear 192->100) works without retraining. Only filters which images are
    included — does NOT remap labels.
    """
    from datasets import load_dataset

    print("[ImageNet-100-Diverse] Loading from HuggingFace (clane9/imagenet-100)...")
    print(f"[ImageNet-100-Diverse] Filtering to {len(IMAGENET100_DIVERSE_CLASS_IDS)} diverse classes")
    ds = load_dataset("clane9/imagenet-100")

    # Filter to diverse classes
    diverse_set = set(IMAGENET100_DIVERSE_CLASS_IDS)
    train_ds = ds['train'].filter(lambda x: x['label'] in diverse_set)
    val_ds = ds['validation'].filter(lambda x: x['label'] in diverse_set)

    if use_aug:
        transform_train = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])
    else:
        transform_train = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ])

    transform_test = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dataset = HuggingFaceImageDataset(train_ds, transform=transform_train)
    val_dataset = HuggingFaceImageDataset(val_ds, transform=transform_test)

    print(f"[ImageNet-100-Diverse] Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    if subset_size:
        indices = np.random.choice(len(train_dataset), min(subset_size, len(train_dataset)), replace=False)
        train_dataset = Subset(train_dataset, indices)
        val_subset_size = max(subset_size // 5, 100)
        val_indices = np.random.choice(len(val_dataset), min(val_subset_size, len(val_dataset)), replace=False)
        val_dataset = Subset(val_dataset, val_indices)
        print(f"Using subset: {len(train_dataset)} train, {len(val_dataset)} val")

    pin = num_workers > 0
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, drop_last=True, pin_memory=pin, persistent_workers=pin)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin, persistent_workers=pin)

    return train_loader, val_loader

def _get_cifar100_loaders(batch_size=64, subset_size=None, num_workers=0, use_aug=False,
                          norm_mean=None, norm_std=None):
    """CIFAR-100 with resize to 224x224 for ViT compatibility."""
    from torchvision import datasets

    print("[CIFAR-100] Loading (auto-downloads on first run)...")

    if norm_mean is None:
        norm_mean = [0.485, 0.456, 0.406]
    if norm_std is None:
        norm_std = [0.229, 0.224, 0.225]
    print(f"[CIFAR-100] Normalization: mean={norm_mean}, std={norm_std}")

    # CIFAR-100 images are 32x32 — resize to 224x224 for ViT
    if use_aug:
        print("Using RandAugment for training...")
        train_transform = transforms.Compose([
            transforms.Resize(224),
            transforms.RandomCrop(224, padding=28),
            transforms.RandomHorizontalFlip(),
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.ToTensor(),
            transforms.Normalize(mean=norm_mean, std=norm_std),
        ])
    else:
        train_transform = transforms.Compose([
            transforms.Resize(224),
            transforms.ToTensor(),
            transforms.Normalize(mean=norm_mean, std=norm_std),
        ])

    val_transform = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=norm_mean, std=norm_std),
    ])

    train_dataset = datasets.CIFAR100(root='./data', train=True, download=True, transform=train_transform)
    val_dataset = datasets.CIFAR100(root='./data', train=False, download=True, transform=val_transform)

    if subset_size is not None:
        indices = np.random.choice(len(train_dataset), min(subset_size, len(train_dataset)), replace=False)
        train_dataset = Subset(train_dataset, indices)

    print(f"[CIFAR-100] Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    pin = num_workers > 0
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, drop_last=True, pin_memory=pin,
                              persistent_workers=pin)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin,
                            persistent_workers=pin)

    return train_loader, val_loader


def _get_imagenet1k_loaders(batch_size=64, subset_size=None, num_workers=0, use_aug=False,
                            norm_mean=None, norm_std=None):
    """Load ImageNet-1k from HuggingFace (ILSVRC/imagenet-1k).

    Downloads val set (~6GB) and streams training set to avoid 167GB download.
    Requires HuggingFace login: `huggingface-cli login` or HF_TOKEN env var.
    """
    from datasets import load_dataset

    print("[ImageNet-1k] Loading from HuggingFace (ILSVRC/imagenet-1k)...")
    print("[ImageNet-1k] Val set downloads ~6GB. Train streams on demand.")

    # Default: DeiT normalization. ViT (augreg) uses [0.5, 0.5, 0.5].
    if norm_mean is None:
        norm_mean = [0.485, 0.456, 0.406]
    if norm_std is None:
        norm_std = [0.229, 0.224, 0.225]
    print(f"[ImageNet-1k] Normalization: mean={norm_mean}, std={norm_std}")

    if use_aug:
        print("Using RandAugment for training...")
        transform_train = transforms.Compose([
            transforms.RandomResizedCrop(224, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(),
            transforms.RandAugment(num_ops=2, magnitude=9),
            transforms.ToTensor(),
            transforms.Normalize(mean=norm_mean, std=norm_std),
        ])
    else:
        transform_train = transforms.Compose([
            transforms.RandomResizedCrop(224, interpolation=transforms.InterpolationMode.BICUBIC),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(mean=norm_mean, std=norm_std),
        ])

    transform_test = transforms.Compose([
        transforms.Resize(248, interpolation=transforms.InterpolationMode.BICUBIC),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(mean=norm_mean, std=norm_std),
    ])

    # Load ImageNet-1k data
    # Priority: 1) Local original parquet files  2) HuggingFace original  3) Resized-256 fallback
    import glob as _glob
    from torchvision.datasets import ImageFolder

    # Priority 1: ImageFolder (extracted images — fastest, standard approach)
    imagefolder_dirs = [
        "/scratch/pradeara/imagenet_original/images",  # server
    ]
    imagefolder_dir = None
    for d in imagefolder_dirs:
        train_dir = os.path.join(d, "train")
        val_dir = os.path.join(d, "val")
        if os.path.isdir(train_dir) and os.path.isdir(val_dir):
            # Verify at least some classes exist
            classes = [c for c in os.listdir(train_dir) if os.path.isdir(os.path.join(train_dir, c))]
            if len(classes) >= 100:
                imagefolder_dir = d
                break

    if imagefolder_dir:
        train_dir = os.path.join(imagefolder_dir, "train")
        val_dir = os.path.join(imagefolder_dir, "val")
        train_dataset = ImageFolder(train_dir, transform=transform_train)
        val_dataset = ImageFolder(val_dir, transform=transform_test)
        print(f"[ImageNet-1k] ImageFolder at: {imagefolder_dir}")
        print(f"[ImageNet-1k] Train: {len(train_dataset)}, Val: {len(val_dataset)}, Classes: {len(train_dataset.classes)}")

        pin = num_workers > 0
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                                  num_workers=num_workers, drop_last=True, pin_memory=pin,
                                  persistent_workers=pin)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                                num_workers=num_workers, pin_memory=pin,
                                persistent_workers=pin)
        return train_loader, val_loader

    # Priority 2: Local parquet files (streaming fallback)
    local_dirs = [
        "/scratch/pradeara/imagenet_original/data",  # server
        os.path.join(os.path.dirname(__file__), '..', '..', '..', '..', 'imagenet_val', 'data'),  # local
    ]
    local_dir = None
    for d in local_dirs:
        if os.path.isdir(d) and _glob.glob(os.path.join(d, "val*")):
            local_dir = d
            break

    use_original = os.environ.get('USE_ORIGINAL_IMAGENET', '0') == '1'

    if local_dir:
        val_files = sorted(_glob.glob(os.path.join(local_dir, "validation-*.parquet")))
        train_files = sorted(_glob.glob(os.path.join(local_dir, "train-*.parquet")))
        print(f"[ImageNet-1k] Original data at: {local_dir}")
        print(f"[ImageNet-1k] Val: {len(val_files)} files, Train: {len(train_files)} files")

        # Val: small (6GB) — load fully into memory
        ds_val = load_dataset("parquet", data_files=val_files, split="train")

        if train_files:
            # Train: large (146GB) — STREAM from parquets, sharded across DataLoader workers
            buf_size = 10000  # 10K buffer per worker (conservative for 48GB RAM with multi-worker)
            def make_stream(seed=42, worker_id=0, num_workers=1):
                # Each worker reads its own subset of parquet files — no duplicate I/O
                worker_files = train_files[worker_id::num_workers]
                ds = load_dataset("parquet", data_files=worker_files, split="train", streaming=True)
                return ds.shuffle(seed=seed, buffer_size=buf_size)
            print(f"[ImageNet-1k] Train: streaming from {len(train_files)} parquets (buffer={buf_size}, sharded)")

            # StreamingImageDataset with factory — reshuffles each epoch
            train_dataset = StreamingImageDataset(
                make_stream, transform=transform_train, length=1281167, buffer_size=buf_size
            )
            val_dataset = HuggingFaceImageDataset(ds_val, transform=transform_test)
            print(f"[ImageNet-1k] Val: {len(val_dataset)}")

            pin = num_workers > 0
            train_loader = DataLoader(train_dataset, batch_size=batch_size,
                                      num_workers=num_workers, drop_last=True, pin_memory=pin)
            val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                                    num_workers=num_workers, pin_memory=pin)
            return train_loader, val_loader
        else:
            print("[ImageNet-1k] No train files, falling back to resized-256")
            ds = load_dataset("evanarlian/imagenet_1k_resized_256")
            ds_train = ds['train']
    elif use_original:
        print("[ImageNet-1k] Using ORIGINAL ILSVRC/imagenet-1k from HuggingFace")
        ds_val = load_dataset("ILSVRC/imagenet-1k", split="validation")
        ds_train = load_dataset("ILSVRC/imagenet-1k", split="train")
    else:
        try:
            ds = load_dataset("evanarlian/imagenet_1k_resized_256")
            ds_train = ds['train']
            ds_val = ds['val']
            print("[ImageNet-1k] Using evanarlian/imagenet_1k_resized_256 (pre-resized, ~40GB)")
        except Exception:
            print("[ImageNet-1k] Falling back to ILSVRC/imagenet-1k (gated, ~167GB)")
            ds_val = load_dataset("ILSVRC/imagenet-1k", split="validation")
            ds_train = load_dataset("ILSVRC/imagenet-1k", split="train")

    train_dataset = HuggingFaceImageDataset(ds_train, transform=transform_train)
    val_dataset = HuggingFaceImageDataset(ds_val, transform=transform_test)

    print(f"[ImageNet-1k] Train: {len(train_dataset)}, Val: {len(val_dataset)}")

    if subset_size:
        indices = np.random.choice(len(train_dataset), min(subset_size, len(train_dataset)), replace=False)
        train_dataset = Subset(train_dataset, indices)
        val_subset_size = max(subset_size // 5, 100)
        val_indices = np.random.choice(len(val_dataset), min(val_subset_size, len(val_dataset)), replace=False)
        val_dataset = Subset(val_dataset, val_indices)
        print(f"Using subset: {len(train_dataset)} train, {len(val_dataset)} val")

    pin = num_workers > 0
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers, drop_last=True, pin_memory=pin,
                              persistent_workers=pin)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers, pin_memory=pin,
                            persistent_workers=pin)

    return train_loader, val_loader


class EntropyCachedDataset(Dataset):
    """Wraps a dataset to also return pre-computed entropy values.

    The entropy cache must be aligned 1:1 with the underlying dataset
    (same ordering, no shuffling during cache creation).

    Usage:
        from adaptive_pruning.components.entropy import EntropyCache
        cache = EntropyCache.load('data/imagenette_entropy_cache.pt')
        cached_ds = EntropyCachedDataset(val_dataset, cache)
        # Returns (image, label, entropy) tuples
    """

    def __init__(self, dataset, entropy_cache):
        self.dataset = dataset
        self.entropy_cache = entropy_cache
        assert len(dataset) == len(entropy_cache), (
            f"Dataset ({len(dataset)}) and cache ({len(entropy_cache)}) size mismatch"
        )

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        image, label = self.dataset[idx]
        entropy = self.entropy_cache[idx]
        return image, label, entropy


def train_one_epoch(model, loader, criterion, optimizer, device, mixup_fn=None):
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for i, (inputs, labels) in enumerate(loader):
        inputs, labels = inputs.to(device), labels.to(device)
        
        # Apply Mixup/CutMix if available
        if mixup_fn is not None:
            inputs, labels = mixup_fn(inputs, labels)
        
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        
        # Accuracy calculation is tricky with Mixup (labels are soft)
        # We only check argmax for rough logging if not mixup, or skip acc if mixup
        total += inputs.size(0)
        
        if mixup_fn is None:
            _, predicted = outputs.max(1)
            correct += predicted.eq(labels).sum().item()
            acc_str = f"{100.*correct/total:.2f}%"
        else:
            # For logging, we can't easily compute exact acc during mixup training
            acc_str = "N/A (Mixup)"

        if i % 20 == 0:
             print(f"Batch {i}/{len(loader)} | Loss: {loss.item():.4f} | Acc: {acc_str}")

    epoch_acc = 100. * correct / total if mixup_fn is None else 0.0
    return running_loss / len(loader), epoch_acc

def validate(model, loader, criterion, device):
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    # Validation criterion should always be CrossEntropy (hard targets)
    # Ensure criterion passed here handles hard targets or we create local one?
    # Usually passed criterion is SoftTarget for training. We use standard CE for val.
    val_criterion = nn.CrossEntropyLoss()
    
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            loss = val_criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()
            
    return running_loss / len(loader), 100. * correct / total

def get_model_size_mb(model):
    """Calculates model size in MB based on parameters."""
    param_size = 0
    for param in model.parameters():
        param_size += param.nelement() * param.element_size()
    buffer_size = 0
    for buffer in model.buffers():
        buffer_size += buffer.nelement() * buffer.element_size()

    size_all_mb = (param_size + buffer_size) / 1024**2
    return size_all_mb

def measure_latency(model, input_shape=(1, 3, 224, 224), device='cpu', num_runs=50):
    model.eval()
    input_tensor = torch.randn(input_shape).to(device)
    model.to(device)
    
    # Warmup
    for _ in range(10):
        with torch.no_grad():
            _ = model(input_tensor)
            
    start_time = time.time()
    for _ in range(num_runs):
        with torch.no_grad():
            _ = model(input_tensor)
    end_time = time.time()
    
    avg_latency = (end_time - start_time) / num_runs * 1000 # ms
    return avg_latency

def print_metrics(name, acc, lat, size):
    print(f"\nModel: {name}")
    print(f"Accuracy: {acc:.2f}%")
    print(f"Latency:  {lat:.2f} ms")
    print(f"Size:     {size:.2f} MB")
