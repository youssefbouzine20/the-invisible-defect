import os
import json
import glob
from typing import Tuple, Optional, Callable, List

from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

# The 15 MVTec AD categories (10 objects + 5 textures).
MVTEC_CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor", "wood", "zipper",
]


def build_train_transform(image_size: int = 224) -> Callable:
    """Training transform: light geometric + photometric jitter (nominal images only)."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.RandomAffine(degrees=2, translate=(0.02, 0.02)),
        transforms.ColorJitter(brightness=0.04, contrast=0.03),
        transforms.ToTensor(),
    ])


def build_eval_transform(image_size: int = 224) -> Callable:
    """Deterministic transform used for validation, test, and calibration images."""
    return transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor(),
    ])


class MVTecNominalDataset(Dataset):
    """Defect-free (nominal) images, selected by explicit sample IDs such as
    ``bottle/train/good/000.png`` relative to the MVTec root."""

    def __init__(
        self,
        dataset_root: str,
        sample_ids: List[str],
        transform: Optional[Callable] = None,
        image_size: int = 224,
    ):
        self.dataset_root = dataset_root
        self.sample_ids = list(sample_ids)
        self.transform = transform if transform is not None else build_eval_transform(image_size)

    def __len__(self) -> int:
        return len(self.sample_ids)

    def __getitem__(self, idx: int) -> torch.Tensor:
        path = os.path.join(self.dataset_root, self.sample_ids[idx])
        return self.transform(Image.open(path).convert("RGB"))


class MVTecTestDataset(Dataset):
    """Official test split for one category: nominal + defective images with native
    ground-truth masks where available."""

    def __init__(self, dataset_root: str, category: str, image_size: int = 224):
        self.category = category
        self.category_dir = os.path.join(dataset_root, category)
        self.test_dir = os.path.join(self.category_dir, "test")
        self.gt_dir = os.path.join(self.category_dir, "ground_truth")
        self.image_size = image_size

        self.img_transform = build_eval_transform(image_size)
        self.mask_transform = transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ])

        self.samples = []
        defect_types = sorted(os.listdir(self.test_dir)) if os.path.exists(self.test_dir) else []
        for defect in defect_types:
            sub_dir = os.path.join(self.test_dir, defect)
            if not os.path.isdir(sub_dir):
                continue
            img_files = sorted(glob.glob(os.path.join(sub_dir, "*.png")) + glob.glob(os.path.join(sub_dir, "*.jpg")))
            is_anomaly = (defect != "good")
            for img_path in img_files:
                base_name = os.path.splitext(os.path.basename(img_path))[0]
                if is_anomaly:
                    mask_path = os.path.join(self.gt_dir, defect, f"{base_name}_mask.png")
                    if not os.path.exists(mask_path):
                        mask_path = os.path.join(self.gt_dir, defect, f"{base_name}.png")
                    if not os.path.exists(mask_path):
                        mask_path = None
                else:
                    mask_path = None
                self.samples.append({
                    "sample_id": f"{category}/test/{defect}/{os.path.basename(img_path)}",
                    "img_path": img_path,
                    "mask_path": mask_path,
                    "defect_type": defect,
                    "label": 1 if is_anomaly else 0,
                })

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, int, str, str]:
        item = self.samples[idx]
        image_tensor = self.img_transform(Image.open(item["img_path"]).convert("RGB"))

        if item["mask_path"] is not None:
            mask = Image.open(item["mask_path"]).convert("L")
            mask_tensor = (self.mask_transform(mask) > 0.5).float()
        else:
            mask_tensor = torch.zeros((1, self.image_size, self.image_size), dtype=torch.float32)

        return image_tensor, mask_tensor, item["label"], item["defect_type"], item["sample_id"]


def load_split_ids(splits_file: str, category: str) -> Optional[Tuple[List[str], List[str]]]:
    """Reads ``train`` / ``validation`` IDs from splits/<category>.json, if present."""
    if not splits_file or not os.path.exists(splits_file):
        return None
    with open(splits_file, "r") as f:
        data = json.load(f)
    train_ids = data.get("train") or data.get("train_ids") or []
    val_ids = data.get("validation") or data.get("val") or data.get("val_ids") or []
    return list(train_ids), list(val_ids)


def _fallback_split(dataset_root: str, category: str, val_split: float, seed: int):
    """Deterministic 80/20 nominal split when no benchmark split file is available."""
    train_good = sorted(
        glob.glob(os.path.join(dataset_root, category, "train", "good", "*.png")) +
        glob.glob(os.path.join(dataset_root, category, "train", "good", "*.jpg"))
    )
    total = len(train_good)
    val_len = int(total * val_split)
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(total, generator=generator).tolist()
    train_ids = [os.path.relpath(train_good[i], dataset_root).replace("\\", "/") for i in perm[: total - val_len]]
    val_ids = [os.path.relpath(train_good[i], dataset_root).replace("\\", "/") for i in perm[total - val_len:]]
    return train_ids, val_ids


def get_dataloaders(
    category: str,
    dataset_root: str,
    splits_dir: str = "./splits",
    batch_size: int = 16,
    image_size: int = 224,
    val_split: float = 0.2,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """
    Builds (train, validation, test) loaders for a single MVTec category.

    Train/validation use the shared benchmark split ``splits/<category>.json`` when
    available, otherwise a deterministic seeded 80/20 split of train/good.
    """
    splits_file = os.path.join(splits_dir, f"{category}.json")
    split = load_split_ids(splits_file, category)
    if split is None:
        split = _fallback_split(dataset_root, category, val_split, seed)
    train_ids, val_ids = split

    train_ds = MVTecNominalDataset(dataset_root, train_ids, build_train_transform(image_size), image_size)
    val_ds = MVTecNominalDataset(dataset_root, val_ids, build_eval_transform(image_size), image_size)
    test_ds = MVTecTestDataset(dataset_root, category, image_size)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)
    return train_loader, val_loader, test_loader
