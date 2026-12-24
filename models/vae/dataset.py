import os
from .handoff import split_ids, official_samples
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
    """Official test images and masks resized to the standalone VAE map grid."""

    def __init__(self, dataset_root: str, category: str, image_size: int = 224):
        self.category = category
        self.image_size = image_size

        self.img_transform = build_eval_transform(image_size)
        self.mask_transform = transforms.Compose([
            transforms.Resize((image_size, image_size), interpolation=transforms.InterpolationMode.NEAREST),
            transforms.ToTensor(),
        ])

        self.samples = official_samples(dataset_root, category)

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


def get_dataloaders(
    category: str,
    dataset_root: str,
    splits_dir: str = "./splits",
    batch_size: int = 16,
    image_size: int = 224,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Use the same verified split as the common evaluator."""
    train_ids, val_ids = split_ids(dataset_root, splits_dir, category)

    train_ds = MVTecNominalDataset(dataset_root, train_ids, build_train_transform(image_size), image_size)
    val_ds = MVTecNominalDataset(dataset_root, val_ids, build_eval_transform(image_size), image_size)
    test_ds = MVTecTestDataset(dataset_root, category, image_size)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)
    return train_loader, val_loader, test_loader
