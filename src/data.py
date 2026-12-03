"""Dataset helpers for paired rover images and indexed segmentation masks."""

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


class TerrainDataset(Dataset):
    """Load matching RGB images and single-channel class-index masks.

    Masks must contain class IDs 0..3, with 255 reserved for ignored pixels.
    Matching files are found by stem, so image and mask extensions may differ.
    """

    def __init__(
        self,
        image_dir: str | Path,
        mask_dir: str | Path,
        image_size: int = 256,
        mean: Sequence[float] = (0.485, 0.456, 0.406),
        std: Sequence[float] = (0.229, 0.224, 0.225),
    ) -> None:
        self.image_dir = Path(image_dir)
        self.mask_dir = Path(mask_dir)
        self.image_size = image_size
        self.mean = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
        self.std = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

        if not self.image_dir.is_dir():
            raise FileNotFoundError(f"Image directory not found: {self.image_dir}")
        if not self.mask_dir.is_dir():
            raise FileNotFoundError(f"Mask directory not found: {self.mask_dir}")

        image_paths = sorted(
            p for p in self.image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}
        )
        mask_by_stem = {p.stem: p for p in self.mask_dir.iterdir() if p.is_file()}
        self.pairs = [(image, mask_by_stem[image.stem]) for image in image_paths if image.stem in mask_by_stem]
        missing = [image.name for image in image_paths if image.stem not in mask_by_stem]
        if missing:
            raise ValueError(f"No matching mask for {len(missing)} image(s), e.g. {missing[0]}")
        if not self.pairs:
            raise ValueError(f"No matching image/mask pairs found in {self.image_dir} and {self.mask_dir}")

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        image_path, mask_path = self.pairs[index]
        image = Image.open(image_path).convert("RGB").resize(
            (self.image_size, self.image_size), Image.Resampling.BILINEAR
        )
        mask_image = Image.open(mask_path)
        if mask_image.mode not in {"L", "P", "I"}:
            raise ValueError(f"Mask must be a single-channel indexed image: {mask_path} (mode={mask_image.mode})")
        mask_image = mask_image.resize((self.image_size, self.image_size), Image.Resampling.NEAREST)

        image_array = np.asarray(image, dtype=np.float32) / 255.0
        image_tensor = torch.from_numpy(image_array).permute(2, 0, 1)
        image_tensor = (image_tensor - self.mean) / self.std
        mask_array = np.asarray(mask_image, dtype=np.int64).copy()
        mask_tensor = torch.from_numpy(mask_array)
        valid = (mask_tensor == 255) | ((mask_tensor >= 0) & (mask_tensor <= 3))
        if not torch.all(valid):
            values = torch.unique(mask_tensor[~valid]).tolist()
            raise ValueError(f"Mask {mask_path} has unsupported pixel values: {values[:10]}")
        return image_tensor, mask_tensor
