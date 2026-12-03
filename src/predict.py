"""Predict a colorized terrain mask for one rover image."""

import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.model import UNet


PALETTE = np.array(
    [[194, 178, 128], [120, 110, 100], [220, 150, 70], [210, 60, 55]],
    dtype=np.uint8,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", required=True, help="Path to one RGB input image")
    parser.add_argument("--checkpoint", required=True, help="Path to a checkpoint produced by src.train")
    parser.add_argument("--output", required=True, help="Output path for the colorized mask PNG")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=True)
    image_size = int(checkpoint.get("image_size", 256))
    model = UNet(num_classes=int(checkpoint.get("num_classes", 4))).to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    original = Image.open(args.image).convert("RGB")
    resized = original.resize((image_size, image_size), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1)
    mean = torch.tensor((0.485, 0.456, 0.406)).view(3, 1, 1)
    std = torch.tensor((0.229, 0.224, 0.225)).view(3, 1, 1)
    tensor = ((tensor - mean) / std).unsqueeze(0).to(device)

    with torch.no_grad():
        class_ids = model(tensor).argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
    mask = Image.fromarray(class_ids).resize(original.size, Image.Resampling.NEAREST)
    color_mask = Image.fromarray(PALETTE[np.asarray(mask, dtype=np.uint8)])
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    color_mask.save(output_path)
    print(f"Saved prediction to {output_path}")


if __name__ == "__main__":
    main()
