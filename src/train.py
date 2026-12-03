"""Train a U-Net baseline on paired rover images and indexed masks."""

import argparse
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

from src.data import TerrainDataset
from src.model import UNet


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    correct = 0
    pixels = 0
    loss_fn = nn.CrossEntropyLoss(ignore_index=255)
    with torch.no_grad():
        for images, masks in loader:
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            total_loss += loss_fn(logits, masks).item() * images.size(0)
            valid = masks != 255
            correct += ((logits.argmax(dim=1) == masks) & valid).sum().item()
            pixels += valid.sum().item()
    return total_loss / max(len(loader.dataset), 1), correct / max(pixels, 1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-images", required=True)
    parser.add_argument("--train-masks", required=True)
    parser.add_argument("--val-images", required=True)
    parser.add_argument("--val-masks", required=True)
    parser.add_argument("--output-dir", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    if args.epochs < 1 or args.batch_size < 1 or args.image_size < 16:
        parser.error("epochs and batch-size must be positive, and image-size must be at least 16")

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    train_data = TerrainDataset(args.train_images, args.train_masks, args.image_size)
    val_data = TerrainDataset(args.val_images, args.val_masks, args.image_size)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = UNet(num_classes=4).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    loss_fn = nn.CrossEntropyLoss(ignore_index=255)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    best_accuracy = -1.0

    print(f"Using {device}; {len(train_data)} training pairs, {len(val_data)} validation pairs")
    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        for images, masks in train_loader:
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(images), masks)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * images.size(0)

        val_loss, val_accuracy = evaluate(model, val_loader, device)
        train_loss = running_loss / max(len(train_data), 1)
        print(f"Epoch {epoch:03d}/{args.epochs} train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_pixel_accuracy={val_accuracy:.4f}")
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save({"model_state_dict": model.state_dict(), "num_classes": 4, "image_size": args.image_size}, output_dir / "best.pt")

    print(f"Best validation pixel accuracy: {best_accuracy:.4f}")


if __name__ == "__main__":
    main()
