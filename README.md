# Mars Rover Terrain Segmentation

Semantic segmentation starter project for Mars rover terrain images, using a PyTorch U-Net and the NASA JPL AI4Mars dataset.

The model is configured for four terrain classes: soil, bedrock, sand, and big rock. The dataset itself is not included.

## Project status

This repository contains a small, reproducible training and prediction baseline. It expects image and mask pairs prepared locally. AI4Mars annotations may need conversion to single-channel class-index masks before training; see [Data layout](#data-layout).

## Setup

Python 3.10 or newer is recommended.

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Data layout

Keep the dataset outside Git. Prepare matching image and mask filenames, for example:

```text
data/
  train/
    images/      # RGB rover images
    masks/       # single-channel PNGs with pixel values 0, 1, 2, 3
  val/
    images/
    masks/
```

Mask values map to class IDs in this order: `0=soil`, `1=bedrock`, `2=sand`, `3=big rock`. Pixels labeled `255` are ignored by the loss. Convert the dataset's annotation format to these IDs before training; do not assume the source annotation colors already match this mapping.

## Train

```bash
python -m src.train \
  --train-images data/train/images \
  --train-masks data/train/masks \
  --val-images data/val/images \
  --val-masks data/val/masks \
  --output-dir checkpoints \
  --epochs 20 \
  --batch-size 4
```

The best checkpoint is saved as `checkpoints/best.pt`.

## Predict

```bash
python -m src.predict \
  --image path/to/rover-image.jpg \
  --checkpoint checkpoints/best.pt \
  --output predictions/rover-image-mask.png
```

The output is a colorized segmentation mask. Generated predictions and checkpoints are excluded from Git.

## Repository structure

```text
src/
  data.py       # paired image and class-mask dataset
  model.py      # U-Net architecture
  train.py      # training loop and checkpointing
  predict.py    # single-image prediction
```

## Notes

- Training resizes images and masks to a fixed square size; masks use nearest-neighbor interpolation.
- The baseline reports mean training loss and validation pixel accuracy. More complete evaluation (such as per-class IoU) can be added next.
- Do not commit the AI4Mars dataset, checkpoints, or generated predictions.

## Acknowledgements

AI4Mars is a dataset from NASA JPL. Refer to the official dataset page and its terms for access and citation guidance before using the data.
