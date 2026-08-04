"""Generate synthetic character training images for the legacy SVM classifier.

No freely downloadable, no-login dataset of real *segmented* license-plate characters
exists (real per-character-labeled plate datasets are Kaggle-gated). This renders each
of the legacy pipeline's 34 character classes (0-9, A-Z minus I/O) from a system
monospace font with random rotation/shift/noise jitter, matching the exact
20x20 binary-image training format `character_recognition_train.py` expects:
train/<letter>/<letter>_<n>.jpg, 10 samples per class.

This is explicitly SYNTHETIC data, not real photographed plate characters -- flagged
clearly in the final report.
"""

import random
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

LETTERS = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "A", "B", "C", "D",
    "E", "F", "G", "H", "J", "K", "L", "M", "N", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z",
]

FONT_PATH = "/System/Library/Fonts/Menlo.ttc"
OUT_DIR = Path(__file__).parent / "legacy_train_data" / "train"
SAMPLES_PER_CLASS = 10
# character_recognition_train.py does NOT resize its inputs -- it assumes training
# images are already 20x20 (matching what charactersegmentation.py produces), so we
# must render directly at 20x20 to match that assumption.
IMG_SIZE = 20

random.seed(0)
np.random.seed(0)


def render_char(ch: str, angle: float, dx: int, dy: int, noise_level: float) -> Image.Image:
    img = Image.new("L", (IMG_SIZE, IMG_SIZE), color=255)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT_PATH, size=16)
    bbox = draw.textbbox((0, 0), ch, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (IMG_SIZE - w) / 2 - bbox[0] + dx
    y = (IMG_SIZE - h) / 2 - bbox[1] + dy
    draw.text((x, y), ch, fill=0, font=font)
    img = img.rotate(angle, fillcolor=255)

    arr = np.array(img).astype(np.float32)
    noise = np.random.normal(0, noise_level, arr.shape)
    arr = np.clip(arr + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    total = 0
    for letter in LETTERS:
        class_dir = OUT_DIR / letter
        class_dir.mkdir(parents=True, exist_ok=True)
        for i in range(SAMPLES_PER_CLASS):
            angle = random.uniform(-8, 8)
            dx = random.randint(-2, 2)
            dy = random.randint(-2, 2)
            noise = random.uniform(3, 12)
            img = render_char(letter, angle, dx, dy, noise)
            img.save(class_dir / f"{letter}_{i}.jpg")
            total += 1
    print(f"Generated {total} synthetic character images under {OUT_DIR}")


if __name__ == "__main__":
    main()
