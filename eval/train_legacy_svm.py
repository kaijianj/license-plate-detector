"""Runs the legacy character_recognition_train.py logic against the synthetic character
data, patched only for API drift (sklearn.externals.joblib was removed years ago; use
joblib directly) -- the training/classification logic itself is unchanged from
legacy/character_recognition_train.py.
"""

import os
from pathlib import Path

import joblib
import numpy as np
from skimage.filters import threshold_otsu
from skimage.io import imread
from sklearn.model_selection import cross_val_score
from sklearn.svm import SVC

LETTERS = [
    "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "A", "B", "C", "D",
    "E", "F", "G", "H", "J", "K", "L", "M", "N", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z",
]

TRAIN_DIR = Path(__file__).parent / "legacy_train_data" / "train"
MODEL_DIR = Path(__file__).parent / "legacy_train_data" / "models" / "svc"


def read_training_data(training_directory):
    image_data = []
    target_data = []
    for each_letter in LETTERS:
        for each in range(10):
            image_path = os.path.join(training_directory, each_letter, f"{each_letter}_{each}.jpg")
            img_details = imread(image_path, as_gray=True)
            binary_image = img_details < threshold_otsu(img_details)
            flat_bin_image = binary_image.reshape(-1)
            image_data.append(flat_bin_image)
            target_data.append(each_letter)
    return np.array(image_data), np.array(target_data)


def main():
    image_data, target_data = read_training_data(TRAIN_DIR)
    print(f"Loaded {len(image_data)} training images, {len(set(target_data))} classes")

    svc_model = SVC(kernel="linear", probability=True)

    accuracy_result = cross_val_score(svc_model, image_data, target_data, cv=4)
    print("4-fold cross validation accuracy per fold:", accuracy_result * 100)
    print(f"Mean cross-validation accuracy: {accuracy_result.mean() * 100:.2f}%")

    svc_model.fit(image_data, target_data)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(svc_model, MODEL_DIR / "svc.pkl")
    print(f"Saved trained SVM to {MODEL_DIR / 'svc.pkl'}")


if __name__ == "__main__":
    main()
