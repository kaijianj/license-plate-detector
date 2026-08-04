"""Evaluate the legacy Otsu+CCA+CCA+SVM pipeline on the same 10 real, human-verified
ground-truth images used for the new pipeline eval, for a direct old-vs-new comparison.
"""

import csv
from pathlib import Path

from eval_new_pipeline import normalize, levenshtein
from legacy_pipeline import load_model, run_pipeline

DATA_DIR = Path(__file__).parent / "ocr_data"
MODEL_PATH = Path(__file__).parent / "legacy_train_data" / "models" / "svc" / "svc.pkl"


def main():
    ground_truth = {}
    with open(DATA_DIR / "USA.csv") as f:
        for row in csv.DictReader(f):
            ground_truth[row["File"]] = row["Plate text"]

    model = load_model(MODEL_PATH)

    n = len(ground_truth)
    plate_region_found = 0
    exact_matches = 0
    cer_num = 0
    cer_den = 0

    print(f"{'file':<14} {'ground_truth':<12} {'predicted':<12} {'#candidates':<12} {'#chars':<8} match")
    for fname, gt_raw in ground_truth.items():
        img_path = DATA_DIR / fname
        pred, num_candidates, num_chars = run_pipeline(img_path, model)
        gt_norm = normalize(gt_raw)
        pred_norm = normalize(pred)

        if num_candidates > 0:
            plate_region_found += 1

        match = pred_norm == gt_norm and pred_norm != ""
        exact_matches += match
        dist = levenshtein(pred_norm, gt_norm)
        cer_num += dist
        cer_den += max(len(gt_norm), 1)

        print(f"{fname:<14} {gt_raw:<12} {pred_norm:<12} {num_candidates:<12} {num_chars:<8} {match}")

    print()
    print(f"N images: {n}")
    print(f"Plate-like region found (CCA stage): {plate_region_found}/{n} ({plate_region_found/n:.1%})")
    print(f"Exact match (normalized): {exact_matches}/{n} ({exact_matches/n:.1%})")
    print(f"Character Error Rate (Levenshtein/len(gt)): {cer_num/cer_den:.3f}")


if __name__ == "__main__":
    main()
