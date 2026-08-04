"""Evaluate the new YOLOv8 + EasyOCR pipeline end-to-end against real, human-verified
ground-truth plate text (UniDataPro/united-states-license-plate-dataset, 10 images).

Reports, per image: detected box conf, raw OCR text, normalized OCR text,
normalized ground truth, exact match, and character error rate (Levenshtein distance).
Also reports detection recall (did we find a plate at all).
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from detect_and_read import LicensePlateReader

DATA_DIR = Path(__file__).parent / "ocr_data"


def normalize(s: str) -> str:
    return "".join(ch for ch in s.upper() if ch.isalnum())


def levenshtein(a: str, b: str) -> int:
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + (ca != cb))
        prev = curr
    return prev[-1]


def main():
    ground_truth = {}
    with open(DATA_DIR / "USA.csv") as f:
        for row in csv.DictReader(f):
            ground_truth[row["File"]] = row["Plate text"]

    reader = LicensePlateReader(conf=0.25)

    rows = []
    detected_count = 0
    exact_matches = 0
    total_cer_num = 0
    total_cer_den = 0

    for fname, gt_raw in ground_truth.items():
        img_path = DATA_DIR / fname
        image, results = reader.process(img_path)
        gt_norm = normalize(gt_raw)

        if not results:
            rows.append((fname, gt_raw, "NO DETECTION", "", False, None))
            total_cer_den += len(gt_norm)
            total_cer_num += len(gt_norm)  # fully wrong if nothing detected
            continue

        # take the highest-confidence detection
        best = max(results, key=lambda r: r["detection_conf"])
        detected_count += 1
        pred_norm = normalize(best["text"])
        match = pred_norm == gt_norm
        exact_matches += match
        dist = levenshtein(pred_norm, gt_norm)
        total_cer_num += dist
        total_cer_den += max(len(gt_norm), 1)

        rows.append((fname, gt_raw, best["text"], pred_norm, match, best["detection_conf"]))

    print(f"{'file':<14} {'ground_truth':<12} {'raw_ocr':<12} {'norm_ocr':<12} {'match':<6} {'det_conf'}")
    for fname, gt_raw, raw_ocr, norm_ocr, match, conf in rows:
        conf_str = f"{conf:.2f}" if conf is not None else "-"
        print(f"{fname:<14} {gt_raw:<12} {raw_ocr:<12} {norm_ocr:<12} {str(match):<6} {conf_str}")

    n = len(ground_truth)
    print()
    print(f"N images: {n}")
    print(f"Plate detected (at least one box): {detected_count}/{n} ({detected_count/n:.1%})")
    print(f"Exact match (normalized, alnum-only): {exact_matches}/{n} ({exact_matches/n:.1%})")
    print(f"Character Error Rate (Levenshtein/len(gt), micro-avg): {total_cer_num/total_cer_den:.3f}")


if __name__ == "__main__":
    main()
