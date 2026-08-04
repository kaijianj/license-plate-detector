"""Diagnostic: for each image, show every individual EasyOCR text fragment found in the
plate crop (not the concatenated string), to separate 'can EasyOCR read the plate number'
from 'does our fragment-concatenation heuristic pick the right fragment(s)'.
"""

import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
from detect_and_read import LicensePlateReader
from eval_new_pipeline import normalize, levenshtein

DATA_DIR = Path(__file__).parent / "ocr_data"


def main():
    ground_truth = {}
    with open(DATA_DIR / "USA.csv") as f:
        for row in csv.DictReader(f):
            ground_truth[row["File"]] = row["Plate text"]

    reader = LicensePlateReader(conf=0.25)

    best_fragment_matches = 0
    best_fragment_cer_num = 0
    best_fragment_cer_den = 0
    n = len(ground_truth)

    for fname, gt_raw in ground_truth.items():
        img_path = DATA_DIR / fname
        image, results = reader.process(img_path)
        gt_norm = normalize(gt_raw)

        if not results:
            print(f"{fname}: NO DETECTION")
            best_fragment_cer_den += len(gt_norm)
            best_fragment_cer_num += len(gt_norm)
            continue

        best_box = max(results, key=lambda r: r["detection_conf"])
        crop = best_box["crop"]
        fragments = reader.reader.readtext(crop)
        frag_texts = [normalize(f[1]) for f in fragments]

        print(f"{fname}: gt={gt_norm!r} fragments={frag_texts}")

        if not frag_texts:
            best_fragment_cer_den += len(gt_norm)
            best_fragment_cer_num += len(gt_norm)
            continue

        # best matching individual fragment (lowest edit distance to ground truth)
        dists = [(levenshtein(f, gt_norm), f) for f in frag_texts]
        dists.sort(key=lambda x: x[0])
        best_dist, best_text = dists[0]
        best_fragment_cer_num += best_dist
        best_fragment_cer_den += max(len(gt_norm), 1)
        if best_text == gt_norm:
            best_fragment_matches += 1

    print()
    print(f"Best-single-fragment exact match: {best_fragment_matches}/{n} ({best_fragment_matches/n:.1%})")
    print(f"Best-single-fragment CER: {best_fragment_cer_num/best_fragment_cer_den:.3f}")


if __name__ == "__main__":
    main()
