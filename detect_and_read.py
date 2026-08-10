"""
License plate recognition: detect-then-read pipeline.

Stage 1 (detect): a YOLOv8 model fine-tuned on license plates locates the
plate as a bounding box.
Stage 2 (read): the cropped plate region is passed to EasyOCR to extract
the plate text.

This replaces the previous Otsu-threshold / connected-component-analysis /
SVM character classifier pipeline (see legacy/).
"""

import argparse
from pathlib import Path

import cv2
import easyocr
from ultralytics import YOLO

DEFAULT_MODEL_PATH = Path(__file__).parent / "models" / "best.pt"


class LicensePlateReader:
    def __init__(self, model_path: Path = DEFAULT_MODEL_PATH, conf: float = 0.25, gpu: bool = False):
        self.detector = YOLO(str(model_path))
        self.reader = easyocr.Reader(["en"], gpu=gpu)
        self.conf = conf

    def detect_plates(self, image):
        """Run YOLOv8 and return a list of (x1, y1, x2, y2, confidence) boxes."""
        results = self.detector(image, conf=self.conf, verbose=False)[0]
        boxes = []
        for box in results.boxes:
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            boxes.append((int(x1), int(y1), int(x2), int(y2), float(box.conf[0])))
        return boxes

    def read_plate_text(self, plate_crop):
        """Run EasyOCR on a cropped plate image and return the best text guess.

        Many plates print a state/country name or slogan in a smaller font
        alongside the plate number (e.g. "ALABAMA", "MINNESOTA"). EasyOCR
        detects those as separate text fragments, so naively concatenating
        every fragment corrupts the result. The plate number is reliably the
        tallest text on the plate, so fragments significantly shorter than
        the tallest detected fragment are dropped before concatenating.
        """
        ocr_results = self.reader.readtext(plate_crop)
        if not ocr_results:
            return "", 0.0

        def text_height(bbox):
            ys = [point[1] for point in bbox]
            return max(ys) - min(ys)

        max_height = max(text_height(bbox) for bbox, _, _ in ocr_results)
        main_fragments = [r for r in ocr_results if text_height(r[0]) >= 0.6 * max_height]

        main_fragments.sort(key=lambda r: r[0][0][0])
        text = "".join(fragment.upper().replace(" ", "") for _, fragment, _ in main_fragments)
        avg_conf = sum(r[2] for r in main_fragments) / len(main_fragments)
        return text, avg_conf

    def process(self, image_path: Path):
        """Detect all plates in an image file and OCR each one.

        Returns (image, results) where results is a list of dicts:
        {box, detection_conf, text, ocr_conf, crop}
        """
        image = cv2.imread(str(image_path))
        if image is None:
            raise FileNotFoundError(f"Could not read image: {image_path}")
        return self.process_image(image)

    def process_image(self, image):
        """Detect all plates in an already-loaded BGR image array and OCR each one.

        Returns (image, results) where results is a list of dicts:
        {box, detection_conf, text, ocr_conf, crop}
        """
        results = []
        for x1, y1, x2, y2, det_conf in self.detect_plates(image):
            crop = image[y1:y2, x1:x2]
            text, ocr_conf = self.read_plate_text(crop)
            results.append(
                {
                    "box": (x1, y1, x2, y2),
                    "detection_conf": det_conf,
                    "text": text,
                    "ocr_conf": ocr_conf,
                    "crop": crop,
                }
            )
        return image, results


def annotate(image, results):
    annotated = image.copy()
    for r in results:
        x1, y1, x2, y2 = r["box"]
        cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
        label = f"{r['text']} ({r['detection_conf']:.2f})"
        cv2.putText(
            annotated, label, (x1, max(0, y1 - 10)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2,
        )
    return annotated


def main():
    parser = argparse.ArgumentParser(description="Detect and read license plates in an image.")
    parser.add_argument("image", type=Path, nargs="?", default=Path("car.jpg"), help="Path to input image")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH, help="Path to YOLOv8 plate-detection weights")
    parser.add_argument("--conf", type=float, default=0.25, help="Detection confidence threshold")
    parser.add_argument("--out", type=Path, default=Path("output.jpg"), help="Path to save annotated output image")
    parser.add_argument("--gpu", action="store_true", help="Use GPU for EasyOCR if available")
    args = parser.parse_args()

    reader = LicensePlateReader(model_path=args.model, conf=args.conf, gpu=args.gpu)
    image, results = reader.process(args.image)

    if not results:
        print("No license plates detected.")
        return

    for i, r in enumerate(results):
        print(f"Plate {i + 1}: text='{r['text']}' detection_conf={r['detection_conf']:.2f} ocr_conf={r['ocr_conf']:.2f} box={r['box']}")

    annotated = annotate(image, results)
    cv2.imwrite(str(args.out), annotated)
    print(f"Saved annotated image to {args.out}")


if __name__ == "__main__":
    main()
