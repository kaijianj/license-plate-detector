"""Gradio demo for the YOLOv8 + EasyOCR license plate pipeline (see detect_and_read.py).

Run locally with `python app.py`, or deploy as-is to a Hugging Face Space
(sdk: gradio, app_file: app.py).
"""

import cv2
import gradio as gr

from detect_and_read import LicensePlateReader, annotate

reader = LicensePlateReader()


def run(image):
    if image is None:
        return None, "Upload a photo of a car to get started."

    bgr_image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    _, results = reader.process_image(bgr_image)

    if not results:
        return image, "No license plate detected."

    annotated = annotate(bgr_image, results)
    annotated_rgb = cv2.cvtColor(annotated, cv2.COLOR_BGR2RGB)

    lines = []
    for i, r in enumerate(results, start=1):
        text = r["text"] or "(unreadable)"
        lines.append(
            f"Plate {i}: {text}  "
            f"[detection confidence {r['detection_conf']:.2f}, OCR confidence {r['ocr_conf']:.2f}]"
        )
    return annotated_rgb, "\n".join(lines)


demo = gr.Interface(
    fn=run,
    inputs=gr.Image(type="numpy", label="Car photo"),
    outputs=[gr.Image(label="Detected plate"), gr.Textbox(label="Result")],
    examples=["car.jpg"],
    title="License Plate Detector (YOLOv8 + EasyOCR)",
    description=(
        "Two-stage license plate recognition: a YOLOv8 model fine-tuned on license "
        "plates locates the plate as a bounding box, then EasyOCR reads the cropped "
        "plate text. Upload a photo of a car to try it."
    ),
)

if __name__ == "__main__":
    demo.launch()
