"""Gradio demo for the YOLOv8 + EasyOCR license plate pipeline (see detect_and_read.py).

Runs on a Hugging Face ZeroGPU Space, and locally with `python app.py`
(without a GPU it falls back to the CPU).
"""

import spaces  # must be imported before anything that loads torch

from functools import lru_cache

import cv2
import gradio as gr
import torch

from detect_and_read import LicensePlateReader, annotate

# Load once on the CPU at startup. This downloads EasyOCR's weights while the Space
# boots, so visitors don't spend their GPU allowance waiting for a download.
cpu_reader = LicensePlateReader(gpu=False)


@lru_cache(maxsize=1)
def get_gpu_reader():
    # ZeroGPU only attaches a real GPU inside @spaces.GPU functions, so this must only
    # be called from there. The models are small, so loading them takes little time.
    return LicensePlateReader(gpu=True)


# duration = the most GPU seconds one request may use. Keep it short: each visitor has
# a small daily allowance, and shorter requests get better queue priority.
@spaces.GPU(duration=20)
def run(image):
    if image is None:
        return None, "Upload a photo of a car to get started."

    reader = get_gpu_reader() if torch.cuda.is_available() else cpu_reader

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
    cache_examples=False,  # don't use GPU time to pre-compute the example
    title="License Plate Detector (YOLOv8 + EasyOCR)",
    description=(
        "Two-stage license plate recognition: a YOLOv8 model fine-tuned on license "
        "plates locates the plate as a bounding box, then EasyOCR reads the cropped "
        "plate text. Upload a photo of a car to try it."
    ),
)

if __name__ == "__main__":
    demo.launch()
