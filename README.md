---
title: License Plate Detector
emoji: 🚗
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 6.22.0
python_version: "3.12.12"
app_file: app.py
pinned: false
---

# license-plate-detector

Two-stage automatic license plate recognition (ALPR): a YOLOv8 model fine-tuned on
license plates locates the plate as a bounding box, then EasyOCR reads the cropped
plate text.

- `detect_and_read.py` — the pipeline (CLI: `python detect_and_read.py <image>`)
- `app.py` — Gradio demo, set up for a Hugging Face ZeroGPU Space (`python app.py` to run locally)
- `legacy/` — the earlier Otsu-threshold / connected-component-analysis / SVM pipeline this replaced
- `eval/` — scripts that measure real detection mAP/precision/recall, OCR/end-to-end
  accuracy, and a head-to-head comparison against the legacy pipeline

# Demo
https://huggingface.co/spaces/brycejung/license-plate-detector

