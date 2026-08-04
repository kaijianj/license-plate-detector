"""One-off converter: Roboflow COCO-format test split -> YOLO format for ultralytics model.val()."""
import json
from pathlib import Path

BASE = Path(__file__).parent / "detection_data" / "test"
COCO_JSON = BASE / "_annotations.coco.json"
IMAGES_DIR = Path(__file__).parent / "detection_data" / "yolo_test" / "images"
LABELS_DIR = Path(__file__).parent / "detection_data" / "yolo_test" / "labels"

IMAGES_DIR.mkdir(parents=True, exist_ok=True)
LABELS_DIR.mkdir(parents=True, exist_ok=True)

coco = json.loads(COCO_JSON.read_text())
images_by_id = {img["id"]: img for img in coco["images"]}

anns_by_image = {}
for ann in coco["annotations"]:
    anns_by_image.setdefault(ann["image_id"], []).append(ann)

for img_id, img in images_by_id.items():
    w, h = img["width"], img["height"]
    src = BASE / img["file_name"]
    dst_img = IMAGES_DIR / img["file_name"]
    dst_img.symlink_to(src.resolve())

    lines = []
    for ann in anns_by_image.get(img_id, []):
        x, y, bw, bh = ann["bbox"]
        xc = (x + bw / 2) / w
        yc = (y + bh / 2) / h
        nw = bw / w
        nh = bh / h
        lines.append(f"0 {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")

    label_path = LABELS_DIR / (Path(img["file_name"]).stem + ".txt")
    label_path.write_text("\n".join(lines))

print(f"Converted {len(images_by_id)} images, {len(coco['annotations'])} boxes -> {IMAGES_DIR} / {LABELS_DIR}")
