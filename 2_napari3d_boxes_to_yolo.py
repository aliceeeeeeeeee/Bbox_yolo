"""Convert napari 3D rectangle annotations (Shapes CSV) to 2D YOLO labels.

- Max-projects boxes along z: y, x = the last two axis-* columns, so it accepts 3D CSVs
  (axis-0 = z, axis-1 = y, axis-2 = x, boxes drawn on the stack) and 2D CSVs
  (axis-0 = y, axis-1 = x, e.g. from 5_predict.py or drawn on the projection).
- Clips boxes to the image field of view; drops boxes with nothing left inside.
- Writes `class xc yc w h` (normalized) into 2d/annotations/<image>.txt,
  matching each CSV to its 2D projection 2d/images/<name>_stdmed.png (made by step 1).
- Step 3 (3__prepare_yolo_dataset.py) then splits images + labels into the YOLO dataset.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(r"C:\Users\grosal\Downloads\test_yolo")
CSV_DIR = ROOT / "3d tif" / "annotations"
IMG_DIR = ROOT / "2d" / "images"
LABEL_DIR = ROOT / "2d" / "annotations"
IMG_SUFFIX = "_stdmed"  # 2D images are <name>{IMG_SUFFIX}.png
CLASS_ID = 0
MIN_SIZE_PX = 2  # drop boxes thinner than this after clipping
DUP_IOU = 0.5    # boxes overlapping more than this are treated as one object seen on several z-slices


def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0


def main():
    LABEL_DIR.mkdir(parents=True, exist_ok=True)
    for csv in sorted(CSV_DIR.glob("*.csv")):
        stem = csv.name.split(" - Shapes")[0] + IMG_SUFFIX
        img_path = IMG_DIR / f"{stem}.png"
        if not img_path.exists():
            print(f"!! no image {img_path.name} for {csv.name}, skipped")
            continue
        W, H = Image.open(img_path).size

        df = pd.read_csv(csv)
        df = df[df["shape-type"] == "rectangle"]
        # y, x = last two axis columns: works for 3D (z, y, x) and 2D (y, x) napari CSVs
        axes = sorted([c for c in df.columns if c.startswith("axis-")], key=lambda c: int(c.split("-")[1]))
        ycol, xcol = axes[-2], axes[-1]
        boxes, dropped, clipped = [], 0, 0
        for _, g in df.groupby("index"):
            y0, y1 = g[ycol].min(), g[ycol].max()
            x0, x1 = g[xcol].min(), g[xcol].max()
            cx0, cy0 = np.clip(x0, 0, W), np.clip(y0, 0, H)
            cx1, cy1 = np.clip(x1, 0, W), np.clip(y1, 0, H)
            if cx1 - cx0 < MIN_SIZE_PX or cy1 - cy0 < MIN_SIZE_PX:
                dropped += 1
                continue
            clipped += (cx0, cy0, cx1, cy1) != (x0, y0, x1, y1)
            boxes.append((cx0, cy0, cx1, cy1))

        # Same object boxed on several z-slices -> keep only the largest box
        boxes.sort(key=lambda b: (b[2] - b[0]) * (b[3] - b[1]), reverse=True)
        kept = []
        for b in boxes:
            if all(iou(b, k) <= DUP_IOU for k in kept):
                kept.append(b)
        n_dup = len(boxes) - len(kept)
        boxes = kept

        lines = [
            f"{CLASS_ID} {(a + c) / 2 / W:.6f} {(b + d) / 2 / H:.6f} {(c - a) / W:.6f} {(d - b) / H:.6f}"
            for a, b, c, d in boxes
        ]
        out = LABEL_DIR / f"{stem}.txt"
        out.write_text("\n".join(lines) + "\n")

        print(f"{stem}: {len(boxes)} boxes "
              f"({clipped} clipped, {dropped} outside FOV, {n_dup} z-duplicates removed)")


if __name__ == "__main__":
    main()
