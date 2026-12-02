"""Step 5: run the trained YOLO on 2D projections and export the boxes.

Outputs in OUT_DIR:
  <name> - Shapes.csv      napari Shapes file (drag & drop into napari, on the 2D png or the 3D tif:
                           the 2D boxes are shown on every z-slice). axis-0 = y, axis-1 = x (pixels).
  detections.csv           all boxes of all images: image, box_id, confidence, x0, y0, x1, y1
  <name>_stdmed.jpg        visualization with boxes (YOLO's own drawing)

<name> is the image name without the "_stdmed" suffix, i.e. the name of the 3D stack,
so 6_crop_from_csv.py can find the matching stack.
"""
from pathlib import Path

import pandas as pd
from ultralytics import YOLO
from tqdm import tqdm
# ======================= SETTINGS (edit here) =======================
WEIGHTS = Path(r"C:\Users\grosal\Downloads\test_yolo\output\train-4\weights\best.pt")
SOURCE = Path(r"O:\Alice_Gros\projects\Cperk\test_yolo\validation\to_predict")  # file or folder of png
OUT_DIR = Path(r"O:\Alice_Gros\projects\Cperk\test_yolo\validation\predictions")
CONF = 0.25          # minimum confidence
IMG_SUFFIX = "_stdmed"
# ====================================================================


def napari_rows(boxes):
    """Rectangles as napari Shapes CSV rows (4 vertices each, axis-0 = y, axis-1 = x)."""
    rows = []
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        for v, (y, x) in enumerate([(y0, x0), (y0, x1), (y1, x1), (y1, x0)]):
            rows.append({"index": i, "shape-type": "rectangle", "vertex-index": v,
                         "axis-0": round(float(y), 2), "axis-1": round(float(x), 2)})
    return rows


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(str(WEIGHTS))
    # stream=True: one image at a time (low memory); save=True writes the jpg visualizations
    results = model.predict(source=str(SOURCE), conf=CONF, save=True, stream=True,
                            project=str(OUT_DIR.parent), name=OUT_DIR.name, exist_ok=True)

    all_rows = []
    for r in results:
        stem = Path(r.path).stem
        name = stem[: -len(IMG_SUFFIX)] if stem.endswith(IMG_SUFFIX) else stem
        xyxy = r.boxes.xyxy.cpu().numpy()
        conf = r.boxes.conf.cpu().numpy()
        order = conf.argsort()[::-1]  # box_id 0 = most confident
        xyxy, conf = xyxy[order], conf[order]

        cols = ["index", "shape-type", "vertex-index", "axis-0", "axis-1"]
        pd.DataFrame(napari_rows(xyxy), columns=cols).to_csv(OUT_DIR / f"{name} - Shapes.csv", index=False)
        for i, ((x0, y0, x1, y1), c) in tqdm(enumerate(zip(xyxy, conf)), total=len(xyxy)):
            all_rows.append(dict(image=name, box_id=i, confidence=round(float(c), 4),
                                 x0=round(float(x0), 1), y0=round(float(y0), 1),
                                 x1=round(float(x1), 1), y1=round(float(y1), 1)))
        print(f"{name}: {len(xyxy)} boxes")

    pd.DataFrame(all_rows, columns=["image", "box_id", "confidence", "x0", "y0", "x1", "y1"]).to_csv(
        OUT_DIR / "detections.csv", index=False)
    print(f"Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
