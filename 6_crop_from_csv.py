"""Step 6: crop every 3D stack along the boxes of its napari Shapes CSV.

For each "<name> - Shapes.csv" in CSV_DIR (from 5_predict.py, or edited/re-saved in napari),
the stack TIF_DIR/<name>.tif is cropped in x/y around every box, keeping all z-slices and
channels. The last two axis-* columns are used as y, x, so CSVs saved from napari on the
3D stack (axis-0 = z) work too. Rotated rectangles / polygons use their bounding box.

Output: OUT_DIR/<name>/<name>_box000.tif ... (ImageJ tifs, pixel size and z-spacing kept)
        (+ OUT_DIR/<name>/<name>_box000.png, the same crop of the 2D projection, if SAVE_2D)
        OUT_DIR/crops.csv : name, box_id, x0, y0, x1, y1 actually used (margin included)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from PIL import Image

# ======================= SETTINGS (edit here) =======================
CSV_DIR = Path(r"O:\Alice_Gros\projects\Cperk\test_yolo\validation\predictions")
TIF_DIR = Path(r"O:\Alice_Gros\projects\Cperk\test_yolo\validation\tifs")
OUT_DIR = Path(r"O:\Alice_Gros\projects\Cperk\test_yolo\validation\crops")
MARGIN = 10          # px added on each side of the box (clipped to the image)

SAVE_2D = True       # also crop the 2D projection
PNG_DIR = Path(r"O:\Alice_Gros\projects\Cperk\test_yolo\validation\to_predict")
IMG_SUFFIX = "_stdmed"
# ====================================================================


def read_boxes(csv):
    """Return [(x0, y0, x1, y1), ...] from a napari Shapes CSV (bounding box of each shape)."""
    df = pd.read_csv(csv)
    axes = sorted([c for c in df.columns if c.startswith("axis-")], key=lambda c: int(c.split("-")[1]))
    ycol, xcol = axes[-2], axes[-1]
    boxes = []
    for _, g in df.groupby("index", sort=True):
        boxes.append((g[xcol].min(), g[ycol].min(), g[xcol].max(), g[ycol].max()))
    return boxes


def imagej_meta(tf):
    """Pixel size, z-spacing and unit of the source stack (so crops keep the scale)."""
    ij = tf.imagej_metadata or {}
    meta = {k: ij[k] for k in ("spacing", "unit", "finterval") if k in ij}
    page = tf.pages[0]
    res = None
    if "XResolution" in page.tags and "YResolution" in page.tags:
        xr, yr = page.tags["XResolution"].value, page.tags["YResolution"].value
        res = (xr[0] / xr[1], yr[0] / yr[1])
    return meta, res


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log = []
    for csv in sorted(CSV_DIR.glob("* - Shapes.csv")):
        name = csv.name.split(" - Shapes")[0]
        tif = TIF_DIR / f"{name}.tif"
        if not tif.exists():
            print(f"!! no stack {tif.name} for {csv.name}, skipped")
            continue
        boxes = read_boxes(csv)
        if not boxes:
            print(f"{name}: no boxes")
            continue

        with tifffile.TiffFile(tif) as tf:
            axes = tf.series[0].axes
            meta, res = imagej_meta(tf)
        try:
            stack = tifffile.memmap(tif)        # reads only the cropped region from disk
        except ValueError:
            stack = tifffile.imread(tif)        # compressed tif: load fully
        yax, xax = axes.index("Y"), axes.index("X")
        H, W = stack.shape[yax], stack.shape[xax]
        img2d = None
        png = PNG_DIR / f"{name}{IMG_SUFFIX}.png"
        if SAVE_2D and png.exists():
            img2d = np.array(Image.open(png))

        out = OUT_DIR / name
        out.mkdir(exist_ok=True)
        for i, (x0, y0, x1, y1) in enumerate(boxes):
            x0 = int(max(0, np.floor(x0) - MARGIN)); y0 = int(max(0, np.floor(y0) - MARGIN))
            x1 = int(min(W, np.ceil(x1) + MARGIN));  y1 = int(min(H, np.ceil(y1) + MARGIN))
            if x1 - x0 < 2 or y1 - y0 < 2:
                continue
            sl = [slice(None)] * stack.ndim
            sl[yax], sl[xax] = slice(y0, y1), slice(x0, x1)
            crop = np.ascontiguousarray(stack[tuple(sl)])
            tifffile.imwrite(out / f"{name}_box{i:03d}.tif", crop, imagej=True, resolution=res,
                             metadata={**meta, "axes": axes})
            if img2d is not None:
                Image.fromarray(img2d[y0:y1, x0:x1]).save(out / f"{name}_box{i:03d}.png")
            log.append(dict(name=name, box_id=i, x0=x0, y0=y0, x1=x1, y1=y1))
        print(f"{name}: {len(boxes)} crops -> {out}")
        del stack

    pd.DataFrame(log).to_csv(OUT_DIR / "crops.csv", index=False)
    print(f"Saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
