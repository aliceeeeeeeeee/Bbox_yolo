"""Step 3: build the YOLO dataset folder (EPFL yolo-workshop layout).

Inputs:
  2d/images/<name>_stdmed.png       (step 1, 1_std_med_projection.py)
  2d/annotations/<name>_stdmed.txt  (step 2, 2_napari3d_boxes_to_yolo.py)
Layout produced:
    dataset/
        images/train/*.png   images/val/*.png
        labels/train/*.txt   labels/val/*.txt
        dataset.yaml

Only images that have a label file are used. The dataset images/ and labels/ folders
are emptied first so old files don't mix in.
"""
from pathlib import Path
import random
import shutil

ROOT = Path(r"C:\Users\grosal\Downloads\test_yolo")
IMG_DIR = ROOT / "2d" / "images"
LABEL_DIR = ROOT / "2d" / "annotations"
SUFFIX = "_stdmed"   # images are IMG_DIR/<name>{SUFFIX}.png
DST = ROOT / "dataset"
VAL_FRACTION = 0.25
CLASS_NAMES = {0: "object"}  # same order as the class ids in the labels
SEED = 0


def main():
    pairs = []
    for img in sorted(IMG_DIR.glob(f"*{SUFFIX}.png")):
        lbl = LABEL_DIR / f"{img.stem}.txt"
        if lbl.exists():
            pairs.append((img, lbl))
        else:
            print(f"!! no label for {img.name}, skipped (run 2_napari3d_boxes_to_yolo.py)")
    if not pairs:
        raise SystemExit(f"No image/label pairs found in {IMG_DIR} and {LABEL_DIR}")

    # empty images/ and labels/ (files only: folders may be locked by Explorer / YOLO)
    for sub in ("images", "labels"):
        for p in (DST / sub).rglob("*"):
            if p.is_file():
                p.unlink()

    random.Random(SEED).shuffle(pairs)
    n_val = max(1, round(len(pairs) * VAL_FRACTION))
    splits = {"val": pairs[:n_val], "train": pairs[n_val:]}

    for split, split_pairs in splits.items():
        (DST / "images" / split).mkdir(parents=True, exist_ok=True)
        (DST / "labels" / split).mkdir(parents=True, exist_ok=True)
        for img, lbl in split_pairs:
            shutil.copy2(img, DST / "images" / split / img.name)
            shutil.copy2(lbl, DST / "labels" / split / lbl.name)
            n_boxes = sum(1 for line in lbl.read_text().splitlines() if line.strip())
            print(f"{split:5s} {img.stem}: {n_boxes} boxes")

    names = "\n".join(f"    {k}: {v}" for k, v in CLASS_NAMES.items())
    (DST / "dataset.yaml").write_text(
        f"# Object class names\nnames:\n{names}\n\n"
        f"# Dataset directory\npath: {DST.as_posix()}\ntrain: images/train\nval: images/val\n",
        encoding="utf-8",
    )
    print(f"Wrote {DST / 'dataset.yaml'}")


if __name__ == "__main__":
    main()
