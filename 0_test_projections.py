"""Compare 2D projections of 3D stacks for YOLO training.

Methods (all computed slice by slice, std accumulated over z):
  max        : max z-projection (reference)
  std        : std z-projection of the raw stack
  std_med    : each slice divided by its median-filtered background, then std
  std_gauss  : each slice divided by its gaussian-blurred background, then std
  std_gamma  : std_gauss pipeline + gamma (x**GAMMA) on each normalized slice, then std
  std_global : each slice divided by its global median value, then std

Visibility is scored against the napari box annotations (axis-1 = y, axis-2 = x):
  CNR  = (mean inside box - mean of surrounding ring) / std of ring, per box
  AUC  = ROC AUC of pixel values inside boxes vs. outside all boxes, per image
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tifffile
from scipy import ndimage as ndi
from sklearn.metrics import roc_auc_score

IMG_DIR = Path(r"C:\Users\grosal\Downloads\test_yolo\3d tif\images")
CSV_DIR = Path(r"C:\Users\grosal\Downloads\test_yolo\3d tif\annotations")
OUT = Path(r"C:\Users\grosal\Downloads\test_yolo\projection_tests")

BG_SIZE = 151   # px, background kernel (larger than most objects: 30-280 px)
DOWN = 4        # median filter computed on a 4x downsampled slice (speed)
GAMMA = 0.5
EPS = 1e-3
METHODS = ["max", "std", "std_med", "std_gauss", "std_gamma", "std_global"]


def bg_median(s):
    small = s[::DOWN, ::DOWN]
    bg = ndi.median_filter(small, size=BG_SIZE // DOWN, mode="reflect")
    return ndi.zoom(bg, DOWN, order=1)[: s.shape[0], : s.shape[1]]


def bg_gauss(s):
    return ndi.gaussian_filter(s, sigma=BG_SIZE / 3, mode="reflect", truncate=3)


def project(stack):
    acc = {m: [0.0, 0.0] for m in METHODS if m != "max"}  # sum, sum of squares
    mx = None
    for z in range(stack.shape[0]):
        s = stack[z].astype(np.float32)
        mx = s if mx is None else np.maximum(mx, s)
        gb = s / (bg_gauss(s) + EPS)
        variants = {
            "std": s,
            "std_med": s / (bg_median(s) + EPS),
            "std_gauss": gb,
            "std_gamma": np.power(np.clip(gb, 0, None), GAMMA),
            "std_global": s / (np.median(s) + EPS),
        }
        for m, v in variants.items():
            acc[m][0] = acc[m][0] + v
            acc[m][1] = acc[m][1] + v * v
        if z % 25 == 0:
            print(f"   z {z}/{stack.shape[0]}", flush=True)
    n = stack.shape[0]
    out = {"max": mx}
    for m, (s1, s2) in acc.items():
        out[m] = np.sqrt(np.clip(s2 / n - (s1 / n) ** 2, 0, None)).astype(np.float32)
    return out


def load_boxes(csv, shape):
    df = pd.read_csv(csv)
    df = df[df["shape-type"] == "rectangle"]
    H, W = shape
    boxes = []
    for _, g in df.groupby("index"):
        y0, y1 = int(max(0, g["axis-1"].min())), int(min(H, g["axis-1"].max()))
        x0, x1 = int(max(0, g["axis-2"].min())), int(min(W, g["axis-2"].max()))
        if x1 - x0 > 2 and y1 - y0 > 2:
            boxes.append((x0, y0, x1, y1))
    return boxes


def score(img, boxes):
    H, W = img.shape
    inside = np.zeros((H, W), bool)
    for x0, y0, x1, y1 in boxes:
        inside[y0:y1, x0:x1] = True
    cnrs = []
    for x0, y0, x1, y1 in boxes:
        m = max(10, int(0.5 * max(x1 - x0, y1 - y0)))
        ring = np.zeros((H, W), bool)
        ring[max(0, y0 - m):y1 + m, max(0, x0 - m):x1 + m] = True
        ring &= ~inside
        if ring.sum() < 50:
            continue
        r = img[ring]
        cnrs.append((img[y0:y1, x0:x1].mean() - r.mean()) / (r.std() + 1e-9))
    rng = np.random.default_rng(0)
    idx_in = np.flatnonzero(inside.ravel())
    idx_out = np.flatnonzero(~inside.ravel())
    idx_in = rng.choice(idx_in, min(len(idx_in), 200_000), replace=False)
    idx_out = rng.choice(idx_out, min(len(idx_out), 200_000), replace=False)
    v = img.ravel()
    y = np.r_[np.ones(len(idx_in)), np.zeros(len(idx_out))]
    auc = roc_auc_score(y, np.r_[v[idx_in], v[idx_out]])
    return np.array(cnrs), auc


def to8(img, lo=1, hi=99.8):
    a, b = np.percentile(img, [lo, hi])
    return np.clip((img - a) / (b - a + 1e-9), 0, 1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for tif in sorted(IMG_DIR.glob("*.tif")):
        csv = CSV_DIR / f"{tif.stem} - Shapes.csv"
        if not csv.exists():
            print(f"!! no annotations for {tif.name}")
            continue
        print(tif.name, flush=True)
        cache = OUT / f"{tif.stem}_projections.npz"
        if cache.exists():
            projs = dict(np.load(cache))
        else:
            stack = tifffile.memmap(tif)
            projs = project(stack)
            np.savez_compressed(cache, **projs)
            for m, p in projs.items():
                tifffile.imwrite(OUT / f"{tif.stem}_{m}.tif", p)
        boxes = load_boxes(csv, projs["max"].shape)

        fig, axes = plt.subplots(2, 3, figsize=(18, 12))
        for ax, m in zip(axes.ravel(), METHODS):
            cnr, auc = score(projs[m], boxes)
            rows.append(dict(image=tif.stem, method=m, n_boxes=len(boxes),
                             cnr_median=np.median(cnr), cnr_mean=cnr.mean(),
                             frac_cnr_gt1=(cnr > 1).mean(), auc=auc))
            ax.imshow(to8(projs[m]), cmap="gray")
            for x0, y0, x1, y1 in boxes:
                ax.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, ec="red", lw=0.8))
            ax.set_title(f"{m}   CNR med={np.median(cnr):.2f}   AUC={auc:.3f}")
            ax.axis("off")
        fig.suptitle(tif.stem)
        fig.tight_layout()
        fig.savefig(OUT / f"{tif.stem}_compare.png", dpi=110)
        plt.close(fig)

        # crop gallery: up to 8 boxes x methods, each crop normalized on its own context
        sel = boxes[:: max(1, len(boxes) // 8)][:8]
        fig, axes = plt.subplots(len(sel), len(METHODS), figsize=(2.6 * len(METHODS), 2.6 * len(sel)), squeeze=False)
        for i, (x0, y0, x1, y1) in enumerate(sel):
            m_ = int(0.6 * max(x1 - x0, y1 - y0))
            ys, xs = slice(max(0, y0 - m_), y1 + m_), slice(max(0, x0 - m_), x1 + m_)
            for j, m in enumerate(METHODS):
                ax = axes[i, j]
                ax.imshow(to8(projs[m][ys, xs], 0.5, 99.5), cmap="gray")
                ax.add_patch(plt.Rectangle((x0 - xs.start, y0 - ys.start), x1 - x0, y1 - y0,
                                           fill=False, ec="red", lw=0.8))
                ax.set_xticks([]); ax.set_yticks([])
                if i == 0:
                    ax.set_title(m)
        fig.tight_layout()
        fig.savefig(OUT / f"{tif.stem}_crops.png", dpi=100)
        plt.close(fig)

    df = pd.DataFrame(rows)
    df.to_csv(OUT / "scores.csv", index=False)
    pd.set_option("display.width", 200)
    print(df.round(3).to_string(index=False))
    print("\nMean over images:")
    print(df.groupby("method")[["cnr_median", "frac_cnr_gt1", "auc"]].mean().round(3)
          .sort_values("cnr_median", ascending=False))


if __name__ == "__main__":
    main()
