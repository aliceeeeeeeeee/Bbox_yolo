"""Background-normalized std z-projection ("std_med") of 3D stacks, for YOLO.

For each z-slice: divide by its median-filtered background (large kernel, computed
on a downsampled slice for speed), then take the std over z of the normalized slices.
This flattens uneven illumination / background patches and makes cells stand out.

Output per stack (in OUT_DIR):
  <stem>_stdmed.png  : uint8, percentile-stretched, ready for YOLO
  <stem>_stdmed.tif  : float32 raw projection (if SAVE_TIF)

Usage: edit the settings below, then run the file (Run button / F5 in VS Code).
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tqdm import tqdm
import numpy as np
import tifffile
from PIL import Image
from scipy import ndimage as ndi

# ======================= SETTINGS (edit here) =======================
INPUT = Path(r"O:\Alice_Gros\projects\Cperk\test_yolo\validation\tifs")  # a .tif stack or a folder of them
OUT_DIR = Path(r"O:\Alice_Gros\projects\Cperk\test_yolo\validation\to_predict")

BG_SIZE = 151     # background median kernel in px (must be > object size)
DOWN = 4          # downsampling factor for the median filter (speed)
CHANNEL = 0    # channel index for 4D stacks (Z,C,Y,X); None for 3D stacks
SAVE_TIF = False   # also save the float32 projection
WORKERS = 8       # parallel threads
# ====================================================================

EPS = 1e-3


def background_median(s, bg_size, down):
    small = s[::down, ::down]
    bg = ndi.median_filter(small, size=max(3, bg_size // down), mode="reflect")
    zoom = (s.shape[0] / bg.shape[0], s.shape[1] / bg.shape[1])
    return ndi.zoom(bg, zoom, order=1)[: s.shape[0], : s.shape[1]]


def load_zyx(path, channel=None):
    """Return a (Z, Y, X) array-like (memory-mapped when possible)."""
    with tifffile.TiffFile(path) as tf:
        axes = tf.series[0].axes
    try:
        arr = tifffile.memmap(path)
    except ValueError:  # compressed / non-contiguous
        arr = tifffile.imread(path)
    axes = axes.replace("I", "Z").replace("Q", "Z")
    if arr.ndim == 3:
        return arr
    if arr.ndim == 4 and "C" in axes and "Z" in axes:
        if channel is None:
            raise ValueError(f"{path.name}: 4D stack with axes {axes}, set CHANNEL")
        arr = np.take(arr, channel, axis=axes.index("C"))
        return arr
    raise ValueError(f"{path.name}: unsupported shape {arr.shape} (axes {axes})")


def std_med_projection(stack, bg_size=151, down=4, workers=8):
    """stack: (Z, Y, X) array. Returns float32 (Y, X) std projection of slice/background."""
    def norm(z):
        s = np.asarray(stack[z], dtype=np.float32)
        return s / (background_median(s, bg_size, down) + EPS)

    n = stack.shape[0]
    s1 = np.zeros(stack.shape[1:], np.float64)
    s2 = np.zeros(stack.shape[1:], np.float64)
    with ThreadPoolExecutor(workers) as ex:
        for v in ex.map(norm, range(n)):
            s1 += v
            s2 += v.astype(np.float64) ** 2
    var = np.clip(s2 / n - (s1 / n) ** 2, 0, None)
    return np.sqrt(var).astype(np.float32)


def to_uint8(img, lo=0.5, hi=99.8):
    a, b = np.percentile(img, [lo, hi])
    return (np.clip((img - a) / (b - a + 1e-9), 0, 1) * 255).astype(np.uint8)


def main():
    files = sorted(INPUT.glob("*.tif*")) if INPUT.is_dir() else [INPUT]
    if not files:
        print(f"No .tif files found in {INPUT}")
        return
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for f in tqdm(files, desc="Processing files"):
        print(f"{f.name} ...", end=" ", flush=True)
        stack = load_zyx(f, CHANNEL)
        proj = std_med_projection(stack, BG_SIZE, DOWN, WORKERS)
        stem = f.name.split(".tif")[0]
        Image.fromarray(to_uint8(proj)).save(OUT_DIR / f"{stem}_stdmed.png")
        if SAVE_TIF:
            tifffile.imwrite(OUT_DIR / f"{stem}_stdmed.tif", proj)
        print(f"done {stack.shape} -> {proj.shape}", flush=True)


if __name__ == "__main__":
    main()
