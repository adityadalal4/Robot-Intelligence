"""A jaw scene from one real X-ray: the teeth's outlines and the X-ray's own bone, lifted to a labelled 3D grid
(`xray.jaw_from_xray`) that `scripts/xray_jaw.py` runs the robot on.

    # a panoramic X-ray from DENTEX (real, with every tooth outlined): lower left (quadrant 3), teeth 6, 7, 8
    python scripts/real_xray_jaw.py --dentex quadrant_enumeration --image train_588.png --quadrant 3 \\
        --teeth 6 7 8 --out real_588_q3.npy
    python scripts/xray_jaw.py real_588_q3.npy                 # the middle tooth (the second molar) out
    python scripts/xray_jaw.py real_588_q3.npy --tooth 2       # the impacted wisdom tooth out

    # any X-ray, with a mask per tooth (crown and roots; e.g. drawn, or from SAM), left to right
    python scripts/real_xray_jaw.py --image my_xray.png --masks t1.png t2.png t3.png --out mine.npy

DENTEX (Hamamci et al., MICCAI 2023; CC BY-NC-SA 4.0): panoramic X-rays with each tooth outlined and numbered
(FDI: quadrant 1-4, tooth 1-8). `--dentex` is its `quadrant_enumeration` folder (`xrays/` and the `.json`);
the disease set (`quadrant-enumeration-disease`) marks which teeth are impacted. Upper quadrants (1, 2) are
flipped so the crowns point up, as in the lower jaw. Writes the grid (`--out`) and `<out>.png`: the X-ray
with the outlines and the bone found in it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cone_cube_env.xray import _refine_tooth, jaw_from_xray, load_xray  # noqa: E402


def dentex_teeth(folder, image, quadrant, teeth):
    """The X-ray and the outlines of the given teeth (FDI numbers within the quadrant) from DENTEX."""
    folder = Path(folder)
    ann = json.loads(next(folder.glob("*.json")).read_text())
    img_id = next(i["id"] for i in ann["images"] if i["file_name"] == image)
    found = {a["category_id_2"] + 1: a["segmentation"][0] for a in ann["annotations"]
             if a["image_id"] == img_id and a["category_id_1"] + 1 == quadrant}
    missing = [t for t in teeth if t not in found]
    if missing:
        raise SystemExit(f"{image}: quadrant {quadrant} has no outline for teeth {missing} (has {sorted(found)})")
    return load_xray(folder / "xrays" / image), [np.array(found[t], float) for t in teeth]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True, help="the X-ray (with --dentex: its file name in xrays/)")
    ap.add_argument("--dentex", help="DENTEX quadrant_enumeration folder")
    ap.add_argument("--quadrant", type=int, default=3, help="DENTEX: FDI quadrant 1-4 (3, 4: lower jaw)")
    ap.add_argument("--teeth", type=int, nargs="+", default=[6, 7, 8], help="DENTEX: FDI tooth numbers, 1-8")
    ap.add_argument("--masks", nargs="+", help="a mask per tooth (white on black), instead of --dentex")
    ap.add_argument("--jaw-mask", help="the jaw bone's mask (default: found in the X-ray)")
    ap.add_argument("--flip", action="store_true", help="upper teeth: flip so the crowns point up")
    ap.add_argument("--crown-vox", type=float, default=16.0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.dentex:
        img, outlines = dentex_teeth(a.dentex, a.image, a.quadrant, a.teeth)
        flip = a.flip or a.quadrant in (1, 2)
    else:
        img = load_xray(a.image)
        outlines = [cv2.imread(m, 0) > 127 for m in a.masks]
        flip = a.flip
    H, W = img.shape[:2]
    masks = []
    for o in outlines:
        if o.ndim == 2 and o.shape == (H, W):
            masks.append(o)
        else:
            q = np.zeros((H, W), np.uint8)
            cv2.fillPoly(q, [o.reshape(-1, 2).round().astype(np.int32)], 1)
            masks.append(q.astype(bool))
    jaw = cv2.imread(a.jaw_mask, 0) > 127 if a.jaw_mask else None
    if flip:
        img, masks = img[::-1].copy(), [m[::-1].copy() for m in masks]
        jaw = None if jaw is None else jaw[::-1].copy()
    grid = jaw_from_xray(img, masks, jaw_mask=jaw, crown_vox=a.crown_vox)
    np.save(a.out, grid)
    preview(img, masks, grid, Path(a.out).with_suffix(".png"))
    n = grid.max() - 1
    print(f"{a.out}: {grid.shape} voxels, {n} teeth, {(grid == 1).sum()} bone voxels")


def preview(img, masks, grid, path, box=None, refine=True):
    """The X-ray with each tooth as found in it, beside the 3D grid seen from the cheek side (bone grey,
    teeth white)."""
    H, W = img.shape[:2]
    ys, xs = np.nonzero(np.any(masks, axis=0))
    pad = int(0.25 * (ys.max() - ys.min()))
    y0, y1, x0, x1 = max(0, ys.min() - pad), min(H, ys.max() + pad), max(0, xs.min() - pad), min(W, xs.max() + pad)
    view = cv2.cvtColor(img[y0:y1, x0:x1].astype(np.uint8), cv2.COLOR_GRAY2BGR)
    for k, m in enumerate(masks):                          # the tooth as refined in the X-ray
        m = _refine_tooth(img, m) if refine else m
        cs, _ = cv2.findContours(m[y0:y1, x0:x1].astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(view, cs, -1, [(80, 200, 80), (60, 60, 230), (230, 160, 40), (200, 80, 200)][k % 4], 2)
    side = np.zeros(grid.shape[::2][::-1], np.uint8)       # (z, x), z up
    side[(grid == 1).any(1).T[::-1]] = 110
    for k in range(2, grid.max() + 1):
        side[(grid == k).any(1).T[::-1]] = 235
    side = cv2.resize(side, (int(side.shape[1] * view.shape[0] / side.shape[0]), view.shape[0]),
                      interpolation=cv2.INTER_NEAREST)
    if box is not None:
        cv2.rectangle(view, (int(box[0]) - x0, int(box[1]) - y0), (int(box[2]) - x0, int(box[3]) - y0), (0, 220, 255), 2)
    cv2.imwrite(str(path), np.hstack([view, cv2.cvtColor(side, cv2.COLOR_GRAY2BGR)]))


if __name__ == "__main__":
    main()
