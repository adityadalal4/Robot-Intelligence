"""End to end: an X-ray -> the important part -> a 3D model -> the robot plugs / unplugs the tooth.

    python scripts/xray_to_robot.py my_xray.png                                     # draw a box round each tooth
    python scripts/xray_to_robot.py my_xray.png --tooth-boxes 1820 810 1990 1100  1960 806 2120 1090  2110 830 2280 1050
    python scripts/xray_to_robot.py my_xray.png --box 1814 804 2280 1101 --teeth 3  # one box round them all
    python scripts/xray_to_robot.py my_xray.png --tooth-boxes ... --tooth 2 --task both   # the third tooth; out, in

1. **The important part.** The tooth to take out and its neighbours (two to four teeth), crowns and roots:
   best a box round each tooth (`--tooth-boxes`, x0 y0 x1 y1 each, left to right); or one box round them all
   (`--box`, with `--teeth N` if you know how many), optionally with a click on each crown (`--points`).
   With none of these a window opens to draw a box round each tooth.
2. **The teeth and the bone, found in the X-ray** (`xray.find_teeth`): a tooth is what is brighter than the
   bone round it; neighbours meet along the darker line between them. The bone is the X-ray's own jaw below
   the crest.
3. **The 3D model** (`xray.jaw_from_xray`): each row of each tooth, each root on its own, taken as round
   across (one X-ray has no depth). Saved as `<out>/jaw.npy`, with `<out>/found.png` (what was found, and
   the model from the cheek side).
4. **The robot** (`scripts/xray_jaw.py`): the tooth (`--tooth`, left to right; default the middle one)
   between its neighbours, the bone a solid rounded ridge with the gum on it, the drilling going by the X-ray
   view. It unplugs it, plugs it, or both: `<out>/aloha_<task>_jaw.gif` and `<out>/jaw_scene.png`.

Upper teeth (crowns pointing down in the X-ray): `--upper`. Any image: PNG, JPG, TIFF, DICOM.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from cone_cube_env.xray import find_teeth, jaw_from_xray, load_xray  # noqa: E402


def pick_boxes(img):
    import cv2
    s = min(1.0, 1400 / img.shape[1])
    print("Draw a box round each tooth, crown and roots: the one to take out and its neighbours, left to right.\n"
          "Enter after each box; Esc when done.")
    rois = cv2.selectROIs("the important part", cv2.resize(img, None, fx=s, fy=s), showCrosshair=False)
    cv2.destroyAllWindows()
    if len(rois) < 2:
        raise SystemExit("draw at least two teeth: the one to take out and a neighbour")
    return [[x / s, y / s, (x + w) / s, (y + h) / s] for x, y, w, h in rois]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("xray")
    ap.add_argument("--tooth-boxes", type=float, nargs="+", help="a box round each tooth: x0 y0 x1 y1 ..., pixels")
    ap.add_argument("--box", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), help="one box round the teeth")
    ap.add_argument("--points", type=float, nargs="+", help="with --box: a click on each crown, x y x y ...")
    ap.add_argument("--teeth", type=int, help="how many teeth are in the box (default: found)")
    ap.add_argument("--tooth", type=int, help="the tooth to take out, left to right from 0 (default: the middle one)")
    ap.add_argument("--task", choices=["unplug", "plug", "both"], default="unplug")
    ap.add_argument("--upper", action="store_true", help="upper teeth: crowns point down in the X-ray")
    ap.add_argument("--no-gum", action="store_true")
    ap.add_argument("--out", default="xray_robot")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    img = load_xray(a.xray)
    boxes = None
    if a.tooth_boxes:
        if len(a.tooth_boxes) % 4:
            raise SystemExit("--tooth-boxes takes four numbers per tooth")
        boxes = np.reshape(a.tooth_boxes, (-1, 4)).tolist()
    elif not a.box:
        boxes = pick_boxes(img)
    points = np.reshape(a.points, (-1, 2)).tolist() if a.points else None
    masks = find_teeth(img, a.box, n=a.teeth, points=points, upper=a.upper, boxes=boxes)
    box = a.box or [min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes)]
    if len(masks) < 2:
        raise SystemExit(f"found {len(masks)} tooth in the box: draw it round the tooth and at least one neighbour")
    if a.upper:                                           # crowns up, as the scene has them
        img, masks = img[::-1].copy(), [m[::-1].copy() for m in masks]
        box = [box[0], img.shape[0] - box[3], box[2], img.shape[0] - box[1]]
    grid = jaw_from_xray(img, masks, refine=False)          # found in the X-ray already
    np.save(out / "jaw.npy", grid)
    from real_xray_jaw import preview
    preview(img, masks, grid, out / "found.png", box=box, refine=False)
    print(f"found {len(masks)} teeth; 3D model {grid.shape} voxels -> {out / 'jaw.npy'}, {out / 'found.png'}")

    from cone_cube_env.xray_scene import jaw_scene
    from xray_jaw import run
    scene = jaw_scene(out / "jaw.npy", tooth=a.tooth)
    os.chdir(out)                                          # the GIFs and the scene picture go in --out
    wins = 0
    for task in (["unplug", "plug"] if a.task == "both" else [a.task]):
        wins += run(scene, task, 1, gum=not a.no_gum)
    sys.exit(0 if wins else 1)


if __name__ == "__main__":
    main()
