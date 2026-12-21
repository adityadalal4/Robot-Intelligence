"""Your own tooth in the plug / unplug task: from a dental X-ray to the cone-cube model the ALOHA robot works on.

    from cone_cube_env.xray import tooth_from_xray, xray_env
    model = tooth_from_xray("my_xray.png", box=(120, 40, 360, 470))   # box round the tooth, in pixels
    env = xray_env(model, task="unplug")                              # AlohaPlugEnv with your tooth's shape

Steps:

1. Segment the tooth (crown and roots) in the X-ray. With a Segment Anything (SAM) checkpoint
   (`sam_checkpoint=`, needs the `segment_anything` package and torch), the box and points prompt SAM.
   Without one, OpenCV GrabCut does the same job from the same prompts.
2. Measure it: the tooth's long axis and tilt, crown width and height, the neck (where the crown meets the
   roots), the number of roots, and each root's length, width at its base and tip, and bend.
3. Map it onto the task's model: the crown becomes the cube, the roots become its cones, scaled so the crown
   is the 4 cm cube the robot's gripper is built for, keeping the X-ray's proportions. A `Geometry` comes out,
   which `AlohaPlugEnv(geometry=...)` takes as it is; nothing else in the environment changes. Values the robot
   task cannot hold (roots longer than 4.5 cm at robot scale) are clamped, and listed in `measurements["clamped"]`.

3D instead of 2D: the mask from step 1 is what xray-sam3d (github.com/adityadalal4/xray-sam3d) needs, with the
X-ray, to predict the tooth in 3D (SAM 3D Objects fine-tuned on X-rays; needs its GPU setup). Its output, the
`.occ.npy` occupancy or the mesh, goes into `tooth_from_3d`, which splits the teeth in it, takes one, and
measures it in 3D (roots counted and measured round), then step 3 as above:

    from cone_cube_env.xray import tooth_from_3d
    model = tooth_from_3d("tooth.occ.npy", tooth=1)       # the middle of three teeth, left to right

A whole jaw from one real X-ray: `jaw_from_xray(image, teeth_masks)` lifts a few teeth (outlines refined in the
X-ray) and the X-ray's own bone to a labelled 3D grid for `xray_scene.jaw_scene` (`scripts/real_xray_jaw.py`).

From one X-ray alone (2D) depth is assumed: roots are taken as round in cross-section. Either way the model
keeps the task's four cones, all bent the same way, and the roots' mean length, widths and bend.
"""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import numpy as np

from .geometry import Geometry, cone_segments

# Limits that keep the model inside what the robot scene can hold (robot scale, metres)
CONE_LENGTH = (0.015, 0.045)  # longer roots than this, the scripted expert no longer unplugs safely in time
BASE_RADIUS = (0.003, 0.009)
MAX_BEND = np.deg2rad(75)


# ---------------------------------------------------------------- loading and segmenting
def load_xray(path) -> np.ndarray:
    """The X-ray as an 8-bit grey image. PNG, JPG, TIFF or BMP; DICOM (.dcm) needs `pydicom`."""
    import cv2
    path = Path(path)
    if path.suffix.lower() in (".dcm", ".dicom"):
        import pydicom
        a = pydicom.dcmread(str(path)).pixel_array.astype(np.float64)
        a = (a - a.min()) / max(np.ptp(a), 1e-9) * 255
        return a.astype(np.uint8)
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def segment_tooth(img: np.ndarray, box=None, points=None, method: str = "auto", sam_checkpoint=None,
                  sam_model: str = "vit_b", invert: bool = False) -> np.ndarray:
    """Binary mask (bool) of one tooth.

    box:    (x0, y0, x1, y1) round the tooth, pixels. Strongly recommended.
    points: [(x, y), ...] on the tooth (positive prompts), e.g. one on the crown and one on each root.
    method: "sam", "grabcut", or "auto" (SAM when a checkpoint is given, else GrabCut).
    invert: set for images where the tooth is darker than its surroundings.
    """
    if invert:
        img = 255 - img
    if method == "sam" or (method == "auto" and sam_checkpoint):
        if not sam_checkpoint:
            raise ValueError("method='sam' needs sam_checkpoint (a Segment Anything .pth file)")
        mask = _segment_sam(img, box, points, sam_checkpoint, sam_model)
    else:
        mask = _segment_grabcut(img, box, points)
    return _clean(mask)


def _segment_sam(img, box, points, checkpoint, model):
    from segment_anything import SamPredictor, sam_model_registry
    sam = sam_model_registry[model](checkpoint=str(checkpoint))
    pred = SamPredictor(sam)
    pred.set_image(np.repeat(img[..., None], 3, axis=2))
    pc = np.array(points, float) if points else None
    masks, scores, _ = pred.predict(point_coords=pc, point_labels=None if pc is None else np.ones(len(pc)),
                                    box=None if box is None else np.array(box, float), multimask_output=True)
    return masks[int(np.argmax(scores))]


def _segment_grabcut(img, box, points):
    import cv2
    h, w = img.shape
    eq = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(img)
    x0, y0, x1, y1 = (int(round(v)) for v in (box if box is not None else (w * 0.05, h * 0.05, w * 0.95, h * 0.95)))
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    gc = np.full((h, w), cv2.GC_BGD, np.uint8)
    inside = eq[y0:y1, x0:x1]
    t, _ = cv2.threshold(inside, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)     # tooth is the bright part
    gc[y0:y1, x0:x1] = np.where(inside > t, cv2.GC_PR_FGD, cv2.GC_PR_BGD)
    for x, y in points or []:
        cv2.circle(gc, (int(x), int(y)), max(3, min(h, w) // 80), int(cv2.GC_FGD), -1)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.grabCut(np.repeat(eq[..., None], 3, axis=2), gc, None, bgd, fgd, 6, cv2.GC_INIT_WITH_MASK)
    return (gc == cv2.GC_FGD) | (gc == cv2.GC_PR_FGD)


def _clean(mask):
    """Largest connected piece, holes filled, edges smoothed."""
    import cv2
    m = mask.astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    m = cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    if n <= 1:
        raise ValueError("no tooth found: give a box round the tooth, or points on it")
    m = (lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    filled = np.zeros_like(m)
    cv2.drawContours(filled, cs, -1, 1, -1)
    # keep real gaps between roots (the furcation): only fill holes that the open mask had closed in
    return (filled & ~(_furcation(m, filled))).astype(bool)


def _furcation(m, filled):
    """Background inside the filled outline that is large (a gap between roots), not a speck."""
    import cv2
    holes = (filled & (1 - m)).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(holes)
    keep = np.zeros_like(m)
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] > 0.01 * m.sum():
            keep[lab == i] = 1
    return keep


# ---------------------------------------------------------------- measuring
def _straighten(mask):
    """Rotate the mask so the tooth's long axis is vertical, crown up. Returns the straight mask, the tilt of
    the axis from the image vertical (degrees) and whether the crown pointed down in the image."""
    import cv2
    ys, xs = np.nonzero(mask)
    c = np.array([xs.mean(), ys.mean()])
    ev, evec = np.linalg.eigh(np.cov(np.c_[xs - c[0], ys - c[1]].T))
    v = evec[:, np.argmax(ev)]
    if v[1] < 0:
        v = -v
    tilt = float(np.degrees(np.arctan2(v[0], v[1])))
    d = int(np.ceil(np.hypot(*mask.shape))) + 4
    canvas = np.zeros((d, d), np.uint8)
    oy, ox = (d - mask.shape[0]) // 2, (d - mask.shape[1]) // 2
    canvas[oy:oy + mask.shape[0], ox:ox + mask.shape[1]] = mask
    best = None
    for sgn in (1, -1):                              # pick the rotation direction that makes the axis vertical
        M = cv2.getRotationMatrix2D((c[0] + ox, c[1] + oy), sgn * tilt, 1.0)
        r = cv2.warpAffine(canvas, M, (d, d), flags=cv2.INTER_NEAREST)
        yy, xx = np.nonzero(r)
        e2, v2 = np.linalg.eigh(np.cov(np.c_[xx, yy].T))
        err = abs(v2[0, np.argmax(e2)])
        if best is None or err < best[0]:
            best = (err, r)
    r = best[1]
    yy, xx = np.nonzero(r)
    r = r[yy.min():yy.max() + 1, xx.min():xx.max() + 1].astype(bool)
    fill = r.sum(1).astype(float)
    q = max(len(r) // 4, 1)
    flipped = fill[-q:].sum() > fill[:q].sum()       # the crown is the solid end, the roots end in gaps and tips
    if flipped:
        r = r[::-1]
    # Refine: the long axis runs from the middle of the crown to the middle of the root apices (curved roots
    # pull the PCA axis toward their bend).
    for _ in range(2):
        H = len(r)
        yy, xx = np.nonzero(r)
        top = xx[yy < 0.25 * H].mean(), yy[yy < 0.25 * H].mean()
        low = yy > 0.9 * H
        bot = xx[low].mean(), yy[low].mean()
        corr = np.degrees(np.arctan2(bot[0] - top[0], bot[1] - top[1]))
        if abs(corr) < 0.5:
            break
        best = None
        for sgn in (1, -1):
            c = _rot(r, sgn * corr)
            yy, xx = np.nonzero(c)
            H2 = len(c)
            err = abs(xx[yy > 0.9 * H2].mean() - xx[yy < 0.25 * H2].mean())
            if best is None or err < best[0]:
                best = (err, c, sgn)
        r = best[1]
        tilt += corr * (-1 if flipped else 1)
    return r, tilt, bool(flipped)


def _rot(m, deg):
    """Rotate a mask about its centre on a canvas big enough to hold it, and crop it to the tooth."""
    import cv2
    d = int(np.ceil(np.hypot(*m.shape))) + 4
    canvas = np.zeros((d, d), np.uint8)
    oy, ox = (d - m.shape[0]) // 2, (d - m.shape[1]) // 2
    canvas[oy:oy + m.shape[0], ox:ox + m.shape[1]] = m
    r = cv2.warpAffine(canvas, cv2.getRotationMatrix2D((d / 2, d / 2), deg, 1.0), (d, d), flags=cv2.INTER_NEAREST)
    yy, xx = np.nonzero(r)
    return r[yy.min():yy.max() + 1, xx.min():xx.max() + 1].astype(bool)


def _runs(row, min_len=2):
    """(start, end) of each run of True in a row."""
    x = np.flatnonzero(np.diff(np.r_[0, row.astype(np.int8), 0]))
    return [(a, b) for a, b in zip(x[::2], x[1::2]) if b - a >= min_len]


def measure_tooth(mask: np.ndarray, px_mm: float | None = None) -> dict:
    """Crown and root measurements from a tooth mask, in pixels (and mm when `px_mm`, pixels per mm, is given)."""
    s, tilt, flipped = _straighten(mask)
    H = len(s)
    span = np.array([np.ptp(np.nonzero(row)[0]) + 1 if row.any() else 0 for row in s], float)
    sm = np.convolve(span, np.ones(7) / 7, mode="same")
    top = int(np.argmax(sm[:max(int(0.45 * H), 2)]))  # the crown's widest row
    below = np.flatnonzero(sm[top:int(0.7 * H)] < 0.85 * sm[top])
    neck = top + int(below[0]) if len(below) else int(0.4 * H)   # neck: where the crown's bulge has narrowed
    split = [r for r in range(top, H) if len(_runs(s[r])) >= 2]
    if split:                                         # and above where the roots part
        neck = min(neck, max(split[0] - int(0.15 * span[top]), top + 1))
    crown_w = float(span[:neck].max())
    # roots: below the neck, count the separate runs in each row
    rows = list(range(neck, H))
    counts = np.array([len(_runs(s[r])) for r in rows])
    mid = counts[int(0.25 * len(counts)):int(0.75 * len(counts))]
    n_roots = int(np.bincount(mid[mid > 0]).argmax()) if (mid > 0).any() else 1
    tracks, alive = [[] for _ in range(n_roots)], [True] * n_roots
    for r in rows:
        rr = [((a + b - 1) / 2, b - a) for a, b in _runs(s[r])]
        if not tracks[0]:
            if len(rr) == n_roots:                   # the roots part here: start one track per root
                for k, (x, wd) in enumerate(sorted(rr)):
                    tracks[k].append((r, x, wd))
            continue
        free = list(rr)
        for k in range(n_roots):                     # each root takes the run nearest where it was
            if not alive[k] or not free:
                alive[k] = alive[k] and bool(free)
                continue
            _, x0, w0 = tracks[k][-1]
            j = int(np.argmin([abs(x - x0) for x, _ in free]))
            if abs(free[j][0] - x0) <= max(0.6 * w0, 6):
                tracks[k].append((r, *free.pop(j)))
            elif r - tracks[k][-1][0] > 5:
                alive[k] = False                     # nothing near it for a while: its apex was the last point
    roots = []
    for t in tracks:
        if len(t) < 5:
            continue
        t = np.array(t, float)                       # (row, x, width)
        pts = np.c_[t[:, 1], t[:, 0]]
        start = np.array([pts[0, 0], neck])          # each root starts at the neck, straight above its top
        pts = np.vstack([start, pts])
        length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        k = max(len(t) // 3, 2)
        d0 = np.polyfit(t[:k, 0], t[:k, 1], 1)[0]    # dx/drow near the base and near the tip
        d1 = np.polyfit(t[-k:, 0], t[-k:, 1], 1)[0]
        # the two fits give the direction a sixth of the way in from each end: scale up to the whole arc
        bend = float(np.degrees(np.arctan(d1) - np.arctan(d0))) * len(t) / max(len(t) - k, 1)
        n0, n1 = max(len(t) // 7, 1), max(len(t) // 10, 1)
        roots.append(dict(length=length, base_width=float(np.median(t[:n0, 2])),
                          tip_width=float(np.median(t[-n1:, 2])), bend_deg=bend,
                          centreline=pts.round(1).tolist()))
    if not roots:
        raise ValueError("could not find the roots below the crown")
    out = dict(units="px", tilt_deg=tilt, crown_down=flipped, length=H, neck_row=neck, crown_width=crown_w,
               crown_height=float(neck), n_roots=len(roots), roots=roots, straight_mask_shape=list(s.shape))
    if px_mm:
        out["mm"] = dict(crown_width=crown_w / px_mm, crown_height=neck / px_mm, tooth_length=H / px_mm,
                         root_lengths=[r["length"] / px_mm for r in roots])
    out["_straight"] = s
    return out


# ---------------------------------------------------------------- 3D: output of xray-sam3d
def load_tooth_3d(path, level: float = 0.5, res: int = 96) -> np.ndarray:
    """A 3D tooth (or a few teeth) from xray-sam3d (github.com/adityadalal4/xray-sam3d) as a bool voxel grid in
    its view frame (x = image right, y = depth, z = image up):

    * `<out>.occ.npy`, the 64^3 occupancy probability `scripts/infer.py` saves beside the mesh;
    * an `occ/*.npz` grid written by `scripts/prepare_dental.py` (packed bits + shape);
    * a mesh `infer.py` wrote (.stl, .obj, .ply, .glb), voxelised at `res` cells across (needs `trimesh`).
    """
    path = Path(path)
    name = path.name.lower()
    if name.endswith(".npy"):
        return np.load(path).astype(np.float32) > level
    if name.endswith(".npz"):
        z = np.load(path)
        shape = tuple(int(v) for v in z["shape"])
        return np.unpackbits(z["occ"])[: int(np.prod(shape))].reshape(shape).astype(bool)
    import trimesh
    m = trimesh.load(path, force="mesh")
    return m.voxelized(float(m.extents.max()) / res).fill().matrix.astype(bool)


def split_teeth(vox: np.ndarray, min_frac: float = 0.05) -> list[np.ndarray]:
    """Separate the teeth in a grid, left to right in the image (x). Teeth that touch are parted by eroding
    until they come apart, then each voxel goes back to the nearest part."""
    from scipy import ndimage
    core = vox.copy()
    for _ in range(6):
        lab, n = ndimage.label(core)
        sizes = ndimage.sum(np.ones_like(core), lab, range(1, n + 1)) if n else []
        big = [i + 1 for i, sz in enumerate(sizes) if sz >= min_frac * max(sizes)]
        if len(big) > 1 or not core.any():
            break
        core = ndimage.binary_erosion(core)
    lab, n = ndimage.label(core)
    if n == 0:
        return [vox]
    sizes = ndimage.sum(np.ones_like(core), lab, range(1, n + 1))
    keep = [i + 1 for i, sz in enumerate(sizes) if sz >= min_frac * sizes.max()]
    if len(keep) == 1:                                  # fused broadly: cut where the mass dips, left to right
        cuts = _profile_cuts(vox)
        if cuts:
            edges = [0, *cuts, vox.shape[0]]
            return [np.where((np.arange(vox.shape[0]) >= a0)[:, None, None]
                             & (np.arange(vox.shape[0]) < a1)[:, None, None], vox, False)
                    for a0, a1 in zip(edges[:-1], edges[1:])]
    seeds = np.where(np.isin(lab, keep), lab, 0)
    _, idx = ndimage.distance_transform_edt(seeds == 0, return_indices=True)
    owner = seeds[tuple(idx)] * vox
    teeth = [owner == k for k in keep]
    return sorted(teeth, key=lambda t: np.argwhere(t)[:, 0].mean())


def _profile_cuts(vox, depth: float = 0.75) -> list[int]:
    """x positions between teeth side by side: dips in the mass per x slice below `depth` of the peaks
    either side."""
    from scipy import ndimage
    prof = ndimage.gaussian_filter1d(vox.sum((1, 2)).astype(float), max(vox.shape[0] / 60, 1))
    xs = np.flatnonzero(prof > 0.05 * prof.max())
    if len(xs) < 3:
        return []
    cuts = []
    for i in range(xs[0] + 1, xs[-1]):
        if prof[i] <= prof[i - 1] and prof[i] < prof[i + 1] and \
                prof[i] < depth * min(prof[xs[0]:i].max(), prof[i + 1:xs[-1] + 1].max()):
            cuts.append(i)
    return cuts


def _frame(a):
    """Unit axis a and two unit vectors across it, the first as close to image x as it can be."""
    a = a / np.linalg.norm(a)
    e1 = np.array([1.0, 0, 0]) - a[0] * a
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.array([0, 1.0, 0]) - a[1] * a
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(a, e1), a


def _resample(vox, c, a):
    """The tooth on a grid along axis a (third index runs from the +a end to the -a end), one voxel a cell."""
    from scipy import ndimage
    e1, e2, a = _frame(a)
    P = np.argwhere(vox) - c
    lo = np.floor(np.c_[P @ e1, P @ e2, -(P @ a)].min(0)) - 2
    hi = np.ceil(np.c_[P @ e1, P @ e2, -(P @ a)].max(0)) + 2
    g = np.stack(np.meshgrid(*[np.arange(l, h + 1) for l, h in zip(lo, hi)], indexing="ij"), -1)
    src = c + g[..., 0:1] * e1 + g[..., 1:2] * e2 - g[..., 2:3] * a
    out = ndimage.map_coordinates(vox.astype(np.float32), src.reshape(-1, 3).T, order=1).reshape(g.shape[:3])
    return out > 0.5


def measure_tooth_3d(vox: np.ndarray, up=(0.0, 0.0, 1.0)) -> dict:
    """Crown and roots of one tooth from its voxel grid, in voxels: the same keys as `measure_tooth`, so
    `geometry_from_measurements` takes either. In 3D the roots really are counted and measured round."""
    from scipy import ndimage
    P = np.argwhere(vox).astype(float)
    c = P.mean(0)
    ev, evec = np.linalg.eigh(np.cov((P - c).T))
    a = evec[:, np.argmax(ev)]
    if a @ np.asarray(up) < 0:
        a = -a
    s = _resample(vox, c, a)                             # s[:, :, k]: slice k along the axis, k = 0 at the +a end
    fill = s.sum((0, 1)).astype(float)
    q = max(len(fill) // 4, 1)
    if fill[-q:].sum() > fill[:q].sum():                 # the crown is the solid end
        a, s = -a, s[:, :, ::-1]
    for _ in range(2):                                   # long axis: crown middle to apex middle
        idx = np.argwhere(s).astype(float)
        H = s.shape[2]
        e1, e2, a3 = _frame(a)
        sel_t, sel_b = idx[:, 2] < 0.25 * H, idx[:, 2] > 0.9 * H
        if not sel_t.any() or not sel_b.any():            # a short, wide tooth: its own top and bottom tenths
            sel_t, sel_b = idx[:, 2] <= np.quantile(idx[:, 2], 0.25), idx[:, 2] >= np.quantile(idx[:, 2], 0.9)
        top, bot = idx[sel_t].mean(0), idx[sel_b].mean(0)
        d = bot - top
        dir_world = d[0] * e1 + d[1] * e2 - d[2] * a3
        a_new = -dir_world / np.linalg.norm(dir_world)
        if np.degrees(np.arccos(np.clip(a_new @ a, -1, 1))) < 0.5:
            break
        P = np.argwhere(vox).astype(float)
        c = P.mean(0)
        a = a_new
        s = _resample(vox, c, a)
    H = s.shape[2]
    span = np.array([np.ptp(np.flatnonzero(s[:, :, k].any(1))) + 1 if s[:, :, k].any() else 0 for k in range(H)], float)
    sm = np.convolve(span, np.ones(5) / 5, mode="same")
    top = int(np.argmax(sm[:max(int(0.45 * H), 2)]))
    below = np.flatnonzero(sm[top:int(0.7 * H)] < 0.85 * sm[top])
    neck = top + int(below[0]) if len(below) else int(0.4 * H)
    labs = [ndimage.label(s[:, :, k]) for k in range(H)]
    parts = [[(np.argwhere(l == i).mean(0), int((l == i).sum())) for i in range(1, n + 1) if (l == i).sum() >= 3]
             for l, n in labs]
    split = [k for k in range(top, H) if len(parts[k]) >= 2]
    if split:
        neck = min(neck, max(split[0] - int(0.15 * span[top]), top + 1))
    counts = np.array([len(parts[k]) for k in range(neck, H)])
    mid = counts[int(0.25 * len(counts)):int(0.75 * len(counts))]
    n_roots = int(np.bincount(mid[mid > 0]).argmax()) if (mid > 0).any() else 1
    tracks, alive = [[] for _ in range(n_roots)], [True] * n_roots
    for k in range(neck, H):
        pr = parts[k]
        if not tracks[0]:
            if len(pr) == n_roots:
                for j, (cc, ar) in enumerate(sorted(pr, key=lambda p: (p[0][0], p[0][1]))):
                    tracks[j].append((k, cc, ar))
            continue
        free = list(pr)
        for j in range(n_roots):
            if not alive[j] or not free:
                continue
            _, c0, a0 = tracks[j][-1]
            i = int(np.argmin([np.linalg.norm(cc - c0) for cc, _ in free]))
            if np.linalg.norm(free[i][0] - c0) <= max(np.sqrt(a0), 3):
                tracks[j].append((k, *free.pop(i)))
            elif k - tracks[j][-1][0] > 4:
                alive[j] = False
    roots = []
    for t in tracks:
        if len(t) < 4:
            continue
        pts = np.array([[cc[0], cc[1], k] for k, cc, _ in t], float)
        pts = np.vstack([[pts[0, 0], pts[0, 1], neck], pts])
        length = float(np.linalg.norm(np.diff(pts, axis=0), axis=1).sum())
        dia = 2 * np.sqrt(np.array([ar for _, _, ar in t], float) / np.pi)
        m = max(len(t) // 3, 2)
        d0 = np.polyfit(pts[1:m + 1, 2], pts[1:m + 1, :2], 1)[0]      # (dx, dy) per slice near base and tip
        d1 = np.polyfit(pts[-m:, 2], pts[-m:, :2], 1)[0]
        v0, v1 = np.r_[d0, 1.0], np.r_[d1, 1.0]
        ang = np.degrees(np.arccos(np.clip(v0 @ v1 / np.linalg.norm(v0) / np.linalg.norm(v1), -1, 1)))
        n0, n1 = max(len(t) // 7, 1), max(len(t) // 10, 1)
        roots.append(dict(length=length, base_width=float(np.median(dia[:n0])), tip_width=float(np.median(dia[-n1:])),
                          bend_deg=float(ang * len(t) / max(len(t) - m, 1)), centreline=pts.round(1).tolist()))
    if not roots:
        raise ValueError("could not find the roots below the crown")
    e = np.array([0.0, 0.0, 1.0])
    tilt = float(np.degrees(np.arccos(np.clip(abs(a @ e), -1, 1))))
    lo = np.floor(-((np.argwhere(vox) - c) @ a).max()) - 2                # the axis position of slice 0
    return dict(units="voxel", tilt_deg=tilt, crown_down=bool(a @ np.asarray(up) < 0), length=H, neck_row=neck,
                crown_width=float(span[:neck].max()), crown_height=float(neck), n_roots=len(roots), roots=roots,
                _axis=a, _neck_point=c + a * -(lo + neck))


def tooth_from_3d(path, tooth: int | None = None, level: float = 0.5) -> dict:
    """xray-sam3d output -> {"geometry", "measurements", "voxels", "teeth"}. With several teeth in the grid
    (a periapical film shows a few), `tooth` picks one, counted left to right in the image; default: the largest."""
    teeth = split_teeth(load_tooth_3d(path, level=level))
    k = int(np.argmax([t.sum() for t in teeth])) if tooth is None else tooth
    meas = measure_tooth_3d(teeth[k])
    meas.update(source=str(path), tooth_index=k, n_teeth=len(teeth))
    return dict(geometry=geometry_from_measurements(meas), measurements=meas, voxels=teeth[k], teeth=len(teeth))


# ---------------------------------------------------------------- model
# ---------------------------------------------------------------- a jaw from one real X-ray (2D -> 3D)
def jaw_from_xray(image, teeth_masks, jaw_mask=None, crown_vox: float = 16.0, depth_ratio: float = 0.95,
                  bone_depth: float = 1.3, refine: bool = True, level: bool = True) -> np.ndarray:
    """A labelled 3D grid of a few teeth in their jaw bone (0 nothing, 1 bone, 2, 3, ... teeth left to right;
    x = image right, y = depth, z = image up), from one real X-ray: the image and a mask (or polygon) per
    tooth, crown and roots, e.g. the outlines in a panoramic or periapical dataset, or SAM's. `jaw_scene` and
    `scripts/xray_jaw.py` take the grid as it is.

    * The teeth keep the X-ray's outline, sizes, spacing and tilt. One X-ray has no depth, so each row of each
      tooth is taken as round across (an ellipse `depth_ratio` as deep as it is wide), each root on its own:
      a two-rooted molar has two round roots.
    * A rough outline (a dataset's polygon round the whole tooth) is refined in the X-ray (`refine`): the tooth
      is what is brighter than the bone round it inside the outline, so the roots come apart where the X-ray
      shows bone between them.
    * The X-ray is first turned so the bite (occlusal) plane is level: the line through the tops of the
      erupted teeth (`level`). A panoramic tips the back teeth; a tooth's tilt is measured against the bite,
      as a dentist does, not against the picture's edge.
    * The bone is the X-ray's own bone: the bright, connected region below the alveolar crest (the line
      through the teeth's necks), round the roots, unless `jaw_mask` gives it. Across, it is `bone_depth`
      times as wide as the widest tooth.
    * Lower jaw: crowns up, as the X-ray shows them. Upper teeth: flip the image and masks first.
    * The grid is scaled so the middle tooth's crown is `crown_vox` voxels wide."""
    import cv2
    from scipy import ndimage
    img = load_xray(image) if isinstance(image, (str, Path)) else np.asarray(image, np.float32)
    if img.max() > 1.5:
        img = img / 255.0
    H, W = img.shape[:2]
    masks = []
    for m in teeth_masks:
        if isinstance(m, (str, Path)):
            m = cv2.imread(str(m), 0) > 127
        m = np.asarray(m)
        if m.ndim == 2 and m.shape == (H, W):
            masks.append(m.astype(bool))
        else:                                            # a polygon (x, y, x, y, ...) or (n, 2)
            q = np.zeros((H, W), np.uint8)
            cv2.fillPoly(q, [np.asarray(m, float).reshape(-1, 2).round().astype(np.int32)], 1)
            masks.append(q.astype(bool))
    masks.sort(key=lambda m: np.argwhere(m)[:, 1].mean())
    if refine:
        masks = [_refine_tooth(img, m) for m in masks]
    if level:
        img, masks, jaw_mask = _level(img, masks, jaw_mask)
    # outlines drawn by hand overlap: each pixel goes to the tooth it is deepest inside
    depth = np.stack([ndimage.distance_transform_edt(m) for m in masks])
    owner = np.where(depth.max(0) > 0, depth.argmax(0), -1)
    masks = [owner == k for k in range(len(masks))]
    # the crop: the teeth, with room round them for the bone
    ys, xs = np.nonzero(owner >= 0)
    tall = ys.max() - ys.min()
    y0, y1 = max(0, ys.min() - int(0.15 * tall)), min(H, ys.max() + int(0.35 * tall))
    x0, x1 = max(0, xs.min() - int(0.15 * tall)), min(W, xs.max() + int(0.15 * tall))
    img, masks = img[y0:y1, x0:x1], [m[y0:y1, x0:x1] for m in masks]
    # crown width (px): the widest row in each tooth's top third
    def crown_w(m):
        r = np.nonzero(m.any(1))[0]
        top = m[r[0]:r[0] + max(1, (r[-1] - r[0]) // 3)]
        return float(top.sum(1).max())
    s = crown_vox / crown_w(masks[len(masks) // 2])
    # the bone, in the X-ray
    if jaw_mask is None:
        necks = []
        for m in masks:
            r = np.nonzero(m.any(1))[0]
            necks.append((np.argwhere(m)[:, 1].mean(), r[0] + 0.33 * (r[-1] - r[0])))
        necks.sort()
        crest = np.interp(np.arange(img.shape[1]), [c for c, _ in necks], [n for _, n in necks])
        blur = cv2.GaussianBlur(img.astype(np.float32), (0, 0), max(1.0, 2.0 / s * 0.25))
        teeth_any = np.any(masks, axis=0)
        soft = blur[~teeth_any]
        thr = float(np.percentile(soft, 10))              # all but the darkest (air, soft tissue) below the crest
        below = np.arange(img.shape[0])[:, None] >= crest[None, :]
        bone = (blur > thr) & below
        bone |= ndimage.binary_dilation(teeth_any, iterations=int(0.6 / s)) & below
        bone = ndimage.binary_closing(bone, iterations=max(1, int(0.5 / s)))
        lab, n = ndimage.label(bone)
        if n:
            bone = lab == (np.argmax(ndimage.sum(bone, lab, range(1, n + 1))) + 1)
        bone = ndimage.binary_fill_holes(bone)
    else:
        jm = cv2.imread(str(jaw_mask), 0) > 127 if isinstance(jaw_mask, (str, Path)) else np.asarray(jaw_mask, bool)
        bone = jm[y0:y1, x0:x1]
    # down to the grid (x = image right, z = image up)
    gw, gh = max(8, int(round(img.shape[1] * s))), max(8, int(round(img.shape[0] * s)))
    small = lambda m: cv2.resize(m.astype(np.float32), (gw, gh), interpolation=cv2.INTER_AREA)[::-1].T > 0.5  # noqa: E731
    teeth2 = [small(m) for m in masks]
    bone2 = small(bone)
    halfs = []
    for t in teeth2:                                   # per row, each run: centre and half width
        hw = 0.0
        for z in range(t.shape[1]):
            for a, b in _runs(t[:, z], 1):
                hw = max(hw, (b - a) / 2)
        halfs.append(hw)
    D = int(np.ceil(2 * max(halfs) * max(depth_ratio, bone_depth))) + 6
    yc = (D - 1) / 2
    y = np.arange(D) - yc
    out = np.zeros((gw, D, gh), np.uint8)
    bh = max(halfs) * bone_depth
    out[np.repeat(bone2[:, None, :], D, 1) & (np.abs(y)[None, :, None] <= bh)] = 1
    for k, t in enumerate(teeth2):
        for z in range(t.shape[1]):
            for a, b in _runs(t[:, z], 1):
                c, w = (a + b - 1) / 2, (b - a) / 2
                xs_ = np.arange(a, b)
                inside = ((xs_[:, None] - c) / w) ** 2 + (y[None, :] / (w * depth_ratio)) ** 2 <= 1.0
                out[a:b, :, z][inside] = 2 + k
    return out


def find_teeth(image, box=None, n: int | None = None, points=None, upper: bool = False, boxes=None) -> list[np.ndarray]:
    """The teeth in the important part of an X-ray (`box` = x0, y0, x1, y1 round the tooth to take out and its
    neighbours, crowns and roots), each a full-image mask, left to right. `points`, one (x, y) click on each
    tooth's crown, says which teeth there are; without them the crowns are found along the top of the teeth
    (`n` of them if given). Teeth are what is brighter than the bone round them, pulp filled; neighbours
    meet along the darker line between them (a watershed from each crown). Most dependable: `boxes`, one round
    each tooth (crown and roots; `box` is then their union): each tooth is found in its own box."""
    import cv2
    from scipy import ndimage
    from skimage.segmentation import watershed
    img = load_xray(image) if isinstance(image, (str, Path)) else np.asarray(image)
    img = img.astype(np.float32) / (255.0 if img.max() > 1.5 else 1.0)
    if boxes is not None:
        boxes = [[float(v) for v in bx] for bx in boxes]
        box = [min(bx[0] for bx in boxes), min(bx[1] for bx in boxes), max(bx[2] for bx in boxes), max(bx[3] for bx in boxes)]
        points = [((bx[0] + bx[2]) / 2, (bx[3] - 0.2 * (bx[3] - bx[1])) if upper else (bx[1] + 0.2 * (bx[3] - bx[1])))
                  for bx in boxes]
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    crop = img[y0:y1, x0:x1]
    if upper:
        crop = crop[::-1]
    size = np.sqrt(crop.size)
    blur = cv2.GaussianBlur(crop, (0, 0), max(1.0, 0.006 * size))
    hp = blur - cv2.GaussianBlur(blur, (0, 0), 0.12 * size)         # the local background taken off
    v8 = ((hp - hp.min()) / max(np.ptp(hp), 1e-9) * 255).astype(np.uint8)
    _, bright = cv2.threshold(v8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = bright > 0
    if boxes is not None:                                           # each tooth brighter than the bone in its box
        bright = np.zeros_like(bright)
        for bx in boxes:
            a0, b0, a1, b1 = [int(round(v)) for v in (bx[0] - x0, bx[1] - y0, bx[2] - x0, bx[3] - y0)]
            if upper:
                b0, b1 = crop.shape[0] - b1, crop.shape[0] - b0
            sub = v8[max(b0, 0):b1, max(a0, 0):a1]
            t, _ = cv2.threshold(sub, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            bright[max(b0, 0):b1, max(a0, 0):a1] |= sub > t
    bright = ndimage.binary_opening(bright, iterations=max(1, int(0.01 * size)))
    bright = ndimage.binary_fill_holes(ndimage.binary_closing(bright, iterations=max(1, int(0.015 * size))))
    if not bright.any():
        raise ValueError("no tooth found in the box: draw it round the teeth, crowns and roots")
    hgt = crop.shape[0]
    if points is not None:                                          # a click on each crown
        seeds = [(int(round(x - x0)), int(round((y1 - 1 - y) if upper else (y - y0)))) for x, y in points]
    else:                                                           # the crowns: along the top of the teeth
        top = np.argmax(bright, 0).astype(float)
        top[~bright.any(0)] = np.nan
        band = np.zeros_like(bright)
        for c in range(bright.shape[1]):
            if not np.isnan(top[c]):
                band[int(top[c]):int(top[c] + 0.2 * hgt), c] = True
        prof = ndimage.gaussian_filter1d((bright & band).sum(0).astype(float), 0.03 * crop.shape[1])
        prof_hi = cv2.GaussianBlur(blur, (0, 0), 0.02 * size)
        lum = np.array([prof_hi[band[:, c], c].mean() if band[:, c].any() else 0 for c in range(bright.shape[1])])
        score = ndimage.gaussian_filter1d(prof * lum, 0.02 * crop.shape[1])
        from scipy.signal import find_peaks
        cols = np.nonzero(score > 0.15 * score.max())[0]
        if n is None:                                               # a molar's crown is about half as wide as
            n = max(2, int(round((cols[-1] - cols[0]) / (0.5 * hgt))))   # the tooth is tall
        # the n crowns: the top of the teeth cut at its n - 1 deepest dips (the contacts between them)
        dips, props = find_peaks(-score[cols[0]:cols[-1] + 1], distance=max(3, int(0.6 * (cols[-1] - cols[0]) / n)))
        dips = np.sort(dips[np.argsort(props.get("prominences", -score[dips + cols[0]]))[::-1][:n - 1]]) + cols[0] \
            if len(dips) else np.array([], int)
        if len(dips):
            dips = np.sort(dips[np.argsort(score[dips])[: n - 1]])
        edges = [cols[0], *dips, cols[-1] + 1]
        peaks = [a0 + int(np.argmax(score[a0:a1])) for a0, a1 in zip(edges[:-1], edges[1:]) if a1 > a0]
        seeds = [(int(c), int(top[c] + 0.08 * hgt)) for c in peaks if not np.isnan(top[c])]
    markers = np.zeros(bright.shape, np.int32)
    r = max(2, int(0.03 * size))
    for k, (cx, cy) in enumerate(seeds):
        cv2.circle(markers, (cx, cy), r, k + 1, -1)
    markers[~ndimage.binary_dilation(bright, iterations=max(1, int(0.01 * size)))] = len(seeds) + 1   # not tooth
    lab = watershed(-blur, markers)
    masks = []
    for k in range(len(seeds)):
        mm = (lab == k + 1) & bright
        if boxes is not None:                                       # and in its own box
            bx = boxes[k]
            inb = np.zeros_like(mm)
            a0, b0, a1, b1 = [int(round(v)) for v in (bx[0] - x0, bx[1] - y0, bx[2] - x0, bx[3] - y0)]
            if upper:
                b0, b1 = crop.shape[0] - b1, crop.shape[0] - b0
            inb[max(b0, 0):b1, max(a0, 0):a1] = True
            mm &= inb
        cl, nc = ndimage.label(mm)
        here = cl[min(seeds[k][1], hgt - 1), min(seeds[k][0], mm.shape[1] - 1)]
        if nc and here == 0:
            here = np.argmax(ndimage.sum(mm, cl, range(1, nc + 1))) + 1
        mm = ndimage.binary_fill_holes(cl == here) if nc else mm
        if mm.sum() < 0.01 * bright.size:
            continue
        m = np.zeros(img.shape, bool)
        m[y0:y1, x0:x1] = mm[::-1] if upper else mm
        masks.append(m)
    return sorted(masks, key=lambda m: np.argwhere(m)[:, 1].mean())


def _level(img, masks, jaw_mask=None):
    """Turn the X-ray (and masks) so the line through the erupted teeth's crown tops is level. Erupted: tops
    within a fifth of a tooth's height of the highest; an impacted tooth lies lower and is left out."""
    import cv2
    tops = []
    for m in masks:
        ys, xs = np.nonzero(m)
        cut = ys.min() + 0.1 * (ys.max() - ys.min())
        tops.append((xs[ys <= cut].mean(), ys[ys <= cut].mean(), ys.max() - ys.min()))
    hi = min(t[1] for t in tops)
    up = [t for t in tops if t[1] - hi <= 0.2 * t[2]]
    if len(up) < 2:
        return img, masks, jaw_mask
    A = np.polyfit([t[0] for t in up], [t[1] for t in up], 1)
    ang = float(np.degrees(np.arctan(A[0])))
    if abs(ang) < 1.0:
        return img, masks, jaw_mask
    c = (float(np.mean([t[0] for t in up])), float(np.mean([t[1] for t in up])))
    R = cv2.getRotationMatrix2D(c, ang, 1.0)
    H, W = img.shape[:2]
    turn = lambda a, f: cv2.warpAffine(np.asarray(a, np.float32), R, (W, H), flags=f)  # noqa: E731
    img = turn(img, cv2.INTER_LINEAR)
    masks = [turn(m, cv2.INTER_NEAREST) > 0.5 for m in masks]
    if jaw_mask is not None and not isinstance(jaw_mask, (str, Path)):
        jaw_mask = turn(jaw_mask, cv2.INTER_NEAREST) > 0.5
    return img, masks, jaw_mask


def _refine_tooth(img, m):
    """The tooth inside a rough outline: brighter than halfway from the bone round it to the tooth's middle,
    one piece, its pulp filled; the furcation between its roots, open below, stays out."""
    import cv2
    from scipy import ndimage
    size = np.sqrt(m.sum())
    region = ndimage.binary_dilation(m, iterations=max(1, int(0.04 * size)))
    blur = cv2.GaussianBlur(np.asarray(img, np.float32), (0, 0), max(1.0, 0.012 * size))
    ring = ndimage.binary_dilation(m, iterations=max(2, int(0.08 * size))) & ~m
    core = ndimage.binary_erosion(m, iterations=max(1, int(0.1 * size)))
    thr = 0.5 * (np.median(blur[ring]) + np.median(blur[core if core.any() else m]))   # halfway: bone to tooth
    tooth = region & (blur > thr) & ndimage.binary_dilation(m, iterations=max(1, int(0.02 * size)))
    tooth = ndimage.binary_opening(tooth, iterations=max(1, int(0.015 * size)))
    lab, n = ndimage.label(tooth)
    if not n:
        return m
    tooth = lab == (np.argmax(ndimage.sum(tooth, lab, range(1, n + 1))) + 1)
    tooth = ndimage.binary_fill_holes(ndimage.binary_closing(tooth, iterations=max(1, int(0.02 * size))))
    return tooth if tooth.sum() > 0.4 * m.sum() else m


def geometry_from_measurements(meas: dict, cube_half: float = 0.02) -> Geometry:
    """The task's cube-and-cones model with the tooth's proportions, scaled so the crown is the robot-size cube."""
    from .aloha_env import ALOHA_GEOMETRY
    sc = 2 * cube_half / meas["crown_width"]
    roots = meas["roots"]
    want = dict(cone_length=np.mean([r["length"] for r in roots]) * sc,
                cone_base_radius=np.mean([r["base_width"] for r in roots]) / 2 * sc,
                cone_tip_radius=np.mean([r["tip_width"] for r in roots]) / 2 * sc,
                bend=np.deg2rad(np.mean([abs(r["bend_deg"]) for r in roots])))
    L = float(np.clip(want["cone_length"], *CONE_LENGTH))
    rb = float(np.clip(want["cone_base_radius"], *BASE_RADIUS))
    rt = float(np.clip(want["cone_tip_radius"], 0.0005, 0.5 * rb))
    bend = float(np.clip(want["bend"], 0.0, MAX_BEND))
    got = dict(cone_length=L, cone_base_radius=rb, cone_tip_radius=rt, bend=bend)
    # what had to be changed to fit the robot task (shown by the script, kept in the saved model)
    meas["clamped"] = {k: dict(measured=float(want[k]), used=got[k]) for k in got if abs(want[k] - got[k]) > 1e-6}
    # the same room for the leaning cones and the gripper that AlohaPlugEnv gives its own default model
    return Geometry(**dict(ALOHA_GEOMETRY, cube_half=cube_half, cone_length=L, cone_base_radius=rb,
                           cone_tip_radius=rt, bend=bend, socket_extra=0.03, second_gap=0.06))


def tooth_from_xray(image, box=None, points=None, method="auto", sam_checkpoint=None, px_mm=None,
                    invert=False) -> dict:
    """X-ray (path or grey array) -> {"geometry": Geometry, "measurements": dict, "mask": bool array}."""
    img = load_xray(image) if not isinstance(image, np.ndarray) else image
    mask = segment_tooth(img, box=box, points=points, method=method, sam_checkpoint=sam_checkpoint, invert=invert)
    meas = measure_tooth(mask, px_mm=px_mm)
    return dict(geometry=geometry_from_measurements(meas), measurements=meas, mask=mask, image=img)


def save_model(model: dict, path) -> None:
    """Write the measurements and the geometry as JSON (reload it with `load_model`)."""
    meas = {k: v for k, v in model["measurements"].items() if not k.startswith("_")}
    g = dataclasses.asdict(model["geometry"])
    Path(path).write_text(json.dumps(dict(measurements=meas, geometry=g), indent=2))


def load_model(path) -> dict:
    d = json.loads(Path(path).read_text())
    return dict(geometry=Geometry(**d["geometry"]), measurements=d["measurements"])


def xray_env(model, task: str = "unplug", **kw):
    """AlohaPlugEnv on your tooth: `model` is what `tooth_from_xray` returns, a saved JSON path, or a Geometry."""
    from .aloha_env import AlohaPlugEnv
    if isinstance(model, (str, Path)):
        model = load_model(model)
    g = model if isinstance(model, Geometry) else model["geometry"]
    env = AlohaPlugEnv(task=task, geometry=g, **kw)
    # long or curved roots take longer to drill free: more time, on this instance only
    if g.cone_length > 0.036:
        env.max_steps = 3000 if env.gum else 2500
    return env


def export_obj(g: Geometry, path, scale: float = 1.0) -> None:
    """The tooth model (cube crown, four cone roots) as a Wavefront OBJ 3D mesh. `scale` multiplies the
    robot-size model, e.g. real crown width / (2 * cube_half) for a life-size tooth."""
    from scipy.spatial import ConvexHull
    h = g.cube_half
    parts = [np.array([[x, y, z] for x in (-h, h) for y in (-h, h) for z in (-h, h)])]
    for yc, zc in g.corners():
        for seg in cone_segments(g):
            parts.append(seg + [h, yc, zc])
    lines, off = ["# tooth model from an X-ray: cube = crown, cones = roots (cones along +x)"], 1
    for i, P in enumerate(parts):
        hull = ConvexHull(P)
        used = np.unique(hull.simplices)
        idx = {v: off + j for j, v in enumerate(used)}
        lines.append(f"o {'crown' if i == 0 else f'root_piece_{i}'}")
        lines += [f"v {x:.6f} {y:.6f} {z:.6f}" for x, y, z in P[used] * scale]
        for a, b, c in hull.simplices:
            n = np.cross(P[b] - P[a], P[c] - P[a])
            if n @ (P[a] - P.mean(0)) < 0:           # faces point outward
                b, c = c, b
            lines.append(f"f {idx[a]} {idx[b]} {idx[c]}")
        off += len(used)
    Path(path).write_text("\n".join(lines) + "\n")


def overlay(model: dict, path) -> None:
    """Save a picture: the X-ray with the tooth outline, and the straightened tooth with neck and root lines."""
    import cv2
    img, mask, meas = model["image"], model["mask"], model["measurements"]
    a = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(a, cs, -1, (0, 200, 255), 2)
    s = meas["_straight"]
    b = cv2.cvtColor((s * 200).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    cv2.line(b, (0, meas["neck_row"]), (b.shape[1] - 1, meas["neck_row"]), (0, 255, 0), 1)
    for r in meas["roots"]:
        pts = np.array(r["centreline"], np.int32)
        cv2.polylines(b, [pts], False, (255, 80, 0), 2)
    scale = a.shape[0] / b.shape[0]
    b = cv2.resize(b, (max(int(b.shape[1] * scale), 1), a.shape[0]), interpolation=cv2.INTER_NEAREST)
    cv2.imwrite(str(path), np.hstack([a, np.full((a.shape[0], 8, 3), 255, np.uint8), b]))
