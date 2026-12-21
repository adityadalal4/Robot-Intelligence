"""The jaw from an X-ray 3D model: the robot takes the scanned tooth itself out of it (or puts it back); the
jaw bone round it is the bone the drill cuts; the teeth beside it are hard and must not be touched.

    from cone_cube_env.xray_scene import XrayJawEnv, jaw_scene
    scene = jaw_scene("teeth.occ.npy", jaw="jaw.occ.npy", tooth=1)     # xray-sam3d's infer.py output
    env = XrayJawEnv(scene, task="unplug")

The model comes from github.com/adityadalal4/xray-sam3d (`scripts/infer.py` saves `<out>.occ.npy` beside the
mesh), in its view frame: x = image right, y = depth, z = image up. Any of these work:

* `teeth` alone: one grid with a few teeth (a periapical film shows two or three). The bone is then the
  usual block, with the neighbouring teeth standing in it.
* `teeth` and `jaw`: two grids, e.g. two infer.py runs on the same X-ray, one with a mask of the teeth, one
  with a mask of the jaw bone (ToothFairy2 has both labels). xray-sam3d scales each prediction to its own
  box, so give both 2D masks too (`teeth_mask`, `jaw_mask`, the PNGs infer.py was given): the 3D grids are
  put back into the image's pixels by their masks' boxes (x and z; depth is centred, the X-ray has none).
* a labelled grid (`.npy` of ints, e.g. from a CBCT): 0 = nothing, 1 = jaw bone, 2, 3, ... = teeth.
* a `.npz` with `teeth` and `jaw` arrays (bool or packed bits + `shape`), already in one frame.

How it is put in the scene: the whole model is scaled so that the tooth's crown is as wide as the robot's
4 cm cube (what the ALOHA hand is made to hold), and otherwise only turned and moved: never stretched, and the
teeth are never moved apart. The tooth to take out is the moving object, with its own shape from the scan
(`real_tooth=True`, the default): drawn with its own surface; solid as its crown's convex hull and its roots
in convex slices 6 mm high, which sit tight in the bone (the socket is drilled round them, 0.5 mm, for
unplug; with `PLUG_ROOM` round them, 3 mm, for plug, a socket cleaned out after the extraction). Its roots'
centrelines (followed slice by slice) are what the expert plans its drilling round, and their apexes say how
far out it is. It stands where it is in the scan, tilted as its crown is (`env.lean_deg`; turned about the
row so it has no tilt across the bone, which one X-ray cannot see, and so it leans toward the right arm,
which comes down its axis). With `real_tooth=False` the cone cube stands in for it, sized from it
(`xray.geometry_from_measurements`).

The teeth beside it keep the scan's spacing. Where a neighbour touches the tooth (a contact point), anywhere
along its way out, CONTACT_GAP (4 mm, ~1 mm at life size: the robot's precision) of the neighbour is left out
(`env.shaved` voxels). The bone top is at the jaw's crest by the tooth; the bone is the jaw (and the teeth's
sockets, filled: the env drills the tooth's own), within the usual block, less the neighbouring teeth.
Without a jaw: the block, its top at the tooth's neck. The drill has a long surgical bur (12.5 cm here, ~3 cm
at life size), so the hand holding it stays clear of the crowns. Bone within SEPTUM (6 mm) of a neighbour
is not drilled: it cracks away when the tooth, drilled free, is gripped. For plug the tray is deep enough
for the roots.

A neighbouring tooth is a fixed mesh: drawn as the model has it, solid (its convex hull) to the arms, the
cube, the drill and the scalpel. Touching it with anything but the soft gum fails the episode (`info["touched_tooth"]`), and the
drill bit touching it breaks it as it would the cube (`info["cube_broken"]`); the hand holding the drill feels
it as it feels the cube (`drill_feel`). `scripts/xray_jaw.py` runs the scripted expert on a scene.
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np

from scipy.spatial import cKDTree

from .aloha_env import ACUTE_SINK, AlohaPlugEnv, _axis_quat, _fmt, _quat_mul, bone_cells
from .geometry import Geometry
from .xray import geometry_from_measurements, load_tooth_3d, measure_tooth_3d, split_teeth

PLUG_ROOM = 0.003     # m: plug, the scanned tooth: room round its roots in the socket
SEPTUM = 0.006        # m: bone this close to a neighbouring tooth is a thin septum: it breaks away, it is not drilled
CONTACT_GAP = 0.004   # m: where a neighbour touches the cube or its cones (contact points), it is cleared by this much (~1 mm at life size: the robot's precision)
SLAB = 0.006         # m: height of the convex pieces a neighbouring tooth is made of, for contact
ROW_REACH = 0.10       # m: the bone (and the teeth kept) go at most this far along the bone from the cube


# ---------------------------------------------------------------- reading the model
def _load(path, level=0.5):
    path = Path(path)
    if path.name.lower().endswith(".npy"):
        a = np.load(path)
        if np.issubdtype(a.dtype, np.integer) and a.max() > 1:
            return a.astype(int)                                  # labelled
        return a.astype(np.float32) > level
    return load_tooth_3d(path, level=level)


def _npz_part(z, key):
    a = z[key]
    if a.dtype == np.uint8 and f"{key}_shape" in z:
        shape = tuple(int(v) for v in z[f"{key}_shape"])
        return np.unpackbits(a)[: int(np.prod(shape))].reshape(shape).astype(bool)
    return a.astype(bool)


def _mask_box(mask_path):
    """(x0, x1, top, bottom) pixel box of a 2D mask."""
    import cv2
    m = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE) > 127
    ys, xs = np.nonzero(m)
    return xs.min(), xs.max() + 1, ys.min(), ys.max() + 1


def _to_pixels(vox, box):
    """Voxel -> image pixel frame (x right, y depth, z up), by the 2D mask's box: affine (scale, offset)."""
    P = np.argwhere(vox)
    lo, hi = P.min(0).astype(float), P.max(0).astype(float) + 1
    x0, x1, top, bot = box
    s = ((x1 - x0) / (hi[0] - lo[0]) + (bot - top) / (hi[2] - lo[2])) / 2
    off = np.array([x0 - s * lo[0], -s * (lo[1] + hi[1]) / 2, -bot - s * lo[2]])     # z up: -row
    return s, off


@dataclasses.dataclass
class JawScene:
    """The model in its own frame (voxel units; `scale_px` / `offset_px` put teeth and jaw in one frame)."""
    teeth: list                       # bool grids, one per tooth, left to right
    target: int                       # which tooth is the cone cube
    jaw: np.ndarray | None            # bool grid, or None (the bone is then the usual block)
    teeth_frame: tuple = (1.0, np.zeros(3))
    jaw_frame: tuple = (1.0, np.zeros(3))
    measurements: dict = dataclasses.field(default_factory=dict)
    geometry: Geometry | None = None


def jaw_scene(teeth, jaw=None, tooth: int | None = None, teeth_mask=None, jaw_mask=None, level: float = 0.5) -> JawScene:
    """Read an X-ray 3D model (see the module docstring for the forms it takes); `tooth` (left to right)
    is the one to take out, by default the one nearest the middle."""
    teeth_path = Path(teeth) if isinstance(teeth, (str, Path)) else None
    jaw_vox = None
    if teeth_path is not None and teeth_path.name.lower().endswith(".npz") and jaw is None:
        z = np.load(teeth_path)
        if "teeth" in z:
            tv = _npz_part(z, "teeth")
            jaw_vox = _npz_part(z, "jaw") if "jaw" in z else None
        else:
            tv = load_tooth_3d(teeth_path, level=level)
    else:
        tv = _load(teeth, level) if teeth_path is not None else np.asarray(teeth)
    if tv.dtype != bool:                                          # labelled grid
        labels = [k for k in np.unique(tv) if k >= 2]
        parts = [tv == k for k in labels]
        jaw_vox = tv == 1 if (tv == 1).any() else jaw_vox
        parts = sorted(parts, key=lambda t: np.argwhere(t)[:, 0].mean())
    else:
        parts = split_teeth(tv)
    if jaw is not None:
        jaw_vox = _load(jaw, level) if isinstance(jaw, (str, Path)) else np.asarray(jaw, bool)
        if jaw_vox.dtype != bool:
            jaw_vox = jaw_vox == 1
    tf = jf = (1.0, np.zeros(3))
    if teeth_mask is not None and jaw_mask is not None and jaw_vox is not None:
        tf, jf = _to_pixels(tv > 0, _mask_box(teeth_mask)), _to_pixels(jaw_vox, _mask_box(jaw_mask))
    elif (teeth_mask is None) != (jaw_mask is None) and jaw_vox is not None:
        raise ValueError("give both masks (teeth_mask and jaw_mask) or neither")
    if tooth is None:
        mid = (tv > 0).shape[0] / 2
        tooth = int(np.argmin([abs(np.argwhere(t)[:, 0].mean() - mid) for t in parts]))
    meas = measure_tooth_3d(parts[tooth])
    meas.update(source=str(teeth), tooth_index=tooth, n_teeth=len(parts))
    return JawScene(parts, tooth, jaw_vox, tf, jf, meas, geometry_from_measurements(meas))


def _tooth_axis(vox, meas):
    """The tooth's crown axis (unit, toward the crown: neck middle to crown-top middle, so curved roots do not
    tip it) and its neck point, voxel frame."""
    if "_axis" not in meas:
        meas.update({k: v for k, v in measure_tooth_3d(vox).items() if k.startswith("_")})
    a, neck = np.asarray(meas["_axis"], float), np.asarray(meas["_neck_point"], float)
    P = np.argwhere(vox).astype(float)
    for _ in range(4):                                     # the neck slice turns with the axis: settle both
        t = (P - neck) @ a
        top = P[t >= 0.75 * t.max()].mean(0)
        band = P[np.abs(t) <= 1.0]
        if not len(band) or t.max() <= 2:
            break
        ax = top - band.mean(0)
        a, neck = ax / np.linalg.norm(ax), band.mean(0)
    return a, neck


# ---------------------------------------------------------------- the environment
class XrayJawEnv(AlohaPlugEnv):
    """AlohaPlugEnv in the jaw of an X-ray 3D model (`jaw_scene`): the scanned tooth (or with
    `real_tooth=False` the cone cube) is the object, at its tilt in the scan. Observation: AlohaPlugEnv's
    without the second cube (30)."""

    def __init__(self, scene: JawScene, task: str = "unplug", real_tooth: bool = True, **kw):
        self.scene, self.real_tooth = scene, real_tooth
        kw.pop("second_cube", None)
        super().__init__(task=task, geometry=scene.geometry, second_cube=False, **kw)
        m = self.model
        self._teeth_geoms = [i for i in range(m.ngeom) if (m.geom(i).name or "").startswith("xtooth")
                             and m.geom_conaffinity[i]]
        self._cube_geoms = list(self._cube_geoms) + self._teeth_geoms      # felt and broken like the cube
        self._other_geoms = set(self._teeth_geoms)                          # no gum inside them
        self._touched_tooth = False
        if self.real_tooth:
            self._tips = self._apexes.copy()                     # its roots' ends, for how far out it is
            solid = set(i for i in range(m.ngeom) if m.geom_contype[i] or m.geom_conaffinity[i])
            self._cube_geoms = [i for i in self._cube_geoms if i in solid]   # not its drawn surface
            self.max_steps = 3500 if self.gum else 3000
        elif scene.geometry.cone_length > 0.036:
            self.max_steps = 3000 if self.gum else 2500
        self._home = self._settle_home()

    bit_len = 0.125     # a long surgical bur: the hand holding the drill stays in front of the bone, clear of the crowns

    def _layout(self, which, acute_deg):
        """The cube where the tooth is in the scan, at its tilt; the scan's teeth and jaw round it, unmoved."""
        sc, g, h = self.scene, self.g, self.g.cube_half
        a, neck = _tooth_axis(sc.teeth[sc.target], sc.measurements)
        k = 2 * h / sc.measurements["crown_width"]                 # m per voxel: the crown is the cube
        # turn the model about the row (image x) so the tooth has no tilt across the bone (the X-ray cannot
        # see that tilt anyway), and about the vertical if need be so it leans toward the right arm
        phi = np.arctan2(a[1], a[2])
        up = np.array([0.0, np.sin(phi), np.cos(phi)])
        ex, ey = -up, np.array([1.0, 0, 0])
        theta = np.arctan2(a @ ey, a @ up)
        if theta < 0:
            ey, theta = -ey, -theta
        ez = np.cross(ex, ey)
        M = np.stack([ex, ey, ez])
        self.lean_deg = float(np.degrees(theta))
        self.acute = -theta
        c, s_ = np.cos(self.acute), np.sin(self.acute)
        self.out_local = -np.array([c, s_, 0.0])
        ts, to = sc.teeth_frame
        neck_px = ts * (neck + 0.5) + to

        def tf(P, frame, face):
            s, o = frame
            return ((s * (P + 0.5) + o - neck_px) / ts) @ M.T * k + face
        face = np.array([h, -h * self.out_local[1], h])            # cube centre on the station's middle
        if sc.jaw is not None:                                     # the bone top at the jaw's crest by the tooth
            J = tf(np.argwhere(sc.jaw).astype(float), sc.jaw_frame, face)
            near = J[np.abs(J[:, 1] - face[1]) < h + 0.01]
            if len(near):
                face[0] += float(np.clip(h - np.percentile(near[:, 0], 2), -h, 0.01))
        self._tf = lambda P, frame: tf(P, frame, face)             # noqa: E731
        self.voxel_m = k
        self.seat_local = face + h * self.out_local
        self.straight_local = None
        self.seat_pos = self.st.to_world(self.seat_local)
        self.seat_quat = _quat_mul(self.st.quat, _axis_quat([0, 0, 1], self.acute))
        self.out_dir = self.st.R @ self.out_local
        self.grip_tilt = np.pi / 2 - theta                         # the right hand comes down the tooth's axis
        if self.real_tooth:
            self._object_points()

    # ------------------------------------------------------------ the scanned tooth itself
    def _object_points(self):
        """The tooth's voxels in the object's frame (as the cube's: x down its axis into the bone, the neck at
        x = cube_half), its roots' centrelines (with radii) and apexes, and the cube-sized stand-ins the parent
        class reads (cone length = how far the roots reach past the neck)."""
        sc, h, c, s_ = self.scene, self.g.cube_half, np.cos(self.acute), np.sin(self.acute)
        Rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
        P = self._tf(np.argwhere(sc.teeth[sc.target]).astype(float), sc.teeth_frame)
        self._tooth_st = P
        L = (P - self.seat_local) @ Rz
        self._tooth_obj = L
        # root centrelines: slice by slice below the neck, each slice's parts followed down
        chains, v = [], self.voxel_m
        for lo in np.arange(h, L[:, 0].max() + 1e-9, v):
            Q = L[(L[:, 0] >= lo) & (L[:, 0] < lo + v)]
            if not len(Q):
                continue
            from scipy.sparse import coo_matrix
            from scipy.sparse.csgraph import connected_components
            pairs = cKDTree(Q).query_pairs(1.5 * v, output_type="ndarray")
            n, lab = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), (len(Q), len(Q))))
            for comp in range(n):
                q = Q[lab == comp]
                cen, r = q.mean(0), np.sqrt(len(q) * v * v / np.pi) + v / 2
                near = [ch for ch in chains if np.linalg.norm(ch[-1][0][1:] - cen[1:]) < max(ch[-1][1], 2 * v)
                        and lo - ch[-1][0][0] < 2.5 * v]
                if near:
                    near[0].append((cen, r))
                else:
                    chains.append([(cen, r)])
        chains = [ch for ch in chains if len(ch) >= 3]
        self._root_P = np.array([p for ch in chains for p, _ in ch])
        self._root_r = np.array([r for ch in chains for _, r in ch])
        self._apexes = np.array([ch[-1][0] + [ch[-1][1] * 0.5, 0, 0] for ch in chains])
        self.n_roots_found = len(chains)
        import dataclasses as dc
        self.g = dc.replace(self.g, cone_length=float(max(L[:, 0].max() - h, 0.01)), bend=0.0)
        self.root_reach = self.g.cone_length
        self.tray_h = max(self.tray_h, self.root_reach + 0.012)     # plug: a tray deep enough for its roots
        # where the right hand holds it: up its axis from the object's centre, at the crown's middle
        self.grip_up = float(np.clip(-(L[:, 0].min() + h) / 2 + 0.004, 0.0, 0.016))

    def _drill_sockets(self):
        """As AlohaPlugEnv's; for plugging the scanned tooth back, its socket has PLUG_ROOM round the roots (a
        socket cleaned out after the extraction), so the crown can be steered clear of its neighbours."""
        super()._drill_sockets()
        if self.task == "plug" and self.real_tooth:
            m = self.model
            ids = np.array(sorted(self._sweep_cells(self._bone, self.seat_pos, self.seat_quat, self.out_dir, 14, PLUG_ROOM)), dtype=int)
            if len(ids):
                m.geom_conaffinity[ids] = 0
                m.geom_rgba[ids, 3] = 0.0
                self.drilled = int((m.geom_conaffinity[self._bone] == 0).sum())
                self._bone_aff0 = m.geom_conaffinity[self._bone].copy()
                self._bone_rgba0 = m.geom_rgba[self._bone].copy()

    def _cone_points(self):
        if not getattr(self, "real_tooth", False):
            return super()._cone_points()
        return self._root_P, self._root_r

    def _object_xml(self):
        if not getattr(self, "real_tooth", False):
            return None, None
        self._scene_xml()
        return self._obj_parts

    def _tooth_xml(self):
        """The scanned tooth as the moving object: its own surface drawn; solid as its crown's convex hull
        (`cube`) and its roots in convex slices (`cone*`: the parts that sit tight in the bone)."""
        from scipy import ndimage
        from scipy.spatial import ConvexHull
        from skimage import measure
        sc, h, L, v = self.scene, self.g.cube_half, self._tooth_obj, self.voxel_m
        c, s_ = np.cos(self.acute), np.sin(self.acute)
        Rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
        vox = ndimage.gaussian_filter(np.pad(sc.teeth[sc.target], 1).astype(np.float32), 0.8)
        V, F, _, _ = measure.marching_cubes(vox, 0.5, step_size=2)
        Vo = (self._tf(V - 1.5, sc.teeth_frame) - self.seat_local) @ Rz
        assets = (f'\n        <mesh name="tooth_vis" vertex="{_fmt(Vo)}" face="{" ".join(map(str, F.ravel()))}"/>'
                  f'\n        <mesh name="tooth_ghost" vertex="{_fmt(Vo)}" face="{" ".join(map(str, F.ravel()))}"/>')
        r = v / 2
        corners = np.array([[i, j, k] for i in (-r, r) for j in (-r, r) for k in (-r, r)])
        crown = L[L[:, 0] <= h]
        pieces = [("cube", (crown[:, None] + corners[None]).reshape(-1, 3))]
        pieces += [(f"cone{n}_0", S) for n, S in enumerate(self._slabs(L[L[:, 0] > h]))]
        geoms = ['<geom name="tooth_vis" type="mesh" mesh="tooth_vis" contype="0" conaffinity="0" group="1" '
                 'rgba="0.97 0.95 0.88 1"/>']
        for name, S in pieces:
            S = S[ConvexHull(S).vertices]
            assets += f'\n        <mesh name="tooth_{name}" vertex="{_fmt(S)}"/>'
            geoms.append(f'<geom name="{name}" type="mesh" mesh="tooth_{name}" group="3" rgba="0.95 0.75 0.2 0"/>')
        m = self.g.density * len(L) * v ** 3
        com = L.mean(0)
        C = np.cov((L - com).T) + np.eye(3) * v * v / 12
        I = m * (np.trace(C) * np.eye(3) - C)
        inertial = (f'<inertial pos="{_fmt(com)}" mass="{m:.5f}" fullinertia="{I[0, 0]:.4e} {I[1, 1]:.4e} {I[2, 2]:.4e} '
                    f'{I[0, 1]:.4e} {I[0, 2]:.4e} {I[1, 2]:.4e}"/>')
        body = inertial + "\n            " + "\n            ".join(geoms)
        ghost = '<geom name="target_tooth" type="mesh" mesh="tooth_ghost" contype="0" conaffinity="0" density="0" rgba="0.2 0.8 0.4 0.2"/>'
        return assets, (body, ghost)

    def _acute_floor(self) -> float:
        """How deep the cube's lowest corner is below the bone top."""
        h = self.g.cube_half
        return max(0.0, self.seat_local[0] + h * (abs(np.cos(self.acute)) + abs(np.sin(self.acute))) - h)

    # ------------------------------------------------------------ placing the model
    def _place_model(self):
        """The neighbouring teeth in the station frame, where the scan has them. Where one touches the cube's
        way out (a contact point: the cube is as wide as the whole crown), the voxels there are left out."""
        if hasattr(self, "_nb"):
            return
        sc, h = self.scene, self.g.cube_half
        c, s_ = np.cos(self.acute), np.sin(self.acute)
        Rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
        nb, self.shaved = [], 0
        for j, t in enumerate(sc.teeth):
            if j == sc.target:
                continue
            P = self._tf(np.argwhere(t).astype(float), sc.teeth_frame)
            L = (P - self.seat_local) @ Rz                          # cube frame
            m = CONTACT_GAP + self.voxel_m / 2
            inside = (np.abs(L[:, 1]) < h + m) & (np.abs(L[:, 2]) < h + m) & (L[:, 0] < h + m)
            if self.real_tooth:                                     # clear of the tooth itself, all the way out
                inside[:] = False
                T = cKDTree(self._tooth_obj)
                for kk in np.arange(0.0, 0.12, self.voxel_m):
                    inside |= T.query(L + [kk, 0, 0])[0] < self.voxel_m + m
            else:
                Q, rad = self._cone_points()                        # and clear of the cones
                d, i = cKDTree(Q).query(L)
                inside |= d < rad[i] + m
            self.shaved += int(inside.sum())
            P = P[~inside]
            if len(P) and np.abs(P[:, 1] - self.seat_local[1]).min() <= ROW_REACH:
                nb.append((j, P, 0.0))
        self._nb = nb

    def _bone_grid(self):
        self._place_model()
        sc, h = self.scene, self.g.cube_half
        ys = [self.g.socket_y[0], self.g.socket_y[1]] + [y for _, P, _ in self._nb for y in (P[:, 1].min(), P[:, 1].max())]
        y0 = max(min(ys) - 0.01, self.seat_local[1] - ROW_REACH)
        y1 = min(max(ys) + 0.01, self.seat_local[1] + ROW_REACH)
        cells, half = bone_cells(self.g, y_range=(y0, y1))
        keep = np.ones(len(cells), bool)
        if sc.jaw is not None:
            # bone where the jaw is, or any tooth was (their sockets: the cube's pocket is drilled at start-up)
            pts = [self._tf(np.argwhere(sc.jaw).astype(float), sc.jaw_frame)]
            pts += [self._tf(np.argwhere(t).astype(float), sc.teeth_frame) for t in sc.teeth]
            d, _ = cKDTree(np.vstack(pts)).query(cells)
            keep &= d <= np.linalg.norm(half) + self.voxel_m
        for _, P, _ in self._nb:                                    # not where a neighbouring tooth stands now
            d, _ = cKDTree(P).query(cells)
            keep &= d > np.linalg.norm(half) * 0.8
        return cells[keep], half

    def _slabs(self, P):
        """A tooth's voxel centres (station frame) in slabs SLAB thick down its height, each a convex piece
        (its voxels' corners): together close to the tooth's own shape, where one hull would fill the space
        under the crown's bulge round the roots."""
        r = self.voxel_m / 2
        corners = np.array([[i, j, k] for i in (-r, r) for j in (-r, r) for k in (-r, r)])
        out, x0 = [], P[:, 0].min()
        for lo in np.arange(x0, P[:, 0].max() + 1e-9, SLAB):
            Q = P[(P[:, 0] >= lo) & (P[:, 0] < lo + SLAB)]
            if not len(Q):
                continue
            from scipy.sparse.csgraph import connected_components
            pairs = cKDTree(Q).query_pairs(1.5 * self.voxel_m, output_type="ndarray")
            from scipy.sparse import coo_matrix
            n, lab = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), (len(Q), len(Q))))
            for c in range(n):
                q = Q[lab == c]
                if len(q) >= 2:
                    out.append((q[:, None] + corners[None]).reshape(-1, 3))
        return out

    def _scene_xml(self):
        if hasattr(self, "_xml_parts"):
            return self._xml_parts
        self._place_model()
        from scipy import ndimage
        from scipy.spatial import ConvexHull
        from skimage import measure
        assets, bodies = "", ""
        self._hulls = []
        for k, (j, P, shift) in enumerate(self._nb):
            # drawn: the tooth's own surface
            vox = ndimage.gaussian_filter(np.pad(self.scene.teeth[j], 1).astype(np.float32), 0.8)
            V, F, _, _ = measure.marching_cubes(vox, 0.5, step_size=2)
            W = np.array([self.st.to_world(v) for v in self._tf(V - 1.5, self.scene.teeth_frame) + [0, shift, 0]])
            assets += f'\n        <mesh name="xtooth{k}" vertex="{_fmt(W)}" face="{" ".join(map(str, F.ravel()))}"/>'
            bodies += (f'\n        <geom name="xtooth{k}" type="mesh" mesh="xtooth{k}" contype="0" conaffinity="0" '
                       f'group="1" rgba="0.96 0.94 0.86 1"/>')
            # solid: convex slabs
            for n, S in enumerate(self._slabs(P)):
                S = np.array([self.st.to_world(v) for v in S])
                hull = ConvexHull(S)
                S = S[hull.vertices]
                self._hulls.append((hull.equations[:, :3], -hull.equations[:, 3]))
                assets += f'\n        <mesh name="xtooth{k}_{n}" vertex="{_fmt(S)}"/>'
                bodies += (f'\n        <geom name="xtooth{k}_{n}" type="mesh" mesh="xtooth{k}_{n}" contype="0" '
                           f'conaffinity="10" solref="0.005 1" solimp="0.95 0.99 0.001" group="3" rgba="0.96 0.94 0.86 0"/>')
        if getattr(self, "real_tooth", False):
            a2, self._obj_parts = self._tooth_xml()
            assets += a2
        self._xml_parts = (assets, bodies)
        return self._xml_parts

    # ------------------------------------------------------------ success
    def touching_other(self) -> bool:
        """Is anything (the robot, a tool, the cube, the flap) touching a neighbouring tooth?"""
        if not hasattr(self, "_teeth_geoms"):
            return False
        ts = self._teeth_set if hasattr(self, "_teeth_set") else set(self._teeth_geoms)
        self._teeth_set = ts
        soft = self._soft if hasattr(self, "_soft") else {i for i in range(self.model.ngeom)
                                                            if (self.model.geom(i).name or "").startswith("gum")}
        self._soft = soft                                   # the gum flap brushing a tooth does it no harm
        for c in self.data.contact[:self.data.ncon]:
            if (c.geom1 in ts) != (c.geom2 in ts) and not {c.geom1, c.geom2} & soft:
                return True
        return False

    def _progress(self):
        progress, success, info = super()._progress()
        info["touched_tooth"] = bool(self._touched)
        return progress, success, info

    def bone_targets(self) -> np.ndarray:
        """As AlohaPlugEnv's, less the thin septum by a neighbouring tooth (`SEPTUM`): the drill cannot take that
        without touching the tooth; it breaks away when the tooth is pulled (see `step`)."""
        B = super().bone_targets()
        return B[self.tooth_gap(B) >= SEPTUM] if len(B) and self._hulls else B

    def step(self, action):
        tight = self._tight_eq is not None and bool(self.data.eq_active[self._tight_eq])
        out = super().step(action)
        if tight and not self.data.eq_active[self._tight_eq] and len(self._bone_block):
            m = self.model
            left = self._bone_block[m.geom_conaffinity[self._bone_block] > 0]
            m.geom_conaffinity[left] = 0                      # the septum cracks away as the tooth is luxated
            m.geom_rgba[left, 3] = 0.0
            self.septum_broken = len(left)
        out[4]["septum_broken"] = getattr(self, "septum_broken", 0)
        return out

    def reset(self, *, seed=None, options=None):
        self.septum_broken = 0
        return super().reset(seed=seed, options=options)

    def teeth_hulls(self):
        """The neighbouring teeth as convex pieces (A x <= b, world frame, unit normals), for scripted experts."""
        return list(self._hulls)

    def tooth_gap(self, pts) -> np.ndarray:
        """Each world point's distance (a lower bound) to the nearest neighbouring tooth; <= 0 inside one."""
        pts = np.atleast_2d(pts)
        if not self._hulls:
            return np.full(len(pts), np.inf)
        return np.min([(pts @ A.T - b).max(1) for A, b in self._hulls], axis=0)
