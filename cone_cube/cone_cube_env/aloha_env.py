"""ALOHA plug / unplug: the right ViperX arm inserts the cone cube into its socket, or pulls it out.

Reuses the bimanual ALOHA robot model from `gym-aloha` and the cone-cube geometry, scaled to
the gripper (4 cm cube, as in gym-aloha's transfer-cube task).

    import gymnasium as gym, cone_cube_env
    env = gym.make("AlohaPlug-v0")      # task="plug"
    env = gym.make("AlohaUnplug-v0")    # task="unplug"

Action (9, in [-1, 1]), end-effector control of both grippers through mocap welds:
    dx, dy, dz      move the right gripper by up to `max_step` m (1 cm) per step
    dyaw            turn it about the vertical by up to 0.05 rad per step
    grip            -1 = closed, +1 = open
    lx, ly, lz      move the left gripper by up to 1 cm per step
    lgrip           left gripper, -1 = closed, +1 = open
The right gripper keeps the 60° downward tilt of the ACT scripted policies; the left points straight down.

Observation (37): pinch point between the fingertips (3), gripper yaw (1), gripper opening 0..1 (1), object
position (3), object quaternion (4), object linear velocity (3), target position (3),
target quaternion (4), second cube position (3) and quaternion (4), left pinch point (3), left gripper
opening (1), scalpel blade tip position (3), drill feel (1): what the hand holding the drill feels when
the bit nears a cube's hard surface, 0 when it is more than `FEEL_ZONE` (1.5 mm) away, rising to 3.
An arm's mocap target stays within `LEASH` (1.5 cm) of its hand, so an arm can only push so hard.

Layout: the bone is an upright block on the table (9 cm tall; neither arm can pass through it). The two
cone cubes stand on its top, side by side along world x, cones down in sockets in the bone. One cube
is straight and sits two bone cells deep in a pocket in the bone top. The other, the one the robot
works on (picked by `which`), leans `acute_deg` (30°) from vertical toward the straight one, its cones
in the bone along that lean and sunk a further `ACUTE_SINK` (1.6 cm) down its axis; it comes out and goes
in along its own leaning axis, which is the right gripper's 60° tilt.

Bone and gum (`gum=False` leaves the gum off): the bone is a block of
hard cells. The gum is one continuous sheet: a 6 mm cap over each cube (top and four sides; the
straight cube's goes down into its pocket) joined by an 18 mm layer on the bone top round the cubes'
feet (for plug, also over the empty socket). It is drawn as one sheet and modelled for contact by hidden
5 mm cells. The cubes cannot pass through it; it has to be cut with the scalpel, which stands in a stand
on the table. Cutting the outline (two cuts across the layer, either side of the moving cube's cap, or
of the socket for plug) frees a flap (`info["flap_free"]`); it stays stuck in place until the left
hand takes hold of it and lifts it off, which exposes the bone. For unplug the cube is a press fit in the
bone (`info["cube_tight"]`): only the bone it would slide through on the way out along its axis (round its
sides and in its cones' path) has to go, drilled with the angled drill that lies on a stand beside the bone
and bores in through the bone's side face (`info["bone_cut"]` counts cells; each costs a little reward). The
bone hides the roots, so the drill goes by feel: if the bit comes within 0.2 mm of a cube the cube is broken
(`info["cube_broken"]`, -5 reward, no success). Once the bone is gone the cube stays seated until both right
fingers hold it. Episodes are 2000 steps long with gum (1500 without).
plug: the moving cube starts in a tray (a small bone block with a socket ready for it, at the same
lean), moved by up to `start_offset` along the table.

Any contact of the robot or the moving cube with the straight cube counts: `info["touched_other"]`
latches true, each contact step costs 1, and an episode with contact cannot succeed.
`info["second_moved"]` is how far the straight cube has been pushed (also penalised; must stay under
3 mm). "obj" below always means the angled (moving) cube, "second cube" the straight one.

plug:   success within 6 mm and 0.1 rad of the leaning seated pose.
unplug: both cubes start plugged in. Success: every cone tip of the moving cube at least 1 cm above
        the bone top.
Reward: dense progress term plus 10 on success (which ends the episode); 50 Hz.
"""
from __future__ import annotations

import dataclasses
import os
import re
import shutil
from pathlib import Path

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .geometry import Geometry, _centerline, _fmt, cone_segments, object_geoms

ALOHA_GEOMETRY = dict(cube_half=0.02, cone_length=0.035, cone_base_radius=0.0065, cone_tip_radius=0.001,
                      socket_half=0.035, wall=0.004, density=600.0)
CACHE = Path.home() / ".cache" / "cone_cube_env" / "aloha_assets"
FINGERTIP = np.array([0.0782, 0.0, -0.0014])   # fingertip pad centre in each finger body's frame (x along the finger)
TILT = np.deg2rad(60)
GUM_CELL = 0.005         # gum cell size
BLADE_LEN = 0.055        # scalpel blade, below its handle
HANDLE_HALF = 0.04       # scalpel handle half length (8 cm handle)
STAND_TOP = 0.065        # top of the scalpel stand on the table; the scalpel's collar rests on it
STAND_XY = (-0.28, 0.34) # where the stand is (world): in front of the bone, beside the drill, in the left arm's reach
DRILL_LEN = 0.085        # bone drill (an angled handpiece): bit sticking out sideways (+y) from its handle's head
DRILL_STAND_TOP = 0.06   # its stand, in front of the bone: the drill lies on it, handle along x, bit toward the bone
DRILL_XY = {1: (-0.12, 0.34), -1: (-0.12, 0.66)}   # its stand: in front of the bone (bit +y) or behind it (bit -y)
TILT_LEFT = np.deg2rad(90)
GUM_THICK = 0.006        # gum layer over the cubes and on the bone face
GUM_TOP = 0.018          # gum layer on the bone top, round the cubes' feet
BAND_HALF = 0.031        # half its width across the bone (3 mm past each side of the bone: room for fingers)
TRAY_XY = (0.12, 0.62)   # plug: where the cube starts, in a tray (world, its seat's middle)
TRAY_H = 0.045           # the tray's height
BONE_H = 0.09            # the bone's height (its top above the table)
ACUTE_SINK = 0.016       # the leaning cube sits this far down its own axis in a slanted pocket in the bone
STRAIGHT_SINK = 2 * BONE_H / round(BONE_H / 0.007)   # the straight cube sits two bone cells deep in a pocket
CUBE_TOUCH = 0.0002      # m: the drill bit this close to a cube has touched it: the cube is broken (episode fails)
FAR = np.array([0.0, 0.05, 0.6])   # somewhere out of everything's way (world)
GRIP_U = -0.012          # the right hand grips a cube this far back of its centre (its fingers clear the bone)


def _quat_mul(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def _axis_quat(axis, angle):
    out = np.zeros(4)
    mujoco.mju_axisAngle2Quat(out, np.asarray(axis, float), angle)
    return out


def quat_angle(q1, q2) -> float:
    return float(2 * np.arccos(np.clip(abs(np.dot(q1, q2)), 0.0, 1.0)))


def _box_halfspaces(centre, yaw, u, v, z):
    """Half-spaces A x <= b (station frame) of a box spanning u, v (in a frame turned by yaw about centre) and z."""
    eu = np.array([np.cos(yaw), np.sin(yaw), 0.0])
    ev = np.array([-np.sin(yaw), np.cos(yaw), 0.0])
    ez = np.array([0.0, 0.0, 1.0])
    c = np.array([centre[0], centre[1], 0.0])
    A, b = [], []
    for e, (lo, hi) in ((eu, u), (ev, v), (ez, z)):
        A += [e, -e]
        b += [hi + e @ c, -lo - e @ c]
    return np.array(A), np.array(b)


def _polytope_vertices(A, b):
    """Corners of the convex polytope A x <= b (every three planes that meet inside it)."""
    from itertools import combinations
    pts = []
    for i, j, k in combinations(range(len(A)), 3):
        M = A[[i, j, k]]
        if abs(np.linalg.det(M)) < 1e-9:
            continue
        x = np.linalg.solve(M, b[[i, j, k]])
        if np.all(A @ x <= b + 1e-9) and not any(np.allclose(x, q, atol=1e-7) for q in pts):
            pts.append(x)
    return np.array(pts)


class Station:
    """Pose of the bone + cubes assembly in the world. The bone is an upright block on the table and the
    cubes sit on its top, cones down into it. Station frame: x points down into the bone (its top is the
    plane x = cube_half), y runs along the bone top (the cubes side by side), z across it; the bone top
    is `height` above the table and centred on (`pos` x, y) across its width."""

    def __init__(self, g: Geometry, pos=(0.0, 0.5), yaw=-np.pi / 2, height=None, ymid=None):
        h = g.cube_half
        self.g, self.yaw = g, yaw
        ymid = sum(g.socket_y) / 2 if ymid is None else ymid
        self.height = BONE_H if height is None else height
        down = _axis_quat([0, 1, 0], np.pi / 2)                 # local x -> world -z, local z -> world +x
        self.quat = _quat_mul(_axis_quat([0, 0, 1], yaw), down)
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, self.quat)
        self.R = R.reshape(3, 3)
        # local (h, ymid, h) is the middle of the bone top; put it at (pos, height)
        self.pos = np.r_[pos[0], pos[1], self.height] - self.R @ np.array([h, ymid, h])
        self.pos = np.asarray(self.pos, float)

    def to_world(self, p_local):
        return self.pos + self.R @ np.asarray(p_local, float)

    def to_local(self, p_world):
        return self.R.T @ (np.asarray(p_world, float) - self.pos)

    def seated(self):
        return self.to_world(self.g.seated_pos()), self.quat.copy()


BONE_WIDTH = 0.056       # across the bone top (world x): narrow enough for the left hand to span its gum


def bone_cells(g: Geometry, cell: float = 0.007, depth=None, y_range=None, width: float = BONE_WIDTH):
    """The bone as a grid of small boxes (station frame): x in [h, h + depth] (down from its top), y along it,
    z across it, centred on the cubes. Returns (centres (n, 3), half size (3,))."""
    h = g.cube_half
    depth = BONE_H if depth is None else depth
    y0, y1 = g.socket_y if y_range is None else y_range
    lo = np.array([h, y0, h - width / 2])
    hi = np.array([h + depth, y1, h + width / 2])
    n = np.maximum(1, np.round((hi - lo) / cell)).astype(int)
    size = (hi - lo) / n
    axes = [lo[i] + size[i] * (np.arange(n[i]) + 0.5) for i in range(3)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3), size / 2


def _inertial(g: Geometry) -> str:
    """Explicit mass and inertia (gym-aloha's scene does not derive them from geoms).
    Cube plus four cones (approximated as straight solid cones), at the cube's centre."""
    side = 2 * g.cube_half
    m_cube = g.density * side ** 3
    r0, r1, L = g.cone_base_radius, g.cone_tip_radius, g.cone_length
    m_cones = 4 * g.density * np.pi * L * (r0 * r0 + r0 * r1 + r1 * r1) / 3
    m = m_cube + m_cones
    reach = g.cube_half + L / 3                       # rough lever arm of the cone mass
    i_cube = m_cube * side ** 2 / 6
    i = i_cube + m_cones * (reach ** 2 + (g.cube_half - r0) ** 2)
    return f'<inertial pos="0 0 0" mass="{m:.5f}" diaginertia="{i:.3e} {i:.3e} {i:.3e}"/>'


def scalpel_rest():
    """Scalpel pose standing in its stand: handle up, blade down into the stand's slot."""
    return np.array([STAND_XY[0], STAND_XY[1], STAND_TOP + 0.003 + HANDLE_HALF]), np.array([1.0, 0, 0, 0])


def scalpel_xml() -> str:
    """A scalpel standing upright in a stand on the table. The handle (with a collar that rests on the
    stand's rim) is solid; the blade collides only with gum (bit 4), so it cuts gum and nothing else
    and slides into the stand's slot."""
    x, y = STAND_XY
    pos, _ = scalpel_rest()
    hs, lip = 0.016, 0.003
    stand = [f'<geom name="stand" type="box" pos="{x} {y} {STAND_TOP / 2}" size="{hs} {hs} {STAND_TOP / 2}" rgba="0.35 0.35 0.4 1"/>']
    for k, (dx, dy, sx, sy) in enumerate([(hs, 0, 0.002, hs), (-hs, 0, 0.002, hs), (0, hs, hs, 0.002), (0, -hs, hs, 0.002)]):
        stand.append(f'<geom name="stand_lip{k}" type="box" pos="{x + dx} {y + dy} {STAND_TOP + lip}" size="{sx} {sy} {lip}" rgba="0.35 0.35 0.4 1"/>')
    return "\n        ".join(stand) + f"""
        <body name="scalpel" pos="{_fmt(pos)}">
            <freejoint name="scalpel_free"/>
            <inertial pos="0 0 -0.01" mass="0.03" diaginertia="2e-5 2e-5 2e-6"/>
            <geom name="handle" type="box" size="0.006 0.006 {HANDLE_HALF}" condim="4" friction="2 0.05 0.001" rgba="0.2 0.5 0.75 1"/>
            <geom name="collar" type="box" pos="0 0 {-HANDLE_HALF}" size="0.012 0.012 0.003" condim="4" friction="1 0.05 0.001" rgba="0.2 0.5 0.75 1"/>
            <geom name="blade" type="box" pos="0 0 {-HANDLE_HALF - 0.003 - BLADE_LEN / 2}" size="0.004 0.0008 {BLADE_LEN / 2}" contype="4" conaffinity="0" margin="0.002" gap="0.002" rgba="0.85 0.87 0.9 1"/>
            <site name="blade_tip" pos="0 0 {-HANDLE_HALF - 0.003 - BLADE_LEN}" size="0.002"/>
        </body>"""


def drill_rest(side: int = 1, bit_len: float = DRILL_LEN):
    """Drill pose lying on its stand: handle along world x, bit pointing at the bone (side 1: from the front,
    along +y; side -1: from behind, along -y, the drill turned half round). A longer bit than DRILL_LEN: the
    stand is that much further from the bone."""
    x, y = DRILL_XY[side]
    y = y - side * (bit_len - DRILL_LEN)
    return np.array([x, y, DRILL_STAND_TOP + 0.006]), (np.array([1.0, 0, 0, 0]) if side == 1 else np.array([0, 0, 0, 1.0]))


DRILL_HEAD = HANDLE_HALF - 0.008
BIT_R = 0.0025                       # the bur's radius
LEASH = 0.015          # how far an arm's mocap target may run ahead of its hand (limits the push)
FEEL_ZONE = 0.0015                   # the hand feels a cube's hard surface from this far     # where the bit comes out of the handle (handle frame x)


def drill_xml(side: int = 1, bit_len: float = DRILL_LEN) -> str:
    """A bone drill lying on a stand beside the bone: an angled handpiece, its handle along x and its bit
    sideways, so it bores into the bone's side face and never needs to go through a cube. The bit cuts bone
    (bit 2) and nothing else; touching a cube with it breaks the cube (see `cube_broken`)."""
    x, y = DRILL_XY[side]
    y = y - side * (bit_len - DRILL_LEN)
    pos, quat = drill_rest(side, bit_len)
    top = DRILL_STAND_TOP
    # a ridge narrower than the handle, so the fingers close on the handle's sides above it
    stand = f'<geom name="dstand" type="box" pos="{x} {y} {top / 2}" size="0.035 0.0035 {top / 2}" rgba="0.35 0.35 0.4 1"/>'
    stand += f'\n        <geom name="dstand_foot" type="box" pos="{x} {y} 0.01" size="0.035 0.02 0.01" rgba="0.35 0.35 0.4 1"/>'
    return stand + f"""
        <body name="drill" pos="{_fmt(pos)}" quat="{_fmt(quat)}">
            <freejoint name="drill_free"/>
            <inertial pos="0 0 0" mass="0.03" diaginertia="2e-5 2e-5 2e-5"/>
            <geom name="drill_handle" type="box" size="{HANDLE_HALF} 0.006 0.006" condim="6" friction="2 0.3 0.02" rgba="0.85 0.55 0.15 1"/>
            <geom name="drill_head" type="box" pos="{DRILL_HEAD} 0.008 0" size="0.008 0.004 0.008" condim="4" friction="1 0.05 0.001" rgba="0.85 0.55 0.15 1"/>
            <geom name="bit" type="cylinder" pos="{DRILL_HEAD} {0.012 + bit_len / 2} 0" quat="0.70710678 -0.70710678 0 0" size="{BIT_R} {bit_len / 2}" contype="2" conaffinity="0" margin="0.002" gap="0.002" rgba="0.7 0.72 0.75 1"/>
            <site name="drill_tip" pos="{DRILL_HEAD} {0.012 + bit_len} 0" size="0.002"/>
        </body>"""


def build_aloha_xml(g: Geometry, st: Station, second_cube: bool = False, solid: bool = False,
                    gum: np.ndarray | None = None, gum_half: float = 0.0025, sheets=(), flap=(),
                    flap_boxes=(), flap_contype: int = 3, tray=None, tight=None, drill_side: int = 1,
                    bone=None, extra_assets: str = "", extra_bodies: str = "", drill_len: float = DRILL_LEN,
                    object_body: str | None = None, target_body: str | None = None) -> Path:
    """Write the ALOHA + cone-cube scene next to a copy of gym-aloha's assets; return its path. `bone` (cell
    centres in the station frame, half size) replaces the default block; `extra_assets` and `extra_bodies`
    are added to the scene's assets and world (both empty by default: the scene is then as before)."""
    from gym_aloha.constants import ASSETS_DIR

    CACHE.mkdir(parents=True, exist_ok=True)
    for f in Path(ASSETS_DIR).iterdir():
        if not (CACHE / f.name).exists():
            shutil.copy(f, CACHE / f.name)

    meshes = "\n        ".join(f'<mesh name="cone_{k}" vertex="{_fmt(v)}"/>' for k, v in enumerate(cone_segments(g)))
    meshes += "".join(f'\n        <mesh name="gum_sheet{k}" vertex="{_fmt(v)}"/>' for k, v in enumerate(sheets))
    meshes += extra_assets
    flap_body, flap_eq = "", ""
    if len(flap):
        # The part of the gum inside the outline cut: a body of its own, welded in place (it is part of the
        # sheet) until the outline is cut all the way round; then it is loose. It is drawn with the meshes and
        # collides with boxes round them; collisions are switched off at start-up and on when it comes loose. The right gripper's fingers go through it (they grip the cube in it).
        from scipy.spatial import ConvexHull
        hulls = [ConvexHull(v) for v in flap]
        vol = np.array([hh.volume for hh in hulls])
        com = sum(v.mean(0) * w for v, w in zip(flap, vol)) / vol.sum()     # the body's frame: at its centre
        meshes += "".join(f'\n        <mesh name="gum_flap{k}" vertex="{_fmt(v - com)}"/>' for k, v in enumerate(flap))
        mass = 1000.0 * vol.sum()                       # soft tissue
        ext = np.ptp(np.vstack(flap), axis=0)
        inertia = mass / 12 * np.array([ext[1] ** 2 + ext[2] ** 2, ext[0] ** 2 + ext[2] ** 2, ext[0] ** 2 + ext[1] ** 2])
        geoms = "".join(f'\n            <geom name="gum_flap{k}" type="mesh" mesh="gum_flap{k}" contype="0" conaffinity="0" '
                        f'group="1" rgba="0.86 0.42 0.52 1"/>' for k in range(len(flap)))
        geoms += "".join(f'\n            <geom name="gum_flap_box{k}" type="box" pos="{_fmt(c - com)}" quat="{_fmt(q)}" size="{_fmt(hs)}" '
                         f'contype="{flap_contype}" conaffinity="1" condim="4" friction="1 0.02 0.001" group="3" rgba="0.86 0.42 0.52 0"/>'
                         for k, (c, q, hs) in enumerate(flap_boxes))
        flap_body = f"""<body name="gum_flap" pos="{_fmt(com)}">
            <freejoint name="gum_flap_free"/>
            <inertial pos="0 0 0" mass="{mass:.6f}" diaginertia="{' '.join(f'{v:.3e}' for v in np.maximum(inertia, 1e-9))}"/>{geoms}
        </body>"""
        flap_eq = f'\n        <weld name="gum_flap_hold" body1="gum_flap" anchor="{_fmt(com)}" solref="0.005 1" solimp="0.95 0.99 0.001"/>'
        # The right hand and the cubes go through the flap's colliders (the flap's cells hold the cube until
        # it is cut free; once loose it is lifted off over the cube).
        right = [f"vx300s_right/{b}" for b in ("gripper_link", "gripper_prop_link", "left_finger_link", "right_finger_link", "wrist_link")]
        right += ["object"] + (["object2"] if second_cube else [])
        flap_eq += "\n    </equality>\n    <contact>" + "".join(
            f'\n        <exclude body1="gum_flap" body2="{b}"/>' for b in right) + "\n    </contact>\n    <equality>"
    walls = ""
    if solid:
        # Bone: a hard block of cells that the cone cubes (bit 2), the gum flap and the arms (bit 8) collide
        # with; the sockets are drilled (cells switched off) once, at start-up, and the drill bores holes in it
        # at run time. Gum: soft cells over the cubes and the bone that the cubes and the right hand's fingers
        # collide with (bit 4); the scalpel cuts them.
        centres, half = bone_cells(g) if bone is None else bone
        walls = "\n        ".join(
            f'<geom name="bone{i}" type="box" pos="{_fmt(st.to_world(c))}" quat="{_fmt(st.quat)}" size="{_fmt(half)}" '
            f'contype="0" conaffinity="10" solref="0.005 1" solimp="0.95 0.99 0.001" rgba="0.95 0.92 0.82 0.16"/>'
            for i, c in enumerate(centres))
        if gum is not None:
            walls += "\n        " + "\n        ".join(
                f'<geom name="gum{i}" type="box" pos="{_fmt(st.to_world(c))}" quat="{_fmt(st.quat)}" size="{gum_half} {gum_half} {gum_half}" '
                f'contype="0" conaffinity="4" solref="0.01 1" solimp="0.9 0.95 0.001" group="3" rgba="0.92 0.45 0.55 0"/>'
                for i, c in enumerate(gum))
            # What is seen: the gum as one continuous sheet (the cells above are its hidden contact model).
            walls += "".join(
                f'\n        <geom name="gum_sheet{k}" type="mesh" mesh="gum_sheet{k}" contype="0" conaffinity="0" '
                f'group="1" rgba="0.86 0.42 0.52 1"/>' for k in range(len(sheets)))
    walls += extra_bodies
    seat_pos, seat_quat = st.seated()
    # The drill locks in the left hand while its fingers hold it (set and switched at run time).
    drill_eq = ('\n        <weld name="drill_hold" body1="vx300s_left/gripper_link" body2="drill" active="false" '
                'solref="0.005 1" solimp="0.95 0.99 0.001"/>') if solid else ""
    if tight is not None:
        # Unplug: the cube is a press fit in the bone; this holds it until the bone round its cones is drilled.
        body, pos, quat = tight
        flap_eq += (f'\n        <weld name="cube_tight" body1="world" body2="{body}" relpose="{_fmt(pos)} {_fmt(quat)}" '
                    f'solref="0.005 1" solimp="0.95 0.99 0.001"/>')
    focus = st.to_world([g.cube_half, sum(g.socket_y) / 2, g.cube_half]) + [0.03, -0.04, -0.02]
    tray_body = ""
    if tray is not None:
        # Plug: the cube starts in a tray, a small block of the same bone with a socket ready for it.
        origin, cells, quat, half = tray
        tray_body = f'<body name="tray" pos="{_fmt(origin)}">' + "".join(
            f'\n            <geom name="tray{i}" type="box" pos="{_fmt(c)}" quat="{_fmt(quat)}" size="{_fmt(half)}" '
            f'contype="0" conaffinity="10" solref="0.005 1" solimp="0.95 0.99 0.001" rgba="0.8 0.78 0.72 0.35"/>'
            for i, c in enumerate(cells)) + "\n        </body>"
    second = ""
    if second_cube:
        pos2, quat2 = st.to_world(g.second_pos()), st.quat
        second = f"""<body name="object2" pos="{_fmt(pos2)}" quat="{_fmt(quat2)}" childclass="cone_cube">
            <freejoint name="object2_free"/>
            {_inertial(g)}
            {object_geoms(g, "second_", True, "0.25 0.45 0.85 1", "0.55 0.75 0.95 1")}
        </body>"""
    xml = f"""<mujoco>
    <include file="scene.xml"/>
    <include file="vx300s_dependencies.xml"/>
    <size memory="256M"/>
    <asset>
        {meshes}
    </asset>
    <default>
        <default class="cone_cube">
            <!-- torsional friction 0.03: a two-finger pinch resists twisting about its own axis -->
            <geom contype="7" conaffinity="1" condim="4" friction="1 0.03 0.0001" solimp="0.95 0.99 0.001" solref="0.01 1" density="{g.density}"/>
        </default>
    </default>
    <equality>
        <weld body1="mocap_left" body2="vx300s_left/gripper_link" relpose="0 0 0 1 0 0 0" solref="0.01 1" solimp="0.95 0.99 0.001"/>
        <weld body1="mocap_right" body2="vx300s_right/gripper_link" relpose="0 0 0 1 0 0 0" solref="0.01 1" solimp="0.95 0.99 0.001"/>{flap_eq}{drill_eq}
    </equality>
    <worldbody>
        <include file="vx300s_left.xml"/>
        <include file="vx300s_right.xml"/>
        <body mocap="true" name="mocap_left" pos="-0.31718881 0.5 0.29525084"/>
        <body mocap="true" name="mocap_right" pos="0.31718881 0.49999888 0.29525084"/>
        {walls}
        {scalpel_xml()}
        {drill_xml(drill_side, drill_len) if solid else ""}
        {tray_body}
        <body name="station_focus" pos="{_fmt(focus)}"/>
        <camera name="station" pos="{_fmt(focus + [-0.22, 0.24, 0.21])}" mode="targetbody" target="station_focus" fovy="50"/>
        <body name="object" pos="{_fmt(seat_pos)}" quat="{_fmt(seat_quat)}" childclass="cone_cube">
            <freejoint name="object_free"/>
            {object_body if object_body is not None else _inertial(g) + chr(10) + "            " + object_geoms(g, "", True, "0.85 0.45 0.15 1", "0.95 0.75 0.2 1")}
        </body>
        {second}
        <body name="target" mocap="true" pos="{_fmt(seat_pos)}" quat="{_fmt(seat_quat)}">
            {target_body if target_body is not None else object_geoms(g, "target_", False, "0.2 0.8 0.4 0.2", "0.2 0.8 0.4 0.2")}
        </body>
        {flap_body}
    </worldbody>
    <actuator>
        <position ctrllimited="true" ctrlrange="0.021 0.057" joint="vx300s_left/left_finger" kp="800" user="1"/>
        <position ctrllimited="true" ctrlrange="-0.057 -0.021" joint="vx300s_left/right_finger" kp="800" user="1"/>
        <position ctrllimited="true" ctrlrange="0.021 0.057" joint="vx300s_right/left_finger" kp="800" user="1"/>
        <position ctrllimited="true" ctrlrange="-0.057 -0.021" joint="vx300s_right/right_finger" kp="800" user="1"/>
    </actuator>
</mujoco>
"""
    # One file per scene, so environments built at the same time (other processes) cannot clash.
    import hashlib
    path = CACHE / f"aloha_cone_cube_{hashlib.sha1(xml.encode()).hexdigest()[:12]}.xml"
    if not path.exists():
        tmp = path.with_suffix(f".{os.getpid()}.tmp")
        tmp.write_text(xml)
        tmp.replace(path)
    return path


class AlohaPlugEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}
    grip_tilt = TILT        # the right gripper's tilt down from level (90 degrees less the cube's lean)
    bit_len = DRILL_LEN     # the drill's bit
    tray_h = TRAY_H         # plug: the tray's height

    def __init__(self, task: str = "plug", render_mode: str | None = None, geometry: Geometry | None = None,
                 max_step: float = 0.01, start_gap=(0.02, 0.05), start_offset: float = 0.02,
                 start_yaw_deg: float = 15.0, second_cube: bool = True, which: str = "first",
                 acute_deg: float = 30.0, block: str = "solid", gum: bool = True, width: int = 640, height: int = 480, camera: str = "station"):
        assert task in ("plug", "unplug"), task
        assert which in ("first", "second") and (second_cube or which == "first"), which
        # The cubes stand in the bone: there is no hollow-socket version of the upright layout.
        assert block == "solid", "AlohaPlugEnv has only the solid bone (block='solid')"
        self.which, self.solid, self.gum = which, block == "solid", gum
        self.max_steps = (2000 if gum else 1500) if self.solid else 800   # cutting, lifting the flap and drilling take a while
        from gym_aloha.constants import DT, START_ARM_POSE

        self.task, self.second_cube = task, second_cube
        self.g = geometry or Geometry(**ALOHA_GEOMETRY)
        if second_cube != self.g.second_cube:
            self.g = dataclasses.replace(self.g, second_cube=second_cube)
        if second_cube and acute_deg and geometry is None:
            # Room in the socket for the leaning cones, and for the turned gripper's fingers beside it.
            self.g = dataclasses.replace(self.g, socket_extra=0.03, second_gap=0.06)
        # Turned so that the cubes stand side by side along world x, the moving one on the far side from the
        # right arm: it leans toward the straight cube, i.e. toward the right arm, along the right gripper's tilt.
        self.st = Station(self.g, yaw=-np.pi / 2 if which == "first" else np.pi / 2)
        self._layout(which, acute_deg)
        tray = None
        if task == "plug":
            cy, h = self.seat_local[1], self.g.cube_half
            self.tray_st = Station(self.g, pos=TRAY_XY, yaw=self.st.yaw, height=self.tray_h, ymid=cy)
            cells, half = bone_cells(self.g, depth=self.tray_h, y_range=(cy - 0.045, cy + 0.045))
            self._tray_origin = self.tray_st.to_world([h, cy, h])
            self.tray_seat = self.tray_st.to_world(self.seat_local)
            tray = (self._tray_origin, [self.tray_st.to_world(c) - self._tray_origin for c in cells], self.st.quat, half)
        # The drill comes from the side of the bone the cones bend toward (where the bone in their way is).
        self.drill_side = 1
        if task == "unplug" and self.solid:
            B = self._block_estimate()
            centre = self.st.to_world([self.g.cube_half, 0.0, self.g.cube_half])[1]
            self.drill_side = 1 if np.mean([self.st.to_world(b)[1] for b in B]) < centre else -1
        gum = self._gum_cells() if self.solid and self.gum else None
        pieces = self._gum_sheet() if gum is not None else []
        world = lambda A, b: np.array([self.st.to_world(v) for v in _polytope_vertices(A, b)])   # noqa: E731
        sheets = [world(A, b) for A, b, f, _ in pieces if not f]
        flap = [world(A, b) for A, b, f, _ in pieces if f]
        boxes = []
        for A, b, f, yaw in pieces:         # each flap piece's bounding box, in the frame it is a box in
            if not f:
                continue
            Rz = np.array([[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]])
            V = _polytope_vertices(A, b) @ Rz                 # into that frame
            lo, hi = V.min(0), V.max(0)
            boxes.append((self.st.to_world(Rz @ ((lo + hi) / 2)), _quat_mul(self.st.quat, _axis_quat([0, 0, 1], yaw)),
                          np.maximum((hi - lo) / 2, 1e-4)))
        self.model = mujoco.MjModel.from_xml_path(str(build_aloha_xml(
            self.g, self.st, second_cube, self.solid, gum, GUM_CELL / 2, sheets, flap, boxes,
            flap_contype=1 if task == "unplug" else 3, tray=tray,
            tight=("object2" if which == "second" else "object", self.seat_pos, self.seat_quat)
            if task == "unplug" and self.solid else None, drill_side=self.drill_side,
            bone=self._bone_grid(), extra_assets=self._scene_xml()[0], extra_bodies=self._scene_xml()[1],
            drill_len=self.bit_len, object_body=self._object_xml()[0], target_body=self._object_xml()[1])))
        self.incisions: list = []          # cut lines on the fixed sheet, world (start, end) pairs
        self.incisions_flap: list = []     # and on the flap, in the flap's frame
        self._blade_prev = None
        self.flap_free, self._has_flap = False, False
        self._flap_verts0 = np.vstack(flap) if flap else np.zeros((0, 3))
        self.data = mujoco.MjData(self.model)
        self.n_sub = int(round(DT / self.model.opt.timestep))
        self.start_arm_pose = np.array(START_ARM_POSE)
        self.max_step, self.start_gap, self.start_offset = max_step, start_gap, start_offset
        self.start_yaw = np.deg2rad(start_yaw_deg)
        self.render_mode, self.width, self.height, self.camera = render_mode, width, height, camera
        self._renderer = None

        self.action_space = spaces.Box(-1.0, 1.0, (9,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (37 if second_cube else 30,), np.float64)

        m = self.model
        self._mocap_r = m.body("mocap_right").mocapid[0]
        self._mocap_l = m.body("mocap_left").mocapid[0]
        self._hand_r, self._hand_l = m.body("vx300s_right/gripper_link").id, m.body("vx300s_left/gripper_link").id
        self._mocap_t = m.body("target").mocapid[0]
        self._grip_body = m.body("vx300s_right/gripper_link").id
        self._obj_qadr = m.joint("object_free").qposadr[0]
        self._obj_vadr = m.joint("object_free").dofadr[0]
        self._finger_q = m.joint("vx300s_right/left_finger").qposadr[0]
        self._fingers = [m.body(f"vx300s_right/{s}_finger_link").id for s in ("left", "right")]
        self._blade_site = m.site("blade_tip").id
        self._fingers_l = [m.body(f"vx300s_left/{s}_finger_link").id for s in ("left", "right")]
        self._finger_q_l = m.joint("vx300s_left/left_finger").qposadr[0]
        self._scalpel_qadr = m.joint("scalpel_free").qposadr[0]
        self._scalpel_vadr = m.joint("scalpel_free").dofadr[0]
        self._scalpel_body = m.body("scalpel").id
        self._has_drill = self.solid
        self._tight_eq = m.equality("cube_tight").id if task == "unplug" and self.solid else None
        if self._has_drill:
            self._bit = m.geom("bit").id
            self._cube_bodies = {m.body("object").id} | ({m.body("object2").id} if second_cube else set())
            self._cube_geoms = [i for i in range(m.ngeom) if m.geom_bodyid[i] in self._cube_bodies]
            self._drill_eq = m.equality("drill_hold").id
            self._drill_body = m.body("drill").id
            self._grip_body_l = m.body("vx300s_left/gripper_link").id
            self._drill_qadr = m.joint("drill_free").qposadr[0]
            self._drill_site = m.site("drill_tip").id
        if second_cube:
            self._obj2_qadr = m.joint("object2_free").qposadr[0]
            self._obj2_vadr = m.joint("object2_free").dofadr[0]
            if which == "second":            # the robot moves the second cube; the first stays put
                self._obj_qadr, self._obj2_qadr = self._obj2_qadr, self._obj_qadr
                self._obj_vadr, self._obj2_vadr = self._obj2_vadr, self._obj_vadr
            self._other_body = m.body("object" if which == "second" else "object2").id
            self._table_body = m.body("table").id
        self._obj_body = m.body("object2" if second_cube and which == "second" else "object").id
        self._touched = False
        names = [m.geom(i).name or "" for i in range(m.ngeom)]
        mine = "second_" if which == "second" else ""
        other = "" if which == "second" else "second_"
        is_cube = lambda n, pre: n.startswith(pre + "cone") or n == pre + "cube"   # noqa: E731
        self._my_geoms = {i for i, n in enumerate(names) if is_cube(n, mine)}
        self._my_cones = {i for i, n in enumerate(names) if n.startswith(mine + "cone")}
        self._other_geoms = {i for i, n in enumerate(names) if second_cube and is_cube(n, other)}
        if task == "plug":
            self._tray_body = m.body("tray").id
            self._drill_tray()
        if self.solid:
            self._bone = np.array([i for i, n in enumerate(names) if n.startswith("bone")])
            self._bone_set = set(self._bone.tolist())
            self._gum = np.array([i for i, n in enumerate(names) if re.fullmatch(r"gum\d+", n)], dtype=int)
            self._gum_set = set(self._gum.tolist())
            self._gum_rgba = m.geom_rgba[self._gum].copy()
            self._gum_size = m.geom_size[self._gum].copy()
            # Bone is solid to the arms too (contact bit 8): no part of either arm goes through it.
            arm = [i for i in range(m.ngeom) if m.geom_contype[i] and (m.body(m.geom_bodyid[i]).name or "").startswith("vx300s")]
            m.geom_contype[arm] |= 8
            self._cutters = {m.geom("blade").id}
            self._drillers = {m.geom("bit").id}
            self.bone_cut = 0
            self._gum_mine = self._gum[self._gum_mine_mask] if len(self._gum) else self._gum
            self.gum_cut = 0
            self._has_flap = self.gum and "gum_flap" in [m.body(i).name for i in range(m.nbody)]
            if self._has_flap:
                self._flap_body = m.body("gum_flap").id
                self._flap_qadr = m.joint("gum_flap_free").qposadr[0]
                self._flap_eq = m.equality("gum_flap_hold").id
                self._flap_geoms = np.array([i for i in range(m.ngeom) if m.geom_bodyid[i] == self._flap_body
                                             and m.geom_contype[i]])
                self._flap_contype = m.geom_contype[self._flap_geoms].copy()
                m.geom_contype[self._flap_geoms] = 0
                m.geom_conaffinity[self._flap_geoms] = 0
                self._flap_graph()
            self._drill_sockets()
        # Cone tips in the cube's frame: base on the cone face corner, plus the end of the (curved) centreline.
        end = _centerline(self.g, np.array([self.g.cone_length]))[0][0]
        self._tips = np.array([[self.g.cube_half + end[0], y, z + end[2]] for y, z in self.g.corners()])
        self._home = None
        self._home = self._settle_home()

    def _layout(self, which: str, acute_deg: float):
        """Seat poses, in the station frame: the straight cube's and the moving (acute) cube's."""
        g = self.g
        self.acute = 0.0
        self.straight_local = None
        if self.second_cube:
            self.straight_local = (g.seated_pos() if which == "second" else g.second_pos()) + [STRAIGHT_SINK, 0, 0]
            mine_local = g.second_pos() if which == "second" else g.seated_pos()
            # Lean the moving cube so that its out direction swings toward the straight cube.
            toward = np.sign(self.straight_local[1] - mine_local[1])
            self.acute = -toward * np.deg2rad(acute_deg)
            # Its leading corner sits at the socket opening (the rest of the cube outside), with the
            # centre of its cone face in line with its slot.
            h, c, s_ = g.cube_half, np.cos(self.acute), np.sin(self.acute)
            self.seat_local = np.array([h - h * (c + abs(s_)), mine_local[1] - h * s_, h])
            # sunk ACUTE_SINK down its own axis into the bone (a slanted pocket)
            self.seat_local += ACUTE_SINK * np.array([c, s_, 0.0])
            self.seat2_pos, self.seat2_quat = self.st.to_world(self.straight_local), self.st.quat.copy()
        else:
            self.seat_local = g.seated_pos()
        self.seat_pos = self.st.to_world(self.seat_local)
        self.seat_quat = _quat_mul(self.st.quat, _axis_quat([0, 0, 1], self.acute))
        self.out_local = -np.array([np.cos(self.acute), np.sin(self.acute), 0.0])   # along its own axis
        self.out_dir = self.st.R @ self.out_local

    def _bone_grid(self):
        """The bone's cells (station frame centres, half size). A subclass can shape the bone here."""
        return bone_cells(self.g)

    def _scene_xml(self) -> tuple[str, str]:
        """Extra (assets, world bodies) for the scene; none here. A subclass can add to the scene here."""
        return "", ""

    def _object_xml(self) -> tuple:
        """(object body contents, target ghost contents) in place of the cone cube's; None: the cone cube."""
        return None, None

    def _gum_cells(self) -> np.ndarray:
        """Centres (station frame) of the gum cells. One sheet: a GUM_THICK cap over each plugged-in cube
        (its top and four sides, down to the bone top; cells inside a cube are removed at reset), joined by
        a GUM_TOP layer on the bone top round the cubes' feet, BAND_HALF either side of the cubes' middle.
        For plug the layer also covers the empty socket. Owner 0 (the moving cube's side: its cap, the
        layer) is on one cell lattice; owner 1 is the straight cube's cap."""
        h, t, c_ = self.g.cube_half, GUM_THICK, GUM_CELL
        lat = lambda o, a, b: [v for v in o + c_ * np.arange(np.floor((a - o) / c_) - 1,      # noqa: E731
                                                             np.ceil((b - o) / c_) + 2) if a <= v <= b]
        pts = []
        caps = [] if self.task == "plug" else [(0, self.seat_local, self.acute)]
        if self.second_cube:
            caps.append((1, self.straight_local, 0.0))
        origin = None
        zs = lat(c_ / 2, -t, 2 * h + t)
        for owner, centre, yaw in caps:
            c, s_ = np.cos(yaw), np.sin(yaw)
            corners = np.array([[centre[0] + c * x - s_ * y, centre[1] + s_ * x + c * y]
                                for x in (-h - t, h + t) for y in (-h - t, h + t)])
            lo, hi = corners.min(0), corners.max(0)
            floor = h + (STRAIGHT_SINK if owner == 1 else self._acute_floor())    # down into its pocket
            xs = np.arange(lo[0], floor, c_) + c_ / 2
            ys = np.arange(lo[1], hi[1], c_) + c_ / 2
            if owner == 0:
                origin = (xs[0], ys[0])
            for x in xs:
                for y in ys:
                    dx, dy = x - centre[0], y - centre[1]
                    u, v = c * dx + s_ * dy, -s_ * dx + c * dy          # in the cube's frame
                    if not (-h - t <= u <= h + t and abs(v) <= h + t and x <= floor - c_ / 2):
                        continue
                    deep = abs(u) < h - c_ and abs(v) < h - c_         # well inside the cube: no shell there
                    pts += [(x, y, z, owner) for z in zs if not (deep and c_ < z < 2 * h - c_)]
        YL, YR, Y0, Y1 = self._band()
        ox, oy = origin if origin is not None else (h - c_ / 2, Y0 + c_ / 2)
        for x in lat(ox, h - GUM_TOP, h - c_ / 2):                       # on the bone top
            for y in lat(oy, YL, YR):
                pts += [(x, y, z, 0) for z in lat(c_ / 2, h - BAND_HALF, h + BAND_HALF)]
        pts = np.array(pts)
        key = np.round(pts[:, :3] / (c_ / 2)).astype(int)
        _, first = np.unique(key, axis=0, return_index=True)
        pts = pts[np.sort(first)]
        self._gum_mine_mask = pts[:, 3] == 0          # the moving cube's side of the sheet (owner 0)
        self._gum_local = pts[:, :3]
        return pts[:, :3]

    def _acute_floor(self) -> float:
        """How deep the leaning cube's lowest corner is in the bone (station x below the bone top)."""
        return ACUTE_SINK * abs(np.cos(self.acute)) if self.second_cube else 0.0

    def _cone_points(self):
        """Points (cube frame) along the four cones' centrelines, with the cone radius there."""
        from .geometry import _centerline
        g, h = self.g, self.g.cube_half
        S = np.linspace(0, g.cone_length, 12)
        cl = _centerline(g, S)[0]
        P, rad = [], []
        for yc, zc in g.corners():
            for sv, q in zip(S, cl):
                P.append([h + q[0], yc + q[1], zc + q[2]])
                rad.append(g.cone_base_radius + (g.cone_tip_radius - g.cone_base_radius) * sv / g.cone_length)
        return np.array(P), np.array(rad)

    def _sweep_out(self, n: int = 30):
        """The moving cube (its corners and cone points, with radii; station frame) at steps along its way
        out of the seat, along its own axis, until its cone tips are 1 cm clear of the bone."""
        g, h = self.g, self.g.cube_half
        P, rad = self._cone_points()
        box = np.array([[u, v, z] for u in np.linspace(-h, h, 7) for v in np.linspace(-h, h, 7) for z in np.linspace(-h, h, 7)])
        P, rad = np.vstack([P, box]), np.r_[rad, np.zeros(len(box))]
        c, s_ = np.cos(self.acute), np.sin(self.acute)
        Rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1]])
        L = (g.cone_extent + h + 0.01) / max(c, 0.5)
        for k in np.linspace(0.0, L, n):
            yield P @ Rz.T + self.seat_local + k * self.out_local, rad      # cube frame: centred

    def _plug_extent(self):
        """Plug: the y range (station frame) of the gum layer on the bone top that the cube and its cones
        pass through on their way in along its axis."""
        if hasattr(self, "_plug_ext"):
            return self._plug_ext
        h = self.g.cube_half
        ys = []
        for W, rad in self._sweep_out():
            hit = (W[:, 0] + rad >= h - GUM_TOP) & (W[:, 0] - rad <= h)
            ys += list(W[hit, 1] - rad[hit]) + list(W[hit, 1] + rad[hit])
        self._plug_ext = (min(ys) - 0.0015, max(ys) + 0.0015)
        return self._plug_ext

    def _block_estimate(self) -> np.ndarray:
        """Unplug: centres of the bone cells the cones sweep through on the way out (estimated here, before
        the model exists; `_bone_block` is the exact set)."""
        cells, half = self._bone_grid()
        hit = np.zeros(len(cells), bool)
        for W, rad in self._sweep_out(14):
            for w, r in zip(W, rad):
                hit |= np.all(np.abs(cells - w) <= half + r + 0.001, axis=1)
        return cells[hit]

    def _band(self):
        """The gum layer on the bone top: its y range (YL, YR; round both cubes) and the flap's (Y0, Y1),
        station frame. Plug: the flap is the layer over the socket (`_plug_extent`). Unplug: it is the
        moving cube's cap with the layer round it and over the bone that has to be drilled for its way out."""
        if hasattr(self, "_band_ext"):
            return self._band_ext
        h, t = self.g.cube_half, GUM_THICK
        if self.task == "plug":
            Y0, Y1 = self._plug_extent()
        else:
            c, s_ = abs(np.cos(self.acute)), abs(np.sin(self.acute))
            reach, cy = (h + t) * (c + s_), self.seat_local[1]
            B = self._block_estimate()
            Y0 = min(cy - reach, B[:, 1].min() - 0.007) - 0.003
            Y1 = max(cy + reach, B[:, 1].max() + 0.007) + 0.003
        ys = [Y0, Y1]
        if self.second_cube:
            ys += [self.straight_local[1] - h - t, self.straight_local[1] + h + t]
        self._band_ext = (min(ys) - 0.012, max(ys) + 0.012, Y0, Y1)
        return self._band_ext

    def _flap_region(self):
        """The flap: the part of the moving cube's side of the sheet between the two outline cuts across the
        layer (y in [Y0, Y1]): for unplug the cube's cap with the layer round it, for plug the layer over
        the socket. As half-spaces (station frame) plus a test on a point."""
        _, _, Y0, Y1 = self._band()
        inside = lambda p: Y0 <= p[1] <= Y1     # noqa: E731
        return (np.array([[0, 1.0, 0], [0, -1.0, 0]]), np.array([Y1, -Y0])), inside

    def _gum_sheet(self):
        """The gum as convex pieces (A x <= b in the station frame, part of the flap?, yaw of the frame they
        are boxes in) that together make the one sheet. Same extent as the cells."""
        if hasattr(self, "_sheet_pieces"):
            return self._sheet_pieces
        h, t = self.g.cube_half, GUM_THICK
        bone = (np.array([[1.0, 0, 0]]), np.array([h]))                  # not into the bone
        pieces, solids = [], []

        def split(A, b):                         # the flap part and the fixed rest, along the outline
            (Af, bf), _ = self._flap_region()
            out = [(np.vstack([A, Af]), np.r_[b, bf], True, 0.0)]
            for k in range(len(Af)):
                out.append((np.vstack([A, -Af[k:k + 1], Af[:k]]), np.r_[b, -bf[k], bf[:k]], False, 0.0))
            return out

        caps = [] if self.task == "plug" else [(0, self.seat_local, self.acute)]
        if self.second_cube:
            caps.append((1, self.straight_local, 0.0))
        for owner, centre, yaw in caps:
            full, gap = (-h - t, h + t), (0.0015 if owner == 0 else 0.0)  # the flap clears the cube a little
            zf = (-t, 2 * h + t)
            front = h + t
            boxes = [((-h - t, -h - gap), full, zf),                                    # top
                     ((-h - gap, front), (h + gap, h + t), zf),                          # sides
                     ((-h - gap, front), (-h - t, -h - gap), zf),
                     ((-h - gap, front), (-h - gap, h + gap), (2 * h + gap, 2 * h + t)),
                     ((-h - gap, front), (-h - gap, h + gap), (-t, -gap))]
            solids.append(_box_halfspaces(centre, yaw, (-h, h), (-h, h), (0.0, 2 * h)))
            floor = h + (STRAIGHT_SINK if owner == 1 else self._acute_floor())
            for u, v, z in boxes:
                A, b = _box_halfspaces(centre, yaw, u, v, z)
                pieces.append((np.vstack([A, bone[0]]), np.r_[b, floor], owner == 0, yaw))
        YL, YR, Y0, Y1 = self._band()
        pieces += split(*_box_halfspaces([0, 0], 0.0, (h - GUM_TOP, h), (YL, YR), (h - BAND_HALF, h + BAND_HALF)))
        ok = lambda A, b: len(V := _polytope_vertices(A, b)) >= 4 and np.linalg.matrix_rank(V - V[0], 1e-6) == 3  # noqa: E731
        pieces = [pc for pc in pieces if ok(pc[0], pc[1])]
        self._sheet_pieces, self._sheet_solids = pieces, solids
        return pieces

    def _flap_graph(self):
        """Cell neighbours (6-connected) within the moving cube's gum, and which cells are flap / anchor /
        on the outline (the cells the scalpel has to cut)."""
        c = GUM_CELL
        idx = np.flatnonzero(self._gum_mine_mask)
        loc = self._gum_local[idx]
        _, inside = self._flap_region()
        flap = np.array([inside(p) for p in loc])
        key = {tuple(np.round((p - loc[0]) / c).astype(int)): k for k, p in enumerate(loc)}
        nbr = [[key[q] for dd in np.vstack([np.eye(3, dtype=int), -np.eye(3, dtype=int)])
                if (q := tuple(np.round((p - loc[0]) / c).astype(int) + dd)) in key] for p in loc]
        outline = flap & np.array([any(not flap[j] for j in nb) for nb in nbr])
        self._fg = dict(geoms=self._gum[idx], flap=flap, nbr=nbr, outline=outline)

    def _check_flap(self):
        """Is the flap cut free (no uncut cell of it joined, through uncut cells, to the anchor)? Then it is a
        loose piece; it still lies stuck where it is (wet tissue) until the left hand takes hold of it."""
        fg = self._fg
        alive = self.model.geom_conaffinity[fg["geoms"]] > 0
        seen = [k for k in range(len(alive)) if alive[k] and not fg["flap"][k]]
        reached = set(seen)
        while seen:
            k = seen.pop()
            for j in fg["nbr"][k]:
                if alive[j] and j not in reached:
                    reached.add(j)
                    seen.append(j)
        flap_alive = np.flatnonzero(alive & fg["flap"])
        if reached & set(flap_alive.tolist()):
            return
        m = self.model
        m.geom_conaffinity[fg["geoms"][flap_alive]] = 0     # that gum is now the loose flap body
        m.geom_contype[self._flap_geoms] = self._flap_contype   # touches the table, cubes, left hand (plug: bone)
        m.geom_conaffinity[self._flap_geoms] = 1
        self.flap_free = True

    def _peel_flap(self):
        """The cut-free flap comes away once both left fingers hold it."""
        m, d = self.model, self.data
        held = set()
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if self._flap_body in (b1, b2):
                held |= {b1, b2} & set(self._fingers_l)
        if len(held) == 2 and self._gripper_opening_left() < 0.9:
            d.eq_active[self._flap_eq] = 0

    @property
    def flap_pos(self) -> np.ndarray:
        return self.data.xpos[self._flap_body].copy()

    def flap_point(self, p_world0) -> np.ndarray:
        """Where a point of the flap, given where it was before it came loose, is now."""
        b = self._flap_body
        return self.data.xpos[b] + self.data.xmat[b].reshape(3, 3) @ (np.asarray(p_world0) - self.model.body_pos[b])

    def flap_grip0(self) -> np.ndarray:
        """Where to take hold of the flap (world, before it came loose); the left fingers close along world
        y, across the bone. Unplug: on the cap's two side faces, near the cube's top. Plug: on the edges of
        the layer over the socket, which stands 3 mm out past each side of the bone."""
        h = self.g.cube_half
        if self.task == "unplug":
            # up its axis until the fingertips (17 mm below) clear the gum layer on the bone top by 3 mm
            k = (self.st.height + GUM_TOP + 0.003 + 0.017 - self.seat_pos[2]) / max(self.out_dir[2], 0.5)
            return self.seat_pos + self.out_dir * float(np.clip(k, 0.012, h + GUM_THICK - 0.002))
        _, _, Y0, Y1 = self._band()
        return self.st.to_world([h - GUM_TOP / 2, (Y0 + Y1) / 2, h])

    def flap_drop(self) -> np.ndarray:
        """Where the grip point goes to set the flap down, on the table beside the bone's left end, out of the
        drill's way; the flap's lowest point ends 4 mm above the table."""
        return np.r_[-0.30, 0.52, self.flap_grip0()[2] - self.flap_extent()[0][2] + 0.004]

    def flap_extent(self) -> tuple[np.ndarray, np.ndarray]:
        """World bounding box of the flap as it was before it came loose."""
        return self._flap_verts0.min(0), self._flap_verts0.max(0)

    def _trace_incision(self):
        """Where the blade swept through the sheet since the last step, draw the cut on its surface."""
        tip = self.data.site_xpos[self._blade_site]
        axis = self.data.site_xmat[self._blade_site].reshape(3, 3)[:, 2]
        now = (self.st.to_local(tip), self.st.to_local(tip + axis * BLADE_LEN))
        prev, self._blade_prev = self._blade_prev, now
        if prev is None or np.linalg.norm(now[0] - prev[0]) < 1e-5:
            return
        quad = np.array([prev[0], now[0], now[1], prev[1]])
        h = self.g.cube_half
        solids = [(A, b) for A, b, _, _ in self._gum_sheet()] + self._sheet_solids
        for A, b, on_flap, _ in self._gum_sheet():
            for i in range(len(A)):
                n = A[i] / np.linalg.norm(A[i])
                sd = quad @ A[i] - b[i]
                pts = [quad[j] + (quad[(j + 1) % 4] - quad[j]) * sd[j] / (sd[j] - sd[(j + 1) % 4])
                       for j in range(4) if (sd[j] > 0) != (sd[(j + 1) % 4] > 0)]
                if len(pts) != 2:
                    continue
                p, d = pts[0], pts[1] - pts[0]
                lo, hi = 0.0, 1.0                                   # clip to this face of the piece
                for k in range(len(A)):
                    if k == i:
                        continue
                    num, den = b[k] - A[k] @ p, A[k] @ d
                    if abs(den) < 1e-12:
                        if num < -1e-9:
                            lo, hi = 1.0, 0.0
                        continue
                    if den > 0:
                        hi = min(hi, num / den)
                    else:
                        lo = max(lo, num / den)
                if hi - lo < 1e-6:
                    continue
                a, e = p + lo * d, p + hi * d
                out = (a + e) / 2 + n * 2e-4                      # an outside face, not one between pieces?
                if out[0] > h or any(np.all(A2 @ out < b2) for A2, b2 in solids):
                    continue
                seg = (self.st.to_world(a + n * 4e-4), self.st.to_world(e + n * 4e-4))
                if on_flap:
                    fb = self._flap_body
                    R, x = self.data.xmat[fb].reshape(3, 3), self.data.xpos[fb]
                    self.incisions_flap.append(tuple(R.T @ (q - x) for q in seg))
                else:
                    self.incisions.append(seg)

    def _contacting(self, cells, geoms, margin: float) -> set:
        """Cells (geom ids) within `margin` of any of `geoms` in the current state."""
        m, d = self.model, self.data
        old = m.geom_margin[cells].copy()
        m.geom_margin[cells] = margin
        mujoco.mj_forward(m, d)
        cs, gs, hit = set(cells.tolist()), set(geoms), set()
        for c in d.contact[:d.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            if g1 in cs and g2 in gs:
                hit.add(g1)
            elif g2 in cs and g1 in gs:
                hit.add(g2)
        m.geom_margin[cells] = old
        return hit

    def _drill_sockets(self):
        """Drill the sockets in the bone once, at start-up. Plug: the moving cube's socket is ready, the
        volume its cones sweep going in along its own (leaning) axis, with 1.5 mm clearance. Unplug: it is
        tight, only the cones' own shape (0.5 mm clearance); the bone the curved cones would sweep through
        on the way out along that axis (`_bone_block`) has to be drilled away at run time. The straight
        cube's socket is as for plug (it never moves)."""
        cones2 = {i for i in self._other_geoms if "cone" in (self.model.geom(i).name or "")}
        # the pocket the leaning cube's foot sits in, along its axis (room round it for the gum lining)
        pocket = self._sweep_cells(self._bone, self.seat_pos, self.seat_quat, self.out_dir, 14, GUM_THICK - 0.001, body=True)
        if self.task == "unplug":
            drilled = pocket | self._sweep_cells(self._bone, self.seat_pos, self.seat_quat, self.out_dir, 1, 0.0005)
            block = self._sweep_cells(self._bone, self.seat_pos, self.seat_quat, self.out_dir, 20, 0.0005) - drilled
        else:
            drilled, block = pocket | self._sweep_cells(self._bone, self.seat_pos, self.seat_quat, self.out_dir, 14, 0.0015), set()
        if self.second_cube:
            up = self.st.R @ np.array([-1.0, 0, 0])
            # its socket, and the pocket its foot sits in (room round it for the gum that lines it)
            drilled |= self._sweep_cells(self._bone, self.seat2_pos, self.seat2_quat, up, 14, 0.0015, cones2)
            h, t = self.g.cube_half, GUM_THICK
            lo = np.array([h, self.straight_local[1] - h - t, -t]) + 1e-4
            hi = np.array([h + STRAIGHT_SINK, self.straight_local[1] + h + t, 2 * h + t]) - 1e-4
            _, half = bone_cells(self.g)
            loc = np.array([self.st.to_local(self.model.geom_pos[i]) for i in self._bone])
            drilled |= set(self._bone[np.all((loc + half > lo) & (loc - half < hi), axis=1)].tolist())
            block -= drilled
        ids = np.array(sorted(drilled), dtype=int)
        self.model.geom_conaffinity[ids] = 0
        self.model.geom_rgba[ids, 3] = 0.0
        self.drilled = len(ids)
        self._bone_block = np.array(sorted(block), dtype=int)
        self._bone_aff0 = self.model.geom_conaffinity[self._bone].copy()
        self._bone_rgba0 = self.model.geom_rgba[self._bone].copy()

    def _sweep_cells(self, cells, pos, quat, direction, n, margin, cones=None, body=False) -> set:
        """Cells the cones of a cube touch (within `margin`) as it goes out of the seat (pos, quat) along
        `direction` until its tips are 1 cm clear (n steps; n = 1: only in the seat). With `cones` (the
        straight cube's), that cube is swept and the moving one is moved out of the way, else the other way."""
        d, g = self.data, self.g
        L = (g.cone_extent + g.cube_half + 0.01) / max(abs(direction[2]), 0.5)
        hit = set()
        for k in np.linspace(0.0, L, n) if n > 1 else [0.0]:
            if cones is None:
                self._place_object(pos + direction * k, quat)
                if self.second_cube:
                    d.qpos[self._obj2_qadr:self._obj2_qadr + 3] = FAR + [0.2, 0, 0]
            else:
                self._place_object(FAR, [1, 0, 0, 0])
                d.qpos[self._obj2_qadr:self._obj2_qadr + 3] = pos + direction * k
                d.qpos[self._obj2_qadr + 3:self._obj2_qadr + 7] = quat
            mine = (self._my_geoms - self._my_cones) if body else self._my_cones
            hit |= self._contacting(np.asarray(cells), mine if cones is None else cones, margin)
        return hit

    def _drill_tray(self):
        """Plug: the tray's socket, ready for the cube (as the bone's for plug)."""
        m = self.model
        self._tray = np.array([i for i in range(m.ngeom) if (m.geom(i).name or "").startswith("tray")])
        ids = np.array(sorted(self._sweep_cells(self._tray, self.tray_seat, self.seat_quat, self.out_dir, 14, 0.0015)
                              | self._sweep_cells(self._tray, self.tray_seat, self.seat_quat, self.out_dir, 14, 0.002, body=True)), dtype=int)
        m.geom_conaffinity[ids] = 0
        m.geom_rgba[ids, 3] = 0.0

    def _reset_gum(self):
        """Fresh gum, minus the cells where a cube is in place (the straight one; the moving one for unplug)."""
        m = self.model
        m.geom_conaffinity[self._bone] = self._bone_aff0           # bone drilled last episode grows back
        m.geom_rgba[self._bone] = self._bone_rgba0
        self.bone_cut = 0
        if self._tight_eq is not None:
            self.data.eq_active[self._tight_eq] = 1
        m.geom_conaffinity[self._gum] = 4
        m.geom_rgba[self._gum] = self._gum_rgba
        m.geom_size[self._gum] = self._gum_size
        inside = set(self._other_geoms)
        if self.task == "unplug":
            inside |= self._my_geoms
        for i in self._contacting(self._gum, inside, 0.0005):
            m.geom_conaffinity[i] = 0
        self.gum_cut = 0
        self.incisions, self.incisions_flap, self._blade_prev = [], [], None
        self._cut_seen = -1
        if self._has_flap:
            m.geom_contype[self._flap_geoms] = 0
            m.geom_conaffinity[self._flap_geoms] = 0
            self.data.eq_active[self._flap_eq] = 1
            self.flap_free = False

    def _cut_pass(self):
        """Gum the scalpel blade touches is cut: it stays (the sheet is drawn whole, with the cut lines on it),
        but where it is parted it no longer holds back the cube or the fingers."""
        m, d = self.model, self.data
        for c in d.contact[:d.ncon]:
            g1, g2 = int(c.geom1), int(c.geom2)
            for cell, other in ((g1, g2), (g2, g1)):
                if cell in self._gum_set and other in self._cutters and m.geom_conaffinity[cell]:
                    m.geom_conaffinity[cell] = 0
                    self.gum_cut += 1
                elif other in self._drillers and m.geom_conaffinity[cell] & 2 and cell in self._bone_set:
                    m.geom_conaffinity[cell] = 0                 # drilled out: a hole in the bone
                    m.geom_rgba[cell] = [0.35, 0.25, 0.2, 0.0]
                    self.bone_cut += 1

    def _settle_home(self):
        """Tilt the right gripper down once and let the arm settle (the weld turns it slowly), then
        cache the arm pose so every reset starts from it."""
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:16] = self.start_arm_pose
        self._place_object(FAR, [1, 0, 0, 0])   # out of the way
        self._place_second()
        self._place_scalpel()
        if self.solid:
            self._place_drill()
            self._reset_gum()
        mujoco.mj_forward(self.model, self.data)
        for mid, body in ((self._mocap_l, "vx300s_left/gripper_link"), (self._mocap_r, "vx300s_right/gripper_link")):
            self.data.mocap_pos[mid] = self.data.xpos[self.model.body(body).id]
            self.data.mocap_quat[mid] = self.data.xquat[self.model.body(body).id]
        self._base_quat = self.data.mocap_quat[self._mocap_r].copy()
        self._yaw = 0.0
        # Pitch about the gripper's own y axis, in whichever direction points the fingers (local x) down.
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, _quat_mul(self._base_quat, _axis_quat([0, 1, 0], self.grip_tilt)))
        self._tilt = self.grip_tilt if R[6] < 0 else -self.grip_tilt
        self.data.mocap_quat[self._mocap_r] = self._grip_quat()
        # Left gripper: closed on the scalpel, pointing straight down, raised a little.
        base_l = self.data.mocap_quat[self._mocap_l].copy()
        mujoco.mju_quat2Mat(R, _quat_mul(base_l, _axis_quat([0, 1, 0], TILT_LEFT)))
        tilt_l = TILT_LEFT if R[6] < 0 else -TILT_LEFT
        # Its fingers close along world y: across the bone, to take hold of the gum flap's edges.
        self.data.mocap_quat[self._mocap_l] = _quat_mul(base_l, _axis_quat([0, 1, 0], tilt_l))
        self.data.mocap_pos[self._mocap_l] += [0.05, 0, 0.0]
        self._set_grip_left(1.0)
        self._set_grip(1.0)
        gr = self.model.body("vx300s_right/gripper_link").id
        gl = self.model.body("vx300s_left/gripper_link").id
        for _ in range(100):
            mujoco.mj_step(self.model, self.data, nstep=self.n_sub * 20)
            if (quat_angle(self.data.xquat[gr], self.data.mocap_quat[self._mocap_r]) < 0.02
                    and quat_angle(self.data.xquat[gl], self.data.mocap_quat[self._mocap_l]) < 0.02):
                break
        return dict(qpos=self.data.qpos[:16].copy(), ctrl=self.data.ctrl.copy(),
                    mocap_pos=self.data.mocap_pos[[self._mocap_l, self._mocap_r]].copy(),
                    mocap_quat=self.data.mocap_quat[[self._mocap_l, self._mocap_r]].copy())

    # ------------------------------------------------------------------ helpers
    @property
    def obj_pos(self):
        return self.data.qpos[self._obj_qadr:self._obj_qadr + 3]

    @property
    def obj_quat(self):
        return self.data.qpos[self._obj_qadr + 3:self._obj_qadr + 7]

    def pinch_point(self) -> np.ndarray:
        """World point midway between the two fingertip pads, 1 cm back from the tips: where a
        grasped object sits. Measured from the fingers, so it includes the arm's sag under gravity."""
        tips = [self.data.xpos[b] + self.data.xmat[b].reshape(3, 3) @ (FINGERTIP + [-0.01, 0, 0]) for b in self._fingers]
        return np.mean(tips, axis=0)

    def _gripper_opening(self) -> float:
        from gym_aloha.constants import normalize_puppet_gripper_position
        return float(normalize_puppet_gripper_position(self.data.qpos[self._finger_q]))

    def _set_grip(self, g01: float):
        from gym_aloha.constants import unnormalize_puppet_gripper_position
        c = unnormalize_puppet_gripper_position(g01)
        self.data.ctrl[2:4] = [c, -c]

    def _place_object(self, pos, quat):
        self.data.qpos[self._obj_qadr:self._obj_qadr + 3] = pos
        self.data.qpos[self._obj_qadr + 3:self._obj_qadr + 7] = quat
        self.data.qvel[self._obj_vadr:self._obj_vadr + 6] = 0

    def _place_second(self):
        """The cube the robot leaves alone: straight, plugged into its seat."""
        if self.second_cube:
            self.data.qpos[self._obj2_qadr:self._obj2_qadr + 3] = self.seat2_pos
            self.data.qpos[self._obj2_qadr + 3:self._obj2_qadr + 7] = self.seat2_quat
            self.data.qvel[self._obj2_vadr:self._obj2_vadr + 6] = 0

    @property
    def obj2_pos(self):
        return self.data.qpos[self._obj2_qadr:self._obj2_qadr + 3]

    @property
    def obj2_quat(self):
        return self.data.qpos[self._obj2_qadr + 3:self._obj2_qadr + 7]

    def _obs(self):
        parts = [self.pinch_point(), [self._yaw], [self._gripper_opening()],
                 self.obj_pos, self.obj_quat, self.data.qvel[self._obj_vadr:self._obj_vadr + 3],
                 self.seat_pos, self.seat_quat]
        if self.second_cube:
            parts += [self.obj2_pos, self.obj2_quat]
        parts += [self.pinch_point_left(), [self._gripper_opening_left()], self.blade_tip(), [self.drill_feel()]]
        return np.concatenate(parts)

    def pinch_point_left(self) -> np.ndarray:
        tips = [self.data.xpos[b] + self.data.xmat[b].reshape(3, 3) @ (FINGERTIP + [-0.01, 0, 0]) for b in self._fingers_l]
        return np.mean(tips, axis=0)

    def _gripper_opening_left(self) -> float:
        from gym_aloha.constants import normalize_puppet_gripper_position
        return float(normalize_puppet_gripper_position(self.data.qpos[self._finger_q_l]))

    def _set_grip_left(self, g01: float):
        from gym_aloha.constants import unnormalize_puppet_gripper_position
        c = unnormalize_puppet_gripper_position(g01)
        self.data.ctrl[0:2] = [c, -c]

    def _place_scalpel(self):
        pos, quat = scalpel_rest()
        self.data.qpos[self._scalpel_qadr:self._scalpel_qadr + 3] = pos
        self.data.qpos[self._scalpel_qadr + 3:self._scalpel_qadr + 7] = quat
        self.data.qvel[self._scalpel_vadr:self._scalpel_vadr + 6] = 0

    def _held_r(self) -> bool:
        """Both right fingers touch the moving cube. Until then a drilled-free cube still sits in what is left of
        its socket (the coarse bone cells would otherwise let it drop into the drilled space)."""
        m, d = self.model, self.data
        held = set()
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if self._obj_body in (b1, b2):
                held |= {b1, b2} & set(self._fingers)
        return len(held) == 2

    def _hold_drill(self):
        """Lock the drill in the left hand once both fingers grip its handle; let go when the hand opens."""
        m, d = self.model, self.data
        if d.eq_active[self._drill_eq]:
            if self._gripper_opening_left() > 0.6:
                d.eq_active[self._drill_eq] = 0
            return
        if self._gripper_opening_left() > 0.6:
            return
        held = set()
        for c in d.contact[:d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if self._drill_body in (b1, b2):
                held |= {b1, b2} & set(self._fingers_l)
        if len(held) == 2:
            g, b = self._grip_body_l, self._drill_body
            Rg = d.xmat[g].reshape(3, 3)
            m.eq_data[self._drill_eq, :3] = 0.0
            m.eq_data[self._drill_eq, 3:6] = Rg.T @ (d.xpos[b] - d.xpos[g])
            qi = np.zeros(4)
            mujoco.mju_negQuat(qi, d.xquat[g])
            m.eq_data[self._drill_eq, 6:10] = _quat_mul(qi, d.xquat[b])
            m.eq_data[self._drill_eq, 10] = 1.0
            d.eq_active[self._drill_eq] = 1

    def _place_drill(self):
        self.data.eq_active[self._drill_eq] = 0
        pos, quat = drill_rest(self.drill_side, self.bit_len)
        self.data.qpos[self._drill_qadr:self._drill_qadr + 3] = pos
        self.data.qpos[self._drill_qadr + 3:self._drill_qadr + 7] = quat

    @property
    def drill_pos(self):
        return self.data.qpos[self._drill_qadr:self._drill_qadr + 3]

    def drill_tip(self) -> np.ndarray:
        return self.data.site_xpos[self._drill_site].copy()

    @property
    def drill_tip_rest(self) -> np.ndarray:
        pos, _ = drill_rest(self.drill_side, self.bit_len)
        return pos + self.drill_side * np.array([DRILL_HEAD, 0.012 + self.bit_len, 0])

    def drill_grip_point(self) -> np.ndarray:
        """Where to take hold of the drill: its handle near the head, from above."""
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, self.data.qpos[self._drill_qadr + 3:self._drill_qadr + 7])
        return self.drill_pos + R.reshape(3, 3) @ [0.018, 0, 0] + [0, 0, 0.005]

    def drill_feel(self) -> float:
        """What the hand holding the drill feels, 0..3: bone gives way to the bit and is not felt; a cube's hard
        surface is, from FEEL_ZONE (1.5 mm) away, rising 2 per mm closer to 3 at the surface (which breaks it)."""
        if not self._has_drill:
            return 0.0
        return 2000.0 * self._bit_near_cube()

    def _bit_near_cube(self) -> float:
        """How far (m) the bit is inside the feel zone round a cube's surface."""
        m, d = self.model, self.data
        if self.drill_tip()[2] > self.st.height + 0.03:        # nowhere near: skip the distance queries
            return 0.0
        dist = min(mujoco.mj_geomDistance(m, d, self._bit, g, FEEL_ZONE, None) for g in self._cube_geoms)
        return float(np.clip(FEEL_ZONE - dist, 0.0, FEEL_ZONE))

    def bone_targets(self) -> np.ndarray:
        """Centres of the bone cells still in the moving cube's way out (for scripted experts)."""
        if not self.solid or not len(self._bone_block):
            return np.zeros((0, 3))
        left = self._bone_block[self.model.geom_conaffinity[self._bone_block] > 0]
        return self.data.geom_xpos[left].copy()

    @property
    def blade_tip_rest(self) -> np.ndarray:
        """Blade tip position when the scalpel stands in its stand."""
        pos, _ = scalpel_rest()
        return pos + [0, 0, -HANDLE_HALF - 0.003 - BLADE_LEN]

    @property
    def scalpel_pos(self):
        return self.data.qpos[self._scalpel_qadr:self._scalpel_qadr + 3]

    def blade_tip(self) -> np.ndarray:
        return self.data.site_xpos[self._blade_site].copy()

    def gum_targets(self) -> np.ndarray:
        """Centres of the cells on the flap's outline not yet cut (for scripted experts); none once it is loose."""
        if not self.solid or not len(self._gum_mine) or not self._has_flap or self.flap_free:
            return np.zeros((0, 3))
        cells = self._fg["geoms"][self._fg["outline"]]
        left = cells[self.model.geom_conaffinity[cells] > 0]
        return self.data.geom_xpos[left].copy()

    def tip_depth(self) -> float:
        """How far the deepest cone tip of the moving cube is inside the socket opening (negative: outside)."""
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, self.obj_quat)
        tips = self.obj_pos + self._tips @ R.reshape(3, 3).T
        return float(max(self.st.to_local(t)[0] for t in tips) - self.g.cube_half)

    def tray_depth(self) -> float:
        """Plug: how far the deepest cone tip of the moving cube is below the tray's top (negative: above)."""
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, self.obj_quat)
        tips = self.obj_pos + self._tips @ R.reshape(3, 3).T
        return float(self.tray_h - tips[:, 2].min())

    def pulled_out(self) -> float:
        """How far (m) the object has moved out of its seat, along its (angled) plug axis."""
        return float((self.obj_pos - self.seat_pos) @ self.out_dir)

    def touching_other(self) -> bool:
        """Is anything but the table and socket (the robot, the moving cube) touching the other cube?"""
        if not self.second_cube:
            return False
        for c in self.data.contact[:self.data.ncon]:
            b1, b2 = self.model.geom_bodyid[c.geom1], self.model.geom_bodyid[c.geom2]
            if self._other_body in (b1, b2) and not {0, self._table_body} & {b1, b2}:
                return True
        return False

    def second_moved(self) -> float:
        return float(np.linalg.norm(self.obj2_pos - self.seat2_pos)) if self.second_cube else 0.0

    def _progress(self):
        moved = self.second_moved()
        touching = self.touching_other()
        self._touched |= touching
        intact = moved < 0.003 and not self._touched
        if self.task == "plug":
            pos_err = float(np.linalg.norm(self.obj_pos - self.seat_pos))
            ang_err = quat_angle(self.obj_quat, self.seat_quat)
            progress, done = -pos_err / 0.03 - 0.5 * ang_err, pos_err < 0.006 and ang_err < 0.1
            info = dict(pos_error=pos_err, angle_error=ang_err)
        else:
            depth = self.tip_depth()
            progress, done = -max(0.0, depth + 0.01) / 0.03, depth <= -0.01
            info = dict(pulled_out=self.pulled_out(), tip_depth=depth)
        if self.second_cube:
            info["second_moved"], info["touched_other"] = moved, self._touched
        return progress - moved / 0.01 - float(touching), done and intact, info

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self._steps = 0
        mujoco.mj_resetData(self.model, self.data)
        h = self._home
        self.data.qpos[:16], self.data.ctrl[:] = h["qpos"], h["ctrl"]
        self.data.mocap_pos[[self._mocap_l, self._mocap_r]] = h["mocap_pos"]
        self.data.mocap_quat[[self._mocap_l, self._mocap_r]] = h["mocap_quat"]
        self._yaw, self._touched, self.cube_broken, self._bone_seen = 0.0, False, False, 0
        if self.task == "plug":
            # In its tray, which is moved by up to `start_offset` along the table each way.
            shift = np.r_[self.np_random.uniform(-1, 1, 2) * self.start_offset, 0.0]
            self.model.body_pos[self._tray_body] = self._tray_origin + shift
            self.tray_pos = self.tray_seat + shift
            self._place_object(self.tray_pos, self.seat_quat)
        else:
            self._place_object(self.seat_pos, self.seat_quat)
        self._place_second()
        self._place_scalpel()
        if self.solid:
            self._place_drill()
            self._reset_gum()
        # The green ghost shows the goal: the seated pose for plug; hidden (below the table) for unplug.
        ghost = self.seat_pos if self.task == "plug" else self.seat_pos - [0, 0, 1.0]
        self.data.mocap_pos[self._mocap_t], self.data.mocap_quat[self._mocap_t] = ghost, self.seat_quat
        mujoco.mj_step(self.model, self.data, nstep=self.n_sub * 5)   # let the object settle on the table
        return self._obs(), {}

    def _grip_quat(self):
        return _quat_mul(_axis_quat([0, 0, 1], self._yaw), _quat_mul(self._base_quat, _axis_quat([0, 1, 0], self._tilt)))

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        p = self.data.mocap_pos[self._mocap_r] + a[:3] * self.max_step
        self.data.mocap_pos[self._mocap_r] = np.clip(p, [-0.25, 0.2, 0.01], [0.45, 0.8, 0.45])
        self._yaw = float(np.clip(self._yaw + a[3] * 0.05, -1.4, 1.4))
        self.data.mocap_quat[self._mocap_r] = self._grip_quat()
        self._set_grip((a[4] + 1) / 2)
        pl = self.data.mocap_pos[self._mocap_l] + a[5:8] * self.max_step
        self.data.mocap_pos[self._mocap_l] = np.clip(pl, [-0.45, 0.2, 0.05], [0.25, 0.8, 0.45])
        for mid, body in ((self._mocap_r, self._hand_r), (self._mocap_l, self._hand_l)):
            lead = self.data.mocap_pos[mid] - self.data.xpos[body]   # an arm pushes only so hard: its target
            n = np.linalg.norm(lead)                                  # stays within LEASH of the hand
            if n > LEASH:
                self.data.mocap_pos[mid] = self.data.xpos[body] + lead * (LEASH / n)
        self._set_grip_left((a[8] + 1) / 2)
        if self.solid:
            for _ in range(self.n_sub):
                mujoco.mj_step(self.model, self.data)
                self._cut_pass()
            self._hold_drill()
            if self._has_drill and self._bit_near_cube() > FEEL_ZONE - CUBE_TOUCH:
                self.cube_broken = True                          # the bit touched a cube
            if self._tight_eq is not None and self.data.eq_active[self._tight_eq] and not len(self.bone_targets()) \
                    and self._held_r():
                self.data.eq_active[self._tight_eq] = 0          # drilled free, and in the hand: it can come out
            if self.gum:
                self._trace_incision()
                if self._has_flap and not self.flap_free and self.gum_cut != getattr(self, "_cut_seen", -1):
                    self._cut_seen = self.gum_cut
                    self._check_flap()
                if self._has_flap and self.flap_free and self.data.eq_active[self._flap_eq]:
                    self._peel_flap()
        else:
            mujoco.mj_step(self.model, self.data, nstep=self.n_sub)

        progress, success, info = self._progress()
        if self.solid:
            success = success and not self.cube_broken
            info["cube_broken"] = self.cube_broken
            info["gum_cut"] = self.gum_cut
            info["flap_free"] = self.flap_free
            info["bone_cut"] = self.bone_cut
            if self._tight_eq is not None:
                info["cube_tight"] = bool(self.data.eq_active[self._tight_eq])
        cut_now = self.bone_cut if self.solid else 0
        new_bone, self._bone_seen = cut_now - getattr(self, "_bone_seen", 0), cut_now
        reward = (progress - 0.01 * float(a[:4] @ a[:4] + a[5:8] @ a[5:8]) - 0.005 * max(new_bone, 0)   # take little bone
                  - (5.0 if self.solid and self.cube_broken else 0.0) + (10.0 if success else 0.0))
        info["is_success"] = bool(success)
        self._steps = getattr(self, "_steps", 0) + 1
        return self._obs(), reward, bool(success), self._steps >= self.max_steps and not success, info

    def render(self):
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, self.height, self.width, max_geom=20000)
        self._renderer.update_scene(self.data, camera=self.camera)
        scn = self._renderer.scene
        fb = getattr(self, "_flap_body", None)
        moved = [] if fb is None else [(self.data.xpos[fb] + self.data.xmat[fb].reshape(3, 3) @ a,
                                        self.data.xpos[fb] + self.data.xmat[fb].reshape(3, 3) @ e)
                                       for a, e in self.incisions_flap]
        for a, e in self.incisions + moved:              # the cuts in the gum sheet
            if scn.ngeom >= scn.maxgeom:
                break
            gm = scn.geoms[scn.ngeom]
            mujoco.mjv_initGeom(gm, mujoco.mjtGeom.mjGEOM_CAPSULE, np.zeros(3), np.zeros(3), np.zeros(9),
                                np.array([0.42, 0.06, 0.14, 1.0], np.float32))
            mujoco.mjv_connector(gm, mujoco.mjtGeom.mjGEOM_CAPSULE, 0.0007, a, e)
            scn.ngeom += 1
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
