"""Procedural geometry and MJCF scene for the cone-cube insertion environment.

The object is a cube with a cone at each of the four corners of one face (+x). Each cone can
bend along a circular arc (`bend` radians; 0 = straight); all four bend the same way, so they
stay parallel. MuJoCo has no cone primitive and uses convex hulls for mesh collision, so a
curved cone is built from short frustum segments: each is convex, the chain is curved.

The socket is a second, larger hollow cube fixed to the table, open on the side facing the
object. When the object is seated, its four cones are inside the socket and the cube itself
stays outside, its cone face at the socket's opening.

With `second_cube=True` the socket is wider and takes two cubes side by side through the same
opening: a second cone cube is plugged in, straight, `second_gap` beside the first cube's seat.
Both cubes stay outside; only their cones are inside.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Geometry:
    cube_half: float = 0.05          # object cube half size (10 cm cube)
    cone_length: float = 0.07        # arc length of each cone
    cone_base_radius: float = 0.016  # radius where the cone meets the cube (fits in a corner)
    cone_tip_radius: float = 0.002   # radius at the tip
    bend: float = np.deg2rad(60)     # total bend of each cone; 0 gives straight cones
    segments: int = 6                # frustum segments per cone (more = smoother curve)
    ring_points: int = 16            # vertices around each ring
    socket_half: float = 0.08        # inner half size of the socket cube (16 cm inside)
    wall: float = 0.008              # socket wall thickness
    density: float = 400.0           # object density, kg/m^3
    second_cube: bool = False        # a second cone cube inside the socket, behind the seat
    second_gap: float = 0.025        # gap between the two cubes' sides once both are seated (straight)
    socket_extra: float = 0.0        # extra inner width on each side (room for a cube plugged in at an angle)

    def corners(self) -> list[tuple[float, float]]:
        """(y, z) of the four cone bases on the +x face, each flush with a corner of the face."""
        c = self.cube_half - self.cone_base_radius
        return [(sy * c, sz * c) for sy in (-1, 1) for sz in (-1, 1)]

    @property
    def reach(self) -> float:
        """Conservative x extent of the cones beyond the cube face."""
        return self.cone_length + self.cone_base_radius

    def seated_pos(self) -> np.ndarray:
        """Object centre when fully inserted: on the table, cone face at the socket opening."""
        return np.array([0.0, 0.0, self.cube_half])

    @property
    def cone_extent(self) -> float:
        """How far the (curved) cones actually reach beyond the cube face, along x."""
        return float(max(v[:, 0].max() for v in cone_segments(self)))

    def second_pos(self) -> np.ndarray:
        """Centre of the second cube: seated beside the first, on the +y side, same opening."""
        return np.array([0.0, 2 * self.cube_half + self.second_gap, self.cube_half])

    @property
    def socket_y(self) -> tuple[float, float]:
        """Inner y range of the socket (widened toward +y for the second cube)."""
        extra = 2 * self.cube_half + self.second_gap if self.second_cube else 0.0
        return -self.socket_half - self.socket_extra, self.socket_half + extra + self.socket_extra


def _centerline(g: Geometry, s: np.ndarray):
    """Point and two normals along a cone's arc, in the face frame (x = outward, bends toward +z)."""
    if abs(g.bend) < 1e-6:
        p = np.c_[s, np.zeros_like(s), np.zeros_like(s)]
        t = np.tile([1.0, 0, 0], (len(s), 1))
    else:
        R = g.cone_length / g.bend
        phi = s / R
        p = np.c_[R * np.sin(phi), np.zeros_like(s), R * (1 - np.cos(phi))]
        t = np.c_[np.cos(phi), np.zeros_like(s), np.sin(phi)]
    n1 = np.c_[-t[:, 2], np.zeros(len(s)), t[:, 0]]   # in the bend plane, perpendicular to t
    n2 = np.tile([0, 1.0, 0], (len(s), 1))            # out of the bend plane
    return p, n1, n2


def cone_segments(g: Geometry) -> list[np.ndarray]:
    """Vertex arrays (k, 3) of the frustum segments of one cone, relative to its base centre."""
    s = np.linspace(0, g.cone_length, g.segments + 1)
    r = g.cone_base_radius + (g.cone_tip_radius - g.cone_base_radius) * s / g.cone_length
    p, n1, n2 = _centerline(g, s)
    ang = np.linspace(0, 2 * np.pi, g.ring_points, endpoint=False)
    rings = [p[i] + r[i] * (np.cos(ang)[:, None] * n1[i] + np.sin(ang)[:, None] * n2[i])
             for i in range(len(s))]
    return [np.vstack([rings[i], rings[i + 1]]) for i in range(g.segments)]


def _fmt(v) -> str:
    return " ".join(f"{x:.5f}" for x in np.ravel(v))


def object_geoms(g: Geometry, prefix: str, collide: bool, rgba_cube: str, rgba_cone: str) -> str:
    """Geoms of the cube with its four cones, for the real object or a see-through target ghost."""
    c = "" if collide else ' contype="0" conaffinity="0" density="0"'
    out = [f'<geom name="{prefix}cube" type="box" size="{g.cube_half} {g.cube_half} {g.cube_half}" rgba="{rgba_cube}"{c}/>']
    for j, (y, z) in enumerate(g.corners()):
        for k in range(g.segments):
            out.append(f'<geom name="{prefix}cone{j}_{k}" type="mesh" mesh="cone_{k}" '
                       f'pos="{g.cube_half} {y:.5f} {z:.5f}" rgba="{rgba_cone}"{c}/>')
    return "\n        ".join(out)


def socket_walls(g: Geometry) -> list[tuple[str, tuple, tuple]]:
    """(name, centre, half size) of the socket's walls. Its interior spans x in
    [cube_half, cube_half + 2*socket_half], y in socket_y, z in [0, 2*socket_half];
    the table is its floor and the -x side is open."""
    s, w, x0 = g.socket_half, g.wall, g.cube_half
    y0, y1 = g.socket_y
    xc, yc, hy = x0 + s, (y0 + y1) / 2, (y1 - y0) / 2
    return [
        ("socket_back", (x0 + 2 * s + w, yc, s), (w, hy + w, s + w)),
        ("socket_left", (xc, y1 + w, s), (s + w, w, s + w)),
        ("socket_right", (xc, y0 - w, s), (s + w, w, s + w)),
        ("socket_top", (xc, yc, 2 * s + w), (s + w, hy + w, w)),
    ]


def block_cells(g: Geometry, cell: float = 0.007) -> tuple[np.ndarray, np.ndarray]:
    """A solid block in place of the hollow socket, as a grid of small boxes that cones can cut
    away. Same outer extent as the socket's inside: x in [cube_half, cube_half + 2*socket_half],
    y in socket_y, z in [0, 2*socket_half]. Returns (centres (n, 3), half size (3,))."""
    y0, y1 = g.socket_y
    lo = np.array([g.cube_half, y0, 0.0])
    hi = np.array([g.cube_half + 2 * g.socket_half, y1, 2 * g.socket_half])
    n = np.maximum(1, np.round((hi - lo) / cell)).astype(int)
    size = (hi - lo) / n
    axes = [lo[i] + size[i] * (np.arange(n[i]) + 0.5) for i in range(3)]
    centres = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    return centres, size / 2


def build_xml(g: Geometry) -> str:
    meshes = "\n    ".join(f'<mesh name="cone_{k}" vertex="{_fmt(v)}"/>' for k, v in enumerate(cone_segments(g)))
    walls = "\n    ".join(f'<geom name="{n}" type="box" pos="{_fmt(p)}" size="{_fmt(sz)}" rgba="0.6 0.8 0.95 0.25"/>'
                          for n, p, sz in socket_walls(g))
    return f"""<mujoco model="cone_cube_socket">
  <compiler angle="radian"/>
  <option timestep="0.002" gravity="0 0 -9.81"/>
  <visual><global offwidth="960" offheight="960"/><quality shadowsize="2048"/></visual>
  <asset>
    {meshes}
    <texture name="grid" type="2d" builtin="checker" rgb1="0.22 0.25 0.28" rgb2="0.18 0.2 0.23" width="256" height="256"/>
    <material name="grid" texture="grid" texrepeat="8 8"/>
  </asset>
  <default><geom density="{g.density}" friction="0.8 0.01 0.001" condim="4"/></default>
  <worldbody>
    <light pos="0.3 -0.6 1.0" dir="-0.2 0.5 -1" diffuse="0.9 0.9 0.9" castshadow="true"/>
    <camera name="iso" pos="-0.45 -0.6 0.45" xyaxes="0.8 -0.6 0 0.3 0.4 0.87"/>
    <camera name="side" pos="0.05 -0.75 0.09" xyaxes="1 0 0 0 0 1"/>
    <geom name="table" type="plane" size="1 1 0.01" material="grid"/>
    {walls}
    <body name="object" pos="{_fmt(g.seated_pos())}">
      <freejoint name="object_free"/>
        {object_geoms(g, "", True, "0.85 0.45 0.15 1", "0.95 0.75 0.2 1")}
    </body>
    <body name="target" mocap="true" pos="{_fmt(g.seated_pos())}">
        {object_geoms(g, "target_", False, "0.2 0.8 0.4 0.25", "0.2 0.8 0.4 0.25")}
    </body>
  </worldbody>
  <actuator>
    <motor name="fx" joint="object_free" gear="1 0 0 0 0 0" ctrlrange="-1 1" ctrllimited="true"/>
    <motor name="fy" joint="object_free" gear="0 1 0 0 0 0" ctrlrange="-1 1" ctrllimited="true"/>
    <motor name="fz" joint="object_free" gear="0 0 1 0 0 0" ctrlrange="-1 1" ctrllimited="true"/>
    <motor name="tx" joint="object_free" gear="0 0 0 1 0 0" ctrlrange="-1 1" ctrllimited="true"/>
    <motor name="ty" joint="object_free" gear="0 0 0 0 1 0" ctrlrange="-1 1" ctrllimited="true"/>
    <motor name="tz" joint="object_free" gear="0 0 0 0 0 1" ctrlrange="-1 1" ctrllimited="true"/>
  </actuator>
</mujoco>
"""
