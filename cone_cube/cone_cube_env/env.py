"""Gymnasium environment: insert a cube's four curved cones into a socket cube.

The object (a cube with four cones on its +x face) starts on the table, pulled back from the
socket and slightly offset and turned. The goal is the seated pose, shown as a green ghost:
cones inside the socket, cube outside it, cone face at the socket's opening.

Action (6, in [-1, 1]): force (x, y, z) in the world frame and torque (x, y, z) in the object's
frame, scaled by `max_force` (N) and `max_torque` (N·m). Gravity is on.

Observation (20): object position (3), orientation quaternion w-x-y-z (4), linear velocity (3),
angular velocity (3), target position (3), target quaternion (4).

Reward per step: -(position error / 0.05 m) - 0.5 * orientation error (rad) - 0.01 * |action|^2
- 0.1 while touching the socket walls. Seating it (within 1 cm and 0.1 rad) gives +10 and ends
the episode. Episodes are truncated after `max_episode_steps` (registered as 500, 10 s).
"""
from __future__ import annotations

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

from .geometry import Geometry, build_xml, socket_walls


def _yaw_quat(yaw: float) -> np.ndarray:
    return np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)])


def quat_angle(q1: np.ndarray, q2: np.ndarray) -> float:
    """Smallest rotation angle (rad) between two unit quaternions."""
    return float(2 * np.arccos(np.clip(abs(np.dot(q1, q2)), 0.0, 1.0)))


class ConeCubeEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array", "human"], "render_fps": 50}

    def __init__(self, render_mode: str | None = None, geometry: Geometry | None = None,
                 max_force: float = 8.0, max_torque: float = 0.3, frame_skip: int = 10,
                 start_gap: tuple[float, float] = (0.03, 0.10), start_offset: float = 0.03,
                 start_yaw_deg: float = 15.0, width: int = 480, height: int = 480, camera: str = "iso"):
        self.g = geometry or Geometry()
        self.model = mujoco.MjModel.from_xml_string(build_xml(self.g))
        self.data = mujoco.MjData(self.model)
        self.model.actuator_gear[:3, :3] *= max_force
        self.model.actuator_gear[3:, 3:] *= max_torque
        self.frame_skip = frame_skip
        self.start_gap, self.start_offset, self.start_yaw = start_gap, start_offset, np.deg2rad(start_yaw_deg)
        self.render_mode, self.width, self.height, self.camera = render_mode, width, height, camera
        self._renderer = self._viewer = None

        self.action_space = spaces.Box(-1.0, 1.0, (6,), np.float32)
        self.observation_space = spaces.Box(-np.inf, np.inf, (20,), np.float64)

        self._obj = self.model.body("object").id
        self._mocap = self.model.body("target").mocapid[0]
        self._wall_ids = {self.model.geom(n).id for n, _, _ in socket_walls(self.g)}
        self._obj_geoms = {i for i in range(self.model.ngeom) if self.model.geom_bodyid[i] == self._obj}
        self.target_pos, self.target_quat = self.g.seated_pos(), np.array([1.0, 0, 0, 0])

    # ------------------------------------------------------------------ helpers
    def _obs(self) -> np.ndarray:
        q, v = self.data.qpos, self.data.qvel
        return np.concatenate([q[:3], q[3:7], v[:3], v[3:6], self.target_pos, self.target_quat])

    def _errors(self) -> tuple[float, float]:
        return (float(np.linalg.norm(self.data.qpos[:3] - self.target_pos)),
                quat_angle(self.data.qpos[3:7], self.target_quat))

    def _wall_contacts(self) -> int:
        n = 0
        for c in self.data.contact[: self.data.ncon]:
            pair = {c.geom1, c.geom2}
            if pair & self._wall_ids and pair & self._obj_geoms:
                n += 1
        return n

    # ------------------------------------------------------------------ gym API
    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        # Start pulled back: cone tips a random gap before the opening, offset sideways, turned.
        # The cones' reach (with a small margin for the yaw turn) keeps them clear of the socket.
        reach = self.g.cone_length + self.g.cone_base_radius
        gap = self.np_random.uniform(*self.start_gap)
        pos = self.g.seated_pos() + np.array([-(reach + gap), self.np_random.uniform(-1, 1) * self.start_offset, 0.0])
        self.data.qpos[:3] = pos
        self.data.qpos[3:7] = _yaw_quat(self.np_random.uniform(-1, 1) * self.start_yaw)
        self.data.mocap_pos[self._mocap] = self.target_pos
        self.data.mocap_quat[self._mocap] = self.target_quat
        mujoco.mj_forward(self.model, self.data)
        return self._obs(), {}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        self.data.ctrl[:] = a
        mujoco.mj_step(self.model, self.data, nstep=self.frame_skip)

        pos_err, ang_err = self._errors()
        walls = self._wall_contacts()
        success = pos_err < 0.01 and ang_err < 0.1
        reward = -pos_err / 0.05 - 0.5 * ang_err - 0.01 * float(a @ a) - (0.1 if walls else 0.0)
        if success:
            reward += 10.0
        info = {"pos_error": pos_err, "angle_error": ang_err, "wall_contacts": walls, "is_success": success}
        if self.render_mode == "human":
            self.render()
        return self._obs(), reward, success, False, info

    def render(self):
        if self.render_mode == "human":
            if self._viewer is None:
                from mujoco import viewer
                self._viewer = viewer.launch_passive(self.model, self.data)
            self._viewer.sync()
            return None
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.model, self.height, self.width)
        self._renderer.update_scene(self.data, camera=self.camera)
        return self._renderer.render()

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
