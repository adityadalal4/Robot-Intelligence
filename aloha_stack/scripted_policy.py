"""Scripted expert for the stacking task (end-effector / mocap space).

The right arm picks the small red box and places it on the large blue box.
The left arm stays still. Waypoints are linearly interpolated, like the
scripted policies in the original ACT repo.
"""
import mujoco
import numpy as np

from .assets import LARGE_HALF, SMALL_HALF

EPISODE_LEN = 400  # 8 s at 50 Hz


def _quat_mul(a, b):
    out = np.zeros(4)
    mujoco.mju_mulQuat(out, np.asarray(a, float), np.asarray(b, float))
    return out


def _axis_angle_quat(axis, degrees):
    out = np.zeros(4)
    mujoco.mju_axisAngle2Quat(out, np.asarray(axis, float), np.deg2rad(degrees))
    return out


class StackPolicy:
    def __init__(self, inject_noise=False, noise=0.01, seed=None):
        self.inject_noise, self.noise = inject_noise, noise
        self.rng = np.random.RandomState(seed)
        self.step_count = 0
        self.left_traj = self.right_traj = None

    def generate_trajectory(self, ts_first):
        init_l = ts_first.observation["mocap_pose_left"]
        init_r = ts_first.observation["mocap_pose_right"]
        env_state = ts_first.observation["env_state"]
        small_xyz = env_state[0:3]
        large_xyz = env_state[7:10]

        # tilt the right gripper down 60 deg, same as ACT's scripted pick
        grip_q = _quat_mul(init_r[3:], _axis_angle_quat([0, 1, 0], -60))

        GRASP = np.array([0, 0, -0.015])             # gripper_link offset that centres the box in the fingers
        large_top = large_xyz[2] + LARGE_HALF[2]
        place_center = np.array([large_xyz[0], large_xyz[1], large_top + SMALL_HALF + 0.008])
        place = place_center + GRASP
        above_large = place + np.array([0, 0, 0.08])

        self.left_traj = [
            {"t": 0, "xyz": init_l[:3], "quat": init_l[3:], "gripper": 0},
            {"t": EPISODE_LEN, "xyz": init_l[:3], "quat": init_l[3:], "gripper": 0},
        ]
        self.right_traj = [
            {"t": 0,   "xyz": init_r[:3],                                 "quat": init_r[3:], "gripper": 0},
            {"t": 90,  "xyz": small_xyz + np.array([0, 0, 0.08]),         "quat": grip_q, "gripper": 1},   # above small box
            {"t": 130, "xyz": small_xyz + GRASP,                          "quat": grip_q, "gripper": 1},   # go down
            {"t": 170, "xyz": small_xyz + GRASP,                          "quat": grip_q, "gripper": 0},   # close
            {"t": 210, "xyz": small_xyz + GRASP + np.array([0, 0, 0.10]), "quat": grip_q, "gripper": 0},   # lift
            {"t": 270, "xyz": above_large,                                "quat": grip_q, "gripper": 0},   # move over large box
            {"t": 310, "xyz": place,                                      "quat": grip_q, "gripper": 0},   # lower onto it
            {"t": 330, "xyz": place,                                      "quat": grip_q, "gripper": 0},   # settle
            {"t": 350, "xyz": place,                                      "quat": grip_q, "gripper": 1},   # release
            {"t": 390, "xyz": place + np.array([0, 0, 0.10]),             "quat": grip_q, "gripper": 1},   # retreat up
            {"t": EPISODE_LEN, "xyz": place + np.array([0, 0, 0.10]),     "quat": grip_q, "gripper": 1},
        ]

    @staticmethod
    def _interp(traj, t):
        for cur, nxt in zip(traj[:-1], traj[1:]):
            if cur["t"] <= t <= nxt["t"]:
                f = 0.0 if nxt["t"] == cur["t"] else (t - cur["t"]) / (nxt["t"] - cur["t"])
                xyz = cur["xyz"] + f * (nxt["xyz"] - cur["xyz"])
                quat = cur["quat"] + f * (nxt["quat"] - cur["quat"])
                quat = quat / np.linalg.norm(quat)
                g = cur["gripper"] + f * (nxt["gripper"] - cur["gripper"])
                return xyz, quat, g
        last = traj[-1]
        return last["xyz"], last["quat"], last["gripper"]

    REPLAN_TIMES = (270, 300, 325)   # while over the large box: correct for the box slipping in the hand

    def _replan(self, ts):
        """Re-aim the remaining right-arm waypoints so the BOX (not the gripper) lands centred on the large box."""
        env_state = ts.observation["env_state"]
        box, large = env_state[0:3], env_state[7:10]
        cmd = self._last_right[:3]
        d = box - cmd                                    # where the box sits relative to the commanded gripper pose
        if self.step_count == self.REPLAN_TIMES[0]:
            self._dz = d[2]                              # vertical offset measured while carrying freely
        d = np.array([d[0], d[1], self._dz])
        large_top = large[2] + LARGE_HALF[2]
        c_place = np.array([large[0], large[1], large_top + SMALL_HALF + 0.006])
        p_place = c_place - d
        p_above = p_place + np.array([0, 0, 0.05])
        q = self._last_right[3:7]
        t = self.step_count
        if t < 300:
            wps = [(t, cmd, 0), (300, p_above, 0), (330, p_place, 0)]
        else:
            wps = [(t, cmd, 0), (330, p_place, 0)]
        wps += [(345, p_place, 0), (360, p_place, 1), (395, p_place + np.array([0, 0, 0.10]), 1),
                (EPISODE_LEN, p_place + np.array([0, 0, 0.10]), 1)]
        self.right_traj = [{"t": a, "xyz": np.asarray(x, float), "quat": q, "gripper": g} for a, x, g in wps]

    def __call__(self, ts):
        if self.step_count == 0:
            self.generate_trajectory(ts)
        if self.step_count in self.REPLAN_TIMES:
            self._replan(ts)
        lx, lq, lg = self._interp(self.left_traj, self.step_count)
        rx, rq, rg = self._interp(self.right_traj, self.step_count)
        if self.inject_noise:
            lx = lx + self.rng.uniform(-self.noise, self.noise, 3)
            rx = rx + self.rng.uniform(-self.noise, self.noise, 3)
        self._last_right = np.concatenate([rx, rq])
        self.step_count += 1
        return np.concatenate([lx, lq, [lg], rx, rq, [rg]])
