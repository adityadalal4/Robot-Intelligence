"""dm_control tasks for "small box on top of large box" with the bimanual ALOHA (ViperX) robot.

Reward (0-4), same style as gym_aloha:
  1  right gripper touches the small box
  2  small box lifted (not touching the table)
  3  small box touches the large box
  4  SUCCESS: small box rests on top of the large box, gripper released,
     small box not touching the table, large box still on the table (below it)

qpos layout: [left arm 8 | right arm 8 | small box 7 | large box 7]
"""
import collections

import numpy as np
from dm_control.suite import base
from gym_aloha.constants import (
    PUPPET_GRIPPER_POSITION_CLOSE,
    START_ARM_POSE,
    normalize_puppet_gripper_position,
    normalize_puppet_gripper_velocity,
    unnormalize_puppet_gripper_position,
)

from .assets import LARGE_HALF, SMALL_HALF

BOX_POSES = [None]  # (small_pose7, large_pose7) set from outside before reset, like gym_aloha
RIGHT_FINGERS = ("vx300s_right/10_left_gripper_finger", "vx300s_right/10_right_gripper_finger")
LEFT_FINGERS = ("vx300s_left/10_left_gripper_finger", "vx300s_left/10_right_gripper_finger")


def sample_stack_poses(seed=None):
    """Random start: small box on the right, large box in the middle, never overlapping."""
    rng = np.random.RandomState(seed)
    small = np.array([rng.uniform(0.10, 0.20), rng.uniform(0.45, 0.58), SMALL_HALF, 1, 0, 0, 0])
    large = np.array([rng.uniform(-0.06, 0.02), rng.uniform(0.45, 0.60), LARGE_HALF[2], 1, 0, 0, 0])
    return small, large


def _contacts(physics):
    pairs = set()
    for i in range(physics.data.ncon):
        c = physics.data.contact[i]
        a = physics.model.id2name(c.geom1, "geom")
        b = physics.model.id2name(c.geom2, "geom")
        pairs.add((a, b))
        pairs.add((b, a))
    return pairs


def stack_reward(physics):
    con = _contacts(physics)
    touch_gripper = any(("small_box", f) in con for f in RIGHT_FINGERS + LEFT_FINGERS)
    small_on_table = ("small_box", "table") in con
    small_on_large = ("small_box", "large_box") in con
    large_on_table = ("large_box", "table") in con

    small_z = physics.named.data.qpos["small_box_joint"][2]
    large_xy = physics.named.data.qpos["large_box_joint"][:2]
    small_xy = physics.named.data.qpos["small_box_joint"][:2]
    above = small_z > 2 * LARGE_HALF[2] and np.all(np.abs(small_xy - large_xy) < np.array(LARGE_HALF[:2]))

    reward = 0
    if touch_gripper:
        reward = 1
    if touch_gripper and not small_on_table:
        reward = 2
    if small_on_large and not small_on_table:
        reward = 3
    if small_on_large and not small_on_table and not touch_gripper and large_on_table and above:
        reward = 4
    return reward


class _Common(base.Task):
    max_reward = 4

    @staticmethod
    def get_qpos(physics):
        q = physics.data.qpos.copy()
        return np.concatenate([q[:6], [normalize_puppet_gripper_position(q[6])],
                               q[8:14], [normalize_puppet_gripper_position(q[14])]])

    @staticmethod
    def get_qvel(physics):
        v = physics.data.qvel.copy()
        return np.concatenate([v[:6], [normalize_puppet_gripper_velocity(v[6])],
                               v[8:14], [normalize_puppet_gripper_velocity(v[14])]])

    @staticmethod
    def get_env_state(physics):
        return physics.data.qpos.copy()[16:]

    def _set_boxes(self, physics):
        assert BOX_POSES[0] is not None, "set aloha_stack.tasks.BOX_POSES[0] before reset"
        small, large = BOX_POSES[0]
        physics.named.data.qpos["small_box_joint"] = small
        physics.named.data.qpos["large_box_joint"] = large

    def get_observation(self, physics):
        obs = collections.OrderedDict()
        obs["qpos"] = self.get_qpos(physics)
        obs["qvel"] = self.get_qvel(physics)
        obs["env_state"] = self.get_env_state(physics)
        obs["images"] = {"top": physics.render(height=480, width=640, camera_id="top")} if self.render else {}
        return obs

    def get_reward(self, physics):
        return stack_reward(physics)


class StackTask(_Common):
    """Joint-position control. Action (14): [left 6 joints, left gripper 0-1, right 6 joints, right gripper 0-1]."""

    def __init__(self, random=None, render=True):
        super().__init__(random=random)
        self.render = render

    def initialize_episode(self, physics):
        with physics.reset_context():
            physics.named.data.qpos[:16] = START_ARM_POSE
            np.copyto(physics.data.ctrl, START_ARM_POSE)
            self._set_boxes(physics)
        super().initialize_episode(physics)

    def before_step(self, action, physics):
        lg = unnormalize_puppet_gripper_position(action[6])
        rg = unnormalize_puppet_gripper_position(action[13])
        env_action = np.concatenate([action[:6], [lg, -lg], action[7:13], [rg, -rg]])
        super().before_step(env_action, physics)


class StackEndEffectorTask(_Common):
    """Mocap (end-effector) control, used only by the scripted expert.
    Action (16): [left xyz, left quat, left gripper, right xyz, right quat, right gripper]."""

    def __init__(self, random=None, render=False):
        super().__init__(random=random)
        self.render = render

    def initialize_episode(self, physics):
        with physics.reset_context():
            physics.named.data.qpos[:16] = START_ARM_POSE
            np.copyto(physics.data.mocap_pos[0], [-0.31718881, 0.5, 0.29525084])
            np.copyto(physics.data.mocap_quat[0], [1, 0, 0, 0])
            np.copyto(physics.data.mocap_pos[1], [0.31718881, 0.49999888, 0.29525084])
            np.copyto(physics.data.mocap_quat[1], [1, 0, 0, 0])
            c = PUPPET_GRIPPER_POSITION_CLOSE
            np.copyto(physics.data.ctrl, [c, -c, c, -c])
            self._set_boxes(physics)
        super().initialize_episode(physics)

    def before_step(self, action, physics):
        np.copyto(physics.data.mocap_pos[0], action[0:3])
        np.copyto(physics.data.mocap_quat[0], action[3:7])
        np.copyto(physics.data.mocap_pos[1], action[8:11])
        np.copyto(physics.data.mocap_quat[1], action[11:15])
        lg = unnormalize_puppet_gripper_position(action[7])
        rg = unnormalize_puppet_gripper_position(action[15])
        np.copyto(physics.data.ctrl, [lg, -lg, rg, -rg])

    def get_observation(self, physics):
        obs = super().get_observation(physics)
        obs["mocap_pose_left"] = np.concatenate([physics.data.mocap_pos[0], physics.data.mocap_quat[0]]).copy()
        obs["mocap_pose_right"] = np.concatenate([physics.data.mocap_pos[1], physics.data.mocap_quat[1]]).copy()
        return obs
