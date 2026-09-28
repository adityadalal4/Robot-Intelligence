"""Gymnasium env for the stacking task. Same interface as gym_aloha.AlohaEnv,
so LeRobot's `--env.type=aloha` config can drive it."""
import gymnasium as gym
import numpy as np
from dm_control import mujoco
from dm_control.rl import control
from gym_aloha.constants import ACTIONS, DT, JOINTS
from gymnasium import spaces

from . import tasks
from .assets import build_assets


def make_dm_env(end_effector=False, render=True):
    joint_xml, ee_xml = build_assets()
    if end_effector:
        physics = mujoco.Physics.from_xml_path(str(ee_xml))
        task = tasks.StackEndEffectorTask(render=render)
    else:
        physics = mujoco.Physics.from_xml_path(str(joint_xml))
        task = tasks.StackTask(render=render)
    return control.Environment(physics, task, float("inf"), control_timestep=DT,
                               n_sub_steps=None, flat_observation=False)


class AlohaStackEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, task="stack", obs_type="pixels_agent_pos", render_mode="rgb_array",
                 observation_width=640, observation_height=480,
                 visualization_width=640, visualization_height=480):
        super().__init__()
        self.task, self.obs_type, self.render_mode = task, obs_type, render_mode
        self.observation_width, self.observation_height = observation_width, observation_height
        self.visualization_width, self.visualization_height = visualization_width, visualization_height
        self._env = make_dm_env(end_effector=False, render=True)

        img = spaces.Box(0, 255, (observation_height, observation_width, 3), np.uint8)
        if obs_type == "pixels":
            self.observation_space = spaces.Dict({"top": img})
        elif obs_type == "pixels_agent_pos":
            self.observation_space = spaces.Dict({
                "pixels": spaces.Dict({"top": img}),
                "agent_pos": spaces.Box(-1000.0, 1000.0, (len(JOINTS),), np.float64),
            })
        else:
            raise NotImplementedError(obs_type)
        self.action_space = spaces.Box(-1, 1, (len(ACTIONS),), np.float32)

    def render(self):
        return self._env.physics.render(height=self.visualization_height,
                                        width=self.visualization_width, camera_id="top")

    def _format(self, raw):
        top = raw["images"]["top"].copy()
        if self.obs_type == "pixels":
            return {"top": top}
        return {"pixels": {"top": top}, "agent_pos": raw["qpos"]}

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        if seed is not None:
            self._env.task._random = np.random.RandomState(seed)
        tasks.BOX_POSES[0] = tasks.sample_stack_poses(seed if seed is not None
                                                      else self.np_random.integers(1 << 31))
        ts = self._env.reset()
        return self._format(ts.observation), {"is_success": False}

    def step(self, action):
        _, reward, _, raw = self._env.step(np.asarray(action, dtype=np.float64))
        success = reward == 4
        return self._format(raw), reward, bool(success), False, {"is_success": bool(success)}

    def close(self):
        pass
