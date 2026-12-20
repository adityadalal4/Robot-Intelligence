"""Cube with four curved cones on one face, to be inserted into a socket cube: a MuJoCo Gymnasium environment.

    import gymnasium as gym, cone_cube_env
    env = gym.make("ConeCube-v0", render_mode="rgb_array")
"""
from gymnasium.envs.registration import register, registry

from .env import ConeCubeEnv
from .geometry import Geometry

if "ConeCube-v0" not in registry:
    register(id="ConeCube-v0", entry_point="cone_cube_env.env:ConeCubeEnv", max_episode_steps=500)
    register(id="AlohaPlug-v0", entry_point="cone_cube_env.aloha_env:AlohaPlugEnv",
             max_episode_steps=1000, kwargs={"task": "plug"})
    register(id="AlohaUnplug-v0", entry_point="cone_cube_env.aloha_env:AlohaPlugEnv",
             max_episode_steps=1000, kwargs={"task": "unplug"})

__all__ = ["ConeCubeEnv", "Geometry"]
