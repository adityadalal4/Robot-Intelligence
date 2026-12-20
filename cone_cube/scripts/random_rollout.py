"""Run a random policy for one episode and save a GIF.

    MUJOCO_GL=egl python scripts/random_rollout.py      # osmesa on machines without a GPU
"""
import sys
from pathlib import Path

import gymnasium as gym
import imageio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cone_cube_env  # noqa: E402,F401  (registers ConeCube-v0)

env = gym.make("ConeCube-v0", render_mode="rgb_array")
obs, info = env.reset(seed=0)
frames, total = [env.render()], 0.0
for _ in range(250):
    obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
    total += reward
    frames.append(env.render())
    if terminated or truncated:
        break
imageio.mimsave("rollout.gif", frames[::2], duration=40, loop=0)   # 25 fps
print(f"return {total:.1f}, final position error {info['pos_error']:.3f} m -> rollout.gif")
env.close()
