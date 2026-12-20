"""Scripted baseline: line the cones up with the socket, then push them in.

Seats the object in 20/20 random starts (median ~100 steps, 2 s). Saves insert.gif.

    MUJOCO_GL=egl python scripts/scripted_insert.py      # osmesa on machines without a GPU
"""
import sys
from pathlib import Path

import gymnasium as gym
import imageio
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import cone_cube_env  # noqa: E402,F401  (registers ConeCube-v0)


def policy(obs: np.ndarray) -> np.ndarray:
    p, q, v, w, tp = obs[:3], obs[3:7], obs[7:10], obs[10:13], obs[13:16]
    err = tp - p
    rot = 2 * np.sign(q[0]) * q[1:4]                     # small-angle rotation error (target = identity)
    aligned = abs(err[1]) < 0.005 and np.linalg.norm(rot) < 0.05
    goal_x = err[0] if aligned else min(err[0] + 0.025, 0)  # stay out of the socket until lined up
    fx = 30 * goal_x - 3 * v[0] + 0.5 * np.sign(goal_x) * (abs(goal_x) > 0.002)   # + friction feed-forward
    fy = 40 * err[1] - 8 * v[1] + 0.4 * np.sign(err[1]) * (abs(err[1]) > 0.002)
    return np.clip(np.r_[fx, fy, 0.0, -6 * rot - 0.8 * w], -1, 1)


if __name__ == "__main__":
    env = gym.make("ConeCube-v0", render_mode="rgb_array")
    successes, frames = 0, []
    for seed in range(20):
        obs, info = env.reset(seed=seed)
        for t in range(500):
            obs, reward, terminated, truncated, info = env.step(policy(obs))
            if seed == 0 and t % 2 == 0:
                frames.append(env.render())
            if terminated or truncated:
                break
        successes += info["is_success"]
    imageio.mimsave("insert.gif", frames + frames[-1:] * 15, duration=40, loop=0)
    print(f"seated {successes}/20 -> insert.gif")
    env.close()
