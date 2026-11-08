"""Record scripted demonstrations for the stacking task.

For each episode:
  1. run the scripted expert in end-effector (mocap) mode -> joint trajectory
  2. replay that joint trajectory in the joint-position env (what the policy controls),
     rendering the top camera
  3. keep the episode only if the replay ends in success (reward 4)

Saves one .npz per episode: images (T,480,640,3 uint8), state (T,14), action (T,14).

Usage:
  MUJOCO_GL=egl python scripts/record_demos.py --n 50 --out demos
"""
import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from aloha_stack import tasks  # noqa: E402
from aloha_stack.env import make_dm_env  # noqa: E402
from aloha_stack.scripted_policy import EPISODE_LEN, StackPolicy  # noqa: E402


def expert_joint_trajectory(ee_env, seed):
    tasks.BOX_POSES[0] = tasks.sample_stack_poses(seed)
    ts = ee_env.reset()
    pol = StackPolicy()
    qpos, grip_cmd = [], []
    for _ in range(EPISODE_LEN):
        a = pol(ts)
        ts = ee_env.step(a)
        qpos.append(ts.observation["qpos"])
        grip_cmd.append([a[7], a[15]])
    if ts.reward != 4:
        return None
    traj = np.array(qpos)
    g = np.array(grip_cmd)
    traj[:, 6], traj[:, 13] = g[:, 0], g[:, 1]   # use commanded gripper, not measured (as in ACT)
    return traj


def replay(joint_env, seed, traj):
    tasks.BOX_POSES[0] = tasks.sample_stack_poses(seed)
    ts = joint_env.reset()
    images, states, rewards = [], [], []
    for a in traj:
        images.append(ts.observation["images"].get("top"))
        states.append(ts.observation["qpos"])
        ts = joint_env.step(a)
        rewards.append(ts.reward)
    return np.array(images), np.array(states, np.float32), np.array(traj, np.float32), rewards


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=50, help="number of successful episodes to save")
    ap.add_argument("--out", default="demos")
    ap.add_argument("--start_seed", type=int, default=0)
    args = ap.parse_args()
    os.environ.setdefault("MUJOCO_GL", "egl")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ee_env = make_dm_env(end_effector=True, render=False)
    joint_env = make_dm_env(end_effector=False, render=True)

    saved, seed, tried = 0, args.start_seed, 0
    while saved < args.n:
        t0 = time.time()
        tried += 1
        traj = expert_joint_trajectory(ee_env, seed)
        if traj is None:
            print(f"seed {seed}: expert failed, skipped")
            seed += 1
            continue
        imgs, states, actions, rewards = replay(joint_env, seed, traj)
        if rewards[-1] != 4:
            print(f"seed {seed}: replay failed (max reward {max(rewards)}), skipped")
            seed += 1
            continue
        np.savez_compressed(out / f"episode_{seed:05d}.npz", images=imgs, state=states,
                            action=actions, seed=seed)
        saved += 1
        print(f"seed {seed}: saved episode {saved}/{args.n}  ({time.time() - t0:.0f}s)")
        seed += 1
    print(f"done: {saved} episodes from {tried} tries -> {out}/")


if __name__ == "__main__":
    main()
