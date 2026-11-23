"""Convert recorded demos (episode_*.npz) into a LeRobot dataset.

Usage:
  python scripts/to_lerobot.py --demos demos --repo_id local/aloha_stack --root datasets/aloha_stack
"""
import argparse
import glob
import shutil
from pathlib import Path

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

TASK = "Put the small red box on top of the large blue box."
NAMES = [f"joint_{i}.pos" for i in range(14)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--demos", default="demos")
    ap.add_argument("--repo_id", default="local/aloha_stack")
    ap.add_argument("--root", default="datasets/aloha_stack")
    args = ap.parse_args()

    files = sorted(glob.glob(f"{args.demos}/episode_*.npz"))
    assert files, f"no episodes found in {args.demos}/"
    root = Path(args.root)
    if root.exists():
        shutil.rmtree(root)

    features = {
        "observation.images.top": {"dtype": "video", "shape": (480, 640, 3),
                                   "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (14,), "names": NAMES},
        "action": {"dtype": "float32", "shape": (14,), "names": NAMES},
    }
    ds = LeRobotDataset.create(repo_id=args.repo_id, fps=50, features=features, root=root,
                               robot_type="aloha", use_videos=True)
    for i, f in enumerate(files):
        d = np.load(f)
        for img, s, a in zip(d["images"], d["state"], d["action"]):
            ds.add_frame({"observation.images.top": img,
                          "observation.state": s.astype(np.float32),
                          "action": a.astype(np.float32),
                          "task": TASK})
        ds.save_episode()
        print(f"episode {i + 1}/{len(files)} written")
    ds.finalize()
    print(f"dataset ready: {root}  ({ds.num_episodes} episodes, {ds.num_frames} frames)")


if __name__ == "__main__":
    main()
