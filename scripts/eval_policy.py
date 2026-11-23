"""Run LeRobot's evaluator on the custom stacking env.

Importing aloha_stack registers "gym_aloha/AlohaStack-v0", then this hands all
arguments to the normal `lerobot-eval` command. Example:

  MUJOCO_GL=egl python scripts/eval_policy.py \
      --policy.path=outputs/train/act_aloha_stack/checkpoints/last/pretrained_model \
      --env.type=aloha --env.task=AlohaStack-v0 \
      --eval.n_episodes=10 --eval.batch_size=1 --eval.use_async_envs=false \
      --policy.device=cuda --output_dir=outputs/eval/act_aloha_stack
"""
import os
import sys
from importlib.metadata import entry_points
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import aloha_stack  # noqa: E402,F401  (registers the env)

ep = next(e for e in entry_points(group="console_scripts") if e.name == "lerobot-eval")
sys.argv = ["lerobot-eval", *sys.argv[1:]]
sys.exit(ep.load()())
