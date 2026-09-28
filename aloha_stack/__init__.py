"""Custom ALOHA task: put the small box on top of the large box.

Importing this package registers the env twice:
  - "aloha_stack/AlohaStack-v0"
  - "gym_aloha/AlohaStack-v0"   (so LeRobot's --env.type=aloha --env.task=AlohaStack-v0 finds it)
"""
from gymnasium.envs.registration import register, registry

for _id in ("aloha_stack/AlohaStack-v0", "gym_aloha/AlohaStack-v0"):
    if _id not in registry:
        register(
            id=_id,
            entry_point="aloha_stack.env:AlohaStackEnv",
            max_episode_steps=400,
            nondeterministic=True,
            kwargs={"obs_type": "pixels", "task": "stack"},
        )
