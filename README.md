<!--START-->


<!--END-->

# Robot Intelligence: ALOHA Box Stacking with ACT

**A new bimanual manipulation task in MuJoCo, a scripted expert that demonstrates it, and an imitation-learning
pipeline that trains an ACT policy on those demonstrations with Hugging Face LeRobot.**

<a href="https://colab.research.google.com/github/adityadalal4/Robot-Intelligence/blob/main/aloha_stack_colab.ipynb"><img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Colab"></a>
![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![MuJoCo](https://img.shields.io/badge/MuJoCo-dm__control-1f6feb)
![LeRobot](https://img.shields.io/badge/%F0%9F%A4%97%20LeRobot-ACT-ffcc4d)

<p align="center">
  <img src="assets/stack_demo.gif" alt="Simulated ALOHA robot: the right arm picks up the small red box and places it on top of the large blue box" width="560">
  <br><sub>Scripted expert demonstration (seed 0), replayed in joint space. It ends with reward 4: the red box is resting on the blue box.</sub>
</p>

## The task

The ALOHA robot has two ViperX 300s arms. Its **right arm must pick up a small red box (4 cm cube) and place it on top
of a large blue box (7 × 7 × 5 cm)**, and the blue box must stay on the table underneath. Both boxes start at random
positions each episode.

| Reward | Meaning |
| :---: | --- |
| 1 | A gripper finger touches the small box |
| 2 | The small box is lifted off the table |
| 3 | The small box touches the large box |
| **4** | **Success:** the small box rests on the large box with the gripper released, and the large box is still on the table |

The task runs at 50 Hz, with 400 steps (8 s) per episode. The policy observes a 640×480 top-camera image and the 14
joint positions, and it outputs 14 joint targets (6 joints and a gripper per arm). The environment is registered as
`gym_aloha/AlohaStack-v0` and has the same interface as `gym-aloha`, so LeRobot's `--env.type=aloha` drives it
unchanged.

## How it works

```
random box layout ─► scripted expert (end-effector space) ─► joint trajectory ─► replay with camera ─► keep successes
                                                                                         │
             evaluate in AlohaStack-v0 ◄── train ACT (LeRobot) ◄── LeRobot dataset ◄─────┘
```

1. **Scene.** `assets.py` reuses the ALOHA robot model from `gym-aloha` and adds the two boxes (with free joints,
   friction and mass). It writes two scenes: a joint-controlled one for the policy, and an end-effector one where
   mocap bodies are welded to the grippers, for the expert.
2. **Scripted expert.** `scripted_policy.py` moves the right gripper through waypoints: above the small box, down,
   close, lift, over the large box, lower, release, retreat. The gripper is tilted 60° down, as in the original ACT
   scripted policies. The expert is **closed-loop**: at three points during placement it measures where the box
   actually sits in the hand and re-aims, so the *box*, not the gripper, lands centered even if it slipped.
3. **Demonstrations.** `record_demos.py` runs the expert in end-effector space and records the joint trajectory.
   It then replays that trajectory in the joint-controlled scene while rendering the camera, which is exactly what
   the policy will control. An episode is kept only if the replay also ends in success. Gripper actions use the
   commanded rather than the measured position, as in ACT.
4. **Dataset.** `to_lerobot.py` converts the episodes into a LeRobot dataset: top-camera video plus 14-D state and
   action at 50 fps, with the language instruction *"Put the small red box on top of the large blue box."*
5. **Policy.** An **ACT** (Action Chunking with Transformers) policy is trained with `lerobot-train`, then evaluated
   in the stacking environment with `eval_policy.py`. That script registers the environment and then hands
   everything to `lerobot-eval`.

**Scripted expert success:** 44 of 50 random layouts in end-effector mode. Failed episodes are skipped
automatically when recording, so the dataset holds successful demonstrations only.

## Quick start

The easiest way to run everything is the **[Colab notebook](https://colab.research.google.com/github/adityadalal4/Robot-Intelligence/blob/main/aloha_stack_colab.ipynb)**
(a T4 GPU is enough). It installs LeRobot, records 50 demos, builds the dataset, trains ACT with checkpoints saved
to Google Drive, and evaluates.

To run locally (Python 3.12, tested with LeRobot 0.7.1):

```bash
pip install "lerobot[aloha,training]"
export MUJOCO_GL=egl            # or osmesa on machines without a GPU

python scripts/record_demos.py --n 50 --out demos
python scripts/to_lerobot.py --demos demos --root datasets/aloha_stack

lerobot-train --dataset.repo_id=local/aloha_stack --dataset.root=datasets/aloha_stack \
  --policy.type=act --policy.device=cuda --policy.push_to_hub=false \
  --steps=50000 --batch_size=8 --save_freq=10000 --output_dir=outputs/train/act_aloha_stack

python scripts/eval_policy.py \
  --policy.path=outputs/train/act_aloha_stack/checkpoints/last/pretrained_model \
  --env.type=aloha --env.task=AlohaStack-v0 --eval.n_episodes=10 --eval.batch_size=1 \
  --eval.use_async_envs=false --policy.device=cuda --output_dir=outputs/eval/act_aloha_stack
```

Use the environment directly from Python:

```python
import gymnasium as gym
import aloha_stack                      # registers AlohaStack-v0

env = gym.make("gym_aloha/AlohaStack-v0", obs_type="pixels_agent_pos")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

## Second task: cone-cube plug and unplug through gum and bone

<p align="center">
  <img src="cone_cube/media/aloha_unplug.gif" alt="The left arm cuts and lifts off a gum flap and drills into the bone's side face; the right arm pulls the leaning cube out along its axis" width="400">
  <img src="cone_cube/media/aloha_plug.gif" alt="The left arm cuts and lifts off the gum flap over the socket; the right arm takes the cube from its tray and inserts it along its axis" width="400"><br>
  <sub>Scripted expert, both arms. Left: unplug. Right: plug.</sub>
</p>

[`cone_cube/`](cone_cube) is a second set of Gymnasium environments on the same ALOHA robot:
`AlohaPlug-v0` and `AlohaUnplug-v0`.

**The scene.** A cube with four curved cones on one face plugs into bone.

- The bone is an upright block on the table that neither arm can pass through.
- Two cubes stand on its top, cones pointing down into the bone.
- The **straight cube** sits in a pocket in the bone top and must not be touched.
- The **acute cube** leans 30° toward the straight one and sits deep in the bone. It goes in and comes out along its
  own leaning axis.
- One sheet of soft gum covers both cubes and the bone top.

**What the robot does:**

- **Unplug:** the left arm takes a scalpel from its stand and cuts the outline of a gum flap. It lifts the flap off
  to expose the bone. Then it takes an angled drill and bores in through the bone's side face, never through the
  cube, removing only the bone the cube would slide through on its way out. The bone hides the cones, so the drill
  goes **by feel**: the observation includes how close the bit is to a cube's hard surface, and if the bit touches
  the cube, the cube is broken and the episode fails. Finally the right arm pulls the cube out along its axis.
- **Plug:** the left arm cuts and removes the flap over the socket. The right arm then takes the cube from a tray and
  inserts it along its axis.

**Results.** The scripted expert plans its bores from the cube's visible pose and the known shape of its cones, and
never looks inside the bone.

- Plug: 20/20, with gum on and off, for either cube, over random tray positions.
- Unplug: every case succeeds (gum on or off, either cube), and no cube was ever broken.
- The straight cube is never touched.

- Without cutting, both tasks fail.
- Without drilling, unplug fails.

**Your own tooth.** `cone_cube/scripts/xray_to_model.py` turns a dental X-ray into the tooth the robot plugs and
unplugs. It segments the tooth (SAM, or GrabCut without a checkpoint) and measures the crown and roots. The crown
becomes the cube and the roots its cones, at the robot's scale. For a 3D tooth, its mask goes to
[xray-sam3d](https://github.com/adityadalal4/xray-sam3d) (SAM 3D fine-tuned on X-rays), and that repo's 3D output
comes back in the same way. See [Your own tooth from an X-ray](cone_cube/README.md#your-own-tooth-from-an-x-ray). Given an X-ray 3D model of the jaw, `cone_cube/scripts/xray_jaw.py`
takes the scanned tooth itself out of it, or plugs it back in (no cone cube is made). The tooth stands where it is in the scan, at its tilt, with the neighbouring teeth at the scan's
spacing; they must not be touched. The bone is a solid, rounded ridge with one continuous layer of gum on it; the drilling goes by an
X-ray view shown beside the camera's. A tooth that is not straight comes out along the way that clears its neighbours, and the gum can cover it over. See [The tooth in its jaw](cone_cube/README.md#the-tooth-in-its-jaw-from-an-x-ray-3d-model).

### From an X-ray to the robot, end to end

📄 **Preprint:** [From a Dental X-ray to Robotic Tooth Extraction (PDF)](cone_cube/paper/preprint.pdf)

`cone_cube/scripts/xray_to_robot.py` takes a dental X-ray all the way to the robot: **X-ray → important part →
3D model → plug / unplug**.

```bash
cd cone_cube
python scripts/xray_to_robot.py my_xray.png                    # a window opens: draw a box round each tooth
python scripts/xray_to_robot.py my_xray.png --tooth-boxes 1824 820 1970 1091  1970 820 2124 1057  2095 814 2270 1037 --task both
```

1. **Important part.** Draw a box round the tooth to take out and round each neighbour, crowns and roots,
   left to right. One box round them all also works (`--box ... --teeth 3`), but it is less reliable.
2. **Teeth and bone from the X-ray.** In each box the tooth is what is brighter than the bone round it.
   Neighbouring teeth are split along the darker line between them. The bone is the X-ray's own jaw below
   the gum line.
3. **3D model.** The X-ray is turned so the bite line is level, since a panoramic tips the back teeth. Each
   row of each tooth, and each root separately, is given a round cross-section, because one X-ray has no
   depth. The model is saved as `jaw.npy`, and `found.png` shows what was found.
4. **Robot.** The tooth stands between its neighbours at the X-ray's spacing and tilt, in a solid, rounded
   bone ridge under one continuous layer of gum. The robot cuts the gum, lifts the flap and drills, steering
   by an X-ray view shown beside the camera. It then unplugs the tooth, plugs it back in, or both
   (`--task`), and saves GIFs. `--tooth K` picks the tooth (0 is the leftmost), and `--upper` handles
   upper teeth.

**How the robot moves.** The left arm does the surgery and the right arm handles the tooth.

- **Both tasks:** the left arm takes the scalpel from its stand, cuts the gum on both sides of the tooth (or of the empty
  socket), puts the scalpel back, then lifts the loose gum flap off the bone and sets it aside.
- **Unplug:** the left arm takes the drill and makes each planned bore straight in from the bone's side face. It slows
  near a tooth and backs out at once if it feels one. Bone still holding the tooth gets one more bore, then the drill
  goes back. The right hand comes down the tooth's axis, grips the crown, and pulls the tooth out slowly along its way
  out (the axis, or the way past its neighbour for an impacted tooth), then lets go.
- **Plug:** the right hand lifts the tooth out of a tray, carries it high and slowly over the socket, and lines it up
  above the neighbouring crowns. It then lowers it down the socket's axis, steering by the root tips and slowing once
  they are in, so the socket straightens the tooth. It lets go and backs away.

More detail is in the [preprint](cone_cube/paper/preprint.pdf), section 2.5.

<p align="center">
  <img src="cone_cube/media/xray_to_robot_found.png" alt="Two real panoramic X-rays with the three lower molars found in each from boxes alone, beside the 3D models built from them" width="720"><br>
  <em>Real panoramic X-rays (DENTEX train_588, top; train_291, bottom): the teeth found from boxes alone, beside the 3D model built from each.</em>
</p>

<p align="center">
  <img src="cone_cube/media/aloha_unplug_jaw.gif" alt="The robot unplugging the second molar built from the real X-ray, with the X-ray view beside the camera" width="49%">
  <img src="cone_cube/media/aloha_unplug_jaw_impacted.gif" alt="The robot taking out the impacted wisdom tooth from under the gum" width="49%"><br>
  <em>Left: the second molar unplugged. Right: the impacted wisdom tooth, covered by the gum, taken out along the way that clears its neighbour.</em>
</p>

Results from boxes alone, with gum:

| X-ray | Tooth | Unplug | Plug |
|---|---|---|---|
| `train_588`, lower left | second molar (tilted 10°) | success, 1122 steps | success, 642 steps |
| `train_588`, lower left | impacted wisdom tooth (tilted 48°, under the gum) | success, 1091 steps | |
| `train_291`, lower left | second molar (tilted 14°) | success, 941 steps | success, 646 steps |

No neighbouring tooth was touched in any run. These are two X-rays so far. The boxes were taken from the
dataset's tooth boxes, standing in for boxes drawn by hand. DENTEX (Hamamci et al., MICCAI 2023) is CC
BY-NC-SA 4.0, and so are the images, GIFs and grid made from it. More detail is in
[`cone_cube/README.md`](cone_cube/README.md#any-x-ray-end-to-end).

The folder also has `ConeCube-v0`, a robot-free version in which a force pushes the cube into a hollow socket.
Details are in [`cone_cube/README.md`](cone_cube/README.md).

```bash
cd cone_cube && pip install -r requirements.txt
MUJOCO_GL=egl python scripts/scripted_plug.py --task unplug     # or --task plug; --which second
```

## Repository layout

| Path | What it does |
| --- | --- |
| [`aloha_stack/assets.py`](aloha_stack/assets.py) | Builds the MuJoCo scenes: ALOHA robot plus the two boxes |
| [`aloha_stack/tasks.py`](aloha_stack/tasks.py) | Joint and end-effector control tasks, the 0–4 reward, random box layouts |
| [`aloha_stack/env.py`](aloha_stack/env.py) | Gymnasium environment `gym_aloha/AlohaStack-v0` |
| [`aloha_stack/scripted_policy.py`](aloha_stack/scripted_policy.py) | Closed-loop scripted expert that generates demonstrations |
| [`scripts/record_demos.py`](scripts/record_demos.py) | Expert → joint trajectory → camera replay → keep successes only |
| [`scripts/to_lerobot.py`](scripts/to_lerobot.py) | Recorded demos → LeRobot dataset |
| [`scripts/eval_policy.py`](scripts/eval_policy.py) | Runs `lerobot-eval` on the custom environment |
| [`aloha_stack_colab.ipynb`](aloha_stack_colab.ipynb) | End-to-end pipeline on Colab |
| [`ACT.ipynb`](ACT.ipynb) | Getting started: sets up LeRobot and `gym-aloha`, and evaluates the pretrained ACT policy on the built-in cube-transfer task |
| [`cone_cube/cone_cube_env/aloha_env.py`](cone_cube/cone_cube_env/aloha_env.py) | Cone-cube plug / unplug on ALOHA: upright bone, gum sheet and flap, scalpel, drill, tray |
| [`cone_cube/scripts/scripted_plug.py`](cone_cube/scripts/scripted_plug.py) | Two-arm scripted expert: cut, lift the flap, drill, plug or unplug |
| [`cone_cube/cone_cube_env/xray.py`](cone_cube/cone_cube_env/xray.py) | Your X-ray, or xray-sam3d's 3D output, to the task's tooth model |
| [`cone_cube/scripts/xray_to_robot.py`](cone_cube/scripts/xray_to_robot.py) | End to end: an X-ray and a box round each tooth → 3D model → the robot unplugs / plugs the tooth |
| [`cone_cube/scripts/real_xray_jaw.py`](cone_cube/scripts/real_xray_jaw.py) | A jaw from one real X-ray with given tooth outlines (DENTEX or your masks) → labelled 3D grid |
| [`cone_cube/cone_cube_env/xray_scene.py`](cone_cube/cone_cube_env/xray_scene.py) | The scanned tooth itself in its jaw, from an X-ray 3D model: neighbouring teeth at the scan's spacing |
| [`readme.py`](readme.py) | Refreshes the stats section at the bottom of this README every day (GitHub Actions) |

## Acknowledgements

Built on [LeRobot](https://github.com/huggingface/lerobot), [gym-aloha](https://github.com/huggingface/gym-aloha)
and [dm_control](https://github.com/google-deepmind/dm_control). ACT and the ALOHA robot come from
[Zhao et al., *Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware*](https://tonyzhaozh.github.io/aloha/) (RSS 2023).

---

<!-- START -->
**Last updated:** 2026-12-21

1 stars · 0 forks · 0 open issues

**Recent commits:**

- 2026-12-21 · Cone cube jaw scene: rounded solid bone, continuous gum, X-ray view, tilted and covered teeth
- 2026-12-21 · Cone cube jaw scene: plug and unplug the scanned tooth itself
- 2026-12-21 · Cone cube jaw scene: plug the tooth back in between its neighbours
- 2026-12-21 · Cone cube: take the tooth out of its jaw, from an X-ray 3D model
- 2026-12-21 · Cone cube: build the tooth from your own X-ray, or from xray-sam3d's 3D output

**Files in repo:** 42
<!-- END -->
