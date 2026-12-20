# Cone Cube Insertion: MuJoCo Gymnasium environments

A cube has **four curved cones on the corners of one face**. The task is to slide them into a **second, hollow
cube (the socket)**: when seated, the cones are inside the socket and the cube itself stays outside.

Three environments:

| ID | Who moves the cube | Task |
| --- | --- | --- |
| `AlohaPlug-v0` | The right arm of the **ALOHA robot** (ViperX), end-effector control | Pick it up and plug it into the socket |
| `AlohaUnplug-v0` | Same | Pull it out of the socket |
| `ConeCube-v0` | A direct force and torque on the cube (no robot) | Plug it in |

## ALOHA plug and unplug

<p align="center">
  <img src="media/aloha_plug.gif" alt="The left arm cuts and lifts off a gum flap over the socket; the right arm takes the leaning cube from its tray and plugs it in along its axis" width="420">
  <img src="media/aloha_unplug.gif" alt="The left arm cuts the gum flap off the leaning cube, drills the bone round its cones, and the right arm pulls it out along its axis" width="420"><br>
  <sub>Scripted expert. Left: plug (green ghost = goal). Right: unplug.</sub>
</p>

The robot is the bimanual ALOHA from `gym-aloha` (the same model as the ACT stacking project), and both arms work.
Everything is scaled to its gripper: a 4 cm cube and 3.5 cm cones.

**The scene.** The bone is an upright block on the table, 9 cm tall; neither arm can pass through it. Two cone cubes
stand on its top, side by side, cones pointing down into sockets in the bone:

- The **straight cube** stands upright and sits two bone cells (1.4 cm) deep in a pocket in the bone top. The robot
  must not touch it.
- The **acute cube** is the one the robot plugs or unplugs. It leans 30° from vertical (`acute_deg`) toward the
  straight cube, with its cones in the bone at that angle. It comes out and goes in along its own leaning axis, which
  matches the right gripper's 60° tilt.

| `which` | Acute cube (robot moves it) | Straight cube (must not be touched) |
| --- | --- | --- |
| `"first"` (default) | orange | blue |
| `"second"` | blue | orange |

**Gum.** One continuous sheet of soft gum covers both cubes and the bone top. It has a 6 mm cap over each cube (top and
four sides; the straight cube's cap goes down into its pocket) and an 18 mm layer on the bone top round the cubes' feet.
For plug, that layer also covers the empty socket. The cubes cannot pass through the gum, so it has to be cut with the
scalpel, which stands in a stand on the table:

1. Two cuts across the layer, on either side of the acute cube's cap (or of the socket, for plug), cut out a flap
   (`info["flap_free"]`).
2. The flap stays stuck in place until the left hand takes hold of it and lifts it off, which exposes the bone.

The sheet is drawn as one piece, with dark incision lines where the blade went through. For contact it is modelled by
hidden 5 mm cells; `info["gum_cut"]` counts the cells the blade has parted.

**Bone and drill.** For unplug, the acute cube is a tight press fit in the bone. It is held fast until the bone that
grips its cones, and the bone its curved cones would sweep through on the way out, have been drilled away. The drill
stands in a second stand (orange handle); its bit cuts only bone (`info["bone_cut"]`, `info["cube_tight"]`).

**Plug start.** For plug, the acute cube starts in a tray: a small bone block with a socket already made for it, at
the same lean. The tray is moved up to 2 cm each way along the table (`start_offset`).

**What the robot does:**

- Unplug: the left arm takes the scalpel and cuts the flap's outline, then puts the scalpel back. It lifts the flap
  off and sets it down on the table, then takes the drill and drills out the bone round the cones. Finally the right
  arm grips the cube's two side faces and pulls it out along its axis.
- Plug: the left arm cuts the flap and lifts it off. The right arm then takes the cube out of its tray along its axis,
  carries it over the bone and inserts it along its axis.

**Rules.** Any contact of the robot or the acute cube with the straight cube fails the episode
(`info["touched_other"]`, −1 per contact step), and so does pushing the straight cube 3 mm or more
(`info["second_moved"]`). Plug succeeds when the acute cube is within 6 mm and 0.1 rad of its leaning seated pose.
Unplug succeeds once every one of its cone tips is 1 cm above the bone top (`info["tip_depth"]`).

```python
env = gym.make("AlohaPlug-v0", which="second")     # or AlohaUnplug-v0; gum=False leaves the gum off
```

| | |
| --- | --- |
| **Action** (9, in [-1, 1]) | Right gripper: move by up to 1 cm per step in x, y, z; turn about the vertical by up to 0.05 rad; −1 closed … +1 open. Left gripper (points straight down): move by up to 1 cm per step in x, y, z; −1 closed … +1 open |
| **Observation** (36) | Pinch point between the fingertips (3), gripper yaw (1), gripper opening (1), acute cube position (3), quaternion (4), velocity (3), its seated position (3) and quaternion (4), straight cube position (3) and quaternion (4), left pinch point (3), left gripper opening (1), scalpel blade tip (3) |
| **Reward** | Dense progress toward the goal, minus a small motion cost; +10 on success |
| **Episode** | 1200 steps at 50 Hz (24 s) with gum, else 600 |

The grippers are driven through mocap bodies welded to them. `pinch_point()` is measured from the fingertip pads, so
it already includes the arm's small sag under gravity.

**Scripted expert** (`scripts/scripted_plug.py --task plug|unplug [--which second]`) works closed-loop on the poses.
Over the four task × `which` combinations it scored **80/80 successes**, and the straight cube was never touched.

| Task | Median steps |
| --- | --- |
| Plug | about 500 |
| Unplug | about 900 |

These checks fail as they should:

- Without cutting, plug and unplug both fail.
- Without drilling, unplug fails, because the cube stays tight.

## Force-controlled version (`ConeCube-v0`)

<p align="center">
  <img src="media/insert.gif" alt="The cube slides along the table until its four curved cones are inside the socket cube" width="420">
  <img src="media/seated_side.png" alt="Side view of the seated pose: cones inside the socket, cube outside" width="420"><br>
  <sub>Left: the scripted baseline seating the object (green ghost = target). Right: the seated pose from the side.</sub>
</p>
<p align="center">
  <img src="media/object.png" alt="The object with curved cones, and the straight-cone variant" width="640"><br>
  <sub>Default curved cones (60° bend), and straight cones (<code>bend=0</code>). All four cones stay parallel.</sub>
</p>

```python
import gymnasium as gym
import cone_cube_env                     # registers the three environments

env = gym.make("AlohaPlug-v0", render_mode="rgb_array")      # or AlohaUnplug-v0, ConeCube-v0
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

### Spaces and reward

| | |
| --- | --- |
| **Action** (6, in [-1, 1]) | Force on the object in x, y, z (world frame, up to 8 N) and torque about its own x, y, z axes (up to 0.3 N·m) |
| **Observation** (20) | Object position (3), quaternion (4), linear velocity (3), angular velocity (3), target position (3), target quaternion (4) |
| **Start** | On the table, cone tips 3–10 cm in front of the opening, up to 3 cm off to the side and turned up to ±15° |
| **Reward** | −position error / 5 cm − 0.5 × orientation error (rad) − 0.01 × ‖action‖² − 0.1 while touching the socket walls; +10 when seated |
| **Success** | Within 1 cm and 0.1 rad (6°) of the seated pose; ends the episode |
| **Episode** | 500 steps at 50 Hz (10 s); MuJoCo runs at 500 Hz |

Gravity and table friction are on. Because the cones bend, the object can only go in when it is lined up: it has to be
centered and square to the opening before it is pushed home.

**Baseline:** `scripts/scripted_insert.py` lines the object up, then pushes it in. It seats the object in 20 of 20
random starts, in about 100 steps (2 s). A random policy never succeeds.

## Changing the shape

Everything is a parameter of `Geometry`; the start distribution is set on the environment:

```python
from cone_cube_env import ConeCubeEnv, Geometry
import numpy as np

env = ConeCubeEnv(geometry=Geometry(
    cube_half=0.05,                       # 10 cm cube
    cone_length=0.07, cone_base_radius=0.016, cone_tip_radius=0.002,
    bend=np.deg2rad(60),                  # 0 for straight cones
    socket_half=0.08,                     # socket: 16 cm inside
), start_gap=(0.03, 0.10), start_offset=0.03, start_yaw_deg=15)
```

MuJoCo has no cone shape and treats each collision mesh as convex, so each cone is built from short frustum segments
(`segments`, 6 by default) along a circular arc. Each piece is convex, so collisions with the curved cone stay
accurate. The socket is four walls (back, two sides, top) on the table, open toward the object.

## Files

| Path | What it does |
| --- | --- |
| `cone_cube_env/geometry.py` | Builds the cone meshes, the socket and the MuJoCo scene |
| `cone_cube_env/env.py` | `ConeCube-v0`: force-controlled environment |
| `cone_cube_env/aloha_env.py` | `AlohaPlug-v0` / `AlohaUnplug-v0`: ALOHA robot scene and environment |
| `scripts/scripted_plug.py` | Scripted ALOHA expert for plug and unplug; saves `aloha_<task>.gif` |
| `scripts/scripted_insert.py` | Scripted baseline for `ConeCube-v0`; saves `insert.gif` |
| `scripts/random_rollout.py` | Runs a random policy and saves `rollout.gif` |
