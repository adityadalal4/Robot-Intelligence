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
  <img src="media/aloha_unplug.gif" alt="The left arm cuts the gum flap off the leaning cube, drills the bone beside it from the bone's side face, and the right arm pulls it out along its axis" width="420"><br>
  <sub>Scripted expert. Left: plug (green ghost = goal). Right: unplug.</sub>
</p>

The robot is the bimanual ALOHA from `gym-aloha` (the same model as the ACT stacking project), and both arms work.
Everything is scaled to its gripper: a 4 cm cube and 3.5 cm cones.

**The scene.** The bone is an upright block on the table, 9 cm tall; neither arm can pass through it. Two cone cubes
stand on its top, side by side, cones pointing down into sockets in the bone:

- The **straight cube** stands upright and sits two bone cells (1.4 cm) deep in a pocket in the bone top. The robot
  must not touch it.
- The **acute cube** is the one the robot plugs or unplugs. It leans 30° from vertical (`acute_deg`) toward the
  straight cube, with its cones in the bone at that angle, and is sunk a further 1.6 cm down its axis (`ACUTE_SINK`),
  so a good part of the cube itself is in the bone. It comes out and goes in along its own leaning axis, which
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

**Bone and drill.** For unplug, the acute cube is a tight press fit in the bone (`info["cube_tight"]`). It is held
fast until the bone it would slide through on the way out along its axis has been drilled away: the bone pressed on its
sides and the bone its curved cones would sweep through. Nothing else has to go, and every bone cell drilled costs a
little reward (`info["bone_cut"]`), so the aim is to take as little bone as possible.

The drill is an angled handpiece (orange handle) lying on a stand beside the bone. The left hand picks it up and bores
straight in through the bone's **side face**, never down through the cube.

**Drilling by feel.** The bone hides the cones, so the drill cannot be steered by looking at them. The observation
carries `drill_feel`: 0 while the bit is more than 1.5 mm from any cube, rising to 3 as it closes in. If the bit
comes within 0.2 mm of a cube, the cube is broken (`info["cube_broken"]`): −5 reward, and the episode can no longer
succeed. Once its bone is gone the cube stays seated until both right fingers hold it.

**Plug start.** For plug, the acute cube starts in a tray: a small bone block with a socket already made for it, at
the same lean. The tray is moved up to 2 cm each way along the table (`start_offset`).

**What the robot does:**

- Unplug: the left arm takes the scalpel and cuts the flap's outline, then puts the scalpel back. It lifts the flap
  off and sets it down on the table. Then it takes the drill and bores into the bone's side face (see below). Finally
  the right arm grips the cube's two side faces and pulls it out along its axis.
- Plug: the left arm cuts the flap and lifts it off. The right arm then takes the cube out of its tray along its axis,
  carries it over the bone and inserts it along its axis.

**Rules.** Breaking the acute cube with the drill fails the episode. So does any contact of the robot or the acute
cube with the straight cube
(`info["touched_other"]`, −1 per contact step), and so does pushing the straight cube 3 mm or more
(`info["second_moved"]`). Plug succeeds when the acute cube is within 6 mm and 0.1 rad of its leaning seated pose.
Unplug succeeds once every one of its cone tips is 1 cm above the bone top (`info["tip_depth"]`).

```python
env = gym.make("AlohaPlug-v0", which="second")     # or AlohaUnplug-v0; gum=False leaves the gum off
```

| | |
| --- | --- |
| **Action** (9, in [-1, 1]) | Right gripper: move by up to 1 cm per step in x, y, z; turn about the vertical by up to 0.05 rad; −1 closed … +1 open. Left gripper (points straight down): move by up to 1 cm per step in x, y, z; −1 closed … +1 open |
| **Observation** (37) | Pinch point between the fingertips (3), gripper yaw (1), gripper opening (1), acute cube position (3), quaternion (4), velocity (3), its seated position (3) and quaternion (4), straight cube position (3) and quaternion (4), left pinch point (3), left gripper opening (1), scalpel blade tip (3), drill feel (1) |
| **Reward** | Dense progress toward the goal, minus a small motion cost, −0.005 per bone cell drilled, −5 once the cube is broken; +10 on success |
| **Episode** | 2000 steps at 50 Hz (40 s) with gum, else 1500 |

The grippers are driven through mocap bodies welded to them. Each mocap target stays within 1.5 cm of its hand
(`LEASH`), so an arm can only push so hard. `pinch_point()` is measured from the fingertip pads, so it already
includes the arm's small sag under gravity.

**Scripted expert** (`scripts/scripted_plug.py --task plug|unplug [--which second]`) works closed-loop on the poses.

It drills without looking into the bone. It knows only the cube's visible pose and the shape of its cones:

1. From those it works out the bone the cube will slide through on the way out.
2. It covers that bone with as few straight bores into the side face as it can. Each bore is planned to stay 5.5 mm
   (axis to surface) clear of where the cube should be, and goes only as deep as it has to.
3. While boring it follows the planned line. Its speed is limited by the gap to where the cube should be, and near
   the cube no step is longer than 1.2 mm, so a step can never carry the bit past the 1.5 mm feel zone to the cube
   without being felt.
4. If `drill_feel` rises, the bit backs out along the same line.

| Task | Successes (gum on and off, both `which`) | Cubes broken | Steps (gum / no gum) | Bone cells drilled |
| --- | --- | --- | --- | --- |
| Plug | 20/20 (5 random tray offsets each) | — | about 495 / 105 | 0 |
| Unplug | 4/4 (the start is fixed, so every seed plays out the same) | 0 | about 1560 / 1170 | 255–290 |

The straight cube was never touched.

Plug drills nothing: its socket is already made. In unplug, most of the drilled bone is the access tunnel through the
side face, about 30 bores. In these runs the drill never once felt a cube.

These checks fail as they should:

- Without cutting, plug and unplug both fail. Pushed into uncut gum, the cube slips out of the hand.
- Without drilling, unplug fails, because the cube stays tight.

## Your own tooth from an X-ray

`cone_cube_env/xray.py` turns a dental X-ray into the tooth model the plug and unplug tasks use. The crown becomes
the cube and the roots become its cones, keeping the tooth's proportions. It is scaled so the crown is the 4 cm cube
the ALOHA gripper is built for. The result is a `Geometry`, which `AlohaPlugEnv(geometry=...)` takes as it is; the
default environments do not change.

<p align="center">
  <img src="media/xray_overlay.png" alt="A synthetic periapical X-ray with the segmented tooth outlined, next to the straightened tooth with its neck line and the two root centrelines" width="560"><br>
  <sub>Synthetic test X-ray (<code>scripts/make_test_xray.py</code>): tooth outline found, then the tooth straightened, with neck and root lines.</sub>
</p>

**1. Segment and measure the tooth in the X-ray.**

```bash
python scripts/xray_to_model.py my_xray.png --box 120 40 360 470 --out my_tooth              # box round the tooth, pixels
python scripts/xray_to_model.py my_xray.png --box ... --sam-checkpoint sam_vit_b_01ec64.pth  # segment with SAM
```

- The box (and any `--point` on the tooth) prompts SAM if you give a Segment Anything checkpoint. Without one,
  OpenCV GrabCut does the segmenting.
- It measures the tooth's tilt, crown width and height, the neck, the number of roots, and each root's length,
  base and tip width, and bend.
- It writes `mask.png`, `overlay.png`, `tooth_model.json`, `tooth_model.obj` (3D mesh) and `scene.png` (the robot
  scene with your tooth).
- `--run unplug` or `--run plug` also runs the scripted expert on the tooth and saves a GIF.

**2. Optional: go 3D with [xray-sam3d](https://github.com/adityadalal4/xray-sam3d).** That repo fine-tunes
SAM 3D Objects to predict a structure in 3D from one X-ray plus its 2D mask, including a dental model trained on
ToothFairy2 CBCT. It needs a GPU (32 GB or more) and the SAM 3D checkpoints. Give it the X-ray and the `mask.png`
from step 1, then feed its output back in:

```bash
python ../xray-sam3d/scripts/infer.py --sam3d-repo ../sam-3d-objects --config ../sam-3d-objects/checkpoints/hf/pipeline.yaml \
    --ckpt runs/teeth/best.pt --image my_xray.png --mask my_tooth/mask.png --out my_tooth/tooth.stl
python scripts/xray_to_model.py my_tooth/tooth.occ.npy --tooth 1 --out my_tooth --run unplug     # or tooth.stl
```

The 3D reader takes `infer.py`'s `.occ.npy` grid, a mesh (`.stl`, `.obj`, `.ply`; needs `trimesh`), or a
`prepare_dental.py` `.npz` grid. A periapical film shows a few teeth, so it separates them and `--tooth` picks one,
counted left to right. In 3D the roots are counted and measured round, rather than assumed from their outline.

```python
from cone_cube_env.xray import tooth_from_xray, tooth_from_3d, xray_env
model = tooth_from_xray("my_xray.png", box=(120, 40, 360, 470))     # or tooth_from_3d("tooth.occ.npy", tooth=1)
env = xray_env(model, task="unplug")                                # AlohaPlugEnv on your tooth
```

**Limits.**

- The task's model has four identical cones, all bent the same way. A tooth's roots become four cones with the
  roots' mean length, widths and bend.
- At robot scale, roots longer than 4.5 cm (about 1.1 times the crown width) are shortened to 4.5 cm. That is as long
  as the scripted expert can still drill free safely in time. Anything changed this way is printed and saved under
  `measurements["clamped"]`.
- Episodes on longer roots get more time (3000 steps with gum).
- With 2D only, depth is assumed. This is a research tool and not for clinical use.

**Checked on synthetic teeth, with gum.** A two-rooted molar measured from a 2D X-ray (25° roots) plugs in
494 steps and unplugs in 2014. A three-rooted molar read from a 3D occupancy grid holding three teeth unplugs in 1913.
No cube was broken. Both had roots that were too long and were shortened to 4.5 cm.

`tests/test_xray.py` checks the whole path on synthetic teeth: root counts of 1 to 3, lengths and bends, teeth
touching in one grid, both 3D file formats, the 2D X-ray, and the environment built on the result. It needs no real
X-ray, GPU or SAM.

## The tooth in its jaw, from an X-ray 3D model

`cone_cube_env/xray_scene.py` puts the robot in the jaw of an X-ray 3D model. The robot plugs and unplugs the
**scanned tooth itself**, with its own crown and roots, where it stands in the scan and at its tilt. No cone
cube is made. The jaw bone round it is the bone the drill cuts. The teeth beside it are fixed and must not be
touched. They keep the scan's spacing: nothing is moved apart.

### Any X-ray, end to end

One command takes an X-ray to the robot. Mark the important part, the tooth to take out and its neighbours;
it finds the teeth and the bone in the X-ray, builds the 3D model, and has the robot unplug the tooth, plug
it back in, or both:

```bash
python scripts/xray_to_robot.py my_xray.png                     # a window opens: draw a box round each tooth
python scripts/xray_to_robot.py my_xray.png --tooth-boxes 1824 820 1970 1091  1970 820 2124 1057  2095 814 2270 1037 --task both
python scripts/xray_to_robot.py my_xray.png --box 1814 804 2280 1101 --teeth 3     # one box round them all
```

1. **The important part.** Best is a box round each tooth, crown and roots, left to right. One box round
   them all also works (`--teeth N` helps, or `--points` with a click on each crown), but teeth whose crowns
   overlap in the X-ray may not come apart.
2. **Teeth and bone, found in the X-ray** (`xray.find_teeth`). A tooth is what is brighter than the bone
   round it in its box. Neighbours meet along the darker line between them. The bone is the X-ray's own jaw
   below the crest.
3. **The 3D model** (`xray.jaw_from_xray`). The X-ray is first turned so the bite line is level; a
   panoramic tips the back teeth. Then each row of each tooth, and each root on its own, is taken as round
   across. The outputs are `jaw.npy` and `found.png` (what was found, beside the model).
4. **The robot.** It works as below, writing `aloha_<task>_jaw.gif` and `jaw_scene.png`. `--tooth K` picks
   the tooth (0 is the leftmost; the default is the middle one), and `--upper` handles upper teeth.

Two real panoramic X-rays from DENTEX, given only the image and a box round each of molars 6, 7 and 8 (the
boxes were taken from the dataset's tooth boxes, standing in for boxes drawn by hand):

<p align="center">
  <img src="media/xray_to_robot_found.png" alt="Two real panoramic X-rays, train_588 and train_291, with the three molars found in each from boxes alone, beside the 3D models built from them" width="720"><br>
  <em>What it found from the boxes alone: train_588 (top) and train_291 (bottom), each beside its 3D model.</em>
</p>

| X-ray | Tooth | Unplug | Plug |
|---|---|---|---|
| `train_588`, lower left | second molar (10 degrees) | success, 1122 steps | success, 642 steps |
| `train_588`, lower left | impacted wisdom tooth (48 degrees, under the gum) | success, 1091 steps | |
| `train_291`, lower left | second molar (14 degrees) | success, 941 steps | success, 646 steps |

No tooth was touched in any run. The GIFs below are from the first two rows. Bone thinner than about 1.5 mm
at life size that still hugs the tooth's own root after drilling is not drilled (`LUX_ZONE`). It breaks off
when the gripped tooth is luxated, as the septum does. Bone the planned bores could not reach gets one more
straight bore each before the drill is put back.

![The second molar from the real X-ray between its neighbours, with the X-ray view beside it](media/jaw_scene.png)
![Unplugging the second molar](media/aloha_unplug_jaw.gif)
![Plugging it back in between its neighbours](media/aloha_plug_jaw.gif)
![Taking out the impacted wisdom tooth under the gum](media/aloha_unplug_jaw_impacted.gif)

### From a real X-ray, with the dataset's outlines

Instead of boxes, a dataset's own tooth outlines can be used. DENTEX `train_588`, lower left jaw: The first and
second molars stand upright and the wisdom tooth behind them is impacted, lying on its side.
`scripts/real_xray_jaw.py` takes the teeth's outlines from the dataset and refines each one in the X-ray
itself, so a molar's two roots come apart where the X-ray shows bone between them. It takes the bone from
the X-ray too: the bright jaw below the crest, the line through the teeth's necks. It then lifts all of
this to 3D: each row of each tooth, and each root on its own, is taken as round across, since one X-ray has
no depth. The grid is in `data/dentex_train_588_q3.npy`.

<p align="center">
  <img src="media/real_xray_jaw.png" alt="The real panoramic X-ray: lower left molars 6 and 7 and the impacted wisdom tooth, each outlined as found in the X-ray, beside the 3D grid seen from the cheek side" width="720"><br>
  <em>Left: the real X-ray, each tooth as found in it. Right: the 3D model lifted from it, seen from the cheek side (bone grey, teeth white).</em>
</p>


```bash
# DENTEX: download dentex-quadrant-enumeration.tar.gz, as in github.com/awerdich/dentexmodel
python scripts/real_xray_jaw.py --dentex quadrant_enumeration --image train_588.png --quadrant 3 \
    --teeth 6 7 8 --out real.npy
python scripts/real_xray_jaw.py --image my_xray.png --masks t1.png t2.png t3.png --out real.npy   # any X-ray
python scripts/xray_jaw.py real.npy                      # the second molar
python scripts/xray_jaw.py real.npy --task plug
python scripts/xray_jaw.py real.npy --tooth 2            # the impacted wisdom tooth
```

DENTEX (Hamamci et al., MICCAI 2023) is licensed CC BY-NC-SA 4.0. So are the X-ray crops in
`media/real_xray_jaw.png` and `media/xray_to_robot_found.png`, the grid made from them, and the GIFs and
`media/jaw_scene.png` made from them.

### From an X-ray 3D model

```bash
python scripts/xray_jaw.py labels.npy                    # one labelled grid: 0 nothing, 1 jaw bone, 2, 3, ... teeth
python scripts/xray_jaw.py teeth.occ.npy                 # xray-sam3d teeth only: the usual bone block round them
python scripts/xray_jaw.py teeth.occ.npy --jaw jaw.occ.npy --teeth-mask teeth.png --jaw-mask jaw.png
```

The last form takes two runs of xray-sam3d's `scripts/infer.py` on the same X-ray: one with a mask of the
teeth, one with a mask of the jaw. Each prediction comes scaled to its own box, so both 2D masks are needed to
line the two grids up in the image. Depth is centred, since one X-ray has none. `--tooth N` picks the tooth,
counted left to right; the default is the middle one. Add `--task plug`, `--no-gum` or `--covered` as needed. `--cube` puts
back the cone cube sized from the tooth.

How the scene is built:
- **Scale.** The whole model is scaled so the tooth's crown is 4 cm wide, the size the ALOHA hand is made to
  hold. It is otherwise only turned and moved, never stretched.
- **The tooth.** It is drawn with its own surface from the scan. For contact, its crown is one convex piece and
  its roots are convex slices 6 mm high, which sit tight in the bone. The expert plans its drilling round the
  roots' centrelines, and the root tips say how far out the tooth is.
- **Tilt.** The tooth keeps the tilt of its crown in the scan (`env.lean_deg`; 6 degrees for the test tooth).
  The right gripper's wrist is set to match, so it comes down the tooth's axis.
- **Neighbours.** They stay at the scan's spacing. Where a neighbour touches the tooth anywhere along its way
  out, at a contact point, 4 mm of that neighbour is left out (about 1 mm at life size, the robot's
  precision). Each neighbour is a mesh, and it is solid as a stack of convex slices 6 mm high.
- **Bone.** The bone top is at the jaw's crest next to the tooth. It is drawn as one solid, rounded ridge
  along the teeth (edges rounded to 12 mm), cut to the jaw bone's shape where the scan gives one, so it cannot
  be seen into. The bone the drill cuts is the same ridge in 7 mm cells, which are not drawn.
- **X-ray.** The drilling goes by the X-ray, as a dentist works from a radiograph. `env.xray_view()` gives the
  view from the cheek side as it is now: bone left (drilled holes show dark), teeth denser, the bur bright.
  The GIFs show it beside the camera's view.
- **Gum.** One continuous layer, 4 mm thick, runs over the top of the ridge and down its sides the whole
  length of the row. It meets each tooth at its neck; it does not lie on top of the bone like a slab.
- **A tooth that is not straight.** A tooth that leans into its neighbour, or more than 20 degrees, is
  impacted (`env.impacted`). Its way out (`env.path_deg`) is the angle closest to its own axis at which it
  clears its neighbours, searched up to 60 degrees off. The right hand is tilted no more than 10 degrees, as
  a hand tilted further swings its fingers into the neighbour. An impacted tooth is covered over by the gum
  (`covered=True` or `--covered` does the same for any tooth). The gum bulges up over the crown, is cut open
  with the flap, and goes once the flap is lifted.
- **Drill.** It has a long surgical bur: 12.5 cm here, about 3 cm at life size. That keeps the hand holding
  it clear of the neighbouring crowns.
- **Septum.** The thin strip of bone between the roots and a neighbour (under 6 mm) is not drilled. The drill
  could not reach it without touching the tooth. It cracks away once the tooth is drilled free and gripped
  (`info["septum_broken"]`).
- **Unplug.** The hand grips the crown's middle and pulls slowly along the tooth's axis.
- **Plug.** The tooth starts in a tray deep enough for its roots. Its socket has 3 mm of room round the
  roots, like a socket cleaned out after extraction. It is lowered slowly in between its neighbours, steered
  by its root tips while they pass the crowns, then by its crown.

Touching a neighbour with the robot, a tool or the tooth fails the episode (`info["touched_tooth"]`); the soft
gum flap brushing it does not. The drill bit touching a neighbour counts as breaking it (`info["cube_broken"]`).
The hand holding the drill feels a neighbour as it feels the tooth.

**Results from the dataset's outlines** (`data/dentex_train_588_q3.npy`, with gum). No tooth was touched in
any run.
- Second molar, unplug: success in 1019 steps.
- Second molar, plug: success in 647 steps.
- Impacted wisdom tooth, unplug: success in 899 steps. It comes out 2 degrees from vertical, the way that
  clears the second molar.

**Results on synthetic jaws** (three two-rooted molars, roots bent 30 degrees):
- Unplug with gum succeeds in 1441 steps; plug with gum succeeds in 648 steps (5/5 over tray positions
  before). Without gum, and the cone-cube version, both succeed too (`tests/test_xray.py --run`).
- A tooth leaning 17 degrees and covered by the gum (`--covered`) comes out in 1685 steps.
- Teeth leaning 30 to 40 degrees with a neighbour very close are recognised as impacted, but the expert
  does not yet get them out. In the narrow bone between the roots, the long bur strays about 1 cm from its
  planned line and touches a root.
- Plug counts as done when the tooth is within the 6 mm success limit on its way into the socket.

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
| `cone_cube_env/xray.py` | Your X-ray (or xray-sam3d's 3D output) to the task's tooth model |
| `scripts/xray_to_model.py` | X-ray to mask, measurements, 3D mesh and robot scene; `--run` runs the expert on it |
| `scripts/make_test_xray.py` | Draws a synthetic periapical X-ray of a two-rooted molar |
| `cone_cube_env/xray_scene.py` | `XrayJawEnv`: the scanned tooth itself in its jaw, the neighbouring teeth beside it, from an X-ray 3D model |
| `scripts/xray_to_robot.py` | End to end: an X-ray, a box round each tooth, the 3D model, the robot unplugging / plugging the tooth |
| `scripts/real_xray_jaw.py` | A jaw from one real X-ray (DENTEX outlines or your masks): teeth and bone lifted to a labelled 3D grid |
| `data/dentex_train_588_q3.npy` | That grid for DENTEX `train_588`, lower left molars 6, 7, 8 (CC BY-NC-SA 4.0) |
| `scripts/xray_jaw.py` | Runs the expert on a jaw scene (drilling kept clear of the teeth); saves `aloha_<task>_jaw.gif` |
| `tests/test_xray.py` | Checks of the X-ray path on synthetic teeth and a synthetic jaw |
| `scripts/scripted_plug.py` | Scripted ALOHA expert for plug and unplug; saves `aloha_<task>.gif` |
| `scripts/scripted_insert.py` | Scripted baseline for `ConeCube-v0`; saves `insert.gif` |
| `scripts/random_rollout.py` | Runs a random policy and saves `rollout.gif` |
