"""Scripted expert for the ALOHA plug / unplug tasks, closed-loop on the object's pose.

    MUJOCO_GL=egl python scripts/scripted_plug.py --task plug     # or --task unplug; osmesa without a GPU
    ... --which second                                             # move the second cube instead

Runs 20 random episodes, prints the success rate and saves aloha_<task>.gif of the first one.
"""
import argparse
import sys
from pathlib import Path

import imageio
import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cone_cube_env.aloha_env import AlohaPlugEnv  # noqa: E402

GRIP_UP = 0.012     # the right hand holds the cube this far up its axis from its centre
CARRY_Z = 0.24      # plug: carry height of the grip point between the tray and the bone


class Expert:
    """Phase machine. Each phase sets a gripper (mocap) target; the action moves toward it."""

    def __init__(self, env: AlohaPlugEnv):
        self.env, self.phase, self.t = env, "approach", 0
        # With gum, the left arm works first: it fetches the scalpel from its stand, cuts the outline of the
        # gum flap and puts the scalpel back, then lifts the loose flap off (exposing the bone) and sets it
        # down. For unplug the cube is tight in the bone: it then fetches the drill and drills out the bone
        # in the cones' way out, and puts the drill back. Then the right arm plugs or unplugs.
        self.lgrip, self.tool = 1.0, "scalpel"
        self.todo = []
        if getattr(env, "solid", False) and len(env.gum_targets()):
            self.todo = ["scalpel", "flap"] + (["drill"] if len(env.bone_targets()) else [])
        elif getattr(env, "solid", False) and len(env.bone_targets()):
            self.todo = ["drill"]
        self._next()
        self.open = 0.8
        self.grip = self.open

    def _next(self):
        """On to the next stage: a tool, the flap, or (last) the right arm."""
        stage = self.todo.pop(0) if self.todo else "right"
        self.t = 0
        if stage in ("scalpel", "drill"):
            self.tool, self.phase = stage, "tool_approach"
        elif stage == "flap" and self.env.flap_free:
            self.phase = "flap_approach"
            self.flap_grip0 = self.env.flap_grip0()
        elif stage == "flap":
            self._next()
        else:
            self.phase = "approach"

    def _targets(self):
        return self.env.gum_targets() if self.tool == "scalpel" else self.env.bone_targets()

    def _tip(self):
        return self.env.blade_tip() if self.tool == "scalpel" else self.env.drill_tip()

    def _cut_plan(self):
        """Waypoints for the blade (or bit) tip: one plunge per gum (bone) column, rows back and forth; it
        rises before moving to a higher column, moves over before going down, and goes over the top between
        columns that are not next to each other (so it never sweeps through a cube or uncut gum)."""
        cell = 0.005 if self.tool == "scalpel" else 0.007
        T = self._targets()
        cols = {}
        for (x, y, z) in T:
            k = (round(x / cell * 2), round(y / cell * 2))
            cols[k] = min(cols.get(k, 9), z)
        xs = sorted({k[0] for k in cols})
        pts = []
        for i, kx in enumerate(xs):
            row = sorted((k for k in cols if k[0] == kx), key=lambda k: k[1], reverse=bool(i % 2))
            for k in row:
                pts.append(np.array([k[0] * cell / 2, k[1] * cell / 2, cols[k] - cell / 2 + 0.0005]))
        if not pts:
            return []
        high = T[:, 2].max() + cell / 2 + 0.02
        way, here = [np.r_[pts[0][:2], high]], None          # come in from above
        for q in pts:
            if here is not None and np.linalg.norm(q[:2] - here[:2]) > 1.6 * cell:
                way += [np.r_[here[:2], high], np.r_[q[:2], high]]
            elif here is not None and q[2] > here[2] + 1e-4:
                way.append(np.r_[here[:2], q[2]])        # up first
            elif here is not None and q[2] < here[2] - 1e-4:
                way.append(np.r_[q[:2], here[2]])        # over first, then down
            way.append(q)
            here = q
        way.append(np.r_[way[-1][:2], high + 0.02])          # and leave upward
        return way

    def _left(self, target):
        """Left-arm action moving the left pinch point toward target."""
        e = self.env
        d = (target - e.pinch_point_left()) / e.max_step
        n = np.linalg.norm(d)
        return d / max(n, 1.0), n * e.max_step

    def _blade(self, target):
        """Left-arm action moving the tool's tip toward target."""
        e = self.env
        d = (target - self._tip()) / e.max_step
        n = np.linalg.norm(d)
        return d / max(n, 1.0), n * e.max_step

    def _tool(self, e):
        """Left arm: fetch the tool, (it cuts in the "cut" phase), put it back."""
        from cone_cube_env.aloha_env import drill_rest, scalpel_rest
        scalpel = self.tool == "scalpel"
        grasp = (e.scalpel_pos if scalpel else e.drill_pos) + [0, 0, 0.015]   # upper part of the handle
        rest_tip = (scalpel_rest() if scalpel else drill_rest())[0][:2]
        rest_z = e.blade_tip_rest[2] if scalpel else e.drill_tip_rest[2]
        high = 0.14 if scalpel else 0.15
        if self.phase == "tool_approach":                        # above the handle, open
            left, dist = self._left(grasp + [0, 0, 0.06])
            if dist < 0.003:
                self.phase = "tool_descend"
        elif self.phase == "tool_descend":
            left, dist = self._left(grasp)
            if dist < 0.002:
                self.phase, self.t, self.lhold = "tool_close", 0, grasp.copy()
        elif self.phase == "tool_close":
            self.lgrip = 0.0
            left, _ = self._left(self.lhold)
            if self.t > 20:
                self.phase = "tool_lift"
        elif self.phase == "tool_lift":                          # blade (bit) up out of the stand's slot
            tip = self._tip()
            left, dist = self._blade(np.r_[tip[:2], high])
            if dist < 0.003:
                self.phase, self.plan, self.t = "cut", self._cut_plan(), 0
        elif self.phase == "tool_return":                        # over the stand
            left, dist = self._blade(np.r_[rest_tip, high])
            if dist < 0.003:
                self.phase = "tool_lower"
        elif self.phase == "tool_lower":                         # blade into the slot, collar on the rim
            target = np.r_[rest_tip, rest_z + 0.001]
            left, dist = self._blade(target)
            if dist < 0.002 or self.t > 60:
                self.phase, self.t = "tool_release", 0
        elif self.phase == "tool_release":
            self.lgrip = 1.0
            left = np.zeros(3)
            if self.t > 15:
                self.phase, self.t, self.lhold = "tool_leave", 0, e.pinch_point_left() + [0, 0, 0.08]
        else:                                                    # tool_leave: hand up, then the right arm
            left, dist = self._left(self.lhold)
            if dist < 0.005:
                self._next()
                return np.zeros(3)
        return left

    def _flap(self, e):
        """Left arm: take the loose flap off by its two cut sides (exposing the bone) and set it down."""
        grip = e.flap_point(self.flap_grip0)
        drop = e.flap_drop()
        if self.phase == "flap_approach":
            self.lgrip = 1.0
            left, dist = self._left(grip + [0, 0, 0.06])
            if dist < 0.003:
                self.phase = "flap_descend"
        elif self.phase == "flap_descend":
            left, dist = self._left(grip)
            if dist < 0.002:
                self.phase, self.t, self.lhold = "flap_close", 0, grip.copy()
        elif self.phase == "flap_close":
            self.lgrip = 0.0
            left, _ = self._left(self.lhold)
            if self.t > 25:
                self.phase, self.lhold = "flap_lift", e.pinch_point_left() + [0, 0, 0.08]
        elif self.phase == "flap_lift":
            left, dist = self._left(self.lhold)
            if dist < 0.004:
                self.phase = "flap_carry"
        elif self.phase == "flap_carry":                         # over the bone, high
            left, dist = self._left(np.r_[drop[:2], self.lhold[2]])
            if dist < 0.004:
                self.phase, self.t = "flap_lower", 0
        elif self.phase == "flap_lower":
            left, dist = self._left(drop)
            if dist < 0.002 or self.t > 60:
                self.phase, self.t = "flap_release", 0
        elif self.phase == "flap_release":
            self.lgrip = 1.0
            left = np.zeros(3)
            if self.t > 15:
                self.phase, self.t, self.lhold = "flap_leave", 0, e.pinch_point_left() + [0, 0, 0.08]
        else:                                                    # flap_leave
            left, dist = self._left(self.lhold)
            if dist < 0.005:
                self._next()
                return np.zeros(3)
        return left

    def _go(self, target, dyaw=0.0):
        """Move the pinch point toward `target` (closed loop on the measured fingertips)."""
        e = self.env
        d = (target - e.pinch_point()) / e.max_step
        n = np.linalg.norm(d)
        if n > 1:
            d /= n
        return np.r_[d, np.clip(dyaw / 0.05, -1, 1), 2 * self.grip - 1], n * e.max_step

    def __call__(self):
        e = self.env
        pinch = e.pinch_point()
        # The right hand holds the cube on its two side faces across the bone (its fingers close along world y),
        # a little up its axis from its centre; "obj" is that grip point, it moves with the cube. The hand's tilt
        # is the cube's lean, so it goes in and out along the cube's own axis, `out`.
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, e.obj_quat)
        obj = e.obj_pos - R.reshape(3, 3)[:, 0] * GRIP_UP
        out = e.out_dir
        seat = e.seat_pos + out * GRIP_UP
        self.t += 1
        idle = np.r_[0, 0, 0, 0, 2 * self.grip - 1]
        if self.phase.startswith("tool_"):
            left = self._tool(e)
            return np.r_[idle, left, 2 * self.lgrip - 1]
        if self.phase.startswith("flap_"):
            left = self._flap(e)
            return np.r_[idle, left, 2 * self.lgrip - 1]
        if self.phase == "cut":                                  # left arm: scalpel through the gum
            left, dist = self._blade(self.plan[0])
            if dist < 0.0015 or self.t > 15:
                self.plan.pop(0)
                self.t = 0
                if not self.plan:
                    self.replans = getattr(self, "replans", 0) + 1 if getattr(self, "replan_tool", None) == self.tool else 1
                    self.replan_tool = self.tool
                    if len(self._targets()) and self.replans <= 3:
                        self.plan = self._cut_plan()          # the flap is not free yet: go over what is left
                    else:
                        self.phase, self.t = "tool_return", 0
            return np.r_[idle, left, 2 * self.lgrip - 1]
        yaw = -e._yaw                                            # keep the hand square to the bone
        if self.phase == "approach":                             # up the cube's axis from it, open
            a, dist = self._go(obj + out * 0.06, dyaw=yaw)
            if dist < 0.004:
                self.phase = "descend"
        elif self.phase == "descend":                            # down the axis onto it
            a, dist = self._go(obj, dyaw=yaw)
            if dist < 0.002:
                self.phase, self.t, self.hold = "close", 0, obj.copy()
        elif self.phase == "close":                              # fixed target: don't chase the cube
            self.grip = 0.0
            a, _ = self._go(self.hold)
            if self.t > 20:
                self.phase, self.t, self.start = "pull", 0, obj.copy()
        elif self.phase == "pull":                               # out along its axis (unplug: of the bone;
            depth = e.tip_depth() if e.task == "unplug" else e.tray_depth()   # plug: of its tray)
            a, dist = self._go(pinch + (self.start + out * 0.08 - obj))
            if depth < -0.012 or dist < 0.002:
                if e.task == "unplug":
                    self.phase, self.t = "release", 0
                else:
                    self.phase, self.t = "rise", 0
        elif self.phase == "rise":                               # plug: up, clear of everything
            a, dist = self._go(pinch + (np.r_[obj[:2], CARRY_Z] - obj))
            if dist < 0.004:
                self.phase = "over"
        elif self.phase == "over":                               # above the seat, up its axis
            goal = seat + out * 0.07
            a, dist = self._go(pinch + (np.r_[goal[:2], CARRY_Z] - obj))
            if dist < 0.004:
                self.phase = "line_up"
        elif self.phase == "line_up":
            a, dist = self._go(pinch + (seat + out * 0.07 - obj))
            if dist < 0.002:
                self.phase = "insert"
        elif self.phase == "insert":                             # down the axis into the seat
            a, dist = self._go(pinch + (seat - obj))
            if dist < 0.0015 or (self.t > 150 and dist < 0.004):
                self.phase, self.t = "release", 0
        elif self.phase == "release":                            # hold the arm still while opening
            self.grip = self.open
            a = np.r_[0, 0, 0, 0, 2 * self.open - 1]
            if self.t > 15:
                self.phase, self.t, self.hold = "retreat", 0, pinch + out * 0.08
        else:                                                    # retreat up the axis
            a, _ = self._go(self.hold)
        return np.r_[a, 0, 0, 0, 2 * self.lgrip - 1]


def run(task, episodes=20, gif=True, which="first"):
    env = AlohaPlugEnv(task=task, which=which, render_mode="rgb_array" if gif else None)
    wins, frames, lengths, moved, cuts, flaps, bones = 0, [], [], [], [], [], []
    for seed in range(episodes):
        env.reset(seed=seed)
        expert = Expert(env)
        done_at = None
        for t in range(env.max_steps):
            obs, reward, terminated, truncated, info = env.step(expert())
            if terminated and done_at is None:
                done_at, ok = t + 1, info
            if gif and seed == 0:
                if t % (2 if env.max_steps <= 400 else 4) == 0:
                    frames.append(env.render())
                if done_at is not None and expert.phase == "retreat" and expert.t > 25:
                    break                                # film the release and retreat too
            elif done_at is not None:
                break
        info = ok if done_at is not None else info
        wins += info["is_success"]
        moved.append(info.get("second_moved", 0.0))
        cuts.append(info.get("gum_cut", 0))
        flaps.append(bool(info.get("flap_free", False)))
        bones.append(info.get("bone_cut", 0))
        lengths.append(done_at or env.max_steps)
        if not info["is_success"]:
            print(f"  seed {seed}: failed in phase {expert.phase}", {k: round(float(v), 4) for k, v in info.items()})
    if gif:
        name = f"aloha_{task}.gif" if which == "first" else f"aloha_{task}_second.gif"
        imageio.mimsave(name, frames + frames[-1:] * 15, duration=40, loop=0)
    print(f"{task} ({which} cube): {wins}/{episodes} successful, median {int(np.median(lengths))} steps, "
          f"other cube moved at most {1000 * max(moved):.1f} mm, median {int(np.median(cuts))} gum cells cut, "
          f"flap cut free in {sum(flaps)}/{episodes}, median {int(np.median(bones))} bone cells drilled")
    return wins


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["plug", "unplug"], default="plug")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--which", choices=["first", "second"], default="first", help="cube the robot moves")
    args = ap.parse_args()
    run(args.task, args.episodes, which=args.which)
