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
from cone_cube_env.aloha_env import BIT_R, BONE_WIDTH, FEEL_ZONE, AlohaPlugEnv  # noqa: E402

FEEL_STOP = 0.2     # N: the drill backs out as soon as the hand feels this (a cube's surface ~3 mm ahead)
GRIP_UP = 0.016     # the right hand holds the cube this far up its axis from its centre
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
        drill = ["drill"] if getattr(env, "solid", False) and env.task == "unplug" else []
        if getattr(env, "solid", False) and len(env.gum_targets()):
            self.todo = ["scalpel", "flap"] + drill
        else:
            self.todo = drill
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
        cell = 0.005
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

    def _bore_plan(self, interfere=0.004):
        """Drill by what can be seen and felt, never by looking into the bone: from the cube's visible pose and
        the known shape of its cones, work out where the cones are and the bone they would sweep through on
        the way out along the cube's axis (only that bone has to go). Cover it with as few straight bores into
        the bone's side face as it can, each planned to keep the bit's axis 5.5 mm from where the cube should be
        and to go only as deep as it has to; while boring, the hand backs out as soon as it feels a cube
        (`drill_feel`), so a cube is never pressed on."""
        e = self.env
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, e.obj_quat)
        R = R.reshape(3, 3)
        P, rad = e._cone_points()                                   # the cones' known shape, cube frame
        C = e.obj_pos + P @ R.T                                     # where they are now
        h = e.g.cube_half

        def gaps(pts):                                              # each point's distance to the seen cube
            to_cones = (np.linalg.norm(pts[:, None] - C[None], axis=2) - rad[None]).min(1)
            local = np.abs((pts - e.obj_pos) @ R) - h                 # the cube's box, exactly
            to_box = np.linalg.norm(np.maximum(local, 0), axis=1) + np.minimum(local.max(1), 0)
            return np.minimum(to_cones, to_box)

        def gap(line):                                              # closest the bit's axis comes to the cube
            return float(gaps(line).min())
        self.gap = gap
        clear = BIT_R + FEEL_ZONE + 0.0015    # keep the bit's surface 1.5 mm outside the zone the hand feels
        out = -R[:, 0]                                              # the cube's axis, out of the bone
        top = e.st.height                                           # the bone top, seen
        side = e.drill_side                                         # where the drill lies: bores go in along side * y
        face = e.obj_pos[1] - side * (BONE_WIDTH / 2 + 0.012)       # just outside that face of the bone
        L = (e.g.cone_extent + e.g.cube_half + 0.01) / max(out[2], 0.5)
        # the cones' surface, as rings round their centrelines
        ring = []
        for j in range(len(C)):
            a = C[min(j + 1, len(C) - 1)] - C[max(j - 1, 0)]
            a = a / (np.linalg.norm(a) + 1e-12)
            n1 = np.cross(a, [0.0, 0.0, 1.0] if abs(a[2]) < 0.9 else [1.0, 0.0, 0.0])
            n1 /= np.linalg.norm(n1)
            n2 = np.cross(a, n1)
            ring += [C[j] + rad[j] * (np.cos(t) * n1 + np.sin(t) * n2) for t in np.linspace(0, 2 * np.pi, 8, endpoint=False)]
        # and the cube's own faces, which the cube's corners carry sideways on the way out
        u = np.linspace(-1, 1, 5)
        for ax in range(3):
            for sgn in (-1, 1):
                for a1 in u:
                    for a2 in u:
                        l = np.empty(3); l[ax] = sgn; l[(ax + 1) % 3] = a1; l[(ax + 2) % 3] = a2
                        ring.append(e.obj_pos + R @ (l * h))
        ring = np.array(ring)
        need = []
        # the bone pressed on the cube's four side faces: the cube slides along it on the way out
        for ax in (1, 2):
            for sgn in (-1, 1):
                for a1 in np.linspace(-1, 1, 7):
                    for a2 in np.linspace(-1, 1, 7):
                        l = np.empty(3); l[ax] = sgn; l[3 - ax] = a1; l[0] = a2
                        q = e.obj_pos + R @ (l * h) + R[:, ax] * sgn * 0.001
                        if q[2] < top - 0.001:
                            need.append(q)
        for j in range(len(C)):                                     # and on the cones' sides
            a = C[min(j + 1, len(C) - 1)] - C[max(j - 1, 0)]
            a = a / (np.linalg.norm(a) + 1e-12)
            n1 = np.cross(a, [0.0, 0.0, 1.0] if abs(a[2]) < 0.9 else [1.0, 0.0, 0.0])
            n1 /= np.linalg.norm(n1)
            n2 = np.cross(a, n1)
            for t in np.linspace(0, 2 * np.pi, 8, endpoint=False):
                q = C[j] + (rad[j] + 0.001) * (np.cos(t) * n1 + np.sin(t) * n2)
                if q[2] < top - 0.001 and gap(q[None]) > 0.0005:
                    need.append(q)
        for k in np.linspace(0.0, L, 25)[1:]:                       # where the cube's surface passes on the way out
            Q = ring + out * k
            for q in Q[Q[:, 2] < top - 0.001]:
                if gap(q[None]) > interfere:
                    need.append(q)                                  # bone it would have to go through
        if not need:
            return []
        need = np.array(need)
        # Greedy set cover. A bore covers a point if its axis passes within BIT_R + 2 mm + 3.5 mm of it (the bit
        # takes bone 2 mm round it, and the bone breaks away in chunks of about 7 mm) and it goes in about as deep.
        # Candidates: lines into the face on a 1.5 mm grid, each as deep as it stays clear of the seen cube; take
        # the one covering most of what is left, again and again, and bore each only as deep as it has to.
        reach = BIT_R + 0.002 + 0.0035
        far = e.obj_pos[1] + side * (BONE_WIDTH / 2)
        ys = np.linspace(face, far, 70)
        xs = np.arange(need[:, 0].min() - reach, need[:, 0].max() + reach, 0.0015)
        zs = np.arange(need[:, 2].min() - reach, top - BIT_R - 0.001, 0.0015)
        X, Z = [g.ravel() for g in np.meshgrid(xs, zs)]
        pts = np.stack([np.repeat(X, len(ys)), np.tile(ys, len(X)), np.repeat(Z, len(ys))], 1)
        ok = (gaps(pts) > clear).reshape(len(X), len(ys))
        depth = np.where(ok.all(1), len(ys), ok.argmin(1)) - 1     # last sample before the line meets the cube
        keep = depth >= 0
        X, Z, y_safe = X[keep], Z[keep], ys[np.maximum(depth[keep], 0)]
        cov = (np.hypot(need[:, None, 0] - X[None], need[:, None, 2] - Z[None]) <= reach) & \
              (side * (need[:, None, 1] - y_safe[None]) <= 0.0035)
        left = np.ones(len(need), bool)
        bores = []
        while left.any():
            score = cov[left].sum(0)
            b = int(score.argmax())
            if score[b] == 0:
                break                                               # what no clear line can reach: left to feel
            hit = left & cov[:, b]
            y_end = need[hit, 1][np.argmax(side * need[hit, 1])]
            y_end = y_safe[b] if side * (y_end - y_safe[b]) > 0 else y_end
            bores.append((np.array([X[b], face, Z[b]]), np.array([X[b], y_end, Z[b]])))
            left &= ~hit
        bores.sort(key=lambda b: (round(b[0][0], 3), -b[0][2]))
        return bores

    def _bore(self, e):
        """Left arm, holding the drill: bore after bore along its planned line, as fast as the seen gap to the
        cube allows (slowest near it), backing out along the same line at once on feeling a cube."""
        start, end = self.bores[0]
        tip = e.drill_tip()
        if self.bstate == "to_start":                            # line up at the face, and settle there
            left, dist = self._blade(start)
            self.settle = self.settle + 1 if dist < 0.0015 else 0
            if self.settle >= 3 or self.t > 60:
                self.bstate, self.t = "in", 0
            return left
        a = (end - start) / np.linalg.norm(end - start)
        s_now = float(np.clip((tip - start) @ a, 0.0, np.linalg.norm(end - start)))
        near = self.gap(tip[None]) - BIT_R                       # seen gap from the bit to the cube
        # Felt every step, so a step under FEEL_ZONE - CUBE_TOUCH (1.3 mm) can never reach the cube unfelt, however
        # wrong the seen pose; longer steps only where the seen gap is wider still. Out, along the line, is quicker.
        if self.bstate == "in":
            step = float(np.clip(near - 0.0028, 0.0012, 0.006))
        else:
            step = 0.008 if near > 0.004 else 0.003
        if self.bstate == "in":
            s_to = min(s_now + step, np.linalg.norm(end - start))
            left, dist = self._blade(start + a * s_to)          # back onto the line, a step further along it
            if e.drill_feel() > FEEL_STOP:
                self.felt += 1
                self.bstate, self.t = "out", 0
            elif np.linalg.norm(end - tip) < 0.0025 or self.t > 80:
                self.bstate, self.t = "out", 0
        else:                                                    # out: back the same way
            left, dist = self._blade(start + a * max(s_now - step, 0.0))
            if s_now < 0.002 or self.t > 60:
                self.bores.pop(0)
                self.bstate, self.t, self.settle = "to_start", 0, 0
                if not self.bores:
                    self.phase = "tool_return"
        return left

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
        from cone_cube_env.aloha_env import scalpel_rest
        scalpel = self.tool == "scalpel"
        # scalpel: the upper part of its upright handle; drill: its lying handle, from above
        grasp = e.scalpel_pos + [0, 0, 0.015] if scalpel else e.drill_grip_point()   # drill: its handle near the head
        rest_tip = scalpel_rest()[0][:2] if scalpel else e.drill_tip_rest[:2]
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
            if dist < 0.003 and self.tool == "drill":
                self.phase, self.bores, self.bstate, self.t, self.felt, self.settle = "bore", self._bore_plan(), "to_start", 0, 0, 0
                self.plan0 = list(self.bores)
                if not self.bores:
                    self.phase = "tool_return"
            elif dist < 0.003:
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
        if self.phase == "bore":
            left = self._bore(e)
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
            a, dist = self._go(pinch + (self.start + out * getattr(self, "pull_len", 0.08) - obj))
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
