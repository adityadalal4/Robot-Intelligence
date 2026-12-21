"""Take the scanned tooth out of the jaw of an X-ray 3D model, or put it back: the scripted expert in `XrayJawEnv`.

    MUJOCO_GL=egl python scripts/xray_jaw.py teeth.occ.npy --jaw jaw.occ.npy \
        --teeth-mask teeth_mask.png --jaw-mask jaw_mask.png --tooth 1            # two xray-sam3d runs
    ... scripts/xray_jaw.py labels.npy                 # one labelled grid: 0 nothing, 1 jaw, 2.. teeth
    ... scripts/xray_jaw.py teeth.occ.npy              # teeth only: the usual bone block round them
    ... --task plug --episodes 5 --no-gum
    ... --cube                                         # the cone cube sized from the tooth instead

Saves aloha_<task>_jaw.gif of the first episode and jaw_scene.png. The expert is scripts/scripted_plug.py's,
with its drilling kept clear of the neighbouring teeth: every bore is cut short (or left out) where the bit
would come within TOOTH_CLEAR of one, and it goes slowest near a tooth as near the cube. The thin septum of
bone left by a neighbour breaks away when the tooth is pulled. Plug: the cube is lowered in between its
neighbours slowly, steered by its cone tips while they pass the crowns (see JawExpert.__call__).
"""
import argparse
import sys
from pathlib import Path

import imageio
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cone_cube_env.aloha_env import BIT_R, FEEL_ZONE  # noqa: E402
from cone_cube_env.xray_scene import XrayJawEnv, jaw_scene  # noqa: E402
from scripted_plug import Expert  # noqa: E402

LINE_UP = 0.11       # plug: lined up this far up the seat's axis, the cone tips above the neighbouring crowns
TOOTH_CLEAR = BIT_R + FEEL_ZONE + 0.0025     # the bit's axis at least this far from a neighbouring tooth
OWN_CLEAR = BIT_R + FEEL_ZONE                # and this far from the scanned tooth being taken out


class JawExpert(Expert):
    """scripted_plug's Expert, minding the neighbouring teeth when it drills and when it plugs."""

    def _bore_plan(self, interfere=0.004):
        bores = super()._bore_plan(interfere)
        e, cube_gap = self.env, self.gap
        # the drill slows by the nearest tooth: a neighbour, or the scanned tooth's own solid shape
        self.gap = lambda line: min(cube_gap(line), float(e.tooth_gap(line).min()), float(e.own_gap(line).min()))  # noqa: E731
        kept = self._clip(bores)
        self.cut_short = len(bores) - sum(np.allclose(b[1], o[1]) for b, o in zip(kept, bores))
        return kept

    def _clip(self, bores):
        """Each bore cut short where it would come too near a tooth: a neighbour, or the scanned tooth itself
        (its own shape, roots and all, at its lean)."""
        e, kept = self.env, []
        for start, end in bores:
            n = max(int(np.linalg.norm(end - start) / 0.001), 2)
            line = start + np.linspace(0, 1, n)[:, None] * (end - start)
            bad = np.flatnonzero((e.tooth_gap(line) < TOOTH_CLEAR) | (e.own_gap(line) < OWN_CLEAR))
            if len(bad) and bad[0] <= 2:
                continue                                  # no room to start this bore by a tooth
            kept.append((start, line[bad[0] - 2] if len(bad) else end))
        return kept

    def _clean_up(self):
        """Bone still holding the tooth after the planned bores (a bore cut short by a tooth may leave a cell
        beyond it): one straight bore into the side of the bone at each such cell, clipped the same way."""
        from scripted_plug import BONE_WIDTH
        e = self.env
        side = e.drill_side
        face = e.obj_pos[1] - side * (BONE_WIDTH / 2 + 0.012)
        bores = [(np.array([T[0], face, T[2]]), np.array([T[0], T[1], T[2]])) for T in e.bone_targets()]
        return self._clip(bores)


    def __init__(self, env):
        import scripted_plug
        scripted_plug.GRIP_UP = getattr(env, "grip_up", 0.016)     # the scanned tooth: hold its crown's middle
        super().__init__(env)
        if getattr(env, "real_tooth", False):                    # out past its longest root
            self.pull_len = max(0.08, env.tip_depth() + 0.03)

    def __call__(self):
        """Plug: the cube goes in between its neighbours with only millimetres to spare. It hangs a few degrees
        off the seat's angle in the grip (the wrist cannot pitch to correct it), which swings its cone tips
        toward a neighbour if it is steered by a point near its top. So it is steered by its cone tips while they
        pass the neighbouring crowns, then (once they are in the socket) by the point midway down its cones, and
        by its crown once they are half in:
        lined up above the seat, its tips above the crowns, then lowered slowly along the seat's axis; the
        socket straightens it."""
        e = self.env
        if (self.phase == "tool_return" and hasattr(self, "plan0") and not getattr(self, "_cleaned", False)
                and len(e.bone_targets())):                     # the drill in hand, its bores done
            self._cleaned = True                                 # once: bone left after the planned bores
            extra = self._clean_up()
            if extra:
                self.bores, self.phase, self.bstate, self.t, self.settle = extra, "bore", "to_start", 0, 0
        if self.phase in ("rise", "over") and getattr(e, "real_tooth", False):
            a = super().__call__()                               # plug: carried over gently, so it does not
            a[:3] *= 0.5                                         # swing in the grip (it is held by its crown)
            return a
        if self.phase == "pull" and getattr(e, "real_tooth", False):
            a = super().__call__()                               # the scanned tooth: out slowly, it may
            a[:3] *= 0.35                                        # pivot a little in the grip
            return a
        if e.task != "plug" or self.phase not in ("line_up", "insert"):
            return super().__call__()
        import mujoco
        # the tips while they pass the crowns, the cones' middle once they are in the socket
        # the crown once the roots are half in (the socket holds them; the crown passes its neighbours' crowns)
        depth = e.tip_depth()
        if getattr(e, "real_tooth", False):                     # its socket has room: the crown as soon as it is in
            mid = e.g.cube_half + 0.8 * e.g.cone_extent if depth <= 0.005 else 0.0
        else:
            mid = (e.g.cube_half + 0.8 * e.g.cone_extent if depth <= 0.005 else
                   e.g.cone_extent / 2 if depth < 0.5 * e.g.cone_extent else 0.0)

        def point(pos, quat):
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, quat)
            return pos + R.reshape(3, 3)[:, 0] * mid
        here, seat = point(e.obj_pos, e.obj_quat), point(e.seat_pos, e.seat_quat)
        self.t += 1
        if self.phase == "line_up":
            a, dist = self._go(e.pinch_point() + (seat + e.out_dir * LINE_UP - here))
            a[:3] *= 0.5
            if dist < 0.002 or self.t > 250:
                self.phase, self.t = "insert", 0
        else:
            a, dist = self._go(e.pinch_point() + (seat - here))
            a[:3] *= 0.3 if depth <= 0.0 else 0.1               # slowly once in the socket: it guides the roots
            if dist < 0.0015 or (self.t > 600 and dist < 0.004):
                self.phase, self.t = "release", 0
        return np.r_[a, 0, 0, 0, 2 * self.lgrip - 1]


def with_xray(env):
    """The camera's view with the X-ray beside it: the X-ray is what the drilling goes by (the bone is solid)."""
    img = env.render()
    xr = env.xray_view(img.shape[0])
    return np.concatenate([img, xr], 1)


def run(scene, task="unplug", episodes=1, gif=True, **kw):
    env = XrayJawEnv(scene, task=task, render_mode="rgb_array" if gif else None, **kw)
    wins, frames = 0, []
    for seed in range(episodes):
        env.reset(seed=seed)
        if seed == 0 and gif:
            imageio.imwrite("jaw_scene.png", with_xray(env))
        ex = JawExpert(env)
        done_at, info, at_done = None, {}, {}
        for t in range(env.max_steps):
            _, _, term, trunc, info = env.step(ex())
            if gif and seed == 0 and t % 4 == 0:
                frames.append(with_xray(env))
            if term and done_at is None:
                done_at, at_done = t + 1, dict(info)           # the result: what follows is only filmed
            if done_at is not None and (not gif or seed or t > done_at + 10):
                break                                    # film it held out of the socket
            if trunc:
                break
        info = at_done if done_at is not None else info
        ok = bool(info.get("is_success"))
        wins += ok
        print(f"  seed {seed}: {'success' if ok else 'failed in phase ' + ex.phase}, {done_at or t + 1} steps, "
              f"touched a tooth: {info.get('touched_tooth')}, cube broken: {info.get('cube_broken')}, "
              f"bone cells drilled: {info.get('bone_cut')}")
    if gif:
        imageio.mimsave(f"aloha_{task}_jaw.gif", frames + frames[-1:] * 15, duration=40, loop=0)
    m = scene.measurements
    print(f"{task}: {wins}/{episodes}; tooth {m['tooth_index']} of {m['n_teeth']}, {m['n_roots']} roots; "
          f"tilt {env.lean_deg:.0f} deg, teeth at the scan's spacing ({env.shaved} contact voxels left out)")
    return wins


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("teeth", help="teeth grid (.occ.npy / .npz / mesh), a labelled .npy, or an .npz with teeth + jaw")
    ap.add_argument("--jaw", help="jaw bone grid (another xray-sam3d output)")
    ap.add_argument("--teeth-mask", help="2D mask the teeth grid was predicted from (to line the two up)")
    ap.add_argument("--jaw-mask", help="2D mask the jaw grid was predicted from")
    ap.add_argument("--tooth", type=int, help="tooth to take out, left to right (default: the middle one)")
    ap.add_argument("--task", choices=["unplug", "plug"], default="unplug")
    ap.add_argument("--episodes", type=int, default=1)
    ap.add_argument("--no-gum", action="store_true")
    ap.add_argument("--covered", action="store_true", help="the gum covers the tooth over (as for an impacted one)")
    ap.add_argument("--cube", action="store_true", help="the cone cube sized from the tooth, not the scanned tooth itself")
    a = ap.parse_args()
    sc = jaw_scene(a.teeth, jaw=a.jaw, tooth=a.tooth, teeth_mask=a.teeth_mask, jaw_mask=a.jaw_mask)
    run(sc, a.task, a.episodes, gum=not a.no_gum, real_tooth=not a.cube,
        covered=True if a.covered else None)
