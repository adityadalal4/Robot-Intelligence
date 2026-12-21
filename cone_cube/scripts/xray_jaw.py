"""Take a tooth out of the jaw of an X-ray 3D model: the scripted expert in `XrayJawEnv`.

    MUJOCO_GL=egl python scripts/xray_jaw.py teeth.occ.npy --jaw jaw.occ.npy \
        --teeth-mask teeth_mask.png --jaw-mask jaw_mask.png --tooth 1            # two xray-sam3d runs
    ... scripts/xray_jaw.py labels.npy                 # one labelled grid: 0 nothing, 1 jaw, 2.. teeth
    ... scripts/xray_jaw.py teeth.occ.npy              # teeth only: the usual bone block round them
    ... --task plug --episodes 5 --no-gum

Saves aloha_<task>_jaw.gif of the first episode and jaw_scene.png. The expert is scripts/scripted_plug.py's,
with its drilling kept clear of the neighbouring teeth: every bore is cut short (or left out) where the bit
would come within TOOTH_CLEAR of one, and it goes slowest near a tooth as near the cube. The thin septum of
bone left by a neighbour breaks away when the tooth is pulled. Unplug works at the scan's spacing; plug
(lowering the cube in between its neighbours, ~2 mm either side) does not yet.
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

TOOTH_CLEAR = BIT_R + FEEL_ZONE + 0.0025     # the bit's axis at least this far from a neighbouring tooth


class JawExpert(Expert):
    """scripted_plug's Expert, minding the neighbouring teeth when it drills."""

    def _bore_plan(self, interfere=0.004):
        bores = super()._bore_plan(interfere)
        e, cube_gap = self.env, self.gap
        self.gap = lambda line: min(cube_gap(line), float(e.tooth_gap(line).min()))   # noqa: E731
        kept = []
        for start, end in bores:
            n = max(int(np.linalg.norm(end - start) / 0.001), 2)
            line = start + np.linspace(0, 1, n)[:, None] * (end - start)
            bad = np.flatnonzero(e.tooth_gap(line) < TOOTH_CLEAR)
            if len(bad) and bad[0] <= 2:
                continue                                  # no room to start this bore by a tooth
            kept.append((start, line[bad[0] - 2] if len(bad) else end))
        self.cut_short = len(bores) - sum(np.allclose(b[1], o[1]) for b, o in zip(kept, bores))
        return kept


def run(scene, task="unplug", episodes=1, gif=True, **kw):
    env = XrayJawEnv(scene, task=task, render_mode="rgb_array" if gif else None, **kw)
    wins, frames = 0, []
    for seed in range(episodes):
        env.reset(seed=seed)
        if seed == 0 and gif:
            imageio.imwrite("jaw_scene.png", env.render())
        ex = JawExpert(env)
        done_at, info, at_done = None, {}, {}
        for t in range(env.max_steps):
            _, _, term, trunc, info = env.step(ex())
            if gif and seed == 0 and t % 4 == 0:
                frames.append(env.render())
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
    a = ap.parse_args()
    sc = jaw_scene(a.teeth, jaw=a.jaw, tooth=a.tooth, teeth_mask=a.teeth_mask, jaw_mask=a.jaw_mask)
    run(sc, a.task, a.episodes, gum=not a.no_gum)
