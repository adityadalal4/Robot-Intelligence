"""Checks of the X-ray -> tooth model path, on synthetic teeth (no real X-ray, no GPU, no SAM needed).

    python tests/test_xray.py          # add --run to have the expert take the tooth out of the jaw scene (slow)
"""
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from cone_cube_env.xray import (geometry_from_measurements, load_tooth_3d, measure_tooth, measure_tooth_3d,  # noqa: E402
                                segment_tooth, split_teeth, tooth_from_3d)


def molar_3d(n=64, roots=2, bend_deg=30.0, crown=14.0, root_len=24.0, x0=32.0):
    """Voxel molar standing along +z (crown up), like xray-sam3d's view frame: roots bend toward +x."""
    x, y, z = np.meshgrid(*[np.arange(n, dtype=float)] * 3, indexing="ij")
    v = np.zeros((n, n, n), bool)
    top, neck = 56.0, 56.0 - crown
    v |= (np.abs(x - x0) <= crown / 2) & (np.abs(y - 32) <= crown / 2) & (z <= top) & (z >= neck)
    v |= (np.abs(x - x0) <= crown / 2 - 2) & (np.abs(y - 32) <= crown / 2 - 2) & (z < neck) & (z >= neck - 3)
    offs = {1: [(0, 0)], 2: [(-3.6, 0), (3.6, 0)], 3: [(-4, -2.5), (4, -2.5), (0, 4)]}[roots]   # 3: a triangle
    for ox, oy in offs:
        px, py, pz = x0 + ox, 32 + oy, neck - 3
        for t in np.linspace(0, 1, 120):
            ang = np.deg2rad(bend_deg) * t
            r = 3.2 * (1 - t) + 0.9 * t
            v |= (x - px) ** 2 + (y - py) ** 2 + (z - pz) ** 2 <= r ** 2
            px += np.sin(ang) * root_len / 120
            pz -= np.cos(ang) * root_len / 120
    return v


def check(name, cond):
    print(("ok   " if cond else "FAIL ") + name)
    return bool(cond)


def main():
    ok = True
    # 3D: root count, length, bend, from a single molar
    for roots, bend in ((1, 0.0), (2, 30.0), (3, 20.0)):
        m = measure_tooth_3d(molar_3d(roots=roots, bend_deg=bend))
        ok &= check(f"3D {roots}-root molar, bend {bend:.0f}: found {m['n_roots']} roots", m["n_roots"] == roots)
        ok &= check(f"   bend measured {np.mean([r['bend_deg'] for r in m['roots']]):.1f} deg",
                    abs(np.mean([r["bend_deg"] for r in m["roots"]]) - bend) < 8)
        ok &= check(f"   root length {np.mean([r['length'] for r in m['roots']]):.1f} (drawn 27)",
                    abs(np.mean([r["length"] for r in m["roots"]]) - 27) < 5)
        ok &= check(f"   crown width {m['crown_width']:.0f} (drawn 15)", abs(m["crown_width"] - 15) <= 2)
    # several teeth touching in one grid, as in a periapical film: split, left to right
    grid = molar_3d(x0=14) | molar_3d(x0=30) | molar_3d(x0=46)
    teeth = split_teeth(grid)
    ok &= check(f"3 teeth in one grid: split into {len(teeth)}", len(teeth) == 3)
    with tempfile.TemporaryDirectory() as d:
        np.save(Path(d) / "teeth.occ.npy", grid.astype(np.float16))       # what xray-sam3d's infer.py saves
        model = tooth_from_3d(Path(d) / "teeth.occ.npy", tooth=1)
        ok &= check("tooth_from_3d on an .occ.npy", model["measurements"]["n_roots"] == 2)
        bits = np.packbits(grid.reshape(-1))
        np.savez_compressed(Path(d) / "s.npz", occ=bits, shape=grid.shape)  # prepare_dental.py's occ format
        ok &= check("load an occ .npz", (load_tooth_3d(Path(d) / "s.npz") == grid).all())
        g = model["geometry"]
        ok &= check(f"geometry: cube {2 * g.cube_half:.3f} m, cones {g.cone_length:.3f} m, bend {np.degrees(g.bend):.0f} deg",
                    0.015 <= g.cone_length <= 0.045 and g.cube_half == 0.02)
    # 2D: segment and measure a synthetic periapical X-ray
    from make_test_xray import molar
    img = molar(tilt_deg=12, bend_deg=25)
    m2 = measure_tooth(segment_tooth(img, box=(60, 30, 400, 540)))
    ok &= check(f"2D X-ray: {m2['n_roots']} roots, bend {np.mean([r['bend_deg'] for r in m2['roots']]):.0f} deg (drawn 25)",
                m2["n_roots"] == 2 and abs(np.mean([r["bend_deg"] for r in m2["roots"]]) - 25) < 8)
    ok &= check(f"   crown {m2['crown_width']:.0f} px (drawn 150)", abs(m2["crown_width"] - 150) < 12)
    g2 = geometry_from_measurements(m2)
    ok &= check(f"   clamped to fit the task: {sorted(m2['clamped'])}", "cone_length" in m2["clamped"])
    # the environment builds on the model
    from cone_cube_env.xray import xray_env
    env = xray_env(g2, task="unplug", gum=False)
    obs, _ = env.reset(seed=0)
    ok &= check(f"AlohaPlugEnv on the model: obs {obs.shape}, {env.max_steps} steps", obs.shape == (37,))
    # the jaw scene: three teeth in a jaw (a labelled grid), the middle one taken out
    from cone_cube_env.xray_scene import XrayJawEnv, jaw_scene
    x, y, z = np.meshgrid(*[np.arange(64)] * 3, indexing="ij")
    lab = np.zeros(grid.shape, int)
    lab[(np.abs(y - 32) <= 11) & (z <= 40) & ~grid] = 1
    for k, t in enumerate(teeth):
        lab[t] = 2 + k
    with tempfile.TemporaryDirectory() as d:
        np.save(Path(d) / "jaw.npy", lab)
        sc = jaw_scene(Path(d) / "jaw.npy")
    ok &= check(f"jaw scene: tooth {sc.target} of {len(sc.teeth)} taken out", sc.target == 1 and len(sc.teeth) == 3)
    env = XrayJawEnv(sc, task="unplug", gum=False)
    env.reset(seed=0)
    ok &= check(f"   the scanned tooth itself is the object: {env.n_roots_found} roots, reaching {100 * env.root_reach:.1f} cm",
                env.n_roots_found == 2 and env.model.geom("tooth_vis").id >= 0)
    ok &= check(f"   upright tooth stands upright: lean {env.lean_deg:.1f} deg", env.lean_deg < 8)
    ok &= check(f"   neighbours at the scan's spacing, not touching the cube at the start ({len(env._nb)} of them)",
                len(env._nb) == 2 and not env.touching_other())
    ok &= check("   bone drawn as one solid rounded ridge (its cells not drawn), the X-ray shows them",
                env.model.geom("ridge_vis").rgba[3] == 1 and (env.model.geom_rgba[env._bone, 3] == 0).all()
                and env.xray_view(120).shape == (120, 120, 3))
    env_g = XrayJawEnv(sc, task="unplug")
    YL, YR, _, _ = env_g._band()
    ys = np.array([env_g.st.to_local(env_g.data.geom_xpos[i])[1] for i in env_g._gum_mine]) if len(env_g._gum_mine) else np.zeros(1)
    c, b = env_g._ridge
    ok &= check(f"   gum one layer along the whole ridge ({len(env_g._gum_sheet())} pieces), not over the teeth",
                abs(YL - (c[1] - b[1])) < 1e-9 and ys.min() < c[1] - b[1] / 2 and ys.max() > c[1] + b[1] / 2
                and not env_g.touching_other())
    tilted = np.zeros_like(lab)                                # the middle tooth leaning 35 degrees into a neighbour
    from scipy import ndimage
    mid = ndimage.rotate(ndimage.shift(molar_3d(x0=32).astype(float), (0, 0, -6), order=0), -35, axes=(0, 2),
                         reshape=False, order=1) > 0.5
    nbrs = molar_3d(x0=10) | molar_3d(x0=54)
    mid &= ~ndimage.binary_dilation(nbrs, iterations=2)
    tilted[(np.abs(y - 32) <= 11) & (z <= 40) & ~(mid | nbrs)] = 1
    for k, t in enumerate(split_teeth(mid | nbrs)):
        tilted[t] = 2 + k
    with tempfile.TemporaryDirectory() as d:
        np.save(Path(d) / "tilted.npy", tilted)
        env_i = XrayJawEnv(jaw_scene(Path(d) / "tilted.npy"), task="unplug")
    ok &= check(f"   a tooth leaning {env_i.lean_deg:.0f} deg into its neighbour is impacted, its way out at "
                f"{env_i.path_deg:.0f} deg, covered over by the gum", env_i.impacted and env_i._covered()
                and env_i.path_deg < env_i.lean_deg and len(env_i._bump))
    # a jaw from one real X-ray: the bundled grid lifted from DENTEX train_588 (lower left molars 6, 7, 8)
    real = Path(__file__).resolve().parents[1] / "data" / "dentex_train_588_q3.npy"
    env_r = XrayJawEnv(jaw_scene(real), task="unplug")
    env_r8 = XrayJawEnv(jaw_scene(real, tooth=2), task="unplug")
    ok &= check(f"   real X-ray: second molar {env_r.n_roots_found} roots, lean {env_r.lean_deg:.0f} deg; wisdom tooth "
                f"lean {env_r8.lean_deg:.0f} deg, impacted, out at {env_r8.path_deg:.0f} deg",
                env_r.n_roots_found == 2 and not env_r.impacted and env_r8.impacted and env_r8.path_deg < 15)
    # the lifting itself, on a drawn X-ray: three bright teeth (rough outlines) in grey bone
    import cv2
    from cone_cube_env.xray import jaw_from_xray
    img = np.full((300, 420), 40, np.uint8)
    img[120:] = 110                                          # the jaw below the crest
    polys = []
    for cx in (90, 210, 330):
        cv2.rectangle(img, (cx - 45, 60), (cx + 45, 150), 220, -1)                    # crown
        for dx in (-25, 25):
            cv2.rectangle(img, (cx + dx - 12, 150), (cx + dx + 12, 260), 200, -1)       # two roots
        polys.append(np.array([[cx - 55, 50], [cx + 55, 50], [cx + 50, 270], [cx - 50, 270]], float))
    g = jaw_from_xray(img, polys)
    x_mid = np.argwhere(g == 3)[:, 0].mean()
    low = np.argwhere(g == 3)
    low = low[low[:, 2] < low[:, 2].min() + 0.3 * np.ptp(low[:, 2])]          # the roots' lower part
    ok &= check(f"jaw_from_xray: {g.max() - 1} teeth, bone, the middle tooth's two roots apart",
                g.max() == 4 and (g == 1).sum() > 0 and (np.abs(low[:, 0] - x_mid) > 1).all())
    from cone_cube_env.xray import find_teeth
    found = find_teeth(img, boxes=[(p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()) for p in polys])
    ok &= check(f"find_teeth: a box round each tooth finds {len(found)} teeth, each in its own box",
                len(found) == 3 and all(abs(np.argwhere(m)[:, 1].mean() - cx) < 15 for m, cx in zip(found, (90, 210, 330))))
    if "--run" in sys.argv:                                    # slow: the scripted expert takes it out
        from xray_jaw import JawExpert
        ex, info = JawExpert(env), {}
        for _ in range(env.max_steps):
            _, _, term, trunc, info = env.step(ex())
            if term or trunc:
                break
        ok &= check(f"   expert unplugs the tooth: success {info['is_success']}, touched a tooth {info['touched_tooth']}",
                    info["is_success"] and not info["touched_tooth"])
        for real in (True, False):
            env = XrayJawEnv(sc, task="plug", gum=False, real_tooth=real)
            env.reset(seed=1)
            ex, info = JawExpert(env), {}
            for _ in range(env.max_steps):
                _, _, term, trunc, info = env.step(ex())
                if term or trunc:
                    break
            ok &= check(f"   expert plugs {'the tooth' if real else 'the cone cube'} back in between them: success "
                        f"{info['is_success']}, touched a tooth {info['touched_tooth']}", info["is_success"] and not info["touched_tooth"])
        env = XrayJawEnv(sc, task="unplug", gum=False, real_tooth=False)
        env.reset(seed=0)
        ex, info = JawExpert(env), {}
        for _ in range(env.max_steps):
            _, _, term, trunc, info = env.step(ex())
            if term or trunc:
                break
        ok &= check(f"   expert unplugs the cone cube too: success {info['is_success']}, touched a tooth {info['touched_tooth']}",
                    info["is_success"] and not info["touched_tooth"])
    print("all passed" if ok else "SOME FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
