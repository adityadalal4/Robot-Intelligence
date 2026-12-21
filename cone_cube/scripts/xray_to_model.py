"""Your X-ray -> 3D tooth model -> the ALOHA plug / unplug task on that tooth.

Two ways in:

  3D, with xray-sam3d (github.com/adityadalal4/xray-sam3d; needs its GPU setup). First make the tooth mask here,
  then let SAM 3D turn X-ray + mask into 3D, then build the task from that:

    python scripts/xray_to_model.py my_xray.png --box 120 40 360 470 --out my_tooth      # writes my_tooth/mask.png
    python ../xray-sam3d/scripts/infer.py --sam3d-repo ../sam-3d-objects --config ... --ckpt runs/teeth/best.pt \
        --image my_xray.png --mask my_tooth/mask.png --out my_tooth/tooth.stl            # also my_tooth/tooth.occ.npy
    python scripts/xray_to_model.py my_tooth/tooth.occ.npy --out my_tooth --run unplug   # or tooth.stl

  2D only (no GPU): the same first command measures the tooth in the X-ray itself and builds the task from that.

More:

    python scripts/xray_to_model.py my_xray.png --box 120 40 360 470 --out my_tooth
    python scripts/xray_to_model.py my_xray.png --box 120 40 360 470 --sam-checkpoint sam_vit_b_01ec64.pth
    python scripts/xray_to_model.py my_xray.png --box ... --run unplug       # also run the scripted expert on it

Writes to --out: overlay.png (outline found, straightened tooth, neck and root lines), tooth_model.json
(measurements and the task geometry), tooth_model.obj (3D mesh), scene.png (the robot scene with your
tooth), and with --run, aloha_<task>_xray.gif and the result.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from cone_cube_env.xray import export_obj, overlay, save_model, tooth_from_3d, tooth_from_xray, xray_env  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image", help="X-ray (PNG, JPG, TIFF, BMP, DICOM), or xray-sam3d 3D output (.occ.npy, .npz, .stl, .obj, .ply)")
    ap.add_argument("--tooth", type=int, help="3D input with several teeth: which one, counted left to right (default: largest)")
    ap.add_argument("--box", type=float, nargs=4, metavar=("X0", "Y0", "X1", "Y1"), help="box round the tooth, pixels")
    ap.add_argument("--point", type=float, nargs=2, action="append", metavar=("X", "Y"), help="a point on the tooth (repeat)")
    ap.add_argument("--sam-checkpoint", help="Segment Anything checkpoint (.pth); without it GrabCut is used")
    ap.add_argument("--method", choices=["auto", "sam", "grabcut"], default="auto")
    ap.add_argument("--invert", action="store_true", help="tooth darker than its surroundings")
    ap.add_argument("--px-mm", type=float, help="pixels per mm, to report sizes in mm and export a life-size mesh")
    ap.add_argument("--out", default="xray_tooth")
    ap.add_argument("--run", choices=["plug", "unplug"], help="run the scripted expert on the tooth")
    ap.add_argument("--which", choices=["first", "second"], default="first")
    ap.add_argument("--no-gum", action="store_true")
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    three_d = a.image.lower().endswith((".npy", ".npz", ".stl", ".obj", ".ply", ".glb"))
    if three_d:
        model = tooth_from_3d(a.image, tooth=a.tooth)
        m, g = model["measurements"], model["geometry"]
        print(f"3D input: {m['n_teeth']} teeth, using tooth {m['tooth_index']} (left to right)")
    else:
        model = tooth_from_xray(a.image, box=a.box, points=a.point, method=a.method, sam_checkpoint=a.sam_checkpoint,
                                px_mm=a.px_mm, invert=a.invert)
        m, g = model["measurements"], model["geometry"]
        overlay(model, out / "overlay.png")
        import cv2
        cv2.imwrite(str(out / "mask.png"), model["mask"].astype(np.uint8) * 255)   # the --mask for xray-sam3d infer.py
    save_model(model, out / "tooth_model.json")
    scale = (m["mm"]["crown_width"] / 1000 / (2 * g.cube_half)) if (a.px_mm and not three_d) else 1.0
    export_obj(g, out / "tooth_model.obj", scale=scale)
    print(f"tooth: tilt {m['tilt_deg']:.1f} deg, crown {m['crown_width']:.0f} x {m['crown_height']:.0f} {m['units']}, "
          f"{m['n_roots']} roots, lengths {[round(r['length']) for r in m['roots']]} {m['units']}, "
          f"bends {[round(r['bend_deg'], 1) for r in m['roots']]} deg")
    for k, v in m.get("clamped", {}).items():
        print(f"  {k}: measured {v['measured']:.4g}, set to {v['used']:.4g} to fit the robot task")
    print(f"model: cube {2 * g.cube_half * 100:.1f} cm, cones {g.cone_length * 100:.1f} cm long, base radius "
          f"{g.cone_base_radius * 1000:.1f} mm, tip {g.cone_tip_radius * 1000:.1f} mm, bend {np.degrees(g.bend):.0f} deg")

    import imageio
    env = xray_env(model, task=a.run or "unplug", which=a.which, gum=not a.no_gum, render_mode="rgb_array")
    env.reset(seed=0)
    imageio.imwrite(out / "scene.png", env.render())
    if a.run:
        from scripted_plug import Expert
        ex, frames = Expert(env), []
        for t in range(env.max_steps):
            obs, r, term, trunc, info = env.step(ex())
            if t % 4 == 0:
                frames.append(env.render())
            if term or trunc:
                break
        imageio.mimsave(out / f"aloha_{a.run}_xray.gif", frames, duration=40, loop=0)
        print(f"{a.run}: {'success' if info['is_success'] else 'failed in phase ' + ex.phase} after {t + 1} steps,"
              f" cube broken {info.get('cube_broken')}, bone cells drilled {info.get('bone_cut')}")
    print("wrote", ", ".join(sorted(p.name for p in out.iterdir())))


if __name__ == "__main__":
    main()
