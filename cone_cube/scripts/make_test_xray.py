"""Draw a synthetic periapical X-ray of a two-rooted molar (for trying the X-ray pipeline without a real one).

    python scripts/make_test_xray.py --out media/xray_synthetic.png
"""
import argparse

import cv2
import numpy as np


def molar(h=560, w=440, tilt_deg=12.0, bend_deg=25.0, seed=0):
    rng = np.random.default_rng(seed)
    bone = cv2.GaussianBlur(rng.normal(95, 30, (h, w)), (0, 0), 3)            # trabecular bone texture
    img = np.clip(bone, 0, 255)
    img[: int(0.28 * h)] *= 0.35                                               # soft tissue / air above the crest
    tooth = np.zeros((h, w), np.uint8)
    cx, top = w // 2, int(0.12 * h)
    cw, ch = 150, 120                                                          # crown
    cv2.ellipse(tooth, (cx, top + ch // 2), (cw // 2, ch // 2), 0, 0, 360, 1, -1)
    cv2.rectangle(tooth, (cx - cw // 2 + 8, top + ch // 2), (cx + cw // 2 - 8, top + ch + 30), 1, -1)
    neck = top + ch + 30
    L = 230                                                                    # roots: tapering arcs that turn by
    for sx in (-1, 1):                                                         # `bend_deg`, both the same way
        x, y, pts_l, pts_r = cx + sx * 38.0, float(neck), [], []
        ts = np.linspace(0, 1, 60)
        for t in ts:
            ang = np.deg2rad(sx * 6 + bend_deg * t)                            # direction from straight down
            r = 26 * (1 - t) + 4 * t
            pts_l.append((x - r * np.cos(ang), y + r * np.sin(ang))); pts_r.append((x + r * np.cos(ang), y - r * np.sin(ang)))
            x += np.sin(ang) * L / len(ts); y += np.cos(ang) * L / len(ts)
        cv2.fillPoly(tooth, [np.array(pts_l + pts_r[::-1], np.int32)], 1)
    cv2.rectangle(tooth, (cx - 60, neck - 30), (cx + 60, neck + 25), 1, -1)    # root trunk
    M = cv2.getRotationMatrix2D((cx, h / 2), tilt_deg, 1.0)
    tooth = cv2.warpAffine(tooth, M, (w, h), flags=cv2.INTER_NEAREST)
    img = np.where(tooth > 0, 185 + rng.normal(0, 6, (h, w)), img)
    img = cv2.GaussianBlur(img, (0, 0), 1.5) + rng.normal(0, 5, (h, w))
    return np.clip(img, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="xray_synthetic.png")
    ap.add_argument("--tilt", type=float, default=12.0)
    ap.add_argument("--bend", type=float, default=25.0)
    a = ap.parse_args()
    cv2.imwrite(a.out, molar(tilt_deg=a.tilt, bend_deg=a.bend))
    print("wrote", a.out)
