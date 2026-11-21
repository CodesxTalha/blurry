"""Side-by-side contact sheet: oval vs head mode, with 3x zooms on the head edge.
Usage: python tools/contact_sheet.py   (uses test/out/suite/* from run_tests.py)"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import anonymize as A  # noqa: E402

SUITE = ROOT / "test" / "out" / "suite"
TILE_W = 420


def label(img, text):
    img = img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def fit(img, w=TILE_W):
    return cv2.resize(img, (w, int(img.shape[0] * w / img.shape[1])), interpolation=cv2.INTER_AREA)


def border_point(orig, out, ell, direction):
    """Walk from the face centre along `direction` until the output stops differing from the
    original: that is where the effect's border is."""
    cx, cy = ell[0], ell[1]
    diff = (np.abs(out.astype(int) - orig.astype(int)).max(axis=2) > 6).astype(np.uint8)
    diff = cv2.morphologyEx(diff, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    h, w = diff.shape
    dx, dy = direction
    last = (int(cx), int(cy))
    for r in range(0, 2000):
        x, y = int(cx + dx * r), int(cy + dy * r)
        if not (0 <= x < w and 0 <= y < h):
            break
        if diff[y, x]:
            last = (x, y)
        elif r > 10:
            break
    return last


def zoom_at(img, pt, z=4, size=80):
    h, w = img.shape[:2]
    x0 = max(0, min(w - size, pt[0] - size // 2))
    y0 = max(0, min(h - size, pt[1] - size // 2))
    return cv2.resize(img[y0:y0 + size, x0:x0 + size], (size * z, size * z), interpolation=cv2.INTER_NEAREST)


CLIPS = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--clips=")),
             ["input", "profile", "dark", "motion"])
TAG = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--tag=")), "")


def main():
    rows = []
    for clip in CLIPS:
        data = json.loads((SUITE / f"{clip}.track.json").read_text())
        tracks = A.clean(data)
        n = len(data["frames"])
        for idx in (int(n * 0.15), int(n * 0.55), int(n * 0.85)):
            act = [S for S, _, a in tracks if a[idx]]
            if not act:
                continue
            ell = act[0][idx, 5:10]
            o = A.grab_frame(SUITE / f"{clip}_face_pixelate.mp4", idx)
            h = A.grab_frame(SUITE / f"{clip}_head_pixelate.mp4", idx)
            src = A.grab_frame(ROOT / "test" / f"{clip}.mp4", idx)
            if o is None or h is None or src is None:
                continue
            d = (0.6, -0.8)  # up and to the right: where hair meets background
            zo, zh = zoom_at(o, border_point(src, o, ell, d)), zoom_at(h, border_point(src, h, ell, d))
            fo, fh = fit(o), fit(h)
            zs = fo.shape[0] // 2  # two square zooms stacked = one frame tall
            zcol = np.vstack([label(cv2.resize(zo, (zs, zs), interpolation=cv2.INTER_NEAREST), "face border 4x"),
                              label(cv2.resize(zh, (zs, fo.shape[0] - zs), interpolation=cv2.INTER_NEAREST), "head border 4x")])
            rows.append(np.hstack([label(fo, f"{clip} #{idx}  FACE OUTLINE"), label(fh, f"{clip} #{idx}  HEAD"), zcol]))
    width = max(r.shape[1] for r in rows)
    rows = [np.pad(r, ((0, 0), (0, width - r.shape[1]), (0, 0))) for r in rows]
    # two sheets so the images stay readable
    half = (len(rows) + 1) // 2
    for k, part in enumerate((rows[:half], rows[half:]), 1):
        hmax = max(r.shape[0] for r in part)
        part = [np.pad(r, ((0, hmax - r.shape[0]), (0, 0), (0, 0))) for r in part]
        p = SUITE / f"contact{TAG}_face_vs_head_{k}.jpg"
        cv2.imwrite(str(p), np.vstack(part), [cv2.IMWRITE_JPEG_QUALITY, 90])
        print(p)


if __name__ == "__main__" and "--edges" not in sys.argv:
    main()


def edges_sheet():
    """Large border close-ups: oval vs head (pixelate), plus head solid fill to show the cutout shape."""
    rows = []
    pairs = [("input", 45), ("input", 255), ("motion", 165), ("dark", 45), ("profile", 165)] if not TAG else \
        [(c, f) for c in CLIPS for f in (100, 200)]
    for clip, idx in pairs:
        data = json.loads((SUITE / f"{clip}.track.json").read_text())
        tracks = A.clean(data)
        act = [S for S, _, a in tracks if a[idx]]
        if not act:
            continue
        ell = act[0][idx, 5:10]
        src = A.grab_frame(ROOT / "test" / f"{clip}.mp4", idx)
        tiles = []
        for name in ("face_pixelate", "head_pixelate", "face_solid"):
            f = SUITE / f"{clip}_{name}.mp4"
            if not f.exists():
                continue
            img = A.grab_frame(f, idx)
            pt = border_point(src, img, ell, (0.6, -0.8))
            tiles.append(label(zoom_at(img, pt, z=4, size=90), f"{clip} #{idx} {name.replace('_', ' ')} 4x"))
        rows.append(np.hstack(tiles + [np.zeros_like(tiles[0])] * (3 - len(tiles))))
    p = SUITE / f"contact{TAG}_edges_zoom.jpg"
    cv2.imwrite(str(p), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 92])
    print(p)


if __name__ == "__main__" and "--edges" in sys.argv:
    edges_sheet()
