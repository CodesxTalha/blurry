"""Create harder test variants of a clip: dark (dim room) and fast head motion (crop/shift animation).
Usage: python tools/make_variants.py test/input.mp4
"""
import math
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from anonymize import mux_audio, video_info  # noqa: E402


def make(src, out, fn):
    fps, n, w, h = video_info(src)
    tmp = out.with_name(out.stem + ".tmp.mp4")
    wr = imageio_ffmpeg.write_frames(str(tmp), (w, h), fps=fps, pix_fmt_in="bgr24", quality=None,
                                     macro_block_size=1, output_params=["-crf", "18"])
    wr.send(None)
    cap = cv2.VideoCapture(str(src))
    rng = np.random.default_rng(0)
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        wr.send(np.ascontiguousarray(fn(f, i, fps, rng)))
        i += 1
    wr.close()
    mux_audio(tmp, src, out)
    tmp.unlink()
    print("wrote", out)


def dark(f, i, fps, rng):
    g = (f.astype(np.float32) / 255) ** 1.8 * 0.35 * 255          # dim + crush shadows
    g += rng.normal(0, 4, f.shape)                                  # sensor noise
    return np.clip(g, 0, 255).astype(np.uint8)


def motion(f, i, fps, rng):
    h, w = f.shape[:2]
    t = i / fps
    zoom = 1.25 + 0.2 * math.sin(t * 1.7)                           # crop window 1/zoom of frame
    cw, ch = w / zoom, h / zoom
    # fast lateral whip (period ~1.3 s) plus vertical bob
    cx = w / 2 + (w - cw) / 2 * math.sin(t * 4.8)
    cy = h / 2 + (h - ch) / 2 * math.sin(t * 3.1 + 1)
    M = np.float32([[zoom, 0, -(cx - cw / 2) * zoom], [0, zoom, -(cy - ch / 2) * zoom]])
    return cv2.warpAffine(f, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


if __name__ == "__main__":
    src = Path(sys.argv[1])
    pre = "" if src.stem == "input" else src.stem + "_"
    make(src, src.with_name(pre + "dark.mp4"), dark)
    make(src, src.with_name(pre + "motion.mp4"), motion)
