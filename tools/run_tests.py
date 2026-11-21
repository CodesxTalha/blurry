"""Automated tests: every clip x effect -> leak check (YuNet on output), coverage check
(YuNet boxes on the original must lie inside the mask), speed, and contact sheets.
Usage: python tools/run_tests.py test/input.mp4 test/dark.mp4 ...
"""
import json
import sys
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import anonymize as A  # noqa: E402

YUNET = ROOT / "models" / "face_detection_yunet_2023mar.onnx"
YUNET_URL = ("https://media.githubusercontent.com/media/opencv/opencv_zoo/main/models/"
             "face_detection_yunet/face_detection_yunet_2023mar.onnx")
SCORE = 0.6  # stricter than the usual 0.9 demo threshold: more things count as a leak
OUT = ROOT / "test" / "out"


def yunet(w, h):
    if not YUNET.exists():
        urllib.request.urlretrieve(YUNET_URL, YUNET)
    return cv2.FaceDetectorYN.create(str(YUNET), "", (w, h), SCORE, 0.3, 5000)


def faces(det, frame):
    _, f = det.detect(frame)
    return [] if f is None else [tuple(int(v) for v in r[:4]) + (float(r[14]), r[4:14].reshape(5, 2))
                                 for r in f]


def leak_check(path):
    _, _, w, h = A.video_info(path)
    det = yunet(w, h)
    cap = cv2.VideoCapture(str(path))
    leaks, i = [], 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        for x, y, bw, bh, s, _ in faces(det, fr):
            leaks.append({"frame": i, "box": [x, y, bw, bh], "score": round(s, 3)})
        i += 1
    return leaks, i


def coverage_check(src, data, margin):
    """Per original frame with a YuNet face:
    strict = every pixel of every YuNet box is covered (mask >= 0.5);
    face   = all 5 YuNet landmarks (eyes, nose, mouth corners) of every face are covered."""
    tracks = A.clean(data)
    n = len(data["frames"])
    _, _, w, h = A.video_info(src)
    det = yunet(w, h)
    cap = cv2.VideoCapture(str(src))
    with_face = covered = feat = 0
    misses = []
    for i in range(n):
        ok, fr = cap.read()
        if not ok:
            break
        boxes = faces(det, fr)
        if not boxes:
            continue
        with_face += 1
        ells = A.frame_ellipses(tracks, i, margin / 100, n)
        face = max(max(e[2], e[3]) for e in ells) * 2 if ells else 0
        mask, _ = A.build_mask(fr.shape, ells, int(max(3, face * 0.06)), full=True)
        ok_all = ok_feat = True
        for x, y, bw, bh, _, lm in boxes:
            for px, py in lm:
                px, py = int(min(max(px, 0), w - 1)), int(min(max(py, 0), h - 1))
                ok_feat &= bool(mask[py, px] >= 0.5)
            x0, y0 = max(0, x), max(0, y)
            x1, y1 = min(w, x + bw), min(h, y + bh)
            if (mask[y0:y1, x0:x1] >= 0.5).mean() < 1.0:   # every box pixel must be covered
                ok_all = False
                misses.append(i)
        covered += ok_all
        feat += ok_feat
    pct = (lambda k: 100.0 * k / with_face if with_face else 100.0)
    return pct(covered), pct(feat), with_face, misses


def contact_sheet(paths_by_clip, effect, n_per_clip=3):
    tiles = []
    for clip, path in paths_by_clip:
        _, n, _, _ = A.video_info(path)
        for k in range(n_per_clip):
            idx = int((k + 0.5) * n / n_per_clip)
            fr = A.grab_frame(path, idx)
            if fr is None:
                continue
            fr = cv2.resize(fr, (480, int(480 * fr.shape[0] / fr.shape[1])))
            cv2.putText(fr, f"{clip} #{idx}", (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            tiles.append(fr)
    th, tw = tiles[0].shape[:2]
    cols = 4
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.zeros((rows * th, cols * tw, 3), np.uint8)
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols)
        sheet[r * th:r * th + t.shape[0], c * tw:c * tw + tw] = t
    p = OUT / f"contact_{effect}.jpg"
    cv2.imwrite(str(p), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return p


def main():
    clips = [Path(p) for p in sys.argv[1:] if p not in A.EFFECTS]
    effects = [e for e in A.EFFECTS if e in sys.argv] or A.EFFECTS  # optional effect filter
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = dict(A.DEFAULTS)
    rows, by_effect = [], {e: [] for e in effects}
    for clip in clips:
        for eff in effects:
            out = OUT / f"{clip.stem}_{eff}.mp4"
            track = out.with_suffix(".track.json")
            track.unlink(missing_ok=True)  # force fresh detection so fps is end-to-end
            s = dict(cfg, effect=eff)
            stats = A.process_video(clip, out, s, log=lambda m: None)
            leaks, nout = leak_check(out)
            cov, fcov, nface, misses = coverage_check(clip, stats["data"], s["margin"])
            row = {"clip": clip.stem, "effect": eff, "frames": stats["frames"], "out_frames": nout,
                   "uncertain": stats["uncertain"], "leaks": len(leaks), "coverage": round(cov, 2),
                   "face_coverage": round(fcov, 2),
                   "yunet_frames": nface, "fps": round(stats["fps"], 1),
                   "leak_frames": sorted({l["frame"] for l in leaks})[:20], "miss_frames": misses[:20]}
            print(json.dumps(row), flush=True)
            rows.append(row)
            by_effect[eff].append((clip.stem, out))
    sheets = [str(contact_sheet(v, e)) for e, v in by_effect.items()]
    (OUT / "results.json").write_text(json.dumps({"rows": rows, "sheets": sheets}, indent=1))
    print("\n| clip | effect | frames | uncertain | leaks | face coverage % | strict box coverage % | fps |")
    print("|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['clip']} | {r['effect']} | {r['frames']} | {r['uncertain']} | {r['leaks']} "
              f"| {r['face_coverage']} | {r['coverage']} | {r['fps']} |")
    print("\nContact sheets:", *sheets, sep="\n  ")


if __name__ == "__main__":
    main()
