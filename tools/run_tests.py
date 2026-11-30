"""Automated tests: leak check, coverage check, speed.

Leak check  = an INDEPENDENT detector (MediaPipe BlazeFace, not used by the pipeline) on every
              output frame; any face it finds is a leak. YuNet (the pipeline's own detector) is
              also run on the output and reported separately.
Coverage    = on every ORIGINAL frame where BlazeFace finds a face: are its eye/nose/mouth
              keypoints (face) and its whole box (strict) inside the rendered mask (>= 0.5)?

Usage: python tools/run_tests.py [filter words, e.g. head dark]
"""
import ast
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import anonymize as A  # noqa: E402

OUT = ROOT / "test" / "out" / "suite"
CLIPS = ["input", "profile", "dark", "motion"]
STRONG = 0.8  # BlazeFace scores real (uncovered) faces 0.9+; covered heads score ~0.5-0.6
SETTINGS = dict(A.DEFAULTS, margin=0, feather=0, block_size=10, pad_frames=0)
PLAN = ([(c, "face", "pixelate") for c in CLIPS] +
        [(c, "head", "pixelate") for c in CLIPS] +
        [(c, "face", e) for c in ("input", "dark") for e in ("blur", "solid", "sticker")])


def test_model_urls():
    used = set()
    for path in ROOT.rglob("*.py"):
        if any(part in {".venv", "__pycache__"} for part in path.parts):
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                func = node.func.attr if isinstance(node.func, ast.Attribute) else node.func.id \
                    if isinstance(node.func, ast.Name) else ""
                if func == "model_path" and node.args and isinstance(node.args[0], ast.Constant) \
                        and isinstance(node.args[0].value, str):
                    used.add(node.args[0].value)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                if any(isinstance(target, ast.Name) and target.id == "MODEL" for target in targets) \
                        and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                    used.add(node.value.value)
    missing = used - A.MODEL_URLS.keys()
    assert not missing, f"Models used without download URLs: {sorted(missing)}"


class Blaze:
    def __init__(self, score=0.5):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        self.det = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=A.model_path("blaze_face_short_range.tflite")),
            running_mode=vision.RunningMode.IMAGE, min_detection_confidence=score))

    def __call__(self, bgr):
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        h, w = bgr.shape[:2]
        out = []
        for d in self.det.detect(img).detections:
            b = d.bounding_box
            kps = [(k.x * w, k.y * h) for k in d.keypoints[:4]]  # eyes, nose tip, mouth
            out.append(((b.origin_x, b.origin_y, b.width, b.height), kps, d.categories[0].score))
        return out


class Haar:
    """OpenCV's built-in Haar cascades (frontal + profile, both directions): never used by the
    pipeline, so a fully independent leak detector."""
    def __init__(self):
        d = cv2.data.haarcascades
        self.front = cv2.CascadeClassifier(d + "haarcascade_frontalface_default.xml")
        self.prof = cv2.CascadeClassifier(d + "haarcascade_profileface.xml")

    def __call__(self, bgr):
        g = cv2.equalizeHist(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
        ms = (max(40, g.shape[0] // 12),) * 2
        n = len(self.front.detectMultiScale(g, 1.1, 8, minSize=ms))
        n += len(self.prof.detectMultiScale(g, 1.1, 8, minSize=ms))
        n += len(self.prof.detectMultiScale(cv2.flip(g, 1), 1.1, 8, minSize=ms))
        return n


def yunet_hits(path):
    _, _, w, h = A.video_info(path)
    y = cv2.FaceDetectorYN.create(A.model_path("face_detection_yunet_2023mar.onnx"), "", (w, h), 0.6)
    cap, n = cv2.VideoCapture(str(path)), 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        n += y.detect(f)[1] is not None
    return n


def run(clip, mask, effect, blaze, haar=None, skin=None, hands=False):
    src = ROOT / "test" / f"{clip}.mp4"
    out = OUT / f"{clip}_{mask}_{effect}.mp4"
    s = dict(SETTINGS, mask=mask, effect=effect, hands=hands)
    cov = {"frames": 0, "strict": 0, "face": 0, "miss": [], "ol_frames": 0, "ol_ok": 0, "ol_miss": [],
           "skin_worst": 0.0, "skin_bad": [], "h_frames": 0, "h_ok": 0, "h_miss": [], "h_skin_worst": 0.0,
           "h_skin_bad": []}
    hand_frames = None
    if hands:
        import handmask as HK
        hand_frames = json.loads((OUT / f"{clip}.hands.json").read_text())["frames"] \
            if (OUT / f"{clip}.hands.json").exists() else None
    track = A.load_or_detect(src, OUT / f"{clip}.track.json")[0]

    def cb(i, frame, m):
        # outline check: every face-outline point the pipeline detected (jaw, chin, cheeks,
        # forehead line, nose) must be inside the rendered mask
        H, W = m.shape
        dets = [f for f in track["frames"][i] if f["src"] == "landmarker"]
        if dets:
            cov["ol_frames"] += 1
            ok = all(m[int(min(max(y, 0), H - 1)), int(min(max(x, 0), W - 1))] >= 0.5
                     for f in dets for x, y in f["pts"])
            cov["ol_ok"] += ok
            if not ok:
                cov["ol_miss"].append(i)
        nonlocal hand_frames
        if hands and hand_frames is None and (OUT / f"{clip}.hands.json").exists():
            hand_frames = json.loads((OUT / f"{clip}.hands.json").read_text())["frames"]  # written by detection
        if hands and hand_frames is None:
            pass
        elif hands:  # every detected hand point inside the mask + hand skin left outside
            hs = hand_frames[i]
            if hs:
                cov["h_frames"] += 1
                Hh, Ww = m.shape
                ok = all(m[int(min(max(y, 0), Hh - 1)), int(min(max(x, 0), Ww - 1))] >= 0.5
                         for h in hs for x, y in h["pts"])
                cov["h_ok"] += ok
                if not ok:
                    cov["h_miss"].append(i)
                if skin is not None:
                    tot = out_px = 0
                    for h in hs:
                        pts = np.asarray(h["pts"], float)
                        Mh = HK.crop_transform(pts)
                        sp = skin.body_skin(frame, Mh) >= 0.5
                        core = np.zeros(m.shape, np.uint8)
                        core = HK.hand_core(pts, np.zeros(2), m.shape) > 0
                        wrist, mid = pts[0], pts[9]
                        ax = (mid - wrist) / max(np.hypot(*(mid - wrist)), 1e-6)
                        yy, xx = np.mgrid[0:m.shape[0], 0:m.shape[1]]
                        sp &= ((xx - wrist[0]) * ax[0] + (yy - wrist[1]) * ax[1]) >= -0.12 * HK.hand_size(pts)
                        _, lab = cv2.connectedComponents(sp.astype(np.uint8), connectivity=8)
                        keep = np.unique(lab[core & sp])
                        sp = np.isin(lab, keep[keep > 0])
                        tot += int(sp.sum())
                        out_px += int((sp & (m < 0.5)).sum())
                    if tot:
                        pct = 100 * out_px / tot
                        cov["h_skin_worst"] = max(cov["h_skin_worst"], pct)
                        if pct > 1.0:
                            cov["h_skin_bad"].append(i)
        if skin is not None:  # face skin (segmenter) left outside the mask, around every detection
            tot = out_px = 0
            for f in track["frames"][i]:
                e = A.face_to_ellipse(f)
                sk = (skin.face_skin(frame, e) >= 0.5).astype(np.uint8)
                core = np.zeros_like(sk)
                cv2.fillPoly(core, [np.round(A.face_polygon(e, A.face_shape(f, e), 0.8) * 16).astype(np.int32)],
                             1, cv2.LINE_8, 4)
                _, lab = cv2.connectedComponents(sk, connectivity=8)
                keep = np.unique(lab[(core > 0) & (sk > 0)])
                sk = np.isin(lab, keep[keep > 0])
                tot += int(sk.sum())
                out_px += int((sk & (m < 0.5)).sum())
            if tot:
                pct = 100 * out_px / tot
                cov["skin_worst"] = max(cov["skin_worst"], pct)
                if pct > 1.0:
                    cov["skin_bad"].append(i)
        faces = blaze(frame)
        if not faces:
            return
        cov["frames"] += 1
        H, W = m.shape
        ok_s = ok_f = True
        for (x, y, bw, bh), kps, _ in faces:
            x0, y0, x1, y1 = max(0, x), max(0, y), min(W, x + bw), min(H, y + bh)
            ok_s &= bool((m[y0:y1, x0:x1] >= 0.5).all())
            ok_f &= all(m[int(min(max(py, 0), H - 1)), int(min(max(px, 0), W - 1))] >= 0.5 for px, py in kps)
        cov["strict"] += ok_s
        cov["face"] += ok_f
        if not ok_f:
            cov["miss"].append(i)

    t = time.time()
    stats = A.process_video(src, out, s, log=lambda m: None, track_path=OUT / f"{clip}.track.json", mask_cb=cb)
    secs = time.time() - t
    cap, leak_frames, i, top, strong = cv2.VideoCapture(str(out)), [], 0, 0.0, 0
    haar_frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if haar is not None and haar(f):
            haar_frames.append(i)
        found = blaze(f)
        if found:
            leak_frames.append(i)
            sc = max(d[2] for d in found)
            top = max(top, sc)
            strong += sc >= STRONG
        i += 1
    pct = lambda k: round(100 * k / cov["frames"], 2) if cov["frames"] else 100.0
    return {"clip": clip, "mask": mask, "effect": effect, "frames": stats["frames"],
            "leaks": len(leak_frames), "leak_frames": leak_frames[:10], "yunet_hits": yunet_hits(out),
            "blaze_max": round(top, 2), "blaze_strong": strong,
            "haar_hits": len(haar_frames), "haar_frames": haar_frames[:10],
            "skin_worst_pct": round(cov["skin_worst"], 2), "skin_bad_frames": len(cov["skin_bad"]),
            "skin_bad": cov["skin_bad"][:15],
            "hand_frames": cov["h_frames"],
            "hand_pts_cov": round(100 * cov["h_ok"] / cov["h_frames"], 2) if cov["h_frames"] else None,
            "hand_miss": cov["h_miss"][:15], "hand_skin_worst_pct": round(cov["h_skin_worst"], 2),
            "hand_skin_bad_frames": len(cov["h_skin_bad"]), "hand_skin_bad": cov["h_skin_bad"][:15],
            "face_cov": pct(cov["face"]), "strict_cov": pct(cov["strict"]), "gt_frames": cov["frames"],
            "miss_frames": cov["miss"][:10], "fallback": stats["fallback"],
            "outline_cov": round(100 * cov["ol_ok"] / cov["ol_frames"], 2) if cov["ol_frames"] else 100.0,
            "outline_miss": cov["ol_miss"][:10],
            "fps": round(stats["frames"] / secs, 1), "cached_track": stats["cached"]}


def main():
    test_model_urls()
    OUT.mkdir(parents=True, exist_ok=True)
    args = sys.argv[1:]
    clips = next((a.split("=", 1)[1].split(",") for a in args if a.startswith("--clips=")), None)
    args = [a for a in args if not a.startswith("--clips=")]
    base = PLAN if clips is None else (
        [(c, m, "pixelate") for c in clips for m in ("face", "head")] +
        [(c, "face", e) for c in clips for e in ("blur", "solid", "sticker")])
    plan = [p for p in base if all(a in p for a in args)]
    blaze = Blaze()
    haar = Haar()
    skin = None
    if "--skin" in sys.argv:
        sys.path.insert(0, str(ROOT / "tools"))
        import skin_check
        skin = skin_check.Skin()
    hands = "--hands" in args
    args = [a for a in args if a not in ("--skin", "--hands")]
    plan = [p for p in base if all(a in p for a in args)]
    for clip in sorted({p[0] for p in plan}):  # detection once per clip, timed separately
        t = time.time()
        data, cached = A.load_or_detect(ROOT / "test" / f"{clip}.mp4", OUT / f"{clip}.track.json")
        if not cached:
            print(f"detection {clip}: {len(data['frames']) / (time.time() - t):.1f} fps", flush=True)
    rows = []
    for clip, mask, effect in plan:
        r = run(clip, mask, effect, blaze, haar, skin, hands)
        print(json.dumps(r), flush=True)
        rows.append(r)
    (OUT / "results.json").write_text(json.dumps(rows, indent=1))
    print("\n| clip | mask | effect | outline cov % | face cov % | worst skin exposed % | frames >1% skin | Haar hits | YuNet hits | fps |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        print(f"| {r['clip']} | {r['mask']} | {r['effect']} | {r['outline_cov']} | {r['face_cov']} | {r['skin_worst_pct']} "
              f"| {r['skin_bad_frames']} | {r['haar_hits']} | {r['yunet_hits']} | {r['fps']} |")


if __name__ == "__main__":
    main()
