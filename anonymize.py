"""Blurry: CPU-only face anonymizer for videos.

Pipeline (4 passes):
  1. detect  - MediaPipe Face Landmarker (VIDEO mode) on a downscaled copy,
               Face Detector as fallback. Raw results saved to a JSON track file.
  2. clean   - drop outliers, interpolate gaps, hold at the ends, zero-lag smoothing.
  3. mask    - oval per face + safety margin (wider when uncertain), union of +-2 frames.
  4. render  - apply effect, write video, mux original audio.

Usage:
  python anonymize.py input.mp4 --effect pixelate --out output.mp4
  python anonymize.py --batch videos/
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"
CONFIG_PATH = ROOT / "config.json"
DEFAULT_STICKER = ROOT / "assets" / "sticker.png"
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
EFFECTS = ["pixelate", "blur", "solid", "sticker"]
MASKS = ["oval", "head"]
DETECT_WIDTH = 640
YUNET_UNCONFIRMED = 0.8  # min YuNet score for a face the landmarker could not confirm
TRACK_VERSION = 3

MODEL_URLS = {
    "selfie_multiclass_256x256.tflite": "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
                                        "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                            "face_landmarker/float16/1/face_landmarker.task",
    "face_detection_yunet_2023mar.onnx": "https://media.githubusercontent.com/media/opencv/opencv_zoo/main/"
                                         "models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
}
# MediaPipe face-mesh outline ("face oval") landmark indices.
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400,
             377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
LEFT_EYE, RIGHT_EYE = 33, 263
# Nose tip / bridge, lips and mouth corners: in profile these stick out past the face oval.
FACE_EXTRA = [1, 4, 5, 195, 0, 13, 14, 17, 61, 291]

DEFAULTS = {"effect": "pixelate", "margin": 10, "block_size": 10, "blur_strength": 6,
            "color": "#000000", "sticker": str(DEFAULT_STICKER),
            "feather": 6,      # border blur: soft edge width, % of face size (0 = hard edge)
            "pad_frames": 0,   # motion padding: also cover the face's position +-N frames (0 = exact)
            "crf": 18,         # output quality (x264 CRF: lower = better/larger)
            "mask": "oval",    # "oval" (face oval) or "head" (hair + face cutout, segmentation)
            "edge_margin_px": 6}  # head mode: grow the cutout by this many pixels


class NoFaceError(RuntimeError):
    pass


# ---------------------------------------------------------------- config / assets
def load_config():
    cfg = dict(DEFAULTS)
    try:
        cfg.update(json.loads(CONFIG_PATH.read_text()))
    except (OSError, ValueError):
        pass
    return cfg


def save_config(cfg):
    keep = {k: cfg[k] for k in DEFAULTS if k in cfg}
    CONFIG_PATH.write_text(json.dumps(keep, indent=2) + "\n")


def model_path(name):
    path = MODELS / name
    if not path.exists():
        MODELS.mkdir(exist_ok=True)
        print(f"Downloading {name} ...")
        urllib.request.urlretrieve(MODEL_URLS[name], path)
    return str(path)


def ensure_default_sticker():
    if not DEFAULT_STICKER.exists():
        DEFAULT_STICKER.parent.mkdir(exist_ok=True)
        s = 512
        img = np.zeros((s, s, 4), np.uint8)
        cv2.circle(img, (s // 2, s // 2), s // 2 - 4, (40, 200, 255, 255), -1, cv2.LINE_AA)  # yellow
        cv2.circle(img, (s // 2, s // 2), s // 2 - 14, (20, 140, 230, 255), 16, cv2.LINE_AA)  # ring
        cv2.imwrite(str(DEFAULT_STICKER), img)
    return str(DEFAULT_STICKER)


def hex_to_bgr(color):
    c = color.lstrip("#")
    if c.startswith("rgb"):  # gradio may return "rgba(r, g, b, a)"
        vals = [float(v) for v in c[c.index("(") + 1:c.index(")")].split(",")[:3]]
        return tuple(int(v) for v in vals[::-1])
    return tuple(int(c[i:i + 2], 16) for i in (4, 2, 0))


# ---------------------------------------------------------------- pass 1: detect
class Detector:
    """Find faces with OpenCV YuNet (good with small faces at any resolution), then run the
    MediaPipe Face Landmarker on a zoomed crop around each face to get its exact outline.
    If the landmarker can't read a face (e.g. profile), the YuNet box is used instead."""

    CROP = 256  # landmarker input size for the zoomed face crop

    def __init__(self, video_mode=False):  # video_mode kept for API compatibility
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        self.landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path("face_landmarker.task")),
            running_mode=vision.RunningMode.IMAGE, num_faces=2, min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5))
        self.yunet = cv2.FaceDetectorYN.create(model_path("face_detection_yunet_2023mar.onnx"), "",
                                               (320, 320), 0.6, 0.3, 50)

    def close(self):
        self.landmarker.close()

    def _yunet(self, img):
        h, w = img.shape[:2]
        self.yunet.setInputSize((w, h))
        _, faces = self.yunet.detect(img)
        return [] if faces is None else faces

    def __call__(self, frame_bgr, ts_ms=0):
        """Return list of faces: {"pts": outline [[x,y],...] in full-res px, "eyes", "conf", "src"}.
        Search order: normal -> brightened (dim rooms) -> rotated +-35 / +-70 degrees (strong head
        tilt, also brightened), stopping at the first pass that finds a face."""
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, DETECT_WIDTH / max(w, h) * 1.5)  # long side <= 960 px: small faces survive
        small = cv2.resize(frame_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) \
            if scale < 1 else frame_bgr
        found = self._search(small, 0, scale)
        retry = not found
        if not found:
            bright = brighten(small)
            found = self._search(bright, 0, scale)
            for rot in (35, -35, 70, -70):
                if found:
                    break
                found = self._search(small, rot, scale) or self._search(bright, rot, scale)
        faces = []
        gate = 0.6 if retry else YUNET_UNCONFIRMED  # hard frames: accept weaker unconfirmed boxes
        for c in found:
            face = self._refine(frame_bgr, c["cx"], c["cy"], c["size"], c["rot"])
            if face is None and c["score"] < gate:
                continue  # weak box the landmarker can't confirm: likely text/pattern, skip
            if face is None:  # landmarker couldn't read it (e.g. profile): use the box + forehead
                face = {"pts": c["corners"], "eyes": c["eyes"], "src": "yunet"}
            face["conf"] = c["score"]
            faces.append(face)
        for f in faces:
            f["pts"] = [[round(float(x), 1), round(float(y), 1)] for x, y in f["pts"]]
            f["eyes"] = [[round(float(x), 1), round(float(y), 1)] for x, y in f["eyes"]]
        return faces

    def _search(self, img, rot, scale):
        """YuNet on img rotated by `rot` degrees (canvas grown so nothing is cut off).
        Returns candidates mapped back to full-res frame coordinates."""
        if rot:
            h, w = img.shape[:2]
            R = cv2.getRotationMatrix2D((w / 2, h / 2), rot, 1.0)
            cos, sin = abs(R[0, 0]), abs(R[0, 1])
            nw, nh = int(h * sin + w * cos), int(h * cos + w * sin)
            R[0, 2] += nw / 2 - w / 2
            R[1, 2] += nh / 2 - h / 2
            img = cv2.warpAffine(img, R, (nw, nh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
            back = cv2.invertAffineTransform(R)
        else:
            back = np.float64([[1, 0, 0], [0, 1, 0]])
        back = back / scale  # rotated-small px -> full-res px

        def tf(pts):
            pts = np.asarray(pts, np.float64).reshape(-1, 2)
            return np.hstack([pts, np.ones((len(pts), 1))]) @ back.T

        out = []
        for r in self._yunet(img):
            x, y, bw, bh = (float(v) for v in r[:4])
            top = y - 0.15 * bh  # include the forehead
            out.append({"cx": tf([[x + bw / 2, y + bh / 2]])[0, 0], "cy": tf([[x + bw / 2, y + bh / 2]])[0, 1],
                        "size": max(bw, bh) / scale, "rot": rot, "score": float(r[14]),
                        "corners": tf([[x, top], [x + bw, top], [x + bw, y + bh], [x, y + bh]]).tolist(),
                        "eyes": tf(r[4:8]).tolist()})
        return out

    def _refine(self, frame, cx, cy, size, rot=0.0):
        """Exact face outline from the landmarker, run on a zoomed square crop around the face,
        rotated by `rot` degrees (the rotation that made the face upright for YuNet)."""
        side = 2.2 * size
        k = self.CROP / side
        A = cv2.getRotationMatrix2D((cx, cy), rot, k)  # frame px -> crop px
        A[0, 2] += self.CROP / 2 - cx
        A[1, 2] += self.CROP / 2 - cy
        crop = cv2.warpAffine(frame, A, (self.CROP, self.CROP), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT)
        Ai = cv2.invertAffineTransform(A)
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        res = self.landmarker.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        best = None
        for lms in res.face_landmarks:
            def back(ids):
                q = np.array([[lms[i].x * self.CROP, lms[i].y * self.CROP, 1.0] for i in ids])
                return q @ Ai.T
            oval = back(FACE_OVAL)
            mx, my = oval[:, 0].mean(), oval[:, 1].mean()
            # must be the same face YuNet found: centre near the box centre, similar size
            d = math.hypot(mx - cx, my - cy)
            if d > 0.6 * size:
                continue
            area = cv2.contourArea(oval.astype(np.float32))
            if not (0.25 < area / (size * size) < 3.0):
                continue
            pts = np.vstack([oval, back(FACE_EXTRA)])
            if best is None or d < best[0]:
                best = (d, {"pts": pts.tolist(), "eyes": back((LEFT_EYE, RIGHT_EYE)).tolist(),
                            "src": "landmarker"})
        return best[1] if best else None


def brighten(rgb):
    lut = (np.linspace(0, 1, 256) ** 0.45 * 255).astype(np.uint8)  # gamma lift
    return cv2.LUT(rgb, lut)


def face_to_ellipse(face):
    """Outline points -> (cx, cy, a, b, theta) oriented along the eye line."""
    p = np.array(face["pts"], float)
    if face.get("eyes"):
        (lx, ly), (rx, ry) = face["eyes"]
        theta = math.atan2(ry - ly, rx - lx)
        if abs(theta) > math.pi / 2:  # keep upright orientation
            theta -= math.copysign(math.pi, theta)
    else:
        theta = 0.0
    c, s = math.cos(theta), math.sin(theta)
    u = p[:, 0] * c + p[:, 1] * s           # rotated coordinates
    v = -p[:, 0] * s + p[:, 1] * c
    vmin, vmax = v.min(), v.max()
    if face.get("src") == "landmarker":
        vmin -= 0.2 * (vmax - vmin)  # outline stops at upper forehead; extend to the hairline
    cu, cv_ = (u.min() + u.max()) / 2, (vmin + vmax) / 2
    a, b = (u.max() - u.min()) / 2, (vmax - vmin) / 2
    cx, cy = cu * c - cv_ * s, cu * s + cv_ * c
    # Outline points lie on a near-ellipse, so a small factor makes the oval contain them all.
    # A box (no outline) needs a bit more so the oval reaches the jaw/forehead corners.
    k = 1.05 if face.get("src") == "landmarker" else 1.15
    return [cx, cy, a * k, b * k, theta]


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return fps, n, w, h


def detect_video(path, progress=None):
    fps, n_est, w, h = video_info(path)
    det = Detector(video_mode=True)
    cap = cv2.VideoCapture(str(path))
    frames = []
    i = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(det(frame, int(i * 1000 / fps)))
        i += 1
        if progress and i % 10 == 0:
            progress(min(i / max(n_est, 1), 1.0), f"Detecting faces {i}/{n_est}")
    cap.release()
    det.close()
    return {"version": TRACK_VERSION, "fps": fps, "width": w, "height": h, "frames": frames}


def file_signature(path):
    st = os.stat(path)
    return {"size": st.st_size, "mtime": int(st.st_mtime)}


def load_or_detect(path, track_path, progress=None):
    sig = file_signature(path)
    try:
        data = json.loads(Path(track_path).read_text())
        if data.get("version") == TRACK_VERSION and data.get("source") == sig:
            return data, True
    except (OSError, ValueError):
        pass
    data = detect_video(path, progress)
    data["source"] = sig
    Path(track_path).write_text(json.dumps(data, separators=(",", ":")))
    return data, False


# ---------------------------------------------------------------- pass 2: clean
def dedupe(ells):
    """Merge overlapping detections of the same face (e.g. landmarker + detector): keep the bigger."""
    out = []
    for e in sorted(ells, key=lambda e: -e[2] * e[3]):
        if all(math.hypot(e[0] - o[0], e[1] - o[1]) > 0.8 * max(o[2], o[3]) for o in out):
            out.append(e)
    return out


def build_tracks(frames):
    """Associate per-frame faces into tracks of ellipses (greedy, closest pairs first)."""
    tracks = []  # each: dict(frame_idx -> ellipse)
    last = {}    # track_id -> (ellipse, frame_idx)
    for i, faces in enumerate(frames):
        ells = dedupe([face_to_ellipse(f) for f in faces])
        pairs = sorted((math.hypot(e[0] - le[0], e[1] - le[1]) / max(le[2], le[3], 1), k, tid)
                       for k, e in enumerate(ells) for tid, (le, li) in last.items() if i - li <= 600)
        assigned, used = {}, set()
        for d, k, tid in pairs:
            if d < 3.0 and k not in assigned and tid not in used:
                assigned[k] = tid
                used.add(tid)
        for k, e in enumerate(ells):
            tid = assigned.get(k)
            if tid is None:
                tid = len(tracks)
                tracks.append({})
            tracks[tid][i] = e
            last[tid] = (e, i)
    return tracks


def clean_track(track, n):
    """Return (params[n,10], uncertainty[n]): columns 0-4 = smoothed ellipse, 5-9 = the raw
    (detected / interpolated) ellipse. Both are drawn, so smoothing can only ADD coverage and the
    actual face is always inside the mask, even during fast motion.
    uncertainty = 0 for detected frames, else the gap length (or distance to nearest detection)."""
    P = np.full((n, 5), np.nan)
    for i, e in track.items():
        P[i] = e
    valid = ~np.isnan(P[:, 0])
    # Outliers: a detection far from where its two neighbours say the face should be (a one-frame
    # glitch). Fast real motion moves the neighbours too, so it is tolerated.
    idx = np.flatnonzero(valid)
    drop = []
    for k in range(1, len(idx) - 1):
        a, i, b = idx[k - 1], idx[k], idx[k + 1]
        t = (i - a) / (b - a)
        exp = P[a] + t * (P[b] - P[a])
        size = max(exp[2], exp[3], 1)
        jump = math.hypot(P[i, 0] - exp[0], P[i, 1] - exp[1])
        allowed = 0.8 * size + 0.5 * math.hypot(P[b, 0] - P[a, 0], P[b, 1] - P[a, 1])
        ratio = max(P[i, 2] / max(exp[2], 1), exp[2] / max(P[i, 2], 1))
        # head roll: a bad mesh fit can come back rotated while position/size look fine
        wrap = lambda x: (x + math.pi) % (2 * math.pi) - math.pi
        roll_exp = P[a, 4] + t * wrap(P[b, 4] - P[a, 4])
        neighbours_agree = abs(wrap(P[b, 4] - P[a, 4])) < 0.35
        bad_roll = neighbours_agree and abs(wrap(P[i, 4] - roll_exp)) > 0.45
        if jump > allowed or ratio > 1.8 or bad_roll:
            drop.append(i)
    P[drop] = np.nan
    valid = ~np.isnan(P[:, 0])
    idx = np.flatnonzero(valid)
    unc = np.zeros(n)
    if len(idx) == 0:
        return None, None
    P[idx, 4] = np.unwrap(P[idx, 4])
    for c in range(5):  # linear interpolation inside, hold at the ends
        P[:, c] = np.interp(np.arange(n), idx, P[idx, c])
    # Uncertainty: gap length for interior gaps, distance to nearest detection at the ends.
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a > 1:
            unc[a + 1:b] = b - a - 1
    unc[:idx[0]] = np.arange(idx[0], 0, -1)
    unc[idx[-1] + 1:] = np.arange(1, n - idx[-1])
    # Zero-lag smoothing (forward-backward EMA). Size never shrinks below the raw value.
    S = filtfilt_ema(P, 0.6)
    S[:, 2:4] = np.maximum(S[:, 2:4], P[:, 2:4])
    return np.hstack([S, P]), unc


def filtfilt_ema(x, alpha):
    def ema(v):
        out = v.copy()
        for i in range(1, len(v)):
            out[i] = alpha * v[i] + (1 - alpha) * out[i - 1]
        return out
    return ema(ema(x)[::-1])[::-1]


def clean(data, max_gap_s=0.25):
    """Returns a list of (params[n,10], uncertainty[n], active[n]) per face track.
    A face is covered where it was detected and for max_gap_s before its first / after its last
    detection. A gap between two detections is filled (interpolated) when the face is at about the
    same place on both sides - the person is still there, just hard to detect (dark, turned,
    tilted) - however long it is. A gap across a big jump (scene cut, person moved away) is only
    bridged for max_gap_s on each side."""
    n = len(data["frames"])
    hold = max(1, int(round(data.get("fps", 30) * max_gap_s)))
    out = []
    for t in build_tracks(data["frames"]):
        S, unc = clean_track(t, n)
        if S is None:
            continue
        det = np.zeros(n, bool)
        det[list(t)] = True
        idx = np.flatnonzero(det)
        active = np.zeros(n, bool)
        active[max(0, idx[0] - hold):min(n, idx[-1] + hold + 1)] = True
        for a, b in zip(idx[:-1], idx[1:]):
            if b - a - 1 <= 2 * hold:
                continue
            ea, eb = t[a], t[b]
            same_place = math.hypot(ea[0] - eb[0], ea[1] - eb[1]) <= 1.5 * max(ea[2], ea[3], eb[2], eb[3])
            if not same_place:  # face jumped: cover only `hold` frames on each side
                active[a + hold + 1:b - hold] = False
        out.append((S, unc, active))
    return out


# ---------------------------------------------------------------- pass 3: mask
def margin_for(base, unc):
    """Safety margin (fraction). Uncertain frames get more, growing with gap length."""
    if unc <= 0:
        return base
    return base + min(0.15, 0.03 + 0.01 * unc)


def frame_ellipses(tracks, i, base_margin, n, pad=0):
    """Ellipses (cx, cy, a, b, theta_deg) covering frame i: the face as detected in frame i
    (interpolated across short misses), optionally unioned with frames i-pad..i+pad."""
    ells = []
    for S, unc, active in tracks:
        for j in range(max(0, i - pad), min(n, i + pad + 1)):
            if not active[j]:
                continue
            m = 1 + margin_for(base_margin, unc[j])
            cx, cy, a, b, th = S[j, 5:]  # the face exactly as detected in that frame
            ells.append((cx, cy, a * m, b * m, math.degrees(th)))
    return ells


def build_mask(shape, ells, feather, full=False):
    """Feathered mask in [0,1], computed only inside the faces' bounding box (fast).
    Feathering grows outward so every ellipse stays fully covered (core = 1).
    Returns (mask_roi, (x0, y0, x1, y1)), or the full-frame mask if full=True."""
    h, w = shape[:2]
    empty = (np.zeros((h, w), np.float32) if full else None), None
    if not ells:
        return empty
    pad = 3 * feather + 2
    x0 = int(max(0, min(e[0] - max(e[2], e[3]) for e in ells) - pad))
    y0 = int(max(0, min(e[1] - max(e[2], e[3]) for e in ells) - pad))
    x1 = int(min(w, max(e[0] + max(e[2], e[3]) for e in ells) + pad + 1))
    y1 = int(min(h, max(e[1] + max(e[2], e[3]) for e in ells) + pad + 1))
    if x1 <= x0 or y1 <= y0:
        return empty
    hard = np.zeros((y1 - y0, x1 - x0), np.uint8)
    core = np.zeros_like(hard)
    for cx, cy, a, b, th in ells:
        c = (cx - x0, cy - y0)
        cv2.ellipse(hard, (c, (2 * (a + feather), 2 * (b + feather)), th), 255, -1)
        cv2.ellipse(core, (c, (2 * a, 2 * b), th), 255, -1)
    roi = cv2.GaussianBlur(hard, (0, 0), max(feather / 2, 0.5))
    roi = np.maximum(roi, core).astype(np.float32) / 255
    if full:
        mask = np.zeros((h, w), np.float32)
        mask[y0:y1, x0:x1] = roi
        return mask, (x0, y0, x1, y1)
    return roi, (x0, y0, x1, y1)


# ---------------------------------------------------------------- pass 4: render
def content_box(src, n=None, frames=None, samples=20):
    """Picture area inside static black letterbox bars (e.g. vertical videos with captions on a
    black band). A row/column counts as bar only if >= half its pixels are near-black in >= 95% of
    frames sampled across the video, and only bands touching the frame edge are trimmed."""
    if frames is None:
        n = n or video_info(src)[1]
        frames = [grab_frame(src, int(i)) for i in np.linspace(0, max(0, n - 1), samples)]
        frames = [f for f in frames if f is not None]
    if not frames:
        return None
    gray = [cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in frames]
    need = 0.95 if len(gray) >= 10 else 1.0

    def band(axis):
        dark = np.mean([np.median(g, axis=axis) < 12 for g in gray], axis=0) >= need
        idx = np.flatnonzero(~dark)
        return (idx[0], idx[-1] + 1) if len(idx) else (0, len(dark))

    y0, y1 = band(1)
    x0, x1 = band(0)
    h, w = gray[0].shape
    if (y1 - y0) * (x1 - x0) < 0.3 * w * h or (y0, y1, x0, x1) == (0, h, 0, w):
        return None  # nothing to trim, or suspicious (very dark video): don't clip anything
    return (int(x0), int(y0), int(x1), int(y1))



class Renderer:
    def __init__(self, settings, content=None):
        self.s = settings
        self.content = content  # (x0, y0, x1, y1) picture area inside letterbox bars, or None
        self.effect = settings["effect"]
        if self.effect not in EFFECTS:
            raise ValueError(f"Unknown effect {self.effect}; choose from {EFFECTS}")
        self.color = hex_to_bgr(settings.get("color") or "#000000")
        self.sticker = None
        if self.effect == "sticker":
            path = settings.get("sticker") or ensure_default_sticker()
            if not Path(path).exists():
                path = ensure_default_sticker()
            st = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
            if st is None:
                raise RuntimeError(f"Cannot read sticker {path}")
            if st.ndim == 2:
                st = cv2.cvtColor(st, cv2.COLOR_GRAY2BGRA)
            if st.shape[2] == 3:
                st = np.dstack([st, np.full(st.shape[:2], 255, np.uint8)])
            self.sticker = st

    def apply(self, frame, ells, cur_ells, face=None):
        """ells: union ellipses for the mask; cur_ells: this frame's ellipses (sticker placement)."""
        if not ells:
            return frame
        if not face:  # real face diameter (px), before margins: drives pixel size + edge softness
            face = max(max(e[2], e[3]) for e in ells) * 2
        feather = int(max(1, face * float(self.s.get("feather", 6)) / 100))
        mask, box = build_mask(frame.shape, ells, feather)
        if box is None:
            return frame
        x0, y0, x1, y1 = box
        if self.content:  # never draw on static black bars (captions live there)
            cx0, cy0, cx1, cy1 = self.content
            mask = mask.copy()
            mask[:max(0, cy0 - y0)] = 0
            mask[max(0, cy1 - y0):] = 0
            mask[:, :max(0, cx0 - x0)] = 0
            mask[:, max(0, cx1 - x0):] = 0
        roi = frame[y0:y1, x0:x1].astype(np.float32)
        m = mask[:, :, None]
        if self.effect == "pixelate":
            fx = self._pixelate(frame[y0:y1, x0:x1], face)
        elif self.effect == "solid":
            fx = np.empty_like(frame[y0:y1, x0:x1]); fx[:] = self.color
        else:  # blur, and the base layer under a sticker
            fx = self._blur(frame[y0:y1, x0:x1], face)
        out_roi = roi * (1 - m) + fx.astype(np.float32) * m
        out = frame.copy()
        out[y0:y1, x0:x1] = np.clip(out_roi, 0, 255).astype(np.uint8)
        if self.effect == "sticker":
            for e in cur_ells:
                self._paste_sticker(out, e)
        return out

    def apply_head(self, frame, items):
        """Head mode. items: list of dicts {mask, box, face, anchor, sticker_ell}; each face gets
        its own effect (pixelate grid anchored to that face) composited through its own mask."""
        import headmask as HM
        out = frame.copy()
        for it in items:
            mask, (x0, y0, x1, y1), face = it["mask"], it["box"], it["face"]
            if self.content:
                cx0, cy0, cx1, cy1 = self.content
                mask = mask.copy()
                mask[:max(0, cy0 - y0)] = 0
                mask[max(0, cy1 - y0):] = 0
                mask[:, :max(0, cx0 - x0)] = 0
                mask[:, max(0, cx1 - x0):] = 0
            src = out[y0:y1, x0:x1]
            if self.effect == "pixelate":
                block = max(4, int(round(face * self.s.get("block_size", 10) / 100)))
                fx = HM.pixelate_anchored(out, (x0, y0, x1, y1), block, it["anchor"])
            elif self.effect == "solid":
                fx = np.empty_like(src); fx[:] = self.color
            else:
                fx = self._blur(src, face)
            m = mask[:, :, None]
            out[y0:y1, x0:x1] = np.clip(src.astype(np.float32) * (1 - m) + fx.astype(np.float32) * m,
                                        0, 255).astype(np.uint8)
        if self.effect == "sticker":
            for it in items:
                self._paste_sticker(out, it["sticker_ell"])
        return out

    def _pixelate(self, img, face):
        block = max(4, int(face * self.s.get("block_size", 10) / 100))
        h, w = img.shape[:2]
        small = cv2.resize(img, (max(1, w // block), max(1, h // block)), interpolation=cv2.INTER_AREA)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_NEAREST)

    def _blur(self, img, face):
        strength = float(self.s.get("blur_strength", 6))
        h, w = img.shape[:2]
        f = 4  # blur at quarter resolution for speed, then upscale
        small = cv2.resize(img, (max(1, w // f), max(1, h // f)), interpolation=cv2.INTER_AREA)
        sigma = max(2.0, face * strength / 40 / f)
        small = cv2.GaussianBlur(small, (0, 0), sigma)
        small = cv2.GaussianBlur(small, (0, 0), sigma)
        return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)

    def _paste_sticker(self, out, e):
        cx, cy, a, b, th = e
        sw, sh = max(2, int(2 * a)), max(2, int(2 * b))
        st = cv2.resize(self.sticker, (sw, sh), interpolation=cv2.INTER_AREA)
        diag = int(math.hypot(sw, sh)) + 2
        canvas = np.zeros((diag, diag, 4), np.uint8)
        ox, oy = (diag - sw) // 2, (diag - sh) // 2
        canvas[oy:oy + sh, ox:ox + sw] = st
        M = cv2.getRotationMatrix2D((diag / 2, diag / 2), -th, 1.0)
        canvas = cv2.warpAffine(canvas, M, (diag, diag), flags=cv2.INTER_LINEAR)
        x0, y0 = int(round(cx - diag / 2)), int(round(cy - diag / 2))
        H, W = out.shape[:2]
        cx0, cy0 = max(0, x0), max(0, y0)
        cx1, cy1 = min(W, x0 + diag), min(H, y0 + diag)
        if cx1 <= cx0 or cy1 <= cy0:
            return
        c = canvas[cy0 - y0:cy1 - y0, cx0 - x0:cx1 - x0].astype(np.float32)
        al = c[:, :, 3:4] / 255
        dst = out[cy0:cy1, cx0:cx1].astype(np.float32)
        out[cy0:cy1, cx0:cx1] = (dst * (1 - al) + c[:, :, :3] * al).astype(np.uint8)


def cur_frame_ellipses(tracks, i, base_margin):
    out = []
    for S, unc, active in tracks:
        if not active[i]:
            continue
        cx, cy, a, b, th = S[i, :5]
        m = 1 + margin_for(base_margin, unc[i])
        out.append((cx, cy, a * m, b * m, math.degrees(th)))
    return out


def mux_audio(video_only, source, out):
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ff, "-y", "-loglevel", "error", "-i", str(video_only), "-i", str(source),
           "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
           "-shortest", str(out)]
    subprocess.run(cmd, check=True)


def process_video(src, out, settings, progress=None, log=print, track_path=None, mask_cb=None):
    """Run all 4 passes. Returns stats dict. Raises NoFaceError if no face is ever found.
    The detection track is cached in track_path (default: next to the output)."""
    t0 = time.time()
    src, out = Path(src), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    track_path = Path(track_path) if track_path else out.with_suffix(".track.json")
    p = progress or (lambda f, m: None)

    data, cached = load_or_detect(src, track_path, lambda f, m: p(0.6 * f, m))
    if cached:
        log(f"Reusing detections from {track_path.name}")
    frames = data["frames"]
    n = len(frames)
    detected = sum(1 for f in frames if f)
    if detected == 0:
        raise NoFaceError(f"WARNING: no face detected anywhere in {src.name}. "
                          "Nothing was exported - check the video (lighting, face size).")
    p(0.6, "Cleaning track")
    tracks = clean(data)
    base = settings.get("margin", 25) / 100
    uncertain = int(sum(1 for i in range(n) if any(u[i] > 0 and a[i] for _, u, a in tracks)))

    renderer = Renderer(settings, content_box(src, n))
    fps, w, h = data["fps"], data["width"], data["height"]
    tmp = out.with_name(out.stem + ".tmp_video.mp4")
    writer = imageio_ffmpeg.write_frames(str(tmp), (w, h), fps=fps, codec="libx264",
                                         pix_fmt_in="bgr24", pix_fmt_out="yuv420p", quality=None,
                                         macro_block_size=1, ffmpeg_log_level="error",
                                         output_params=["-crf", str(int(settings.get("crf", 18))),
                                                        "-preset", "veryfast"])
    writer.send(None)
    fallback = 0
    if settings.get("mask") == "head":
        fallback = render_head(src, n, tracks, settings, renderer, writer, p, mask_cb)
    else:
        cap = cv2.VideoCapture(str(src))
        i = 0
        while i < n:
            ok, frame = cap.read()
            if not ok:
                break
            ells = frame_ellipses(tracks, i, base, n, int(settings.get("pad_frames", 0)))
            cur = cur_frame_ellipses(tracks, i, base)
            raw = [2 * max(S[i, 2], S[i, 3]) for S, _, active in tracks if active[i]]
            face = max(raw) if raw else None
            if mask_cb:
                fe = face or (max(max(e[2], e[3]) for e in ells) * 2 if ells else 0)
                mask_cb(i, frame, build_mask(frame.shape, ells, int(max(1, fe * float(
                    settings.get("feather", 6)) / 100)), full=True)[0])
            frame = renderer.apply(frame, ells, cur, face)
            writer.send(np.ascontiguousarray(frame))
            i += 1
            if i % 10 == 0:
                p(0.6 + 0.38 * i / n, f"Rendering {i}/{n}")
        cap.release()
    writer.close()
    p(0.98, "Muxing audio")
    mux_audio(tmp, src, out)
    tmp.unlink(missing_ok=True)
    elapsed = time.time() - t0
    stats = {"frames": n, "detected": detected, "uncertain": uncertain, "faces": len(tracks),
             "fps": n / elapsed if elapsed else 0, "seconds": elapsed, "cached": cached,
             "out": str(out), "track": str(track_path), "data": data, "fallback": fallback}
    stats["status"] = (f"{n:,} frames, {uncertain:,} uncertain frames covered with wider margin, "
                       f"{stats['fps']:.0f} fps")
    if settings.get("mask") == "head":
        stats["status"] += f", head shape fell back to oval on {fallback:,} face-frames"
    p(1.0, "Done")
    return stats


def _head_params(S, unc, i, base, settings):
    """Per-face head-mask parameters at frame i (raw ellipse = exact face this frame)."""
    raw = S[i, 5:]
    r = max(raw[2], raw[3])
    m = margin_for(base, unc[i])
    dilate = float(settings.get("edge_margin_px", 6)) + m * r
    return raw, dilate


def render_head(src, n, tracks, settings, renderer, writer, p, mask_cb=None):
    """Head-shape render pass. Segments each face on a face-centred crop (crop placement from the
    smoothed track, so crops are stable), averages crops over +-2 frames (motion compensated by
    construction), and composites. Returns how many face-frames fell back to the oval."""
    import headmask as HM
    seg = HM.HeadSegmenter(model_path(HM.MODEL))
    base = settings.get("margin", 25) / 100
    W2 = 2
    # stable per-track face size for block size / blur (no block jitter frame to frame)
    sizes = [filtfilt_ema(2 * np.maximum(S[:, 7], S[:, 8]), 0.08) for S, _, _ in tracks]
    probs = {}            # (track, frame) -> 256x256 float16 head probability
    frames = {}           # frame index -> BGR frame (lookahead buffer)
    fallback = 0
    cap = cv2.VideoCapture(str(src))

    def segment(j, frame):
        for t, (S, _, active) in enumerate(tracks):
            if active[j]:
                M = HM.HeadSegmenter.crop_transform(S[j, :5])
                probs[(t, j)] = seg.head_prob(frame, M).astype(np.float16)

    def render(i):
        nonlocal fallback
        frame = frames.pop(i)
        items = []
        full = np.zeros(frame.shape[:2], np.float32) if mask_cb else None
        for t, (S, unc, active) in enumerate(tracks):
            if not active[i]:
                continue
            win = [probs[(t, j)].astype(np.float32) for j in range(i - W2, i + W2 + 1) if (t, j) in probs]
            avg = np.mean(win, axis=0)
            prob = np.maximum(avg, probs[(t, i)].astype(np.float32))  # when unsure, cover more
            raw, dilate = _head_params(S, unc, i, base, settings)
            face = float(sizes[t][i])
            feather = max(1.0, face * float(settings.get("feather", 6)) / 100)
            M = HM.HeadSegmenter.crop_transform(S[i, :5])
            mask, box, fb = HM.head_mask(prob, M, raw, frame.shape, dilate, feather)
            if fb or mask is None:  # unreliable segmentation: oval for this face on this frame
                fallback += 1
                e = (raw[0], raw[1], raw[2] * (1 + margin_for(base, unc[i])),
                     raw[3] * (1 + margin_for(base, unc[i])), math.degrees(raw[4]))
                mask, box = build_mask(frame.shape, [e], int(feather))
                if box is None:
                    continue
            m_ = 1 + margin_for(base, unc[i])
            items.append({"mask": mask, "box": box, "face": face, "anchor": (S[i, 0], S[i, 1]),
                          "sticker_ell": (S[i, 0], S[i, 1], S[i, 2] * m_, S[i, 3] * m_, math.degrees(S[i, 4]))})
            if full is not None:
                x0, y0, x1, y1 = box
                full[y0:y1, x0:x1] = np.maximum(full[y0:y1, x0:x1], mask)
        if mask_cb:
            mask_cb(i, frame, full)
        out = renderer.apply_head(frame, items) if items else frame
        writer.send(np.ascontiguousarray(out))
        for key in [k for k in probs if k[1] < i - W2]:
            del probs[key]

    j = 0
    while j < n:
        ok, frame = cap.read()
        if not ok:
            break
        frames[j] = frame
        segment(j, frame)
        if j - W2 >= 0:
            render(j - W2)
        j += 1
        if j % 5 == 0:
            p(0.6 + 0.38 * j / n, f"Rendering head shapes {j}/{n}")
    for i in sorted(frames):
        render(i)
    cap.release()
    seg.close()
    return fallback


# ---------------------------------------------------------------- preview
def grab_frame(src, idx):
    cap = cv2.VideoCapture(str(src))
    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


_PREVIEW_DET = None
_PREVIEW_CACHE = {}  # (path, size, mtime) -> [(frame_idx, frame, faces)]


def preview_samples(src):
    """Start / middle / end frames and their detections (IMAGE mode), cached per video."""
    global _PREVIEW_DET
    key = (str(src),) + tuple(file_signature(src).values())
    if key not in _PREVIEW_CACHE:
        if _PREVIEW_DET is None:
            _PREVIEW_DET = Detector(video_mode=False)  # kept loaded: repeat previews are fast
        _, n, _, _ = video_info(src)
        samples = []
        for idx in sorted({0, max(0, n // 2), max(0, n - 2)}):
            frame = grab_frame(src, idx)
            if frame is not None:
                samples.append((idx, frame, _PREVIEW_DET(frame)))
        _PREVIEW_CACHE.clear()
        _PREVIEW_CACHE[key] = samples
    return _PREVIEW_CACHE[key]


def preview(src, settings):
    """Render the effect on start / middle / end frames. Returns BGR images."""
    samples = preview_samples(src)
    renderer = Renderer(settings, content_box(src, None, [f for _, f, _ in samples]))
    base = settings.get("margin", 25) / 100
    if settings.get("mask") == "head":
        return _preview_head(src, samples, settings, renderer, base)
    images = []
    for idx, frame, faces in samples:
        ells = []
        for f in faces:
            cx, cy, a, b, th = face_to_ellipse(f)
            ells.append((cx, cy, a * (1 + base), b * (1 + base), math.degrees(th)))
        raw = [2 * max(face_to_ellipse(f)[2:4]) for f in faces]
        images.append(renderer.apply(frame, ells, ells, max(raw) if raw else None))
    return images


_PREVIEW_SEG = None
_PREVIEW_PROBS = {}  # (video key, frame idx, face idx) -> head probability (settings-independent)


def _preview_head(src, samples, settings, renderer, base):
    import headmask as HM
    global _PREVIEW_SEG
    key = (str(src),) + tuple(file_signature(src).values())
    images = []
    for idx, frame, faces in samples:
        items = []
        for k, f in enumerate(faces):
            e = face_to_ellipse(f)
            M = HM.HeadSegmenter.crop_transform(e)
            pk = (key, idx, k)
            if pk not in _PREVIEW_PROBS:
                if _PREVIEW_SEG is None:
                    _PREVIEW_SEG = HM.HeadSegmenter(model_path(HM.MODEL))
                if len(_PREVIEW_PROBS) > 60:
                    _PREVIEW_PROBS.clear()
                _PREVIEW_PROBS[pk] = _PREVIEW_SEG.head_prob(frame, M)
            r = max(e[2], e[3])
            face = 2 * r
            feather = max(1.0, face * float(settings.get("feather", 6)) / 100)
            dilate = float(settings.get("edge_margin_px", 6)) + base * r
            mask, box, fb = HM.head_mask(_PREVIEW_PROBS[pk], M, e, frame.shape, dilate, feather)
            if fb or mask is None:
                mask, box = build_mask(frame.shape, [(e[0], e[1], e[2] * (1 + base), e[3] * (1 + base),
                                                      math.degrees(e[4]))], int(feather))
                if box is None:
                    continue
            items.append({"mask": mask, "box": box, "face": face, "anchor": (e[0], e[1]),
                          "sticker_ell": (e[0], e[1], e[2] * (1 + base), e[3] * (1 + base), math.degrees(e[4]))})
        images.append(renderer.apply_head(frame, items) if items else frame.copy())
    return images


# ---------------------------------------------------------------- CLI
def main(argv=None):
    cfg = load_config()
    ap = argparse.ArgumentParser(description="Anonymize faces in videos (CPU only).")
    ap.add_argument("input", nargs="?", help="input video")
    ap.add_argument("--out", help="output video (default: <input>_anon.mp4)")
    ap.add_argument("--batch", help="process every video in this folder into <folder>/done/")
    ap.add_argument("--effect", choices=EFFECTS, default=cfg["effect"])
    ap.add_argument("--margin", type=float, default=cfg["margin"], help="safety margin in %%")
    ap.add_argument("--block-size", type=float, default=cfg["block_size"],
                    help="pixelate block size, %% of face width")
    ap.add_argument("--blur-strength", type=float, default=cfg["blur_strength"], help="1-10")
    ap.add_argument("--color", default=cfg["color"], help="solid fill color, e.g. #000000")
    ap.add_argument("--sticker", default=cfg["sticker"], help="PNG with transparency")
    ap.add_argument("--feather", type=float, default=cfg["feather"],
                    help="border blur: soft edge width, %% of face size (0 = hard edge)")
    ap.add_argument("--pad-frames", type=int, default=cfg["pad_frames"],
                    help="motion padding: also cover the face position +-N frames")
    ap.add_argument("--crf", type=int, default=cfg["crf"], help="output quality, 14-28 (lower=better)")
    ap.add_argument("--mask", choices=MASKS, default=cfg["mask"],
                    help="oval = face oval; head = exact hair + face cutout (slower)")
    ap.add_argument("--edge-margin-px", type=float, default=cfg["edge_margin_px"],
                    help="head mode: grow the cutout by this many pixels")
    a = ap.parse_args(argv)
    settings = {"effect": a.effect, "margin": a.margin, "block_size": a.block_size,
                "blur_strength": a.blur_strength, "color": a.color, "sticker": a.sticker,
                "feather": a.feather, "pad_frames": a.pad_frames, "crf": a.crf,
                "mask": a.mask, "edge_margin_px": a.edge_margin_px}

    if a.batch:
        folder = Path(a.batch)
        jobs = [(v, folder / "done" / (v.stem + ".mp4"))
                for v in sorted(folder.iterdir()) if v.suffix.lower() in VIDEO_EXTS]
        if not jobs:
            sys.exit(f"No videos found in {folder}")
    elif a.input:
        src = Path(a.input)
        jobs = [(src, Path(a.out) if a.out else src.with_name(src.stem + "_anon.mp4"))]
    else:
        ap.error("give an input video or --batch <folder>")

    failed = 0
    for src, out in jobs:
        print(f"\n{src} -> {out}")
        def prog(f, msg):
            print(f"\r  [{f * 100:5.1f}%] {msg:<40}", end="", flush=True)
        try:
            stats = process_video(src, out, settings, prog, log=lambda m: print("\n  " + m))
            print(f"\n  {stats['status']}")
        except NoFaceError as e:
            print(f"\n  {e}")
            failed += 1
    sys.exit(2 if failed else 0)


if __name__ == "__main__":
    main()
