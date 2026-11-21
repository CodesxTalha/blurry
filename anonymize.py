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
DETECT_WIDTH = 640
TRACK_VERSION = 1

MODEL_URLS = {
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                            "face_landmarker/float16/1/face_landmarker.task",
    "blaze_face_short_range.tflite": "https://storage.googleapis.com/mediapipe-models/face_detector/"
                                     "blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
}
# MediaPipe face-mesh outline ("face oval") landmark indices.
FACE_OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400,
             377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
LEFT_EYE, RIGHT_EYE = 33, 263

DEFAULTS = {"effect": "pixelate", "margin": 25, "block_size": 10, "blur_strength": 6,
            "color": "#000000", "sticker": str(DEFAULT_STICKER),
            "feather": 6,      # border blur: soft edge width, % of face size (0 = hard edge)
            "pad_frames": 2,   # motion padding: union each mask with +-N neighbouring frames
            "crf": 18}         # output quality (x264 CRF: lower = better/larger)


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
    """Landmarker (VIDEO or IMAGE mode) + Face Detector fallback (IMAGE mode)."""

    def __init__(self, video_mode=True):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        mode = vision.RunningMode.VIDEO if video_mode else vision.RunningMode.IMAGE
        self.video_mode = video_mode
        self.landmarker = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path("face_landmarker.task")),
            running_mode=mode, num_faces=4, min_face_detection_confidence=0.4,
            min_face_presence_confidence=0.4, min_tracking_confidence=0.4))
        self.detector = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=model_path("blaze_face_short_range.tflite")),
            running_mode=vision.RunningMode.IMAGE, min_detection_confidence=0.35))

    def close(self):
        self.landmarker.close()
        self.detector.close()

    def __call__(self, frame_bgr, ts_ms=0):
        """Return list of faces: {"pts": [[x,y],...] outline in full-res px, "eyes", "conf", "src"}."""
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, DETECT_WIDTH / w)
        small = cv2.resize(frame_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) \
            if scale < 1 else frame_bgr
        sh, sw = small.shape[:2]
        rgb = cv2.cvtColor(small, cv2.COLOR_BGR2RGB)
        img = self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb)
        res = (self.landmarker.detect_for_video(img, ts_ms) if self.video_mode
               else self.landmarker.detect(img))
        faces = []
        for lms in res.face_landmarks:
            pts = [[lms[i].x * sw / scale, lms[i].y * sh / scale] for i in FACE_OVAL]
            eyes = [[lms[i].x * sw / scale, lms[i].y * sh / scale] for i in (LEFT_EYE, RIGHT_EYE)]
            faces.append({"pts": pts, "eyes": eyes, "conf": 1.0, "src": "landmarker"})
        # Fallback: Face Detector for any face the landmarker missed. If still nothing,
        # retry on a brightened copy (dim rooms). Extra detections only ever add coverage.
        for attempt in (rgb, None):
            if attempt is None:
                if faces:
                    break
                attempt = brighten(rgb)
            det = self.detector.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                                     data=np.ascontiguousarray(attempt)))
            for d in det.detections:
                b = d.bounding_box
                x0, y0 = b.origin_x / scale, b.origin_y / scale
                x1, y1 = x0 + b.width / scale, y0 + b.height / scale
                if any(_inside(f["pts"], (x0 + x1) / 2, (y0 + y1) / 2) for f in faces):
                    continue
                # BlazeFace box is roughly brows-to-chin; extend up for forehead.
                y0 -= 0.25 * (y1 - y0)
                pts = [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]
                kp = d.keypoints  # 0 = right eye, 1 = left eye (normalized)
                eyes = [[kp[1].x * sw / scale, kp[1].y * sh / scale],
                        [kp[0].x * sw / scale, kp[0].y * sh / scale]] if len(kp) >= 2 else None
                faces.append({"pts": pts, "eyes": eyes, "conf": float(d.categories[0].score),
                              "src": "detector"})
            if faces:
                break
        for f in faces:
            f["pts"] = [[round(x, 1), round(y, 1)] for x, y in f["pts"]]
            if f["eyes"]:
                f["eyes"] = [[round(x, 1), round(y, 1)] for x, y in f["eyes"]]
        return faces


def brighten(rgb):
    lut = (np.linspace(0, 1, 256) ** 0.45 * 255).astype(np.uint8)  # gamma lift
    return cv2.LUT(rgb, lut)


def _inside(pts, x, y):
    p = np.array(pts)
    return p[:, 0].min() <= x <= p[:, 0].max() and p[:, 1].min() <= y <= p[:, 1].max()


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
    return [cx, cy, a * 1.05, b * 1.05, theta]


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
                       for k, e in enumerate(ells) for tid, (le, li) in last.items() if i - li <= 60)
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
    """Return (params[n,5], uncertainty[n]) where uncertainty = 0 for detected frames,
    else the length of the gap the frame sits in (or distance to nearest detection)."""
    P = np.full((n, 5), np.nan)
    for i, e in track.items():
        P[i] = e
    valid = ~np.isnan(P[:, 0])
    # Outliers: a center or size jump far from the median of nearby detections.
    idx = np.flatnonzero(valid)
    drop = []
    for k, i in enumerate(idx):
        nb = idx[max(0, k - 3):k + 4]
        nb = nb[nb != i]
        if len(nb) < 2:
            continue
        med = np.median(P[nb], axis=0)
        size = max(med[2], med[3], 1)
        jump = math.hypot(P[i, 0] - med[0], P[i, 1] - med[1]) / size
        ratio = max(P[i, 2] / max(med[2], 1), med[2] / max(P[i, 2], 1))
        if jump > 0.8 or ratio > 1.6:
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
    S = filtfilt_ema(P, 0.5)
    S[:, 2:4] = np.maximum(S[:, 2:4], P[:, 2:4])
    return S, unc


def filtfilt_ema(x, alpha):
    def ema(v):
        out = v.copy()
        for i in range(1, len(v)):
            out[i] = alpha * v[i] + (1 - alpha) * out[i - 1]
        return out
    return ema(ema(x)[::-1])[::-1]


def clean(data):
    """Returns a list of (params[n,5], uncertainty[n], active[n]) per face track.
    Long tracks are held to the video start/end. Very short tracks (< 5 detections, often false
    positives) are only held for 1 s around their detections, so a stray blob doesn't stay all video."""
    n = len(data["frames"])
    hold = int(round(data.get("fps", 30)))
    out = []
    for t in build_tracks(data["frames"]):
        S, unc = clean_track(t, n)
        if S is None:
            continue
        active = np.ones(n, bool)
        if len(t) < 5:
            active[:] = False
            active[max(0, min(t) - hold):min(n, max(t) + hold + 1)] = True
        out.append((S, unc, active))
    return out


# ---------------------------------------------------------------- pass 3: mask
def margin_for(base, unc):
    """Safety margin (fraction). Uncertain frames get more, growing with gap length."""
    if unc <= 0:
        return base
    return base + min(0.75, 0.15 + 0.03 * unc)


def frame_ellipses(tracks, i, base_margin, n, pad=2):
    """Ellipses (cx, cy, a, b, theta_deg) covering frame i: union over frames i-pad..i+pad."""
    ells = []
    for S, unc, active in tracks:
        for j in range(max(0, i - pad), min(n, i + pad + 1)):
            if not active[j]:
                continue
            cx, cy, a, b, th = S[j]
            m = 1 + margin_for(base_margin, unc[j])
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
class Renderer:
    def __init__(self, settings):
        self.s = settings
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

    def apply(self, frame, ells, cur_ells):
        """ells: union ellipses for the mask; cur_ells: this frame's ellipses (sticker placement)."""
        if not ells:
            return frame
        face = max(max(e[2], e[3]) for e in ells) * 2  # largest face diameter (px)
        feather = int(max(1, face * float(self.s.get("feather", 6)) / 100))
        mask, box = build_mask(frame.shape, ells, feather)
        if box is None:
            return frame
        x0, y0, x1, y1 = box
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
        cx, cy, a, b, th = S[i]
        m = 1 + margin_for(base_margin, unc[i])
        out.append((cx, cy, a * m, b * m, math.degrees(th)))
    return out


def mux_audio(video_only, source, out):
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [ff, "-y", "-loglevel", "error", "-i", str(video_only), "-i", str(source),
           "-map", "0:v:0", "-map", "1:a?", "-c:v", "copy", "-c:a", "aac", "-b:a", "192k",
           "-shortest", str(out)]
    subprocess.run(cmd, check=True)


def process_video(src, out, settings, progress=None, log=print, track_path=None):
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

    renderer = Renderer(settings)
    fps, w, h = data["fps"], data["width"], data["height"]
    tmp = out.with_name(out.stem + ".tmp_video.mp4")
    writer = imageio_ffmpeg.write_frames(str(tmp), (w, h), fps=fps, codec="libx264",
                                         pix_fmt_in="bgr24", pix_fmt_out="yuv420p", quality=None,
                                         macro_block_size=1, ffmpeg_log_level="error",
                                         output_params=["-crf", str(int(settings.get("crf", 18))),
                                                        "-preset", "veryfast"])
    writer.send(None)
    cap = cv2.VideoCapture(str(src))
    i = 0
    while i < n:
        ok, frame = cap.read()
        if not ok:
            break
        ells = frame_ellipses(tracks, i, base, n, int(settings.get("pad_frames", 2)))
        frame = renderer.apply(frame, ells, cur_frame_ellipses(tracks, i, base))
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
             "out": str(out), "track": str(track_path), "data": data}
    stats["status"] = (f"{n:,} frames, {uncertain:,} uncertain frames covered with wider margin, "
                       f"{stats['fps']:.0f} fps")
    p(1.0, "Done")
    return stats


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
    renderer = Renderer(settings)
    base = settings.get("margin", 25) / 100
    images = []
    for idx, frame, faces in preview_samples(src):
        ells = []
        for f in faces:
            cx, cy, a, b, th = face_to_ellipse(f)
            ells.append((cx, cy, a * (1 + base), b * (1 + base), math.degrees(th)))
        img = renderer.apply(frame, ells, ells)
        label = f"frame {idx}" + ("" if ells else " - NO FACE FOUND HERE")
        cv2.putText(img, label, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 255), 2)
        images.append(img)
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
    a = ap.parse_args(argv)
    settings = {"effect": a.effect, "margin": a.margin, "block_size": a.block_size,
                "blur_strength": a.blur_strength, "color": a.color, "sticker": a.sticker,
                "feather": a.feather, "pad_frames": a.pad_frames, "crf": a.crf}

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
