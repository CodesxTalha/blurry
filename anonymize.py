"""Blurry: face anonymizer with a CPU fallback and optional CUDA acceleration.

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
import os
os.environ["MPLBACKEND"] = "Agg"

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
import urllib.request
from functools import lru_cache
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
MASKS = ["face", "head", "oval"]  # face = exact face outline (default), head = hair+face cutout, oval = legacy
K_SHAPE = 96  # face contour stored as K radii around the face (so it can be interpolated over gaps)
PHI = np.linspace(0, 2 * np.pi, K_SHAPE, endpoint=False)
DETECT_WIDTH = 640
YUNET_UNCONFIRMED = 0.8  # min YuNet score for a face the landmarker could not confirm
TRACK_VERSION = 6

MODEL_URLS = {
    "hand_landmarker.task": "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
                            "hand_landmarker/float16/1/hand_landmarker.task",
    "selfie_multiclass_256x256.tflite": "https://storage.googleapis.com/mediapipe-models/image_segmenter/"
                                        "selfie_multiclass_256x256/float32/latest/selfie_multiclass_256x256.tflite",
    "face_landmarker.task": "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                            "face_landmarker/float16/1/face_landmarker.task",
    "blaze_face_short_range.tflite": "https://storage.googleapis.com/mediapipe-models/face_detector/"
                                     "blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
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
            "mask": "face",    # "face" (exact face outline), "head" (hair + face cutout), "oval" (legacy)
            "edge_margin_px": 6,  # head mode: grow the cutout by this many pixels
            "hands": False,    # also anonymize hands
            "hand_shape": "full"}  # "full" = whole hand area (steady), "exact" = palm + fingers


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
    if name not in MODEL_URLS:
        known = ", ".join(sorted(MODEL_URLS))
        raise KeyError(f"Unknown model {name!r}. Known model names: {known}")
    path = MODELS / name
    if not path.exists():
        MODELS.mkdir(parents=True, exist_ok=True)
        url = MODEL_URLS[name]
        print(f"Downloading {name} ...")
        fd, temporary_name = tempfile.mkstemp(prefix=f".{name}.", suffix=".part", dir=MODELS)
        os.close(fd)
        temporary_path = Path(temporary_name)
        try:
            urllib.request.urlretrieve(url, temporary_path)
            os.replace(temporary_path, path)
        except Exception as exc:
            temporary_path.unlink(missing_ok=True)
            raise RuntimeError(f"Failed to download model from {url} into {MODELS}: {exc}") from exc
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
        # third opinion when YuNet finds nothing (faces half hidden by hands, profile, head down)
        self.blaze = vision.FaceDetector.create_from_options(vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=model_path("blaze_face_short_range.tflite")),
            running_mode=vision.RunningMode.IMAGE, min_detection_confidence=0.5))

    def close(self):
        self.landmarker.close()
        self.blaze.close()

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
            if not found:
                found = self._blaze(small, scale) or self._blaze(bright, scale)
        faces = []
        gate = 0.6 if retry else YUNET_UNCONFIRMED  # hard frames: accept weaker unconfirmed boxes
        for c in found:
            face = self._refine(frame_bgr, c["cx"], c["cy"], c["size"], c["rot"])
            if face is not None:  # tilted head: refit on a crop rotated so the face is upright
                face = self._upright_refit(frame_bgr, face, c["size"]) or face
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

    def _blaze(self, img, scale):
        """MediaPipe BlazeFace candidates (same format as _search), for occluded / turned faces."""
        h, w = img.shape[:2]
        res = self.blaze.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                              data=np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))))
        out = []
        for d in res.detections:
            b = d.bounding_box
            x, y, bw, bh = b.origin_x / scale, b.origin_y / scale, b.width / scale, b.height / scale
            top = y - 0.25 * bh  # BlazeFace's box is brows-to-chin: include the forehead
            kp = d.keypoints
            eyes = [[kp[1].x * w / scale, kp[1].y * h / scale], [kp[0].x * w / scale, kp[0].y * h / scale]]
            out.append({"cx": x + bw / 2, "cy": y + bh / 2, "size": max(bw, bh) * 1.1, "rot": 0,
                        "score": float(d.categories[0].score),
                        "corners": [[x, top], [x + bw, top], [x + bw, y + bh], [x, y + bh]], "eyes": eyes})
        return out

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

    def _upright_refit(self, frame, face, size):
        """The face mesh is most accurate on an upright face. If the head is rolled more than
        ~12 degrees, run the landmarker again on a crop rotated to make the eyes level."""
        (lx, ly), (rx, ry) = face["eyes"]
        roll = math.degrees(math.atan2(ry - ly, rx - lx))
        if abs(roll) > 90:
            roll -= math.copysign(180, roll)
        if abs(roll) < 12:
            return None
        p = np.array(face["pts"], float)
        cx, cy = p[:, 0].mean(), p[:, 1].mean()
        v = np.array([rx - lx, ry - ly])
        # pick the rotation sign that levels the eye line in the crop
        best = min((roll, -roll), key=lambda r: abs(math.atan2(*(cv2.getRotationMatrix2D((0, 0), r, 1.0)[:, :2] @ v)[::-1])))
        return self._refine(frame, cx, cy, size, best)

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


def _min_enclosing_ellipse(P, tol=1e-2, iters=400):
    """Smallest-area ellipse containing all points P (Khachiyan's algorithm).
    Returns centre c and matrix A with (x-c)^T A (x-c) <= 1 for every point."""
    mu, sc = P.mean(0), max(P.std(), 1e-6)
    Pn = (P - mu) / sc                      # normalise for numerical stability
    N, d = Pn.shape
    Q = np.vstack([Pn.T, np.ones(N)])
    u = np.full(N, 1.0 / N)
    for _ in range(iters):
        X = (Q * u) @ Q.T
        M = np.einsum("ij,ji->i", Q.T @ np.linalg.inv(X), Q)
        j = int(np.argmax(M))
        step = (M[j] - d - 1) / ((d + 1) * (M[j] - 1))
        nu = (1 - step) * u
        nu[j] += step
        done = np.linalg.norm(nu - u) < tol
        u = nu
        if done:
            break
    c = Pn.T @ u
    A = np.linalg.inv((Pn.T * u) @ Pn - np.outer(c, c)) / d
    return c * sc + mu, A / (sc * sc)


def _eye_angle(face):
    if face.get("eyes"):
        (lx, ly), (rx, ry) = face["eyes"]
        theta = math.atan2(ry - ly, rx - lx)
        if abs(theta) > math.pi / 2:  # keep upright orientation
            theta -= math.copysign(math.pi, theta)
        return theta
    return 0.0


def _face_points(face, forehead=0.2):
    """All face points (outline, nose, lips) plus the forehead up to the hairline: the mesh outline
    stops at the upper forehead, so the upper outline points are repeated 20% of the face height
    higher."""
    p = np.array(face["pts"], float)
    theta = _eye_angle(face)
    c, s = math.cos(theta), math.sin(theta)
    u = p[:, 0] * c + p[:, 1] * s
    v = -p[:, 0] * s + p[:, 1] * c
    vmin, vmax = v.min(), v.max()
    hgt = vmax - vmin
    top = v < vmin + 0.45 * hgt
    U = [u, u[top]]
    V = [v, v[top] - forehead * hgt]
    U, V = np.concatenate(U), np.concatenate(V)
    return np.stack([U * c - V * s, U * s + V * c], 1)


def face_shape(face, ell):
    """Exact face contour as K_SHAPE radii (fractions of the face oval) at angles PHI in the
    oval's own frame. The contour is the convex hull of every face point (jaw, chin, cheeks,
    forehead to the hairline, nose and lips). Detector boxes without an outline get the oval."""
    if face.get("src") != "landmarker":
        return np.ones(K_SHAPE)
    cx, cy, a, b, th = ell
    # the always-covered contour reaches only a little above the mesh's forehead line; the skin
    # segmentation (face mode) carries the mask up to the real hairline, so it never spills into hair
    pts = _face_points(face, forehead=0.06)
    c, s = math.cos(th), math.sin(th)
    dx, dy = pts[:, 0] - cx, pts[:, 1] - cy
    q = np.stack([(dx * c + dy * s) / a, (-dx * s + dy * c) / b], 1)
    hull = cv2.convexHull(q.astype(np.float32)).reshape(-1, 2).astype(np.float64)
    e0, e1 = hull, np.roll(hull, -1, 0)
    d = e1 - e0
    rx, ry = np.cos(PHI)[:, None], np.sin(PHI)[:, None]
    det = -rx * d[None, :, 1] + ry * d[None, :, 0]           # ray t*r meets edge e0 + s*d
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (-e0[None, :, 0] * d[None, :, 1] + e0[None, :, 1] * d[None, :, 0]) / det
        sv = (rx * e0[None, :, 1] - ry * e0[None, :, 0]) / det
    ok = (np.abs(det) > 1e-12) & (t > 0) & (sv >= -1e-9) & (sv <= 1 + 1e-9)
    rho = np.where(ok, t, np.inf).min(1)
    rho[~np.isfinite(rho)] = 1.0
    rho = np.clip(rho, 0.05, 1.0)
    return _add_ears(face, ell, rho)


def _add_ears(face, ell, rho):
    """The face mesh has no ears. When the head is turned, the ear on the camera side is visible
    next to the cheek: add it as a smooth rounded bulge on that side of the contour. Frontal faces
    (ears hidden by hair or small) keep the exact face contour."""
    p = np.array(face["pts"], float)
    if len(p) < len(FACE_OVAL) + len(FACE_EXTRA):
        return rho
    cx, cy, a, b, th = ell
    c, s = math.cos(th), math.sin(th)

    def norm(x, y):  # pixel -> oval-normalised coordinates
        dx, dy = x - cx, y - cy
        return (dx * c + dy * s) / a, (-dx * s + dy * c) / b

    iL, iR, iN = FACE_OVAL.index(234), FACE_OVAL.index(454), len(FACE_OVAL) + FACE_EXTRA.index(1)
    L, R, N = (np.array(norm(*p[i])) for i in (iL, iR, iN))
    half = max(1e-6, abs(R[0] - L[0]) / 2)
    yaw = (N[0] - (L[0] + R[0]) / 2) / half * (1 if R[0] > L[0] else -1)   # >0: nose towards R
    out = rho.copy()
    for edge, w in ((L, yaw), (R, -yaw)):     # the ear opposite the nose direction is visible
        vis = min(1.0, max(0.0, (w - 0.15) / 0.35))
        if vis <= 0:
            continue
        direction = edge / max(np.hypot(*edge), 1e-6)
        tip = edge + direction * 0.55 * half * vis          # outer edge of the ear
        phi_e = math.atan2(tip[1], tip[0])
        r_tip = float(np.hypot(*tip))
        dphi = (PHI - phi_e + np.pi) % (2 * np.pi) - np.pi
        bump = r_tip * np.exp(-(dphi / 0.5) ** 2)           # smooth, rounded, about ear-height wide
        out = np.maximum(out, bump)
    return np.clip(out, 0.05, 1.8)


def face_polygon(ell, rho, scale=1.0, up=4):
    """Smooth closed contour (pixel coordinates) from an oval + contour radii.
    The radii are upsampled with a periodic Catmull-Rom spline, never going inside the straight
    line between samples, so the contour always encloses the stored face shape."""
    cx, cy, a, b, th = ell
    r = np.asarray(rho, float)
    n = len(r)
    t = np.linspace(0, 1, up, endpoint=False)
    p0, p1, p2, p3 = np.roll(r, 1), r, np.roll(r, -1), np.roll(r, -2)
    cr = 0.5 * ((2 * p1)[:, None] + (-p0 + p2)[:, None] * t + (2 * p0 - 5 * p1 + 4 * p2 - p3)[:, None] * t ** 2
                + (-p0 + 3 * p1 - 3 * p2 + p3)[:, None] * t ** 3)
    lin = p1[:, None] * (1 - t) + p2[:, None] * t
    rr = (np.maximum(cr, lin) * scale).reshape(-1)
    ph = (PHI[:, None] + t * (2 * np.pi / n)).reshape(-1)
    u, v = a * rr * np.cos(ph), b * rr * np.sin(ph)
    c, s = math.cos(th), math.sin(th)
    return np.stack([cx + u * c - v * s, cy + u * s + v * c], 1)


def build_mask_poly(shape, polys, feather):
    """Mask from face contours: core = filled contours grown by 1 px (so the edge never falls
    inside the face), plus a thin outward anti-aliased edge (or a wider feather).
    Returns (mask_roi float32, (x0, y0, x1, y1)) or (None, None)."""
    h, w = shape[:2]
    if not polys:
        return None, None
    allp = np.vstack(polys)
    pad = int(3 * feather + 4)
    x0 = int(max(0, math.floor(allp[:, 0].min()) - pad))
    y0 = int(max(0, math.floor(allp[:, 1].min()) - pad))
    x1 = int(min(w, math.ceil(allp[:, 0].max()) + pad + 1))
    y1 = int(min(h, math.ceil(allp[:, 1].max()) + pad + 1))
    if x1 <= x0 or y1 <= y0:
        return None, None
    core = np.zeros((y1 - y0, x1 - x0), np.uint8)
    off = np.array([x0, y0], np.float64)
    for p in polys:  # one at a time: fillPoly with several polygons uses even-odd fill (overlaps vanish)
        cv2.fillPoly(core, [np.round((p - off) * 16).astype(np.int32)], 255, cv2.LINE_8, 4)
    core = cv2.dilate(core, np.ones((3, 3), np.uint8))
    if feather >= 2:
        k = 2 * int(round(feather)) + 1
        grown = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        soft = cv2.GaussianBlur(grown, (0, 0), feather / 2)
    else:
        soft = cv2.GaussianBlur(core, (0, 0), 0.7)
    return np.maximum(core, soft).astype(np.float32) / 255, (x0, y0, x1, y1)


def track_polygon(S, unc, j, base):
    """Face contour of a track at frame j (as detected, or interpolated across a short gap)."""
    m = 1 + margin_for(base, unc[j])
    return face_polygon(S[j, 5:10], S[j, 10:], m)


def face_to_ellipse(face):
    """Face points -> (cx, cy, a, b, theta): the SMALLEST oval that contains the whole face
    outline (jaw corners, chin, nose tip in profile) plus the forehead up to the hairline.
    `a` is the half-width along the eye line (angle theta), `b` the half-height."""
    p = np.array(face["pts"], float)
    theta = _eye_angle(face)
    c, s = math.cos(theta), math.sin(theta)
    u = p[:, 0] * c + p[:, 1] * s           # rotated coordinates (u along the eyes, v down the face)
    v = -p[:, 0] * s + p[:, 1] * c
    if face.get("src") != "landmarker":
        # a detector box (no outline): oval through the box with room for the jaw corners
        cu, cv_ = (u.min() + u.max()) / 2, (v.min() + v.max()) / 2
        a, b = (u.max() - u.min()) / 2 * 1.2, (v.max() - v.min()) / 2 * 1.2
        return [cu * c - cv_ * s, cu * s + cv_ * c, a, b, theta]
    P = _face_points(face)
    hull = cv2.convexHull(P.astype(np.float32)).reshape(-1, 2).astype(np.float64)
    centre, A = _min_enclosing_ellipse(hull)  # depends only on the hull: ~20 points, fast
    w, vec = np.linalg.eigh(A)
    axes = 1 / np.sqrt(w)
    k = int(np.argmax(np.abs(vec.T @ np.array([c, s]))))  # axis closest to the eye line
    d = vec[:, k] if vec[:, k] @ np.array([c, s]) >= 0 else -vec[:, k]
    th = math.atan2(d[1], d[0])
    a, b = axes[k], axes[1 - k]
    # guarantee containment exactly (the iteration stops within a tolerance), +1% for rounding
    ct, st = math.cos(th), math.sin(th)
    dx, dy = P[:, 0] - centre[0], P[:, 1] - centre[1]
    r = np.sqrt(((dx * ct + dy * st) / a) ** 2 + ((-dx * st + dy * ct) / b) ** 2).max()
    k2 = max(1.0, r) * 1.01
    return [float(centre[0]), float(centre[1]), float(a * k2), float(b * k2), th]


def video_info(path):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return fps, n, w, h


def resolve_device(device=None):
    requested = (device or os.environ.get("BLURRY_DEVICE", "auto")).strip().lower()
    if requested not in {"auto", "cpu", "cuda"}:
        raise ValueError("BLURRY_DEVICE must be 'cpu' or 'cuda'")
    if requested == "cpu":
        return "cpu"
    try:
        import torch
    except ImportError as exc:
        if requested == "cuda":
            raise RuntimeError("BLURRY_DEVICE=cuda requires CUDA-enabled PyTorch") from exc
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if requested == "cuda":
        raise RuntimeError("BLURRY_DEVICE=cuda was requested, but torch.cuda.is_available() is false")
    return "cpu"


def get_detector(device="auto", gpu_id=0):
    device = resolve_device(device)
    if device == "cpu":
        return Detector(video_mode=True)
    from gpu_backend import CudaDetector
    return CudaDetector(gpu_id)


def detect_video(path, progress=None, device=None):
    fps, n_est, w, h = video_info(path)
    device = resolve_device(device)
    if device == "cuda":
        from gpu_backend import configured_gpu_count, detect_video_multi
        if configured_gpu_count() > 1 and n_est >= 300:
            frames = detect_video_multi(path, n_est, progress)
            return {"version": TRACK_VERSION, "device": device, "fps": fps,
                    "width": w, "height": h, "frames": frames}

    det = get_detector(device)
    cap = cv2.VideoCapture(str(path))
    frames, i = [], 0
    batch_size = 8 if device == "cuda" else 1
    try:
        while True:
            batch = []
            batch_start = i
            while len(batch) < batch_size:
                ok, frame = cap.read()
                if not ok:
                    break
                batch.append(frame)
                i += 1
            if not batch:
                break
            if device == "cuda":
                frames.extend(det.detect_batch(batch))
            else:
                frames.extend(det(frame, int((batch_start + offset) * 1000 / fps))
                              for offset, frame in enumerate(batch))
            if progress:
                progress(min(i / max(n_est, 1), 1.0), f"Detecting faces {i}/{n_est}")
    finally:
        cap.release()
        det.close()
    return {"version": TRACK_VERSION, "device": device, "fps": fps,
            "width": w, "height": h, "frames": frames}


def file_signature(path):
    st = os.stat(path)
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def load_or_detect(path, track_path, progress=None, device=None):
    device = resolve_device(device)
    sig = file_signature(path)
    try:
        data = json.loads(Path(track_path).read_text())
        if data.get("version") == TRACK_VERSION and data.get("source") == sig \
                and data.get("device") == device:
            return data, True
    except (OSError, ValueError):
        pass
    data = detect_video(path, progress, device)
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
        ells = dedupe([(lambda e, f=f: e + list(face_shape(f, e)))(face_to_ellipse(f)) for f in faces])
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
    P = np.full((n, len(next(iter(track.values())))), np.nan)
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
    for c in range(P.shape[1]):  # linear interpolation inside, hold at the ends
        P[:, c] = np.interp(np.arange(n), idx, P[idx, c])
    # Uncertainty: gap length for interior gaps, distance to nearest detection at the ends.
    for a, b in zip(idx[:-1], idx[1:]):
        if b - a > 1:
            unc[a + 1:b] = b - a - 1
    unc[:idx[0]] = np.arange(idx[0], 0, -1)
    unc[idx[-1] + 1:] = np.arange(1, n - idx[-1])
    # Zero-lag smoothing (forward-backward EMA). Size never shrinks below the raw value.
    S = filtfilt_ema(P[:, :5], 0.6)
    S[:, 2:4] = np.maximum(S[:, 2:4], P[:, 2:4])
    return np.hstack([S, P]), unc  # cols 0-4 smoothed oval, 5-9 raw oval, 10+ contour radii


def filtfilt_ema(x, alpha):
    def ema(v):
        out = v.copy()
        for i in range(1, len(v)):
            out[i] = alpha * v[i] + (1 - alpha) * out[i - 1]
        return out
    return ema(ema(x)[::-1])[::-1]


class Track(tuple):
    """(S, unc, active) plus .extra = {frame: detection} for detections rejected as glitches.
    Those frames use the rebuilt face AND the rejected detection (when unsure, cover more)."""


def merge_masks(m1, b1, m2, b2):
    """Union of two ROI masks."""
    if b1 is None:
        return m2, b2
    if b2 is None:
        return m1, b1
    x0, y0 = min(b1[0], b2[0]), min(b1[1], b2[1])
    x1, y1 = max(b1[2], b2[2]), max(b1[3], b2[3])
    out = np.zeros((y1 - y0, x1 - x0), np.float32)
    for m, b in ((m1, b1), (m2, b2)):
        sl = out[b[1] - y0:b[3] - y0, b[0] - x0:b[2] - x0]
        np.maximum(sl, m, out=sl)
    return out, (x0, y0, x1, y1)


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
        dropped = {i: t[i] for i in range(n) if i in t and unc[i] > 0}
        det = np.zeros(n, bool)
        det[list(t)] = True
        idx = np.flatnonzero(det)
        active = np.zeros(n, bool)
        edge = int(round(data.get("fps", 30) * 2))  # a face seen in the first/last 2 s was there
        lo = 0 if idx[0] <= edge else max(0, idx[0] - hold)          # from the start / until the end
        hi = n if idx[-1] >= n - 1 - edge else min(n, idx[-1] + hold + 1)
        active[lo:hi] = True
        for a, b in zip(idx[:-1], idx[1:]):
            if b - a - 1 <= 2 * hold:
                continue
            ea, eb = t[a], t[b]
            same_place = math.hypot(ea[0] - eb[0], ea[1] - eb[1]) <= 1.5 * max(ea[2], ea[3], eb[2], eb[3])
            if not same_place:  # face jumped: cover only `hold` frames on each side
                active[a + hold + 1:b - hold] = False
        tr = Track((S, unc, active))
        tr.extra = dropped
        out.append(tr)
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
            cx, cy, a, b, th = S[j, 5:10]  # the face exactly as detected in that frame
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
                fx = HM.pixelate_anchored(out, (x0, y0, x1, y1), block, it["anchor"], mask)
            elif self.effect == "solid":
                fx = np.empty_like(src); fx[:] = self.color
            else:
                fx = self._blur(src, face)
            m = mask[:, :, None]
            out[y0:y1, x0:x1] = np.clip(src.astype(np.float32) * (1 - m) + fx.astype(np.float32) * m,
                                        0, 255).astype(np.uint8)
        if self.effect == "sticker":
            for it in items:
                if it.get("sticker_ell") is not None:  # hands get the blurred base only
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


class VideoEncodeError(RuntimeError):
    def __init__(self, codec, stderr):
        self.codec = codec
        self.stderr = stderr.strip() or "FFmpeg produced no diagnostic output."
        super().__init__(f"{codec} encoding failed: {self.stderr}")


class RawVideoWriter:
    def __init__(self, path, size, fps, codec, output_params):
        self.codec = codec
        self.stderr_file = tempfile.TemporaryFile()
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        cmd = [ff, "-y", "-f", "rawvideo", "-vcodec", "rawvideo", "-s", f"{size[0]}x{size[1]}",
               "-pix_fmt", "bgr24", "-r", str(fps), "-i", "-", "-an", "-vcodec", codec,
               "-pix_fmt", "yuv420p", *output_params, "-loglevel", "error", str(path)]
        self.process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                        stderr=self.stderr_file)

    def send(self, frame):
        if frame is None:
            return
        try:
            self.process.stdin.write(np.ascontiguousarray(frame).tobytes())
        except (BrokenPipeError, OSError) as exc:
            self._raise_error(exc)

    def _stderr(self):
        self.stderr_file.flush()
        self.stderr_file.seek(0)
        return self.stderr_file.read().decode("utf-8", errors="replace")

    def _raise_error(self, cause=None):
        if self.process.stdin and not self.process.stdin.closed:
            try:
                self.process.stdin.close()
            except OSError:
                pass
        self.process.wait()
        message = self._stderr()
        self.stderr_file.close()
        error = VideoEncodeError(self.codec, message)
        if cause:
            raise error from cause
        raise error

    def close(self):
        if self.process.stdin and not self.process.stdin.closed:
            try:
                self.process.stdin.close()
            except OSError:
                pass
        returncode = self.process.wait()
        message = self._stderr()
        self.stderr_file.close()
        if returncode:
            raise VideoEncodeError(self.codec, message)

    def abort(self):
        if self.process.poll() is None:
            self.process.terminate()
            self.process.wait()
        if not self.stderr_file.closed:
            self.stderr_file.close()


@lru_cache(maxsize=32)
def _nvenc_probe(width, height, crf):
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    params = ["-preset", "p4", "-cq", str(crf), "-b:v", "0"]
    command = [ff, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
               f"color=c=black:s={width}x{height}:r=30:d=1", "-frames:v", "30",
               "-c:v", "h264_nvenc", "-pix_fmt", "yuv420p", *params, "-f", "null", "-"]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as exc:
        return False, str(exc)
    return result.returncode == 0, result.stderr


def video_encoder(device, crf, width, height):
    requested = os.environ.get("BLURRY_ENCODER", "auto").strip().lower()
    if requested not in {"auto", "nvenc", "libx264"}:
        raise ValueError("BLURRY_ENCODER must be 'auto', 'nvenc', or 'libx264'")
    if requested == "libx264":
        return "libx264", ["-crf", str(crf), "-preset", "veryfast"]
    if requested == "nvenc" or (requested == "auto" and device == "cuda"):
        supported, error = _nvenc_probe(width, height, crf)
        if supported:
            return "h264_nvenc", ["-preset", "p4", "-cq", str(crf), "-b:v", "0"]
        if requested == "nvenc":
            raise RuntimeError(f"BLURRY_ENCODER=nvenc requested, but the test encode failed: {error.strip()}")
    return "libx264", ["-crf", str(crf), "-preset", "veryfast"]


def monotonic_progress_callback(progress):
    last = [0.0]

    def report(fraction, message):
        last[0] = max(last[0], min(1.0, float(fraction)))
        if progress is not None:
            progress(last[0], message)

    return report


def _stage_timing_names():
    return ("face_detection", "hand_detection", "tracking", "rendering", "encode", "audio_mux")


def _process_video_once(src, out, settings, progress=None, log=print, track_path=None, mask_cb=None,
                        encoder_override=None):
    """Run all 4 passes. Returns stats dict. Raises NoFaceError if no face is ever found.
    The detection track is cached in track_path (default: next to the output)."""
    t0 = time.time()
    src, out = Path(src), Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    track_path = Path(track_path) if track_path else out.with_suffix(".track.json")
    p = progress or (lambda f, m: None)
    device = resolve_device()

    face_progress_end = 0.3 if settings.get("hands") else 0.6
    face_detection_started = time.perf_counter()
    data, cached = load_or_detect(src, track_path,
                                  lambda f, m: p(face_progress_end * f, m), device)
    face_detection_seconds = time.perf_counter() - face_detection_started
    if cached:
        log(f"Reusing detections from {track_path.name}")
        p(face_progress_end, "Reusing face detections")
    frames = data["frames"]
    n = len(frames)
    detected = sum(1 for f in frames if f)
    if detected == 0:
        raise NoFaceError(f"WARNING: no face detected anywhere in {src.name}. "
                          "Nothing was exported - check the video (lighting, face size).")
    hand_tracks = None
    hand_detection_seconds = 0.0
    if settings.get("hands"):
        import handmask as HK
        face_frames = [[face_to_ellipse(f) for f in fr] for fr in data["frames"]]
        hand_signature = {**file_signature(src), "face_device": device}
        hand_detection_started = time.perf_counter()
        hframes = HK.load_or_detect_hands(src, Path(str(track_path).replace(".track.json", "") + ".hands.json"),
                                          model_path(HK.MODEL), hand_signature,
                                          lambda f, m: p(0.3 + 0.3 * f, m), face_frames)
        hand_detection_seconds = time.perf_counter() - hand_detection_started
    tracking_started = time.perf_counter()
    if settings.get("hands"):
        hand_tracks = HK.track_hands(hframes, data["fps"],
                                     0.5 if settings.get("hand_shape", "full") == "full" else 0.3)
    p(0.6, "Tracking")
    tracks = clean(data)
    base = settings.get("margin", 25) / 100
    uncertain = int(sum(1 for i in range(n) if any(u[i] > 0 and a[i] for _, u, a in tracks)))
    tracking_seconds = time.perf_counter() - tracking_started

    renderer = Renderer(settings, content_box(src, n))
    fps, w, h = data["fps"], data["width"], data["height"]
    tmp = out.with_name(out.stem + ".tmp_video.mp4")
    encode_started = time.perf_counter()
    codec, encoder_params = (encoder_override, ["-crf", str(int(settings.get("crf", 18))),
                                                "-preset", "veryfast"]) if encoder_override else \
        video_encoder(device, int(settings.get("crf", 18)), w, h)
    writer = RawVideoWriter(tmp, (w, h), fps, codec, encoder_params)
    writer.send(None)
    fallback = 0
    render_started = time.perf_counter()
    try:
        if settings.get("mask") == "head":
            fallback = render_head(src, n, tracks, settings, renderer, writer, p, mask_cb, hand_tracks)
        elif settings.get("mask", "face") == "face":
            render_face(src, n, tracks, settings, renderer, writer, p, mask_cb, hand_tracks)
        else:
            hseg, hand_state = None, {}
            if hand_tracks is not None:
                import headmask as HM
                hseg = HM.HeadSegmenter(model_path(HM.MODEL))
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
                if hand_tracks is not None:
                    hi = hand_items(frame, hand_tracks[i], hseg, settings,
                                    [h for j in range(max(0, i - 1), min(n, i + 2)) for h in hand_tracks[j]],
                                    [S[i, 5:10] for S, _, a in tracks if a[i]], hand_state)
                    if hi:
                        frame = renderer.apply_head(frame, hi)
                writer.send(np.ascontiguousarray(frame))
                i += 1
                if i % 10 == 0:
                    p(0.6 + 0.38 * i / n, f"Rendering {i}/{n}")
            cap.release()
    except BaseException:
        writer.abort()
        raise
    render_wall_seconds = time.perf_counter() - render_started
    writer.close()
    rendering_seconds = render_wall_seconds
    encoding_seconds = time.perf_counter() - encode_started
    audio_started = time.perf_counter()
    p(0.98, "Adding audio")
    mux_audio(tmp, src, out)
    audio_mux_seconds = time.perf_counter() - audio_started
    tmp.unlink(missing_ok=True)
    elapsed = time.time() - t0
    stats = {"frames": n, "detected": detected, "uncertain": uncertain, "faces": len(tracks),
             "hand_frames": sum(1 for h in hand_tracks if h) if hand_tracks is not None else 0,
             "fps": n / elapsed if elapsed else 0, "seconds": elapsed, "cached": cached,
             "out": str(out), "track": str(track_path), "data": data, "fallback": fallback}
    stats["timings"] = dict(zip(_stage_timing_names(), (
        face_detection_seconds, hand_detection_seconds, tracking_seconds,
        rendering_seconds, encoding_seconds, audio_mux_seconds,
    )))
    stats["status"] = (f"{n:,} frames, {uncertain:,} uncertain frames covered with wider margin, "
                       f"{stats['fps']:.0f} fps")
    if settings.get("mask") == "head":
        stats["status"] += f", head shape fell back to oval on {fallback:,} face-frames"
    timing_summary = ", ".join(f"{name}={seconds:.2f}s" for name, seconds in stats["timings"].items())
    log(f"Stage timings: {timing_summary}")
    p(1.0, "Done")
    return stats


def process_video(src, out, settings, progress=None, log=print, track_path=None, mask_cb=None):
    callback = monotonic_progress_callback(progress)
    try:
        return _process_video_once(src, out, settings, callback, log, track_path, mask_cb)
    except VideoEncodeError as exc:
        if exc.codec != "h264_nvenc":
            raise
        log(f"NVENC failed with FFmpeg stderr: {exc.stderr}. Retrying the full export with libx264.")
        tmp = Path(out).with_name(Path(out).stem + ".tmp_video.mp4")
        tmp.unlink(missing_ok=True)
        return _process_video_once(src, out, settings, callback, log, track_path, mask_cb,
                                   encoder_override="libx264")


def _head_params(S, unc, i, base, settings):
    """Per-face head-mask parameters at frame i (raw ellipse = exact face this frame)."""
    raw = S[i, 5:10]
    r = max(raw[2], raw[3])
    m = margin_for(base, unc[i])
    dilate = float(settings.get("edge_margin_px", 6)) + m * r
    return raw, dilate


def face_parts(S, unc, j, base, glitch=None):
    """(core contours, clip contour) for a face at frame j. Core = what is always covered: the
    landmark contour, or for a detector box (no landmarks) the inner part of its oval. Clip = where
    face skin may extend the mask."""
    rho = S[j, 10:]
    ell = S[j, 5:10]
    m = 1 + margin_for(base, unc[j])
    box_face = bool(np.all(rho > 0.999))
    core = [face_polygon(ell, rho, m)]
    if glitch is not None:
        core.append(face_polygon(glitch[:5], glitch[5:], m))
    clip = face_polygon(ell, rho, 1.5 * m)  # room for the ears
    # a box without landmarks: when the skin reading is reliable keep only its inner half
    min_core = [face_polygon(ell, rho, 0.5)] + core[1:] if box_face else None
    return core, clip, min_core


def hand_items(frame, hands, seg, settings, window=None, faces=None, state=None):
    """Render items for the hands in one frame. hand_shape "exact": palm + every finger, extended
    by skin segmentation up to the wrist. "full": the whole hand area (incl. between the fingers)
    for this frame and the frames around it (window), steady even with fast motion."""
    import handmask as HK
    import headmask as HM
    items = []
    fe = float(settings.get("feather", 6))
    if settings.get("hand_shape", "full") == "full":
        H, W = frame.shape[:2]
        m = np.zeros((H, W), np.uint8)
        for p, _ in (window if window is not None else hands):   # detected hands, this frame +-1
            HK.grown_hull_into(m, p)
        if seg is not None and state is not None:                # plus skin areas (missed hands)
            sk = HK.skin_hands(seg.full_frame_prob(frame, HM.BODY_SKIN), faces or [], frame.shape)
            m |= sk | state.get("prev_skin", np.zeros_like(sk)) | state.get("prev2_skin", np.zeros_like(sk))
            state["prev2_skin"] = state.get("prev_skin", np.zeros_like(sk))  # 2 frames of memory: no flicker
            state["prev_skin"] = sk
        for mask, box, c, size in HK.mask_items(m):
            face = 0.75 * size
            if fe > 0:
                mask = cv2.GaussianBlur(mask, (0, 0), max(1.0, face * fe / 200))
            items.append({"mask": mask, "box": box, "face": face, "anchor": c, "sticker_ell": None})
        return items
    for pts, interp in hands:
        s = HK.hand_size(pts)
        if s < 12:
            continue
        M = HK.crop_transform(pts)
        skin = seg.multi_prob(frame, M, [(HM.BODY_SKIN,)])[0] if seg is not None else None
        face = 0.75 * s  # block size / blur strength relative to the hand
        mask, box = HK.hand_mask(pts, frame.shape, skin, M, interp, max(1.0, face * fe / 100) if fe > 0 else 0)
        if box is None:
            continue
        c = np.asarray(pts).mean(0)
        items.append({"mask": mask, "box": box, "face": face, "anchor": (c[0], c[1]), "sticker_ell": None})
    return items


def render_face(src, n, tracks, settings, renderer, writer, p, mask_cb=None, hand_tracks=None):
    """Face-outline render pass: the exact face. Core = landmark contour (jaw, chin, cheeks,
    forehead to the hairline), extended by the face-skin segmentation so the edge follows the
    real skin boundary (also on tilted and profile faces). Skin is segmented on a face-centred
    crop and averaged over +-2 frames (motion compensated by construction). The mosaic is
    anchored to the face and averaged only inside the face."""
    import headmask as HM
    seg = HM.HeadSegmenter(model_path(HM.MODEL))
    base = settings.get("margin", 25) / 100
    pad = int(settings.get("pad_frames", 0))
    W2 = 2
    sizes = [filtfilt_ema(2 * np.maximum(S[:, 7], S[:, 8]), 0.08) for S, _, _ in tracks]
    probs, frames, hands = {}, {}, {}
    hand_state = {}
    cap = cv2.VideoCapture(str(src))

    def segment(j, frame):
        for t, (S, _, active) in enumerate(tracks):
            if active[j]:
                M = HM.HeadSegmenter.crop_transform(S[j, :5])
                face_p, hand_p = seg.multi_prob(frame, M, [(HM.FACE_SKIN,), (HM.BODY_SKIN,)])
                probs[(t, j)] = face_p.astype(np.float16)
                hands[(t, j)] = hand_p.astype(np.float16)

    def render(i):
        frame = frames.pop(i)
        items = []
        full = np.zeros(frame.shape[:2], np.float32) if mask_cb else None
        for t, (S, unc, active) in enumerate(tracks):
            if not active[i]:
                continue
            win = [probs[(t, j)].astype(np.float32) for j in range(i - W2, i + W2 + 1) if (t, j) in probs]
            prob = np.maximum(np.mean(win, axis=0), probs[(t, i)].astype(np.float32))  # unsure: cover more
            core, clip, min_core = face_parts(S, unc, i, base, tracks[t].extra.get(i))
            for j in range(max(0, i - pad), min(n, i + pad + 1)):  # motion padding
                if j != i and active[j]:
                    core.append(track_polygon(S, unc, j, base))
            face = float(sizes[t][i])
            fe = float(settings.get("feather", 6))
            feather = max(1.0, face * fe / 100) if fe > 0 else 0
            M = HM.HeadSegmenter.crop_transform(S[i, :5])
            mask, box, _ = HM.skin_face_mask(prob, M, core, clip, frame.shape, 0, feather, min_core,
                                             occluder=hands[(t, i)].astype(np.float32))
            if box is None:
                continue
            m_ = 1 + margin_for(base, unc[i])
            items.append({"mask": mask, "box": box, "face": face, "anchor": (S[i, 0], S[i, 1]),
                          "sticker_ell": (S[i, 0], S[i, 1], S[i, 2] * m_, S[i, 3] * m_, math.degrees(S[i, 4]))})
            if full is not None:
                x0, y0, x1, y1 = box
                full[y0:y1, x0:x1] = np.maximum(full[y0:y1, x0:x1], mask)
        if hand_tracks is not None:
            hi = hand_items(frame, hand_tracks[i], seg, settings,
                            [h for j in range(max(0, i - 1), min(n, i + 2)) for h in hand_tracks[j]],
                            [S[i, 5:10] for S, _, a in tracks if a[i]], hand_state)
            items += hi
            if full is not None:
                for it in hi:
                    x0, y0, x1, y1 = it["box"]
                    full[y0:y1, x0:x1] = np.maximum(full[y0:y1, x0:x1], it["mask"])
        if mask_cb:
            mask_cb(i, frame, full)
        writer.send(np.ascontiguousarray(renderer.apply_head(frame, items) if items else frame))
        for key in [k for k in probs if k[1] < i - W2]:
            del probs[key]
            hands.pop(key, None)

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
            p(0.6 + 0.38 * j / n, f"Rendering exact face edges {j}/{n}")
    for i in sorted(frames):
        render(i)
    cap.release()
    seg.close()


def render_head(src, n, tracks, settings, renderer, writer, p, mask_cb=None, hand_tracks=None):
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
    hand_state = {}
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
            mask, box, fb = HM.head_mask(prob, M, raw, frame.shape, dilate, feather,
                                         safe_poly=track_polygon(S, unc, i, 0.0))
            glitch = tracks[t].extra.get(i)
            if glitch is not None and not (fb or mask is None):
                gm, gb = build_mask_poly(frame.shape, [face_polygon(glitch[:5], glitch[5:], 1 + base)], feather)
                mask, box = merge_masks(mask, box, gm, gb)
            if fb or mask is None:  # unreliable segmentation: exact face outline for this frame
                fallback += 1
                polys = [track_polygon(S, unc, i, base)]
                if glitch is not None:
                    polys.append(face_polygon(glitch[:5], glitch[5:], 1 + base))
                mask, box = build_mask_poly(frame.shape, polys, feather)
                if box is None:
                    continue
            m_ = 1 + margin_for(base, unc[i])
            items.append({"mask": mask, "box": box, "face": face, "anchor": (S[i, 0], S[i, 1]),
                          "sticker_ell": (S[i, 0], S[i, 1], S[i, 2] * m_, S[i, 3] * m_, math.degrees(S[i, 4]))})
            if full is not None:
                x0, y0, x1, y1 = box
                full[y0:y1, x0:x1] = np.maximum(full[y0:y1, x0:x1], mask)
        if hand_tracks is not None:
            hi = hand_items(frame, hand_tracks[i], seg, settings,
                            [h for j in range(max(0, i - 1), min(n, i + 2)) for h in hand_tracks[j]],
                            [S[i, 5:10] for S, _, a in tracks if a[i]], hand_state)
            items += hi
            if full is not None:
                for it in hi:
                    x0, y0, x1, y1 = it["box"]
                    full[y0:y1, x0:x1] = np.maximum(full[y0:y1, x0:x1], it["mask"])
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
            _PREVIEW_DET = get_detector()  # kept loaded: repeat previews are fast
        _, n, _, _ = video_info(src)
        samples = []
        for idx in sorted({0, max(0, n // 2), max(0, n - 2)}):
            frame = grab_frame(src, idx)
            if frame is not None:
                samples.append((idx, frame, _PREVIEW_DET(frame)))
        _PREVIEW_CACHE.clear()
        _PREVIEW_CACHE[key] = samples
    return _PREVIEW_CACHE[key]


_PREVIEW_HANDS = {}


def _preview_hand_items(src, idx, frame, settings):
    import handmask as HK
    global _PREVIEW_SEG
    key = (str(src),) + tuple(file_signature(src).values()) + (idx,)
    if key not in _PREVIEW_HANDS:
        if "det" not in _PREVIEW_HANDS:
            _PREVIEW_HANDS["det"] = HK.HandDetector(model_path(HK.MODEL))
        faces = [face_to_ellipse(f) for f in next(fs for ix, _, fs in preview_samples(src) if ix == idx)]
        _PREVIEW_HANDS[key] = [(np.asarray(h["pts"], float), False) for h in _PREVIEW_HANDS["det"](frame, faces)]
    if _PREVIEW_SEG is None:
        import headmask as HM
        _PREVIEW_SEG = HM.HeadSegmenter(model_path(HM.MODEL))
    faces = [face_to_ellipse(f) for f in next(fs for ix, _, fs in preview_samples(src) if ix == idx)]
    return hand_items(frame, _PREVIEW_HANDS[key], _PREVIEW_SEG, settings, None, faces, {})


def preview(src, settings):
    """Render the effect on start / middle / end frames. Returns BGR images."""
    images = _preview_faces(src, settings)
    if settings.get("hands"):
        renderer = Renderer(settings)
        out = []
        for (idx, frame, _), img in zip(preview_samples(src), images):
            hi = _preview_hand_items(src, idx, frame, settings)
            out.append(renderer.apply_head(img, hi) if hi else img)
        images = out
    return images


def _preview_faces(src, settings):
    samples = preview_samples(src)
    renderer = Renderer(settings, content_box(src, None, [f for _, f, _ in samples]))
    base = settings.get("margin", 25) / 100
    if settings.get("mask") == "head":
        return _preview_head(src, samples, settings, renderer, base)
    if settings.get("mask", "face") == "face":
        return _preview_face(samples, settings, renderer, base, src)
    images = []
    for idx, frame, faces in samples:
        ells = []
        for f in faces:
            cx, cy, a, b, th = face_to_ellipse(f)
            ells.append((cx, cy, a * (1 + base), b * (1 + base), math.degrees(th)))
        raw = [2 * max(face_to_ellipse(f)[2:4]) for f in faces]
        images.append(renderer.apply(frame, ells, ells, max(raw) if raw else None))
    return images


def _preview_face(samples, settings, renderer, base, src=None):
    import headmask as HM
    global _PREVIEW_SEG
    key = (str(src),) + tuple(file_signature(src).values()) if src else ("?",)
    images = []
    for idx, frame, faces in samples:
        items = []
        for k, f in enumerate(faces):
            e = face_to_ellipse(f)
            rho = face_shape(f, e)
            S = np.array([list(e) + list(e) + list(rho)])
            core, clip, min_core = face_parts(S, np.zeros(1), 0, base)
            M = HM.HeadSegmenter.crop_transform(e)
            pk = (key, idx, k, "skin")
            if pk not in _PREVIEW_PROBS:
                if _PREVIEW_SEG is None:
                    _PREVIEW_SEG = HM.HeadSegmenter(model_path(HM.MODEL))
                if len(_PREVIEW_PROBS) > 60:
                    _PREVIEW_PROBS.clear()
                _PREVIEW_PROBS[pk] = _PREVIEW_SEG.multi_prob(frame, M, [(HM.FACE_SKIN,), (HM.BODY_SKIN,)])
            face = 2 * max(e[2], e[3])
            fe = float(settings.get("feather", 6))
            skin_p, hand_p = _PREVIEW_PROBS[pk]
            mask, box, _ = HM.skin_face_mask(skin_p, M, core, clip, frame.shape, 0,
                                             max(1.0, face * fe / 100) if fe > 0 else 0, min_core, occluder=hand_p)
            if box is None:
                continue
            items.append({"mask": mask, "box": box, "face": face, "anchor": (e[0], e[1]),
                          "sticker_ell": (e[0], e[1], e[2] * (1 + base), e[3] * (1 + base), math.degrees(e[4]))})
        images.append(renderer.apply_head(frame, items) if items else frame.copy())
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
            mask, box, fb = HM.head_mask(_PREVIEW_PROBS[pk], M, e, frame.shape, dilate, feather,
                                         safe_poly=face_polygon(e, face_shape(f, e)))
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
    ap = argparse.ArgumentParser(description="Anonymize faces in videos (CPU or CUDA).")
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
                    help="face = exact face outline (default); head = hair + face cutout (slower); oval = legacy oval")
    ap.add_argument("--hands", action=argparse.BooleanOptionalAction, default=cfg.get("hands", False),
                    help="also anonymize hands (exact hand shape)")
    ap.add_argument("--hand-shape", choices=["full", "exact"], default=cfg.get("hand_shape", "full"),
                    help="full = whole hand area (steady); exact = palm + fingers")
    ap.add_argument("--edge-margin-px", type=float, default=cfg["edge_margin_px"],
                    help="head mode: grow the cutout by this many pixels")
    a = ap.parse_args(argv)
    settings = {"effect": a.effect, "margin": a.margin, "block_size": a.block_size,
                "blur_strength": a.blur_strength, "color": a.color, "sticker": a.sticker,
                "feather": a.feather, "pad_frames": a.pad_frames, "crf": a.crf,
                "mask": a.mask, "edge_margin_px": a.edge_margin_px, "hands": a.hands,
                "hand_shape": a.hand_shape}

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
