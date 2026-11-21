"""Hand masks for Blurry: follow the exact shape of each hand (palm + every finger).

Per frame:
  1. MediaPipe Hand Landmarker finds each hand's 21 points (wrist, knuckles, finger joints, tips).
  2. Hands are tracked across frames; a hand missed for a few frames (motion blur) is filled in
     from the frames on both sides.
  3. Core shape: the palm polygon plus each finger drawn as a thick stroke (bone by bone), so the
     mask follows the fingers instead of a blob. Always covered.
  4. Exact edge: skin segmentation (selfie_multiclass "body skin") on a zoomed crop around the
     hand, kept only where it touches the core and only up to the wrist (the forearm is cut off).
"""
import json
import math
from pathlib import Path

import cv2
import numpy as np

MODEL = "hand_landmarker.task"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/"
             "float16/1/hand_landmarker.task")
HANDS_VERSION = 4
FINGERS = [(0, 1, 2, 3, 4), (5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20)]
PALM = [0, 1, 2, 5, 9, 13, 17]
DETECT_LONG_SIDE = 960
_GAMMA = (np.linspace(0, 1, 256) ** 0.45 * 255).astype(np.uint8)


class HandDetector:
    def __init__(self, model_path):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        opts = lambda c: vision.HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=model_path), running_mode=vision.RunningMode.IMAGE,
            num_hands=4, min_hand_detection_confidence=c, min_hand_presence_confidence=c)
        self.lm = vision.HandLandmarker.create_from_options(opts(0.35))
        self.lm_near = vision.HandLandmarker.create_from_options(opts(0.25))  # zoomed crops near faces

    def close(self):
        self.lm.close()
        self.lm_near.close()

    def __call__(self, frame, faces=()):
        """List of hands: {"pts": [[x, y] * 21] full-res px, "score", "side"}.
        faces: face ovals (cx, cy, a, b, theta) - hands near a face (on the head, over the mouth)
        are searched again on a zoomed crop around the head, where the palm detector does better."""
        h, w = frame.shape[:2]
        scale = min(1.0, DETECT_LONG_SIDE / max(w, h))
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else frame
        hands = self._detect(self.lm, small, scale, (0, 0))
        if not hands and small.mean() < 90:  # dark scene: retry brightened
            hands = self._detect(self.lm, cv2.LUT(small, _GAMMA), scale, (0, 0))
        for cx, cy, a, b, _ in faces:
            r = max(a, b)
            side = int(min(3.0 * r, min(h, w)))
            if side < 32:
                continue
            for dx, dy in ((0, -0.3), (-1.2, -0.3), (1.2, -0.3)):  # over the head, left and right of it
                x0 = int(min(max(0, cx + dx * r - side / 2), w - side))
                y0 = int(min(max(0, cy + dy * r - side / 2), h - side))
                k = 384 / side
                img = cv2.resize(frame[y0:y0 + side, x0:x0 + side], (384, 384),
                                 interpolation=cv2.INTER_AREA if k < 1 else cv2.INTER_LINEAR)
                found = self._detect(self.lm_near, img, k, (x0, y0))
                if not found and img.mean() < 90:
                    found = self._detect(self.lm_near, cv2.LUT(img, _GAMMA), k, (x0, y0))
                for hnd in found:
                    p = np.asarray(hnd["pts"])
                    c, sz = p.mean(0), hand_size(p)
                    if all(np.hypot(*(c - np.asarray(o["pts"]).mean(0))) > 0.5 * sz for o in hands):
                        hands.append(hnd)
        if len(hands) < 2 * max(1, len(faces)):  # still missing hands: search each half, zoomed in
            for fx0, fx1 in ((0.0, 0.6), (0.4, 1.0)):
                x0, x1 = int(fx0 * w), int(fx1 * w)
                c = frame[:, x0:x1]
                k = min(1.0, 640 / max(c.shape[:2]))
                img = cv2.resize(c, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else c
                for hnd in self._detect(self.lm_near, img, k, (x0, 0)):
                    p = np.asarray(hnd["pts"])
                    cc, sz = p.mean(0), hand_size(p)
                    if all(np.hypot(*(cc - np.asarray(o["pts"]).mean(0))) > 0.5 * sz for o in hands):
                        hands.append(hnd)
        return hands

    def _detect(self, lm, img, scale, off):
        sh, sw = img.shape[:2]
        res = lm.detect(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                      data=np.ascontiguousarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))))
        out = []
        for lms, hd in zip(res.hand_landmarks, res.handedness):
            pts = [[round(off[0] + l.x * sw / scale, 1), round(off[1] + l.y * sh / scale, 1)] for l in lms]
            out.append({"pts": pts, "score": round(float(hd[0].score), 3), "side": hd[0].category_name})
        return out


def hand_size(pts):
    p = np.asarray(pts, float)
    return float(np.hypot(*(p.max(0) - p.min(0))))


def detect_hands_video(path, model_path, progress=None, face_frames=None):
    det = HandDetector(model_path)
    cap = cv2.VideoCapture(str(path))
    n_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        faces = face_frames[i] if face_frames is not None and i < len(face_frames) else ()
        frames.append(det(frame, faces))
        i += 1
        if progress and i % 10 == 0:
            progress(min(i / max(n_est, 1), 1.0), f"Finding hands {i}/{n_est}")
    cap.release()
    det.close()
    return frames


def load_or_detect_hands(path, cache_path, model_path, signature, progress=None, face_frames=None):
    try:
        data = json.loads(Path(cache_path).read_text())
        if data.get("version") == HANDS_VERSION and data.get("source") == signature:
            return data["frames"]
    except (OSError, ValueError):
        pass
    frames = detect_hands_video(path, model_path, progress, face_frames)
    Path(cache_path).write_text(json.dumps({"version": HANDS_VERSION, "source": signature, "frames": frames},
                                           separators=(",", ":")))
    return frames


def track_hands(frames, fps, max_gap_s=0.3):
    """Associate hands across frames and fill short gaps. Returns per frame a list of
    (pts[21x2], interpolated: bool)."""
    n = len(frames)
    max_gap = max(2, int(round(max_gap_s * fps)))
    tracks, last = [], {}
    for i, hands in enumerate(frames):
        used = set()
        for hnd in sorted(hands, key=lambda h: -h["score"]):
            p = np.asarray(hnd["pts"], float)
            c, s = p.mean(0), hand_size(p)
            best, bd = None, None
            for tid, (lp, li, side) in last.items():
                if tid in used or i - li > max_gap + 1:
                    continue
                d = np.hypot(*(c - lp.mean(0))) / max(s, 1)
                if d < 1.5 and (bd is None or d < bd):  # hands move fast
                    best, bd = tid, d
            if best is None:
                best = len(tracks)
                tracks.append({})
            tracks[best][i] = p
            last[best] = (p, i, hnd["side"])
            used.add(best)
    out = [[] for _ in range(n)]
    for t in tracks:
        idx = sorted(t)
        for i in idx:
            out[i].append((t[i], False))
        for a, b in zip(idx[:-1], idx[1:]):
            if 1 < b - a <= max_gap + 1:
                for k in range(a + 1, b):
                    w = (k - a) / (b - a)
                    out[k].append((t[a] * (1 - w) + t[b] * w, True))
    return out


def hand_core(pts, shape_off, shape, grow=1.0):
    """Palm polygon + thick strokes along every finger, rasterised into an ROI."""
    p = np.asarray(pts, float) - shape_off
    s = hand_size(pts)
    t = max(3, int(round(0.11 * s * grow)))       # finger thickness ~ 11% of the hand diagonal
    m = np.zeros(shape, np.uint8)
    q = lambda a: np.round(a * 16).astype(np.int32)
    cv2.fillPoly(m, [q(cv2.convexHull(p[PALM].astype(np.float32)).reshape(-1, 2))], 1, cv2.LINE_8, 4)
    for f in FINGERS:
        for a, b in zip(f[:-1], f[1:]):
            cv2.line(m, tuple(q(p[a])), tuple(q(p[b])), 1, t, cv2.LINE_8, 4)
        tip, prev = p[f[-1]], p[f[-2]]
        d = tip - prev
        ext = tip + d / max(np.hypot(*d), 1e-6) * 0.45 * t  # the tip landmark sits inside the fingertip
        cv2.line(m, tuple(q(tip)), tuple(q(ext)), 1, t, cv2.LINE_8, 4)
        cv2.circle(m, tuple(q(ext)), int(round(t / 2 * 16)), 1, -1, cv2.LINE_8, 4)
    return m


def crop_transform(pts, crop=256):
    p = np.asarray(pts, float)
    c, s = p.mean(0), hand_size(p)
    side = 2.0 * s
    k = crop / side
    return np.float32([[k, 0, -(c[0] - side / 2) * k], [0, k, -(c[1] - side / 2) * k]])


def hand_mask(pts, frame_shape, skin_prob=None, M=None, interpolated=False, feather_px=0):
    """Exact hand mask. skin_prob: body-skin probability on the crop M (or None = core only).
    Returns (mask_roi float32, (x0, y0, x1, y1))."""
    H, W = frame_shape[:2]
    p = np.asarray(pts, float)
    s = hand_size(p)
    pad = int(0.35 * s + 3 * feather_px + 6)
    x0, y0 = int(max(0, p[:, 0].min() - pad)), int(max(0, p[:, 1].min() - pad))
    x1, y1 = int(min(W, p[:, 0].max() + pad + 1)), int(min(H, p[:, 1].max() + pad + 1))
    if x1 <= x0 or y1 <= y0:
        return None, None
    off = np.array([x0, y0], float)
    shape = (y1 - y0, x1 - x0)
    core = hand_core(p, off, shape, 1.25 if interpolated else 1.0)
    m = core
    if skin_prob is not None and M is not None:
        A = M.astype(np.float64).copy()
        A[:, 2] += A[:, 0] * x0 + A[:, 1] * y0
        sp = cv2.warpAffine(skin_prob, A, (shape[1], shape[0]), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        # allowed region: around the core, and not past the wrist (no forearm)
        k = 2 * int(round(0.22 * s)) + 1
        clip = cv2.dilate(core, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        wrist, mid = p[0] - off, p[9] - off
        axis = (mid - wrist) / max(np.hypot(*(mid - wrist)), 1e-6)
        yy, xx = np.mgrid[0:shape[0], 0:shape[1]]
        along = (xx - wrist[0]) * axis[0] + (yy - wrist[1]) * axis[1]
        clip[along < -0.12 * s] = 0
        seg = ((sp >= 0.45) & (clip > 0)).astype(np.uint8)
        if (seg & core).sum() >= 0.35 * max(1, core.sum()):  # skin reading is plausible
            m = core | seg
            n_lab, lab = cv2.connectedComponents(m, connectivity=8)
            if n_lab > 2:
                keep = np.unique(lab[core > 0])
                m = np.isin(lab, keep[keep > 0]).astype(np.uint8)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))  # +1 px: the edge never falls inside the hand
    mf = m.astype(np.float32)
    if feather_px >= 2:
        kf = 2 * int(round(feather_px)) + 1
        soft = cv2.GaussianBlur(cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kf, kf))).astype(np.float32),
                                (0, 0), feather_px / 2)
    else:
        soft = cv2.GaussianBlur(mf, (0, 0), 0.7)
    return np.maximum(mf, soft), (x0, y0, x1, y1)


def full_hand_mask(hand_pts, frame_shape, feather_px=0):
    """Whole-hand mask: each hand's outline (all 21 points) grown to cover the full fingers and
    the gaps between them, for every hand position given (e.g. this frame +-1).
    Returns a list of (mask_roi, box, centre, size) - one per separate hand area."""
    H, W = frame_shape[:2]
    if not hand_pts:
        return []
    allp = np.vstack([np.asarray(p, float) for p in hand_pts])
    smax = max(hand_size(p) for p in hand_pts)
    pad = int(0.3 * smax + 3 * feather_px + 6)
    x0, y0 = int(max(0, allp[:, 0].min() - pad)), int(max(0, allp[:, 1].min() - pad))
    x1, y1 = int(min(W, allp[:, 0].max() + pad + 1)), int(min(H, allp[:, 1].max() + pad + 1))
    if x1 <= x0 or y1 <= y0:
        return []
    off = np.array([x0, y0], float)
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    for p in hand_pts:
        p = np.asarray(p, float)
        g = 0.16 * hand_size(p)                       # finger thickness + skin beyond the points
        hull = cv2.convexHull((p - off).astype(np.float32)).reshape(-1, 2)
        c = hull.mean(0)
        d = hull - c
        n = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)[:, None]
        grown = hull + d / n * g                      # push the outline out by g
        one = np.zeros_like(m)
        cv2.fillPoly(one, [np.round(grown * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
        k = 2 * int(round(g * 0.6)) + 1
        one = cv2.dilate(one, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))  # round the corners
        m |= one
    out = []
    n_lab, lab, stats, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
    for k in range(1, n_lab):
        part = (lab == k).astype(np.uint8)
        part = cv2.dilate(part, np.ones((3, 3), np.uint8))
        pf = part.astype(np.float32)
        if feather_px >= 2:
            kf = 2 * int(round(feather_px)) + 1
            soft = cv2.GaussianBlur(cv2.dilate(part, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kf, kf))).astype(np.float32),
                                    (0, 0), feather_px / 2)
        else:
            soft = cv2.GaussianBlur(pf, (0, 0), 0.7)
        bx, by, bw, bh = stats[k, :4]
        size = float(np.hypot(bw, bh)) * 0.6
        out.append((np.maximum(pf, soft), (x0, y0, x1, y1), (x0 + cents[k][0], y0 + cents[k][1]), size))
    return out


def grown_hull_into(m, pts, off=(0, 0)):
    """Draw one whole-hand area (outline of the 21 points pushed out to cover fingers) into m."""
    p = np.asarray(pts, float) - np.asarray(off, float)
    g = 0.16 * hand_size(p)
    hull = cv2.convexHull(p.astype(np.float32)).reshape(-1, 2)
    d = hull - hull.mean(0)
    n = np.maximum(np.hypot(d[:, 0], d[:, 1]), 1e-6)[:, None]
    one = np.zeros_like(m)
    cv2.fillPoly(one, [np.round((hull + d / n * g) * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
    k = 2 * int(round(g * 0.6)) + 1
    m |= cv2.dilate(one, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))


def skin_hands(body_prob, faces, frame_shape):
    """Hands found by skin colour/segmentation alone (for hands the hand detector misses: motion
    blur, dim light, half out of frame): body-skin areas that are not the face, neck or chest."""
    H, W = frame_shape[:2]
    body = (body_prob >= 0.5).astype(np.uint8)
    excl = np.zeros((H, W), np.uint8)
    for cx, cy, a, b, th in faces:
        cv2.ellipse(excl, ((float(cx), float(cy)), (float(2 * a * 1.7), float(2 * b * 1.5)), float(np.degrees(th))), 1, -1)
        cv2.rectangle(excl, (int(cx - 1.1 * a), int(cy)), (int(cx + 1.1 * a), int(cy + 2.6 * b)), 1, -1)
    cand = body & (1 - excl)
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand, connectivity=8)
    out = np.zeros_like(cand)
    for k in range(1, n):
        if st[k, 4] >= 0.0015 * H * W:  # ignore specks
            part = (lab == k).astype(np.uint8)
            g = int(max(6, 0.15 * math.sqrt(st[k, 4])))  # grow: a half-found hand becomes a whole hand
            out |= cv2.dilate(part, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * g + 1, 2 * g + 1)))
    return out & (1 - excl)


def mask_items(m, feather_px=0):
    """Split a full-frame hand mask into per-area ROI masks: [(mask_roi, box, centre, size)]."""
    out = []
    n, lab, st, cents = cv2.connectedComponentsWithStats(m, connectivity=8)
    H, W = m.shape
    for k in range(1, n):
        bx, by, bw, bh = st[k, :4]
        pad = int(3 * feather_px + 4)
        x0, y0, x1, y1 = max(0, bx - pad), max(0, by - pad), min(W, bx + bw + pad), min(H, by + bh + pad)
        part = (lab[y0:y1, x0:x1] == k).astype(np.uint8)
        part = cv2.dilate(part, np.ones((3, 3), np.uint8))
        pf = part.astype(np.float32)
        soft = cv2.GaussianBlur(pf, (0, 0), max(0.7, feather_px / 2)) if feather_px < 2 else \
            cv2.GaussianBlur(cv2.dilate(part, cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                             (2 * int(round(feather_px)) + 1,) * 2)).astype(np.float32), (0, 0), feather_px / 2)
        out.append((np.maximum(pf, soft), (x0, y0, x1, y1), (cents[k][0], cents[k][1]), float(np.hypot(bw, bh)) * 0.6))
    return out
