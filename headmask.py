"""Head-shape mask (hair + face outline, like a cutout) for Blurry.

How it works, per face per frame:
  1. Crop a square around the head, centred on the (smoothed) face track, and run MediaPipe's
     selfie_multiclass segmenter on it. Working on a face-sized crop keeps the mask sharp even for
     small faces (a 256 px map of the whole frame would be far too coarse).
  2. Head probability = hair + face-skin classes (body skin, clothes and background are ignored).
     Because every crop is face-centred and face-scaled, averaging the crops of frames i-2..i+2
     is automatically motion compensated: edges stop flickering without leaving trails.
  3. Map the probability back to full resolution with bilinear interpolation (smooth edges),
     threshold, clip to a head region above the chin, drop stray blobs, fill holes, union with a
     slightly smaller face oval (the face is ALWAYS covered), dilate by edge_margin_px, then
     anti-alias the edge outward by ~1-2 px.
  4. If segmentation looks unreliable on a frame (face not found as skin, or the mask floods the
     whole head region, e.g. dark hair on a dark background) that face falls back to the oval.
"""
import math

import cv2
import numpy as np

CROP = 256
_GAMMA = (np.linspace(0, 1, 256) ** 0.45 * 255).astype(np.uint8)
HAIR, BODY_SKIN, FACE_SKIN = 1, 2, 3  # selfie_multiclass classes: 0 bg, 1 hair, 2 body skin, 3 face skin, 4 clothes, 5 other
MODEL = "selfie_multiclass_256x256.tflite"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/image_segmenter/selfie_multiclass_256x256/"
             "float32/latest/selfie_multiclass_256x256.tflite")


class HeadSegmenter:
    def __init__(self, model_path):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        self.seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=model_path),
            running_mode=vision.RunningMode.IMAGE,
            output_confidence_masks=True, output_category_mask=False))

    def close(self):
        self.seg.close()

    @staticmethod
    def crop_transform(ell):
        """Affine full-res -> 256 px crop for a face ellipse (cx, cy, a, b, theta_rad).
        The crop is a square centred a bit above the face (hair) and ~3.6 face radii wide."""
        cx, cy, a, b, th = ell
        r = max(a, b)
        ux, uy = math.sin(th), -math.cos(th)          # "up" direction of the face
        ccx, ccy = cx + 0.3 * b * ux, cy + 0.3 * b * uy
        side = 3.6 * r
        k = CROP / side
        x0, y0 = ccx - side / 2, ccy - side / 2
        return np.float32([[k, 0, -x0 * k], [0, k, -y0 * k]])

    def _crop(self, frame, M):
        k = float(M[0, 0])
        if k < 1:  # downscale: cut the crop at full resolution, then area-resample (no aliasing)
            side = int(math.ceil(CROP / k))
            T = np.float32([[1, 0, M[0, 2] / k], [0, 1, M[1, 2] / k]])
            big = cv2.warpAffine(frame, T, (side, side), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
            crop = cv2.resize(big, (CROP, CROP), interpolation=cv2.INTER_AREA)
        else:
            crop = cv2.warpAffine(frame, M, (CROP, CROP), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        return crop

    def head_prob(self, frame, M, classes=(HAIR, FACE_SKIN)):
        """Probability of `classes` (default hair + face skin) on the 256x256 crop given by M."""
        crop = self._crop(frame, M)
        return self._multi(crop, [classes])[0]

    def full_frame_prob(self, frame, cls, width=640):
        """Probability of one class over the whole frame (segmented at `width` px, upscaled)."""
        h, w = frame.shape[:2]
        k = min(1.0, width / w)
        sm = cv2.resize(frame, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA) if k < 1 else frame
        res = self.seg.segment(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                             data=np.ascontiguousarray(cv2.cvtColor(sm, cv2.COLOR_BGR2RGB))))
        p = res.confidence_masks[cls].numpy_view().astype(np.float32).reshape(sm.shape[:2])
        if sm.mean() < 90:
            sb = cv2.LUT(sm, _GAMMA)
            res = self.seg.segment(self.mp.Image(image_format=self.mp.ImageFormat.SRGB,
                                                 data=np.ascontiguousarray(cv2.cvtColor(sb, cv2.COLOR_BGR2RGB))))
            p = np.maximum(p, res.confidence_masks[cls].numpy_view().astype(np.float32).reshape(sm.shape[:2]))
        return cv2.resize(p, (w, h), interpolation=cv2.INTER_LINEAR)

    def multi_prob(self, frame, M, groups):
        """Like head_prob for several class groups at once (one segmentation pass)."""
        return self._multi(self._crop(frame, M), groups)

    def _multi(self, crop, groups):
        out = self._probs(crop, groups)
        if crop.mean() < 90:  # dark room: also segment a brightened copy and keep the union
            out = [np.maximum(a, b) for a, b in zip(out, self._probs(cv2.LUT(crop, _GAMMA), groups))]
        return out

    def _probs(self, crop, groups):
        rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
        res = self.seg.segment(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb))
        cm = [m.numpy_view().astype(np.float32).reshape(CROP, CROP) for m in res.confidence_masks]
        return [np.clip(sum(cm[c] for c in g), 0, 1) for g in groups]


def _ellipse_poly(ell, sx, sy, oy=0.0, chin=None):
    """Polygon of an ellipse in the face's rotated frame: centre offset oy*b along the face axis,
    semi-axes (sx*a, sy*b), optionally clipped at v <= chin*b (below = towards the chin)."""
    cx, cy, a, b, th = ell
    t = np.linspace(0, 2 * np.pi, 72, endpoint=False)
    u = sx * a * np.cos(t)
    v = oy * b + sy * b * np.sin(t)
    if chin is not None:
        v = np.minimum(v, chin * b)
    c, s = math.cos(th), math.sin(th)
    x = cx + u * c - v * s
    y = cy + u * s + v * c
    return np.stack([x, y], 1)


def head_region_poly(ell):
    """Where hair/face pixels may count: a generous dome over the head, cut just below the chin,
    so hands, arms, shoulders and long hair below the jaw are never included."""
    return _ellipse_poly(ell, 1.75, 1.6, oy=-0.4, chin=1.06)


def safety_poly(ell):
    """The face oval (smallest oval containing the whole face outline, jaw included):
    always covered, even if segmentation misses part of the face."""
    return _ellipse_poly(ell, 1.0, 1.0)


def _fill_holes(m):
    h, w = m.shape
    ff = np.zeros((h + 4, w + 4), np.uint8)  # floodFill mask = padded image + 2
    inv = (m == 0).astype(np.uint8)
    pad = np.pad(inv, 1, constant_values=1)
    cv2.floodFill(pad, ff, (0, 0), 2)
    holes = pad[1:-1, 1:-1] == 1
    out = m.copy()
    out[holes] = 1
    return out


def head_mask(prob, M, ell_raw, frame_shape, dilate_px, feather_px, safe_poly=None):
    """Build the full-res head mask for one face.
    prob: 256x256 head probability (already time-averaged) on the crop given by M.
    ell_raw: the face ellipse as detected in this frame. Returns (mask_roi float32, box, fell_back)."""
    H, W = frame_shape[:2]
    region = head_region_poly(ell_raw)
    pad = int(dilate_px + 3 * feather_px + 4)
    x0 = int(max(0, math.floor(region[:, 0].min()) - pad))
    y0 = int(max(0, math.floor(region[:, 1].min()) - pad))
    x1 = int(min(W, math.ceil(region[:, 0].max()) + pad + 1))
    y1 = int(min(H, math.ceil(region[:, 1].max()) + pad + 1))
    if x1 <= x0 or y1 <= y0:
        return None, None, False
    rw, rh = x1 - x0, y1 - y0
    # crop -> ROI, bilinear: the 256 px probability becomes a smooth full-res field
    A = M.astype(np.float64).copy()
    A[:, 2] += A[:, 0] * x0 + A[:, 1] * y0
    p = cv2.warpAffine(prob, A, (rw, rh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    off = np.array([x0, y0], np.float32)
    clip = np.zeros((rh, rw), np.uint8)
    cv2.fillPoly(clip, [np.round((region - off) * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
    safe = np.zeros((rh, rw), np.uint8)
    sp = safety_poly(ell_raw) if safe_poly is None else np.asarray(safe_poly, np.float64)
    cv2.fillPoly(safe, [np.round((sp - off) * 16).astype(np.int32)], 1, cv2.LINE_8, 4)

    seg = ((p >= 0.4) & (clip > 0)).astype(np.uint8)
    # reliability: the face itself must read as head, and the mask must not flood the region
    safe_n = max(1, int(safe.sum()))
    face_hit = (seg & safe).sum() / safe_n
    flood = seg.sum() / max(1, int(clip.sum()))
    if face_hit < 0.5 or flood > 0.92:
        return None, (x0, y0, x1, y1), True

    m = seg | safe
    # keep only blobs connected to the face (drops another person's hair, stray speckles)
    n_lab, lab = cv2.connectedComponents(m, connectivity=8)
    if n_lab > 2:
        keep = np.unique(lab[safe > 0])
        m = np.isin(lab, keep[keep > 0]).astype(np.uint8)
    m = _fill_holes(m)
    if dilate_px > 0:
        k = 2 * int(round(dilate_px)) + 1
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    core = m.astype(np.float32)
    # outward-only soft edge: the core stays exactly 1, a 1-2 px (or feather) fringe is added outside
    if feather_px >= 2:
        kf = 2 * int(round(feather_px)) + 1
        grown = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kf, kf))).astype(np.float32)
        soft = cv2.GaussianBlur(grown, (0, 0), feather_px / 2)
    else:
        soft = cv2.GaussianBlur(core, (0, 0), 1.0)
    return np.maximum(core, soft), (x0, y0, x1, y1), False


def _raster(poly, off, shape):
    m = np.zeros(shape, np.uint8)
    cv2.fillPoly(m, [np.round((np.asarray(poly, np.float64) - off) * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
    return m


def skin_face_mask(prob, M, core_polys, clip_poly, frame_shape, dilate_px, feather_px, min_core_polys=None,
                   occluder=None):
    """Exact face selection: the landmark contour(s) (core, always covered) plus every face-skin
    pixel connected to it inside clip_poly, so the edge follows the real skin boundary.
    prob: time-averaged face-skin probability on the crop M. Returns (mask_roi, box, used_skin)."""
    H, W = frame_shape[:2]
    pts = np.vstack([clip_poly] + list(core_polys))
    pad = int(dilate_px + 3 * feather_px + 4)
    x0 = int(max(0, math.floor(pts[:, 0].min()) - pad))
    y0 = int(max(0, math.floor(pts[:, 1].min()) - pad))
    x1 = int(min(W, math.ceil(pts[:, 0].max()) + pad + 1))
    y1 = int(min(H, math.ceil(pts[:, 1].max()) + pad + 1))
    if x1 <= x0 or y1 <= y0:
        return None, None, False
    rw, rh = x1 - x0, y1 - y0
    off = np.array([x0, y0], np.float64)
    A = M.astype(np.float64).copy()
    A[:, 2] += A[:, 0] * x0 + A[:, 1] * y0
    p = cv2.warpAffine(prob, A, (rw, rh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                       borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    clip = _raster(clip_poly, off, (rh, rw))
    core = np.zeros((rh, rw), np.uint8)
    for cp in core_polys:  # one at a time (fillPoly with several polygons is even-odd)
        core |= _raster(cp, off, (rh, rw))
    seg = ((p >= 0.45) & (clip > 0)).astype(np.uint8)
    # min core: what is kept when the skin reading is reliable (for a detector box without
    # landmarks, only the inner part of its oval - the skin gives the real face shape)
    mcore = core
    if min_core_polys is not None:
        mcore = np.zeros((rh, rw), np.uint8)
        for cp in min_core_polys:
            mcore |= _raster(cp, off, (rh, rw))
    seen = seg
    if occluder is not None:  # a hand over the face hides skin but proves a face is there
        po = cv2.warpAffine(occluder, A, (rw, rh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        seen = seg | ((po >= 0.45) & (clip > 0)).astype(np.uint8)
    reliable = ((seen & mcore).sum() / max(1, int(mcore.sum())) >= 0.6
                and seg.sum() / max(1, int(clip.sum())) <= 0.9)
    m = mcore | seg if reliable else core
    if reliable:
        n_lab, lab = cv2.connectedComponents(m, connectivity=8)
        if n_lab > 2:  # keep only skin connected to the face (no hands, other people)
            keep = np.unique(lab[mcore > 0])
            m = np.isin(lab, keep[keep > 0]).astype(np.uint8)
        m = _fill_holes(m)
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))  # +1 px: the edge never falls inside the face
    if dilate_px >= 1:
        k = 2 * int(round(dilate_px)) + 1
        m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    core_f = m.astype(np.float32)
    if feather_px >= 2:
        kf = 2 * int(round(feather_px)) + 1
        grown = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kf, kf))).astype(np.float32)
        soft = cv2.GaussianBlur(grown, (0, 0), feather_px / 2)
    else:
        soft = cv2.GaussianBlur(core_f, (0, 0), 0.7)
    return np.maximum(core_f, soft), (x0, y0, x1, y1), bool(reliable)


def pixelate_anchored(frame, box, block, anchor, mask=None):
    """Mosaic of frame[box] whose grid is anchored to `anchor` (the face centre), so blocks move
    with the head instead of shimmering when the box changes. With `mask` (same size as the box),
    each block averages only the pixels inside the mask, so blocks on the edge never pick up the
    background and the edge stays one clean line."""
    H, W = frame.shape[:2]
    x0, y0, x1, y1 = box
    ax, ay = int(round(anchor[0])), int(round(anchor[1]))
    gx0 = ax - math.ceil((ax - x0) / block) * block
    gy0 = ay - math.ceil((ay - y0) / block) * block
    nx = math.ceil((x1 - gx0) / block)
    ny = math.ceil((y1 - gy0) / block)
    gx1, gy1 = gx0 + nx * block, gy0 + ny * block
    # grid region may extend past the frame: replicate edge pixels
    src = cv2.copyMakeBorder(frame[max(0, gy0):min(H, gy1), max(0, gx0):min(W, gx1)],
                             max(0, -gy0), max(0, gy1 - H), max(0, -gx0), max(0, gx1 - W),
                             cv2.BORDER_REPLICATE)
    if mask is None:
        small = cv2.resize(src, (nx, ny), interpolation=cv2.INTER_AREA)
    else:
        wgt = np.zeros(src.shape[:2], np.float32)
        wgt[y0 - gy0:y1 - gy0, x0 - gx0:x1 - gx0] = (mask > 0.5).astype(np.float32)
        num = cv2.resize(src.astype(np.float32) * wgt[:, :, None], (nx, ny), interpolation=cv2.INTER_AREA)
        den = cv2.resize(wgt, (nx, ny), interpolation=cv2.INTER_AREA)[:, :, None]
        plain = cv2.resize(src, (nx, ny), interpolation=cv2.INTER_AREA).astype(np.float32)
        small = np.where(den > 1e-4, num / np.maximum(den, 1e-4), plain).clip(0, 255).astype(np.uint8)
    big = cv2.resize(small, (nx * block, ny * block), interpolation=cv2.INTER_NEAREST)
    return big[y0 - gy0:y1 - gy0, x0 - gx0:x1 - gx0]
