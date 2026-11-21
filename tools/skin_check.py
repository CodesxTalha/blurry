"""Independent exposure check: segment FACE SKIN (selfie_multiclass class 3) on the original frame
around each detected face and measure how much face skin lies outside the rendered mask.
Usage: python tools/skin_check.py clip.mp4 [mask=face] [frames=a-b]"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import anonymize as A  # noqa: E402
import headmask as HM  # noqa: E402


class Skin:
    def __init__(self):
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision
        self.mp = mp
        self.seg = vision.ImageSegmenter.create_from_options(vision.ImageSegmenterOptions(
            base_options=BaseOptions(model_asset_path=A.model_path(HM.MODEL)),
            running_mode=vision.RunningMode.IMAGE, output_confidence_masks=True))

    def body_skin(self, frame, M):
        """Full-frame body-skin (hands/arms) probability from a crop M (raw + brightened if dark)."""
        k = float(M[0, 0])
        side = int(np.ceil(HM.CROP / k)) if k < 1 else None
        if side:
            T = np.float32([[1, 0, M[0, 2] / k], [0, 1, M[1, 2] / k]])
            crop = cv2.resize(cv2.warpAffine(frame, T, (side, side), borderMode=cv2.BORDER_REPLICATE),
                              (HM.CROP, HM.CROP), interpolation=cv2.INTER_AREA)
        else:
            crop = cv2.warpAffine(frame, M, (HM.CROP, HM.CROP), borderMode=cv2.BORDER_REPLICATE)

        def one(img):
            res = self.seg.segment(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
            return res.confidence_masks[HM.BODY_SKIN].numpy_view().astype(np.float32).reshape(HM.CROP, HM.CROP)
        p = one(crop)
        if crop.mean() < 90:
            p = np.maximum(p, one(cv2.LUT(crop, HM._GAMMA)))
        h, w = frame.shape[:2]
        return cv2.warpAffine(p, M.astype(np.float64), (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)

    def face_skin(self, frame, ell):
        """Full-frame face-skin probability around one face (zoomed crop, like head mode)."""
        M = HM.HeadSegmenter.crop_transform(ell)
        crop = cv2.warpAffine(frame, M, (HM.CROP, HM.CROP), flags=cv2.INTER_AREA if M[0, 0] < 1 else cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REPLICATE) if M[0, 0] >= 1 else None
        if crop is None:
            k = float(M[0, 0]); side = int(np.ceil(HM.CROP / k))
            T = np.float32([[1, 0, M[0, 2] / k], [0, 1, M[1, 2] / k]])
            crop = cv2.resize(cv2.warpAffine(frame, T, (side, side), borderMode=cv2.BORDER_REPLICATE), (HM.CROP, HM.CROP),
                              interpolation=cv2.INTER_AREA)
        def one(img):
            res = self.seg.segment(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
            return res.confidence_masks[HM.FACE_SKIN].numpy_view().astype(np.float32).reshape(HM.CROP, HM.CROP)
        p = one(crop)
        if crop.mean() < 90:  # dark: the reference is the union of raw and brightened readings
            p = np.maximum(p, one(cv2.LUT(crop, HM._GAMMA)))
        h, w = frame.shape[:2]
        return cv2.warpAffine(p, M.astype(np.float64), (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)


def main():
    src = Path(sys.argv[1])
    mask_mode = next((a.split("=")[1] for a in sys.argv[2:] if a.startswith("mask=")), "face")
    rng = next((a.split("=")[1] for a in sys.argv[2:] if a.startswith("frames=")), None)
    skin = Skin()
    out = ROOT / "test" / "out" / "skin"
    out.mkdir(parents=True, exist_ok=True)
    track = out / f"{src.stem}.track.json"
    s = dict(A.DEFAULTS, mask=mask_mode, margin=0, feather=0, block_size=10, pad_frames=0)
    a, b = (int(x) for x in rng.split("-")) if rng else (0, 10 ** 9)
    worst = []

    def cb(i, frame, m):
        if not (a <= i <= b) or m is None:
            return
        data = json.loads(track.read_text())
        ys, xs = np.nonzero(m > 0)
        if len(xs) == 0:
            return
        total_out = 0; total = 0
        for f in data["frames"][i]:
            e = A.face_to_ellipse(f)
            sk = (skin.face_skin(frame, e) >= 0.5).astype(np.uint8)
            # only skin connected to this face counts (the segmenter can misfire on walls etc.)
            core = np.zeros_like(sk)
            cv2.fillPoly(core, [np.round(A.face_polygon(e, A.face_shape(f, e), 0.8) * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
            n_lab, lab = cv2.connectedComponents(sk, connectivity=8)
            keep = np.unique(lab[(core > 0) & (sk > 0)])
            sk = np.isin(lab, keep[keep > 0])
            total += int(sk.sum()); total_out += int((sk & (m < 0.5)).sum())
        if total:
            worst.append((total_out, round(100 * total_out / total, 2), i))

    A.process_video(src, out / f"{src.stem}_{mask_mode}.mp4", s, log=lambda m: None, track_path=track, mask_cb=cb)
    worst.sort(reverse=True)
    print(f"{src.stem} [{mask_mode}] frames checked {len(worst)}; face-skin px outside mask - worst: "
          + ", ".join(f"#{i}: {px}px ({pct}%)" for px, pct, i in worst[:8]))
    print("frames with >50 px of face skin exposed:", sorted(i for px, _, i in worst if px > 50)[:40])


if __name__ == "__main__":
    main()
