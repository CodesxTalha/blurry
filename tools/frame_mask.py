"""Rebuild the exact face-mode mask for one frame (same steps as render_face) - for debugging."""
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import anonymize as A  # noqa: E402
import headmask as HM  # noqa: E402

_SEG = None


def face_mask(src, track_path, i, margin=0.0):
    global _SEG
    if _SEG is None:
        _SEG = HM.HeadSegmenter(A.model_path(HM.MODEL))
    data = json.loads(Path(track_path).read_text())
    tracks = A.clean(data)
    n = len(data["frames"])
    frames = {j: A.grab_frame(src, j) for j in range(max(0, i - 2), min(n, i + 3))}
    frame = frames[i]
    full = np.zeros(frame.shape[:2], np.float32)
    for t, (S, unc, active) in enumerate(tracks):
        if not active[i]:
            continue
        probs = [_SEG.head_prob(frames[j], HM.HeadSegmenter.crop_transform(S[j, :5]), (HM.FACE_SKIN,))
                 for j in frames if active[j]]
        cur, hand = _SEG.multi_prob(frame, HM.HeadSegmenter.crop_transform(S[i, :5]),
                                    [(HM.FACE_SKIN,), (HM.BODY_SKIN,)])
        prob = np.maximum(np.mean(probs, axis=0), cur)
        core, clip, min_core = A.face_parts(S, unc, i, margin, tracks[t].extra.get(i))
        mask, box, _ = HM.skin_face_mask(prob, HM.HeadSegmenter.crop_transform(S[i, :5]), core, clip,
                                         frame.shape, 0, 0, min_core, occluder=hand)
        if box is not None:
            x0, y0, x1, y1 = box
            full[y0:y1, x0:x1] = np.maximum(full[y0:y1, x0:x1], mask)
    return frame, full, data["frames"][i]
