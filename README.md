# blurry

A local face and hand anonymizer for videos. Its CPU backend uses MediaPipe face landmarks; optional CUDA uses batched MTCNN face boxes and NVENC encoding. MediaPipe hand detection and head segmentation remain on CPU.

```bash
# Python 3.10-3.12
pip install --no-deps mediapipe==0.10.21   # skips jax/jaxlib (not needed)
pip install -r requirements.txt

# Optional GPU face detection (requires CUDA-enabled torch and torchvision)
pip install --no-deps -r requirements-gpu.txt

# CLI
python anonymize.py input.mp4 --effect pixelate --out output.mp4
python anonymize.py input.mp4 --effect solid --color "#ff0000"
python anonymize.py input.mp4 --effect sticker --sticker my.png
python anonymize.py --batch videos/          # -> videos/done/*.mp4
python anonymize.py in.mp4 --mask head --edge-margin-px 0   # hair + face cutout (slower)
python anonymize.py in.mp4 --hands                          # also blur hands (exact hand shape)
python anonymize.py in.mp4 --block-size 20 --feather 10 --margin 35   # chunkier, softer, wider

# Web app (http://127.0.0.1:7860) - drag & drop, live before/after preview, export
python app.py
```

GPU detection is selected automatically when CUDA-enabled PyTorch is available. Set `BLURRY_DEVICE=cpu` or `BLURRY_DEVICE=cuda` to override selection. The GPU backend batches face detection and uses multiple CUDA devices when available; hand detection and head segmentation remain on CPU. Video encoding uses `h264_nvenc` when the selected FFmpeg build advertises it, otherwise it uses `libx264`.

Effects: `pixelate`, `blur`, `solid`, `sticker`. Masks: `face` (default: the exact face contour from the face landmarks - jaw, chin, cheeks, forehead up to the hairline - drawn as one anti-aliased line on the face edge), `head` (hair + face cutout via MediaPipe's selfie_multiclass segmenter on a zoomed crop per face, cut at the chin, always including the exact face contour; slower) and `oval` (legacy). The mosaic grid is anchored to each face and edge blocks only average pixels inside the mask, so the border stays clean. Settings: pixel size, blur strength, fill color, sticker PNG, border blur, coverage size (0 = exact face), cutout margin, motion padding, output quality. Defaults come from `config.json`, which the UI updates. Hands (optional, `--hands` or the "Blur hands too" switch): MediaPipe Hand Landmarker finds the 21 points of every hand (also with zoomed searches around the head and in each half of the frame), the mask is the palm plus each finger drawn bone by bone, extended by skin segmentation up to the wrist, with short detection gaps filled in.

How it works (4 passes): it detects faces on a 640 px copy of every frame. Then it cleans the track: drops outliers, interpolates gaps and smooths forward and backward. Next it builds an oval mask with a safety margin (0 = exact face outline). Frames with uncertain detections get a wider margin, and each mask is combined with the masks of the 2 frames before and after. Finally it renders the effect and adds the original audio back.
The raw detections are saved as `<output>.track.json`. If no face is found anywhere in a video, the tool exports nothing and prints a warning.

Tests: `python tools/make_variants.py test/input.mp4` then
`python tools/run_tests.py` (oval vs head on all test clips: leak check with an independent detector, face-coverage check, speed) and `python tools/contact_sheet.py [--edges]` for side-by-side sheets.

<!-- -->

<!-- -->
