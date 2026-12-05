# Blurry

A local face and hand anonymizer for videos. Its CPU backend uses MediaPipe face landmarks; optional CUDA uses MTCNN face boxes and NVENC encoding. MediaPipe hand detection and head segmentation remain on CPU.

```bash
# Python 3.10-3.12
pip install --no-deps mediapipe==0.10.21   # skips jax/jaxlib (not needed)
pip install -r requirements.txt

# Optional GPU face detection (install CUDA torch and matching torchvision first)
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

CUDA face detection is selected automatically when CUDA-enabled PyTorch is available. It uses facenet-pytorch MTCNN boxes; the existing CPU backend retains its MediaPipe face landmarks. Hand detection and head segmentation remain on CPU. CUDA face detection is currently per-frame because facenet-pytorch 2.5.2 fails on ragged multi-frame results with current NumPy; multi-GPU workers still process separate contiguous frame ranges.

Environment variables:

- `BLURRY_DEVICE=auto|cpu|cuda` selects the face detector; default `auto`.
- `BLURRY_ENCODER=auto|nvenc|libx264` selects video encoding; default `auto`, which probes NVENC by actually encoding a one-second test clip.
- `BLURRY_GPUS=N` caps the number of GPU workers; default `2`. Multi-GPU workers start only for videos with at least 300 estimated frames.
- `BLURRY_AUTH=user:password` enables HTTP Basic auth for all routes. Leave unset to disable it. Use this when exposing the app through a public tunnel.
- `BLURRY_GPU_REFINE` is reserved for a future hybrid GPU-detection/MediaPipe-refinement mode and currently has no effect.

Stage timings appear in the server log and finished-job status. Rendering and encoding wall-clock windows overlap while frames stream to FFmpeg: render covers the render loop, while encode covers the encoder process lifetime plus the NVENC probe.

## Kaggle (T4)

Enable Internet and select the T4 GPU accelerator. Kaggle's existing CUDA PyTorch and matching torchvision should be kept; do not let facenet-pytorch replace them:

```bash
pip install --no-deps mediapipe==0.10.21
pip install -r requirements.txt
pip install --no-deps -r requirements-gpu.txt
python app.py
```

For `facenet-pytorch==2.5.2`, `--no-deps` avoids its old torch pin. Install matching `torchvision` first if the notebook image does not already provide it; the GPU requirements file adds Pillow, requests, and tqdm. The CPU requirements already enforce `numpy<2`. First-run models/checkpoints download into `models/`. For a public Cloudflare tunnel, set `BLURRY_AUTH` before starting `app.py` and keep the notebook session alive.

Effects: `pixelate`, `blur`, `solid`, `sticker`. Masks: `face` (default: the exact face contour from the face landmarks - jaw, chin, cheeks, forehead up to the hairline - drawn as one anti-aliased line on the face edge), `head` (hair + face cutout via MediaPipe's selfie_multiclass segmenter on a zoomed crop per face, cut at the chin, always including the exact face contour; slower) and `oval` (legacy). The mosaic grid is anchored to each face and edge blocks only average pixels inside the mask, so the border stays clean. Settings: pixel size, blur strength, fill color, sticker PNG, border blur, coverage size (0 = exact face), cutout margin, motion padding, output quality. Defaults come from `config.json`, which the UI updates. Hands (optional, `--hands` or the "Blur hands too" switch): MediaPipe Hand Landmarker finds the 21 points of every hand (also with zoomed searches around the head and in each half of the frame), the mask is the palm plus each finger drawn bone by bone, extended by skin segmentation up to the wrist, with short detection gaps filled in.

How it works (4 passes): it detects faces on a 640 px copy of every frame. Then it cleans the track: drops outliers, interpolates gaps and smooths forward and backward. Next it builds an oval mask with a safety margin (0 = exact face outline). Frames with uncertain detections get a wider margin, and each mask is combined with the masks of the 2 frames before and after. Finally it renders the effect and adds the original audio back.
The raw detections are saved as `<output>.track.json`. If no face is found anywhere in a video, the tool exports nothing and prints a warning.

Tests: `python tools/make_variants.py test/input.mp4` then
`python tools/run_tests.py` (oval vs head on all test clips: leak check with an independent detector, face-coverage check, speed) and `python tools/contact_sheet.py [--edges]` for side-by-side sheets.

<!-- -->

<!-- -->
