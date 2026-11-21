# blurry

A face anonymizer for videos that runs locally on the CPU. It uses MediaPipe Face Landmarker, with Face Detector as a fallback, and needs no GPU or cloud service.

```bash
# Python 3.10-3.12
pip install --no-deps mediapipe==0.10.21   # skips jax/jaxlib (not needed)
pip install -r requirements.txt

# CLI
python anonymize.py input.mp4 --effect pixelate --out output.mp4
python anonymize.py input.mp4 --effect solid --color "#ff0000"
python anonymize.py input.mp4 --effect sticker --sticker my.png
python anonymize.py --batch videos/          # -> videos/done/*.mp4
python anonymize.py in.mp4 --block-size 20 --feather 10 --margin 35   # chunkier, softer, wider

# Web app (http://127.0.0.1:7860) - drag & drop, live before/after preview, export
python app.py
```

Effects: `pixelate`, `blur`, `solid`, `sticker`. Every effect uses a feathered oval mask. Settings: pixel size, blur strength, fill color, sticker PNG, border blur (edge softness), safety margin, motion padding and output quality. Default settings come from `config.json`, which the UI updates each time you use it. The web app (`app.py` + `static/`) calls the same pipeline as the CLI: drop a video, pick an effect and privacy level, compare original vs. anonymized with a slider, then export. Everything stays on this computer.

How it works (4 passes): it detects faces on a 640 px copy of every frame. Then it cleans the track: drops outliers, interpolates gaps and smooths forward and backward. Next it builds an oval mask with a safety margin (0 = exact face outline). Frames with uncertain detections get a wider margin, and each mask is combined with the masks of the 2 frames before and after. Finally it renders the effect and adds the original audio back.
The raw detections are saved as `<output>.track.json`. If no face is found anywhere in a video, the tool exports nothing and prints a warning.

Tests: `python tools/make_variants.py test/input.mp4` then
`python tools/run_tests.py test/input.mp4 test/dark.mp4 test/motion.mp4`. This runs a leak check (an independent detector, YuNet, run on every output frame), a coverage check and a speed measurement, and writes contact sheets.
