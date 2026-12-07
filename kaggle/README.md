# Blurry Pro — Kaggle GPU T4 × 2 Notebook

A single, self-contained `.ipynb` notebook ([Blurry_Kaggle_T4x2.ipynb](Blurry_Kaggle_T4x2.ipynb)) that launches a minimal, zero-lag browser UI powered by **both Kaggle T4 GPUs (`cuda:0` + `cuda:1`)**.

## How to Run on Kaggle
1. Upload `Blurry_Kaggle_T4x2.ipynb` to Kaggle (**Create -> New Notebook -> File -> Import Notebook**).
2. In the right sidebar (**Session options**):
   - **Accelerator:** `GPU T4 x2`
   - **Internet:** `On`
3. Click **Run All**.
4. Open the `https://....trycloudflare.com` URL printed by the last cell in your browser.

## Minimal Controls
- **Pixel Size** (`2px` – `40px`, default `8px`): Exact fixed mosaic block size (not scaled by video resolution), anchored to each face/finger center (zero shimmer, zero background bleed).
- **Face Region**:
  - **Face Only**: Exact face contour/corners (jawline, chin, cheeks, forehead — excludes hair, ears, neck).
  - **Full Head**: Exact face + hair + ears + hat cutout (cleanly stops at the neck).
- **Fingers (`Off` / `On`)**: When **On**, blurs **only exact fingers** (knuckle/MCP to fingertip with tapered anatomy + skin-edge snap — **never** the palm or wrist).

## Under the Hood
- **Dual-T4 Parallelism**: Splits the video across both T4 GPUs with overlapping temporal windows and lossless FFmpeg concat + original audio muxing.
- **BiSeNet ResNet-34 (Native PyTorch CUDA FP16)**: Roll-aligned `512×512` batched GPU semantic face/head parsing on Tensor Cores (`batch_size=32`) with motion-compensated zero-phase temporal smoothing (zero flicker, zero lag).
- **PyTorch CUDA Pixelation**: Mask-weighted `avg_pool2d` mosaic on GPU + hardware `h264_nvenc` encoding (auto-falls back to `libx264`).
