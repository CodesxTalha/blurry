# Blurry Pro — Kaggle GPU T4 × 2 Notebook

A single, self-contained `.ipynb` notebook ([Blurry_Kaggle_T4x2.ipynb](Blurry_Kaggle_T4x2.ipynb)) that launches a minimal, zero-lag browser UI saturating **both Kaggle T4 GPUs (`cuda:0` + `cuda:1`)** with hardware **NVDEC + NVENC** and **4 parallel workers**.

## How to Run on Kaggle
1. Upload `Blurry_Kaggle_T4x2.ipynb` to Kaggle (**Create -> New Notebook -> File -> Import Notebook**).
2. In the right sidebar (**Session options**):
   - **Accelerator:** `GPU T4 x2`
   - **Internet:** `On`
3. Click **Run All**.
4. Open the `https://....trycloudflare.com` URL printed by the last cell in your browser.

## Minimal Controls
- **Pixel Size** (`1` – `40`, default `8`): Resolution-independent mosaic strength (works identically on 720p, 1080p, and 4K — `8` cleanly blurs faces even in 4K, `40` produces massive ultra-chunky blocks).
- **Face Region**:
  - **Face Only**: Exact face corners/contour (jawline, chin, cheeks, forehead — excludes hair, ears, neck).
  - **Full Head**: Exact face + hair + ears + hat cutout (cleanly stops at the neck).
- **Hands (`Off` / `On`)**: When **On**, blurs the **full hand** (palm + all 5 fingers cleanly cut at the wrist with local YCrCb skin-edge snap — zero forearm/background bleed).

## Under the Hood
- **Hardware NVDEC + NVENC (BtbN FFmpeg)**: Unlocks T4 hardware video decode (`-hwaccel cuda`) and hardware encode (`h264_nvenc -preset p1`) instead of slow CPU `libx264`.
- **4 Parallel Workers (2 per T4 GPU)**: Losslessly splits the video at keyframe boundaries (`-c copy`) across 4 concurrent workers with overlapped async decode/encode queues.
- **BiSeNet ResNet-34 (Native PyTorch CUDA FP16)**: Roll-aligned `512×512` batched GPU semantic parsing + 100% GPU temporal smoothing and `F.grid_sample` mask warping.
- **ROI-Only GPU Pixelation**: Uploads & pixelates only the tight face/hand bounding boxes (30× less PCIe bandwidth on 4K).
