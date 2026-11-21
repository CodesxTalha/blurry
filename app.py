"""Local UI for Blurry. Run: python app.py  ->  http://127.0.0.1:7860
Same pipeline as the CLI (anonymize.py); this file only wires up the controls."""
import shutil
import time
from pathlib import Path

import cv2
import gradio as gr

import anonymize as A

OUT_DIR = A.ROOT / "outputs"
SETTING_KEYS = ["effect", "block_size", "blur_strength", "color", "sticker",
                "margin", "feather", "pad_frames", "crf"]


def make_settings(effect, block, blur, color, sticker, margin, feather, pad, crf):
    sticker_path = A.load_config().get("sticker") or str(A.DEFAULT_STICKER)
    if sticker and Path(sticker).exists():  # keep an uploaded sticker around for next time
        dst = A.ROOT / "assets" / ("user_" + Path(sticker).name)
        dst.parent.mkdir(exist_ok=True)
        if Path(sticker).resolve() != dst.resolve():
            shutil.copy(sticker, dst)
        sticker_path = str(dst)
    s = dict(zip(SETTING_KEYS, [effect, block, blur, color, sticker_path, margin, feather,
                                int(pad), int(crf)]))
    A.save_config(s)  # remember last-used settings
    return s


def on_effect(effect):
    return [gr.update(visible=effect == e) for e in ("pixelate", "blur", "solid", "sticker")]


def do_preview(video, *args):
    if not video:
        return None, "Upload a video first."
    t = time.time()
    imgs = A.preview(video, make_settings(*args))
    missing = sum(1 for _, _, faces in A.preview_samples(video) if not faces)
    note = f" - no face found in {missing} sample frame(s)" if missing else ""
    return ([cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in imgs],
            f"Preview ready ({time.time() - t:.1f} s){note}")


def do_process(video, *args, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video first.")
    s = make_settings(*args)
    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / f"{Path(video).stem}_{s['effect']}_{time.strftime('%Y%m%d-%H%M%S')}.mp4"
    try:
        stats = A.process_video(video, out, s, progress=lambda f, m: progress(f, desc=m),
                                track_path=OUT_DIR / (Path(video).stem + ".track.json"))
    except A.NoFaceError as e:
        return None, None, str(e)
    status = stats["status"] + (" (reused face track)" if stats["cached"] else "")
    return str(out), str(out), status


def do_reset():
    d = A.DEFAULTS
    return [d["effect"], d["block_size"], d["blur_strength"], d["color"], None, d["margin"],
            d["feather"], d["pad_frames"], d["crf"]]


def build():
    cfg = A.load_config()
    A.ensure_default_sticker()
    eff = cfg["effect"]
    with gr.Blocks(title="Blurry - face anonymizer") as demo:
        gr.Markdown("## Blurry - face anonymizer\nRuns locally on the CPU. Nothing is uploaded anywhere.")
        with gr.Row():
            with gr.Column(scale=1):
                video = gr.Video(label="Your video", sources=["upload"])
                effect = gr.Dropdown(A.EFFECTS, value=eff, label="Effect")
                block = gr.Slider(2, 40, value=cfg["block_size"], step=1, visible=eff == "pixelate",
                                  label="Pixel size (% of face width; bigger = chunkier; under ~10% faces may stay recognizable)")
                blur = gr.Slider(1, 10, value=cfg["blur_strength"], step=0.5, visible=eff == "blur",
                                 label="Blur strength")
                color = gr.ColorPicker(value=cfg["color"], label="Fill color", visible=eff == "solid")
                sticker = gr.File(label="Sticker PNG (optional; default is a plain circle)",
                                  file_types=[".png"], type="filepath", visible=eff == "sticker")
                feather = gr.Slider(0, 30, value=cfg["feather"], step=1,
                                    label="Border blur (soft edge, % of face size; 0 = hard edge)")
                margin = gr.Slider(0, 100, value=cfg["margin"], step=1,
                                   label="Safety margin (% bigger than the face)")
                with gr.Accordion("Advanced", open=False):
                    pad = gr.Slider(0, 6, value=cfg["pad_frames"], step=1,
                                    label="Motion padding (also cover the face position +-N frames)")
                    crf = gr.Slider(14, 28, value=cfg["crf"], step=1,
                                    label="Output quality (lower = better quality, bigger file)")
                    reset = gr.Button("Reset settings to defaults", size="sm")
                with gr.Row():
                    preview_btn = gr.Button("Preview")
                    process_btn = gr.Button("Process video", variant="primary")
            with gr.Column(scale=1):
                gallery = gr.Gallery(label="Preview: start / middle / end", columns=3, height="auto")
                preview_status = gr.Markdown()
                result = gr.Video(label="Result")
                download = gr.File(label="Download")
                status = gr.Textbox(label="Status", interactive=False)

        settings = [effect, block, blur, color, sticker, margin, feather, pad, crf]
        effect.change(on_effect, effect, [block, blur, color, sticker])
        preview_btn.click(do_preview, [video] + settings, [gallery, preview_status])
        # Live preview: re-render the sample frames whenever a setting changes (fast, cached).
        video.change(do_preview, [video] + settings, [gallery, preview_status])
        for c in (effect, color, sticker):
            c.change(do_preview, [video] + settings, [gallery, preview_status])
        for c in (block, blur, feather, margin):
            c.release(do_preview, [video] + settings, [gallery, preview_status])
        process_btn.click(do_process, [video] + settings, [result, download, status])
        reset.click(do_reset, None, settings)
    return demo


if __name__ == "__main__":
    build().launch(server_name="127.0.0.1", server_port=7860, share=False)
