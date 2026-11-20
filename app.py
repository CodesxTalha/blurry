"""Minimal local UI for Blurry. Run: python app.py  ->  http://127.0.0.1:7860"""
import shutil
import time
from pathlib import Path

import cv2
import gradio as gr

import anonymize as A

OUT_DIR = A.ROOT / "outputs"


def settings_from(effect, margin, block, blur, color, sticker):
    cfg = A.load_config()
    sticker_path = sticker if sticker else cfg.get("sticker") or str(A.DEFAULT_STICKER)
    if sticker and Path(sticker).exists():  # keep uploaded stickers around for next time
        dst = A.ROOT / "assets" / ("user_" + Path(sticker).name)
        dst.parent.mkdir(exist_ok=True)
        if Path(sticker).resolve() != dst.resolve():
            shutil.copy(sticker, dst)
        sticker_path = str(dst)
    s = {"effect": effect, "margin": margin, "block_size": block, "blur_strength": blur,
         "color": color, "sticker": sticker_path}
    A.save_config(s)
    return s


def on_effect(effect):
    return [gr.update(visible=effect == e) for e in ("pixelate", "blur", "solid", "sticker")]


def do_preview(video, *args):
    if not video:
        raise gr.Error("Upload a video first.")
    imgs = A.preview(video, settings_from(*args))
    return [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in imgs]


def do_process(video, *args, progress=gr.Progress()):
    if not video:
        raise gr.Error("Upload a video first.")
    s = settings_from(*args)
    OUT_DIR.mkdir(exist_ok=True)
    out = OUT_DIR / f"{Path(video).stem}_{s['effect']}_{time.strftime('%H%M%S')}.mp4"
    try:
        stats = A.process_video(video, out, s, progress=lambda f, m: progress(f, desc=m),
                                track_path=OUT_DIR / (Path(video).stem + ".track.json"))
    except A.NoFaceError as e:
        return None, None, str(e)
    return str(out), str(out), stats["status"]


def build():
    cfg = A.load_config()
    A.ensure_default_sticker()
    with gr.Blocks(title="Blurry - face anonymizer") as demo:
        gr.Markdown("## Blurry - face anonymizer (runs locally, CPU only)")
        with gr.Row():
            with gr.Column():
                video = gr.Video(label="Upload video", sources=["upload"])
                effect = gr.Dropdown(A.EFFECTS, value=cfg["effect"], label="Effect")
                block = gr.Slider(3, 40, value=cfg["block_size"], step=1,
                                  label="Block size (% of face width)",
                                  visible=cfg["effect"] == "pixelate")
                blur = gr.Slider(1, 10, value=cfg["blur_strength"], step=0.5, label="Blur strength",
                                 visible=cfg["effect"] == "blur")
                color = gr.ColorPicker(value=cfg["color"], label="Fill color",
                                       visible=cfg["effect"] == "solid")
                sticker = gr.File(label="Sticker PNG (optional, default: plain circle)",
                                  file_types=[".png"], type="filepath",
                                  visible=cfg["effect"] == "sticker")
                margin = gr.Slider(0, 100, value=cfg["margin"], step=1, label="Safety margin (%)")
                with gr.Row():
                    preview_btn = gr.Button("Preview")
                    process_btn = gr.Button("Process video", variant="primary")
            with gr.Column():
                gallery = gr.Gallery(label="Preview (start / middle / end)", columns=3, height="auto")
                result = gr.Video(label="Result")
                download = gr.File(label="Download")
                status = gr.Textbox(label="Status", interactive=False)

        inputs = [effect, margin, block, blur, color, sticker]
        effect.change(on_effect, effect, [block, blur, color, sticker])
        preview_btn.click(do_preview, [video] + inputs, gallery)
        process_btn.click(do_process, [video] + inputs, [result, download, status])
    return demo


if __name__ == "__main__":
    build().launch(server_name="127.0.0.1", server_port=7860, share=False)
