"""Blurry local web app. Run: python app.py  ->  http://127.0.0.1:7860
A small FastAPI backend around the same pipeline the CLI uses (anonymize.py); the UI lives in static/."""
import os
os.environ["MPLBACKEND"] = "Agg"

import base64
import hmac
import shutil
import threading
import time
import traceback
import uuid
from pathlib import Path

import cv2
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import anonymize as A

UPLOADS = A.ROOT / "uploads"
OUT_DIR = A.ROOT / "outputs"
STATIC = A.ROOT / "static"
for d in (UPLOADS, OUT_DIR):
    d.mkdir(exist_ok=True)

app = FastAPI(title="Blurry")
videos = {}            # video id -> {"path", "name", ...info}
jobs = {}              # job id -> {"progress", "message", "done", "error", "stats", "output"}
cpu_lock = threading.Lock()      # one full-video job at a time on a laptop CPU
preview_lock = threading.Lock()  # previews are quick and can run while a job renders


@app.middleware("http")
async def optional_basic_auth(request, call_next):
    credentials = os.environ.get("BLURRY_AUTH")
    if credentials:
        expected = "Basic " + base64.b64encode(credentials.encode("utf-8")).decode("ascii")
        supplied = request.headers.get("authorization", "")
        if not hmac.compare_digest(supplied, expected):
            return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="Blurry"'})
    return await call_next(request)


class Settings(BaseModel):
    effect: str = "pixelate"
    block_size: float = 10
    blur_strength: float = 6
    color: str = "#000000"
    sticker: str | None = None
    margin: float = 25
    feather: float = 6
    pad_frames: int = 2
    crf: int = 18
    mask: str = "face"
    edge_margin_px: float = 6
    hands: bool = False
    hand_shape: str = "full"


class Req(BaseModel):
    video_id: str
    settings: Settings


def jpeg_data_url(img, max_w=960):
    if img.shape[1] > max_w:
        img = cv2.resize(img, (max_w, int(img.shape[0] * max_w / img.shape[1])), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return "data:image/jpeg;base64," + base64.b64encode(buf).decode()


def get_video(vid):
    if vid not in videos:
        raise HTTPException(404, "Video not found - please upload it again.")
    return videos[vid]


def to_settings(s: Settings):
    d = s.model_dump()
    if not d["sticker"] or not Path(d["sticker"]).exists():
        d["sticker"] = str(A.ensure_default_sticker())
    A.save_config(d)  # remember last-used settings
    return d


@app.get("/api/config")
def config():
    return {"settings": A.load_config(), "defaults": A.DEFAULTS, "effects": A.EFFECTS}


@app.post("/api/upload")
def upload(file: UploadFile = File(...)):
    ext = Path(file.filename or "video.mp4").suffix.lower()
    if ext not in A.VIDEO_EXTS:
        raise HTTPException(400, f"Unsupported file type {ext}. Use one of: {', '.join(sorted(A.VIDEO_EXTS))}")
    vid = uuid.uuid4().hex[:12]
    path = UPLOADS / f"{vid}{ext}"
    with open(path, "wb") as f:
        shutil.copyfileobj(file.file, f, 1024 * 1024)
    try:
        fps, n, w, h = A.video_info(path)
    except RuntimeError as e:
        path.unlink(missing_ok=True)
        raise HTTPException(400, str(e))
    videos[vid] = {"path": str(path), "name": Path(file.filename).stem, "fps": fps, "frames": n,
                   "width": w, "height": h, "duration": n / fps if fps else 0}
    return {"video_id": vid, **videos[vid]}


@app.post("/api/sticker")
def sticker(file: UploadFile = File(...)):
    dst = A.ROOT / "assets" / f"user_{uuid.uuid4().hex[:8]}.png"
    dst.parent.mkdir(exist_ok=True)
    with open(dst, "wb") as f:
        shutil.copyfileobj(file.file, f)
    if cv2.imread(str(dst), cv2.IMREAD_UNCHANGED) is None:
        dst.unlink()
        raise HTTPException(400, "That file isn't a readable PNG image.")
    return {"path": str(dst)}


@app.get("/api/sticker-image")
def sticker_image(path: str = ""):
    p = Path(path).resolve() if path else Path(A.ensure_default_sticker()).resolve()
    if p.parent != (A.ROOT / "assets").resolve() or not p.exists():
        p = Path(A.ensure_default_sticker()).resolve()
    return FileResponse(p, media_type="image/png")


@app.post("/api/preview")
def preview(req: Req):
    try:
        v = get_video(req.video_id)
        s = to_settings(req.settings)
        t = time.time()
        with preview_lock:
            samples = A.preview_samples(v["path"])
            after = A.preview(v["path"], s)
        return {"ms": int((time.time() - t) * 1000), "frames": [
            {"index": idx, "time": idx / v["fps"], "face": bool(faces),
             "before": jpeg_data_url(frame), "after": jpeg_data_url(img)}
            for (idx, frame, faces), img in zip(samples, after)]}
    except HTTPException:
        traceback.print_exc()
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc


def run_job(jid, v, s):
    job = jobs[jid]
    stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in v["name"])[:60] or "video"
    out = OUT_DIR / f"{stem}_{s['effect']}_{time.strftime('%Y%m%d-%H%M%S')}.mp4"

    def progress(f, msg):
        job.update(progress=round(f, 4), message=msg)

    try:
        with cpu_lock:
            stats = A.process_video(v["path"], out, s, progress=progress, log=print,
                                    track_path=OUT_DIR / f"{Path(v['path']).stem}.track.json")
        stats.pop("data", None)
        job.update(done=True, progress=1.0, message="Done", stats=stats, output=out.name)
    except A.NoFaceError as e:
        traceback.print_exc()
        job.update(done=True, error=f"{type(e).__name__}: {e}")
    except Exception as e:  # surface anything unexpected in the UI
        traceback.print_exc()
        job.update(done=True, error=f"{type(e).__name__}: {e}")


@app.post("/api/process")
def process(req: Req):
    try:
        v = get_video(req.video_id)
        s = to_settings(req.settings)
        jid = uuid.uuid4().hex[:12]
        jobs[jid] = {"progress": 0.0, "message": "Starting...", "done": False, "error": None,
                     "stats": None, "output": None}
        threading.Thread(target=run_job, args=(jid, v, s), daemon=True).start()
        return {"job_id": jid}
    except HTTPException:
        traceback.print_exc()
        raise
    except Exception as exc:
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"{type(exc).__name__}: {exc}") from exc


@app.get("/api/job/{jid}")
def job(jid: str):
    if jid not in jobs:
        raise HTTPException(404, "Unknown job")
    return jobs[jid]


@app.get("/outputs/{name}")
def output(name: str, download: int = 0):
    path = (OUT_DIR / name).resolve()
    if path.parent != OUT_DIR.resolve() or not path.exists():
        raise HTTPException(404)
    return FileResponse(path, media_type="video/mp4", filename=name if download else None)


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")

if __name__ == "__main__":
    print("Blurry is running at http://127.0.0.1:7860  (Ctrl+C to stop)")
    uvicorn.run(app, host="127.0.0.1", port=7860, log_level="warning")
