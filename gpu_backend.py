"""Optional batched CUDA face detection using facenet-pytorch's MTCNN."""
import hashlib
import multiprocessing as mp
import os
import queue
import traceback
import urllib.request
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent
WEIGHTS = ROOT / "models" / "mtcnn"
SOURCE = "787da06156087cd6b616fe6608213722bddc30cd"
ASSETS = {
    "pnet.pt": "b41187335aa7bb5e53316ed05deed497d07ce185",
    "rnet.pt": "e7dddc4f275ee01f74dbb1fd3a1185cbba32c09d",
    "onet.pt": "367bdbe6e3e9aea53873b0515bfb554d7aca6182",
}


def cuda_device_count():
    try:
        import torch
    except ImportError:
        return 0
    return torch.cuda.device_count() if torch.cuda.is_available() else 0


def _weight_path(name):
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    path = WEIGHTS / name
    expected = ASSETS[name]
    if path.exists():
        content = path.read_bytes()
        digest = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
        if digest == expected:
            return path
        path.unlink()

    url = f"https://raw.githubusercontent.com/timesler/facenet-pytorch/{SOURCE}/data/{name}"
    temporary_path = WEIGHTS / f".{name}.{os.getpid()}.part"
    try:
        with urllib.request.urlopen(url, timeout=60) as response:
            content = response.read()
        digest = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
        if digest != expected:
            raise RuntimeError("downloaded checkpoint failed its integrity check")
        temporary_path.write_bytes(content)
        os.replace(temporary_path, path)
    except Exception as exc:
        temporary_path.unlink(missing_ok=True)
        raise RuntimeError(f"Could not download MTCNN weight {name} into {WEIGHTS}: {exc}") from exc
    return path


class CudaDetector:
    def __init__(self, gpu_id=0):
        try:
            import torch
            from facenet_pytorch.models.mtcnn import ONet, PNet, RNet
        except ImportError as exc:
            raise RuntimeError(
                "CUDA face detection requires CUDA-enabled PyTorch and facenet-pytorch; "
                "install the GPU requirements after installing matching torch/torchvision."
            ) from exc
        if not torch.cuda.is_available() or gpu_id >= torch.cuda.device_count():
            raise RuntimeError(f"CUDA device {gpu_id} is not available")

        self.torch = torch
        self.device = torch.device(f"cuda:{gpu_id}")
        torch.cuda.set_device(self.device)
        try:
            self.pnet = self._load(PNet, "pnet.pt")
            self.rnet = self._load(RNet, "rnet.pt")
            self.onet = self._load(ONet, "onet.pt")
            from facenet_pytorch.models.utils.detect_face import detect_face
            self.detect_face = detect_face
        except Exception as exc:
            raise RuntimeError(f"Could not initialize the CUDA MTCNN detector: {exc}") from exc

    def _load(self, model_type, filename):
        model = model_type(pretrained=False)
        state = self.torch.load(_weight_path(filename), map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        return model.eval().to(self.device)

    def detect_batch(self, frames):
        if not frames:
            return []
        rgb_batch, scales = [], []
        for frame in frames:
            h, w = frame.shape[:2]
            scale = min(1.0, 960 / max(h, w))
            small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) \
                if scale < 1 else frame
            sx, sy = small.shape[1] / w, small.shape[0] / h
            rgb_batch.append(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
            scales.append((sx, sy))

        boxes, points = self.detect_face(
            np.ascontiguousarray(np.stack(rgb_batch)), 12, self.pnet, self.rnet, self.onet,
            (0.6, 0.7, 0.7), 0.709, self.device,
        )
        results = []
        for index, (frame_boxes, frame_points) in enumerate(zip(boxes, points)):
            detections = []
            if frame_boxes is not None and len(frame_boxes):
                sx, sy = scales[index]
                for box, landmarks in zip(frame_boxes, frame_points):
                    x0, y0, x1, y1, score = map(float, box[:5])
                    x0, x1 = max(0.0, x0 / sx), min(frames[index].shape[1], x1 / sx)
                    y0, y1 = max(0.0, y0 / sy), min(frames[index].shape[0], y1 / sy)
                    if x1 <= x0 or y1 <= y0:
                        continue
                    eyes = [[float(p[0]) / sx, float(p[1]) / sy] for p in landmarks[:2]]
                    detections.append({
                        "pts": [[x0, y0], [x1, y0], [x1, y1], [x0, y1]],
                        "eyes": eyes,
                        "conf": score,
                        "src": "cuda_mtcnn",
                    })
            results.append(detections)
        return results

    def __call__(self, frame, ts_ms=0):
        return self.detect_batch([frame])[0]

    def close(self):
        self.pnet = self.rnet = self.onet = None
        self.torch.cuda.empty_cache()


def _detect_chunk(video_path, start, stop, gpu_id, batch_size, output_queue):
    cap = None
    detector = None
    try:
        cv2.setNumThreads(1)
        detector = CudaDetector(gpu_id)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        index = start
        while index < stop:
            batch_start = index
            batch = []
            while index < stop and len(batch) < batch_size:
                ok, frame = cap.read()
                if not ok:
                    break
                batch.append(frame)
                index += 1
            if not batch:
                break
            output_queue.put(("batch", gpu_id, batch_start, detector.detect_batch(batch)))
        output_queue.put(("done", gpu_id, stop, None))
    except Exception:
        output_queue.put(("error", gpu_id, start, traceback.format_exc()))
    finally:
        if cap is not None:
            cap.release()
        if detector is not None:
            detector.close()


def detect_video_multi(video_path, frame_count, progress, batch_size=8):
    progress = progress or (lambda fraction, message: None)
    device_count = min(cuda_device_count(), frame_count)
    context = mp.get_context("spawn")
    output_queue = context.Queue()
    chunk_size = (frame_count + device_count - 1) // device_count
    chunks = [(i * chunk_size, min(frame_count, (i + 1) * chunk_size)) for i in range(device_count)]
    processes = [
        context.Process(target=_detect_chunk, args=(video_path, start, stop, gpu_id, batch_size, output_queue))
        for gpu_id, (start, stop) in enumerate(chunks)
    ]
    results = [None] * frame_count
    completed = [0] * device_count
    finished = 0

    try:
        for process in processes:
            process.start()
        while finished < device_count:
            try:
                kind, gpu_id, index, payload = output_queue.get(timeout=0.5)
            except queue.Empty:
                failed = [p for p in processes if p.exitcode not in (None, 0)]
                if failed:
                    raise RuntimeError(f"CUDA detection worker exited with code {failed[0].exitcode}")
                continue
            if kind == "error":
                raise RuntimeError(f"CUDA detection failed on GPU {gpu_id}:\n{payload}")
            if kind == "done":
                finished += 1
                continue
            for offset, detections in enumerate(payload):
                results[index + offset] = detections
            completed[gpu_id] += len(payload)
            progress(min(sum(completed) / max(frame_count, 1), 1.0),
                     f"Detecting faces {sum(completed)}/{frame_count} on {device_count} GPUs")

        for process in processes:
            process.join()
        if any(result is None for result in results):
            raise RuntimeError("CUDA detection did not return results for every video frame")
        return results
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join()
        output_queue.close()