"""Optional batched CUDA face detection using facenet-pytorch's MTCNN."""
import os
os.environ["MPLBACKEND"] = "Agg"

import hashlib
import multiprocessing as mp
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


def configured_gpu_count():
    raw = os.environ.get("BLURRY_GPUS", "2")
    try:
        limit = int(raw)
    except ValueError as exc:
        raise ValueError("BLURRY_GPUS must be a non-negative integer") from exc
    if limit < 0:
        raise ValueError("BLURRY_GPUS must be a non-negative integer")
    return min(cuda_device_count(), limit)


def _weight_path(name, package_data=None):
    WEIGHTS.mkdir(parents=True, exist_ok=True)
    expected = ASSETS[name]

    def matches(path):
        if not path.is_file():
            return False
        content = path.read_bytes()
        digest = hashlib.sha1(b"blob " + str(len(content)).encode() + b"\0" + content).hexdigest()
        return digest == expected

    packaged_path = package_data / name if package_data is not None else None
    if packaged_path is not None and matches(packaged_path):
        return packaged_path

    path = WEIGHTS / name
    if matches(path):
        return path
    path.unlink(missing_ok=True)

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
            from facenet_pytorch.models import mtcnn as mtcnn_module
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
        self.package_data = Path(mtcnn_module.__file__).resolve().parents[1] / "data"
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
        state = self.torch.load(_weight_path(filename, self.package_data),
                                map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        return model.eval().to(self.device)

    def detect_batch(self, frames):
        if not frames:
            return []
        results = []
        with self.torch.inference_mode():
            for frame in frames:
                h, w = frame.shape[:2]
                scale = min(1.0, 960 / max(h, w))
                small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) \
                    if scale < 1 else frame
                sx, sy = small.shape[1] / w, small.shape[0] / h
                rgb = np.ascontiguousarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB))
                batch_boxes, batch_points = self.detect_face(
                    rgb, 12, self.pnet, self.rnet, self.onet, (0.6, 0.7, 0.7), 0.709, self.device,
                )
                frame_boxes = batch_boxes[0] if len(batch_boxes) else None
                frame_points = batch_points[0] if len(batch_points) else None
                detections = []
                if frame_boxes is not None and len(frame_boxes):
                    for box, landmarks in zip(frame_boxes, frame_points):
                        x0, y0, x1, y1, score = map(float, box[:5])
                        x0, x1 = max(0.0, x0 / sx), min(w, x1 / sx)
                        y0, y1 = max(0.0, y0 / sy), min(h, y1 / sy)
                        if x1 <= x0 or y1 <= y0:
                            continue
                        eyes = sorted(([float(p[0]) / sx, float(p[1]) / sy] for p in landmarks[:2]),
                                      key=lambda point: point[0])
                        top = max(0.0, y0 - 0.25 * (y1 - y0))
                        detections.append({
                            "pts": [[x0, top], [x1, top], [x1, y1], [x0, y1]],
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


def _detect_with_oom_retry(detector, frames, batch_size):
    results = []
    offset = 0
    current_size = batch_size
    while offset < len(frames):
        size = min(current_size, len(frames) - offset)
        try:
            results.extend(detector.detect_batch(frames[offset:offset + size]))
        except RuntimeError as exc:
            if "out of memory" not in str(exc).lower() or size <= 1:
                raise
            detector.torch.cuda.empty_cache()
            current_size = max(1, size // 2)
            continue
        offset += size
    return results, current_size


def _detect_chunk(video_path, start, stop, is_last, gpu_id, batch_size, output_queue):
    cap = None
    detector = None
    try:
        cv2.setNumThreads(1)
        detector = CudaDetector(gpu_id)
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video: {video_path}")
        for _ in range(start):
            if not cap.grab():
                break
        index = start
        while is_last or index < stop:
            batch_start = index
            batch = []
            while (is_last or index < stop) and len(batch) < batch_size:
                ok, frame = cap.read()
                if not ok:
                    break
                batch.append(frame)
                index += 1
            if not batch:
                break
            detections, batch_size = _detect_with_oom_retry(detector, batch, batch_size)
            output_queue.put(("batch", gpu_id, batch_start, detections))
        output_queue.put(("done", gpu_id, index, None))
    except Exception:
        output_queue.put(("error", gpu_id, start, traceback.format_exc()))
    finally:
        if cap is not None:
            cap.release()
        if detector is not None:
            detector.close()


def _frame_chunks(frame_count, worker_count):
    chunk_size = (frame_count + worker_count - 1) // worker_count
    return [(index * chunk_size, min(frame_count, (index + 1) * chunk_size))
            for index in range(worker_count)]


def _ordered_frames(results):
    if not results:
        return []
    frame_total = max(results) + 1
    missing = [index for index in range(frame_total) if index not in results]
    if missing:
        raise RuntimeError(f"CUDA detection returned a gap starting at frame {missing[0]}")
    return [results[index] for index in range(frame_total)]


def detect_video_multi(video_path, frame_count, progress, batch_size=8):
    progress = progress or (lambda fraction, message: None)
    if frame_count <= 0:
        return []
    device_count = min(configured_gpu_count(), frame_count)
    if device_count <= 1:
        raise RuntimeError("Multi-GPU detection requires at least two configured CUDA devices")
    context = mp.get_context("spawn")
    output_queue = context.Queue()
    chunks = _frame_chunks(frame_count, device_count)
    processes = [
        context.Process(target=_detect_chunk,
                        args=(video_path, start, stop, gpu_id == device_count - 1,
                              gpu_id, batch_size, output_queue))
        for gpu_id, (start, stop) in enumerate(chunks)
    ]
    results = {}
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
                frame_index = index + offset
                if frame_index in results:
                    raise RuntimeError(f"CUDA workers returned duplicate frame {frame_index}")
                results[frame_index] = detections
            completed[gpu_id] += len(payload)
            progress(min(sum(completed) / max(frame_count, 1), 1.0),
                     f"Detecting faces {sum(completed)}/{frame_count} on {device_count} GPUs")

        for process in processes:
            process.join()
        frames = _ordered_frames(results)
        frame_total = len(frames)
        progress(1.0, f"Detecting faces {frame_total}/{frame_total} on {device_count} GPUs")
        return frames
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join()
        output_queue.close()