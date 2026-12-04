import base64
import os
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
from starlette.requests import Request
from starlette.responses import Response

import anonymize as A
import app as app_module
import gpu_backend as G
from tools.run_tests import test_model_urls


class RuntimeTests(unittest.TestCase):
    def test_model_urls_cover_literal_assets(self):
        test_model_urls()

    def test_file_signature_detects_subsecond_modifications(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "video.mp4"
            path.write_bytes(b"video")
            first = A.file_signature(path)
            stat = os.stat(path)
            os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns + 100_000_000))
            second = A.file_signature(path)

        self.assertEqual(first["size"], second["size"])
        self.assertNotEqual(first, second)

    def test_unknown_model_lists_known_assets(self):
        with self.assertRaisesRegex(KeyError, "Known model names"):
            A.model_path("not-" + "a-model.tflite")

    def test_encoder_falls_back_when_nvenc_probe_fails(self):
        with patch.dict(os.environ, {"BLURRY_ENCODER": "auto"}), \
                patch.object(A, "_nvenc_probe", return_value=(False, "no CUDA device")):
            self.assertEqual(A.video_encoder("cuda", 18, 64, 64),
                             ("libx264", ["-crf", "18", "-preset", "veryfast"]))

    def test_encoder_manual_cpu_selection_skips_probe(self):
        with patch.dict(os.environ, {"BLURRY_ENCODER": "libx264"}), \
                patch.object(A, "_nvenc_probe") as probe:
            self.assertEqual(A.video_encoder("cuda", 18, 64, 64),
                             ("libx264", ["-crf", "18", "-preset", "veryfast"]))
            probe.assert_not_called()

    def test_progress_callback_never_decreases(self):
        values = []
        report = A.monotonic_progress_callback(lambda fraction, message: values.append(fraction))
        for value in (0.3, 0.6, 0.2, 0.95, 1.2):
            report(value, "stage")
        self.assertEqual(values, [0.3, 0.6, 0.6, 0.95, 1.0])

    def test_timing_names_cover_requested_stages(self):
        self.assertEqual(set(A._stage_timing_names()), {
            "face_detection", "hand_detection", "tracking", "rendering", "encode", "audio_mux",
        })

    def test_gpu_chunk_order_and_gap_detection(self):
        self.assertEqual(G._frame_chunks(10, 2), [(0, 5), (5, 10)])
        self.assertEqual(G._ordered_frames({2: "c", 0: "a", 1: "b"}), ["a", "b", "c"])
        self.assertEqual(G._ordered_frames({0: "a", 1: "b"}), ["a", "b"])
        with self.assertRaisesRegex(RuntimeError, "gap starting at frame 1"):
            G._ordered_frames({0: "a", 2: "c"})

    def test_cuda_oom_reduces_batch_size(self):
        class FakeCuda:
            @staticmethod
            def empty_cache():
                return None

        class FakeTorch:
            cuda = FakeCuda()

        class FakeDetector:
            torch = FakeTorch()

            @staticmethod
            def detect_batch(frames):
                if len(frames) > 2:
                    raise RuntimeError("CUDA out of memory")
                return [[frame] for frame in frames]

        results, final_batch = G._detect_with_oom_retry(FakeDetector(), list(range(8)), 8)
        self.assertEqual(results, [[frame] for frame in range(8)])
        self.assertEqual(final_batch, 2)


class AuthTests(unittest.IsolatedAsyncioTestCase):
    async def test_basic_auth_guards_all_requests_when_configured(self):
        async def call_next(request):
            return Response(status_code=200)

        def make_request(authorization=""):
            return Request({
                "type": "http", "http_version": "1.1", "method": "GET", "scheme": "http",
                "path": "/outputs/file.mp4", "raw_path": b"/outputs/file.mp4", "query_string": b"",
                "root_path": "", "headers": [(b"authorization", authorization.encode())] if authorization else [],
                "client": ("127.0.0.1", 1), "server": ("127.0.0.1", 7860),
            })

        with patch.dict(os.environ, {"BLURRY_AUTH": "user:password"}):
            denied = await app_module.optional_basic_auth(make_request(), call_next)
            token = base64.b64encode(b"user:password").decode("ascii")
            allowed = await app_module.optional_basic_auth(make_request(f"Basic {token}"), call_next)
        self.assertEqual(denied.status_code, 401)
        self.assertIn("WWW-Authenticate", denied.headers)
        self.assertEqual(allowed.status_code, 200)


class CudaTests(unittest.TestCase):
    def test_ragged_face_counts_and_inference_mode(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is not installed")
        if not torch.cuda.is_available():
            self.skipTest("CUDA is unavailable")

        detector = G.CudaDetector.__new__(G.CudaDetector)
        detector.torch = torch
        detector.device = torch.device("cuda:0")
        detector.pnet = detector.rnet = detector.onet = object()

        def fake_detect_face(image, *args):
            self.assertTrue(torch.is_inference_mode_enabled())
            count = int(image[0, 0, 0])
            boxes = np.tile(np.array([[10, 16, 50, 48, 0.9]], dtype=np.float32), (count, 1))
            points = np.zeros((count, 5, 2), dtype=np.float32)
            if count:
                points[:, 0, 0] = 40
                points[:, 1, 0] = 20
            return [boxes], [points]

        detector.detect_face = fake_detect_face
        frames = [np.full((64, 64, 3), value, dtype=np.uint8) for value in (0, 1, 2)]
        result = detector.detect_batch(frames)
        self.assertEqual([len(frame_faces) for frame_faces in result], [0, 1, 2])
        self.assertEqual(result[1][0]["eyes"], [[20.0, 0.0], [40.0, 0.0]])
        self.assertEqual(result[1][0]["pts"][0][1], 8.0)


if __name__ == "__main__":
    unittest.main()