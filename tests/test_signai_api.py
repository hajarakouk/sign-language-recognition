import unittest
from pathlib import Path
from unittest.mock import patch

import cv2
import httpx
import numpy as np

from api import main
from api.translation import TRANSLATIONS


class SignAIAPITests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=main.app), base_url="http://test")
        self.addAsyncCleanup(self.client.aclose)

    async def test_upload_uses_the_existing_pipeline_and_translates_result(self):
        root = Path(__file__).resolve().parents[1]
        response = await self.client.get("/health")
        self.assertEqual(response.json(), {"status": "ok"})
        with patch.dict("os.environ", {"ASL_MAX_DISTANCE": ""}):
            with (root / "data/hello/clip_02.mp4").open("rb") as clip:
                response = await self.client.post(
                    "/predict", data={"output_language": "fr"},
                    files={"video": ("hello.mp4", clip, "video/mp4")},
                )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["label"], "hello")
        self.assertEqual(response.json()["text"], "Bonjour")
        self.assertEqual(response.json()["output_language"], "fr")
        labels = {item.label for item in main.get_templates()}
        self.assertEqual(set(TRANSLATIONS), labels | {"unknown"})

    async def test_unreadable_video_returns_422(self):
        response = await self.client.post("/predict", files={"video": ("bad.mp4", b"invalid")})
        self.assertEqual(response.status_code, 422)

    async def test_oversized_upload_is_rejected(self):
        with patch.object(main, "MAX_UPLOAD_BYTES", 4):
            response = await self.client.post("/predict", files={"video": ("big.mp4", b"12345")})
        self.assertEqual(response.status_code, 413)

    async def test_clip_with_no_hands_returns_unknown_without_a_distance(self):
        import tempfile

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "blank.mp4"
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 15, (160, 120))
            self.assertTrue(writer.isOpened())
            try:
                writer.write(np.zeros((120, 160, 3), dtype=np.uint8))
            finally:
                writer.release()
            with path.open("rb") as clip:
                response = await self.client.post("/predict", files={"video": ("blank.mp4", clip)})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["label"], "unknown")
        self.assertIsNone(response.json()["distance"])
