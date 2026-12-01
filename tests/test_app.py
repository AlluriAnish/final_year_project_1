from __future__ import annotations

import io
import unittest

import cv2
import numpy as np

from app import app


class WasteAppTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = app.test_client()

    def test_homepage_renders(self) -> None:
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"Identify material", response.data)

    def test_health_reports_four_classes(self) -> None:
        response = self.client.get("/api/health")
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json["classes"], ["plastic", "metal", "glass", "organic"])

    def test_prediction_accepts_image(self) -> None:
        ok, encoded = cv2.imencode(".png", np.full((96, 96, 3), (40, 130, 220), dtype=np.uint8))
        self.assertTrue(ok)
        response = self.client.post(
            "/api/predict",
            data={"image": (io.BytesIO(encoded.tobytes()), "sample.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 200)
        self.assertIn(response.json["label"], {"plastic", "metal", "glass", "organic"})

    def test_prediction_rejects_non_image(self) -> None:
        response = self.client.post(
            "/api/predict",
            data={"image": (io.BytesIO(b"not an image"), "sample.png")},
            content_type="multipart/form-data",
        )
        self.assertEqual(response.status_code, 400)

    def test_prediction_requires_image(self) -> None:
        response = self.client.post("/api/predict", data={})
        self.assertEqual(response.status_code, 400)


if __name__ == "__main__":
    unittest.main()
