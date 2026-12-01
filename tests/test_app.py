from __future__ import annotations

import io
import unittest

import cv2
import numpy as np

from app import app
from waste_classifier import WasteClassifier


class FakeTFLiteInterpreter:
    def __init__(self) -> None:
        self.input = None

    def set_tensor(self, _index: int, value: np.ndarray) -> None:
        self.input = value

    def invoke(self) -> None:
        pass

    def get_tensor(self, _index: int) -> np.ndarray:
        return np.array([[0.82, 0.1, 0.05, 0.03]], dtype=np.float32)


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

    def test_tflite_prediction_maps_model_labels_to_app_order(self) -> None:
        classifier = WasteClassifier()
        classifier._load_attempted = True
        classifier._interpreter = FakeTFLiteInterpreter()
        classifier._interpreter_input_index = 0
        classifier._interpreter_output_index = 1
        classifier._model_labels = ("glass", "metal", "organic", "plastic")

        ok, encoded = cv2.imencode(".png", np.full((96, 128, 3), 120, dtype=np.uint8))
        self.assertTrue(ok)
        result = classifier.predict(encoded.tobytes())

        self.assertEqual(result["label"], "glass")
        self.assertEqual(result["mode"], "trained-model")
        self.assertEqual(result["top_predictions"][0]["label"], "glass")


if __name__ == "__main__":
    unittest.main()
