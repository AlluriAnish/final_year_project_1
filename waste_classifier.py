from __future__ import annotations

import json
import os
import threading
from pathlib import Path

import cv2
import numpy as np

LABELS = ("plastic", "metal", "glass", "organic")
IMAGE_SIZE = 224
MODEL_DIR = Path(__file__).parent / "models"
DEFAULT_MODEL_PATH = MODEL_DIR / "waste_classifier.keras"
DEFAULT_TFLITE_MODEL_PATH = MODEL_DIR / "waste_classifier.tflite"


class WasteImageError(ValueError):
    """Raised when an uploaded file is not a usable image."""


class WasteClassifier:
    def __init__(self) -> None:
        configured_path = os.environ.get("WASTE_MODEL_PATH")
        if configured_path:
            self.model_path = Path(configured_path)
        elif DEFAULT_MODEL_PATH.is_file():
            self.model_path = DEFAULT_MODEL_PATH
        else:
            self.model_path = DEFAULT_TFLITE_MODEL_PATH
        self._model = None
        self._interpreter = None
        self._interpreter_input_index: int | None = None
        self._interpreter_output_index: int | None = None
        self._model_labels: tuple[str, ...] = LABELS
        self._model_error: str | None = None
        self._load_attempted = False
        self._lock = threading.Lock()
        self._prediction_lock = threading.Lock()

    def status(self) -> dict[str, object]:
        self._load_model()
        model_ready = self._model is not None or self._interpreter is not None
        return {
            "mode": "trained-model" if model_ready else "demo-heuristic",
            "model_ready": model_ready,
            "model_path": str(self.model_path),
            "model_error": self._model_error,
            "classes": list(LABELS),
        }

    def predict(self, image_bytes: bytes) -> dict[str, object]:
        if not image_bytes:
            raise WasteImageError("The uploaded file is empty.")

        buffer = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
        if image is None or image.size == 0:
            raise WasteImageError("That file could not be read as an image.")

        height, width = image.shape[:2]
        if width < 24 or height < 24:
            raise WasteImageError("Use an image at least 24 by 24 pixels.")

        self._load_model()
        if self._interpreter is not None:
            side = min(height, width)
            top = (height - side) // 2
            left = (width - side) // 2
            image = image[top : top + side, left : left + side]

        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (IMAGE_SIZE, IMAGE_SIZE), interpolation=cv2.INTER_AREA)

        if self._interpreter is not None:
            batch = resized[np.newaxis, ...].astype(np.float32)
            with self._prediction_lock:
                self._interpreter.set_tensor(self._interpreter_input_index, batch)
                self._interpreter.invoke()
                raw_scores = self._interpreter.get_tensor(self._interpreter_output_index)[0]
            label_indices = [self._model_labels.index(label) for label in LABELS]
            scores = np.asarray(raw_scores[label_indices], dtype=np.float64)
            mode = "trained-model"
        elif self._model is not None:
            scores = np.asarray(self._model.predict(resized[np.newaxis, ...], verbose=0)[0], dtype=np.float64)
            mode = "trained-model"
        else:
            scores = self._demo_scores(resized)
            mode = "demo-heuristic"

        scores = np.clip(scores, 0.0, None)
        total = float(scores.sum())
        if total <= 0:
            scores = np.full(len(LABELS), 1.0 / len(LABELS))
        else:
            scores /= total

        ranking = np.argsort(scores)[::-1]
        best = int(ranking[0])
        return {
            "label": LABELS[best],
            "confidence": round(float(scores[best]), 4),
            "top_predictions": [
                {"label": LABELS[int(index)], "confidence": round(float(scores[index]), 4)}
                for index in ranking
            ],
            "mode": mode,
            "image_size": {"width": int(width), "height": int(height)},
        }

    def _load_model(self) -> None:
        if self._load_attempted:
            return
        with self._lock:
            if self._load_attempted:
                return
            self._load_attempted = True
            if not self.model_path.is_file():
                return
            try:
                if self.model_path.suffix.lower() == ".tflite":
                    import tensorflow as tf

                    labels_path = self.model_path.with_name("labels.json")
                    self._model_labels = tuple(json.loads(labels_path.read_text(encoding="utf-8")))
                    if len(self._model_labels) != len(LABELS) or set(self._model_labels) != set(LABELS):
                        raise ValueError(f"{labels_path} must contain exactly these labels: {', '.join(LABELS)}")

                    interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
                    interpreter.allocate_tensors()
                    input_details = interpreter.get_input_details()[0]
                    output_details = interpreter.get_output_details()[0]
                    if tuple(input_details["shape"]) != (1, IMAGE_SIZE, IMAGE_SIZE, 3):
                        raise ValueError("TFLite model must accept a 1x224x224x3 image.")
                    if input_details["dtype"] != np.float32:
                        raise ValueError("TFLite model must accept float32 image input.")
                    if tuple(output_details["shape"]) != (1, len(LABELS)):
                        raise ValueError("TFLite model must return one score for each of the four classes.")

                    self._interpreter = interpreter
                    self._interpreter_input_index = input_details["index"]
                    self._interpreter_output_index = output_details["index"]
                else:
                    from tensorflow import keras

                    self._model = keras.models.load_model(self.model_path)
            except Exception as error:  # Keep the upload workflow available in demo mode.
                self._model_error = f"Could not load model: {error}"

    @staticmethod
    def _demo_scores(rgb_image: np.ndarray) -> np.ndarray:
        """Produce a clearly non-ML visual estimate until trained weights exist."""
        hsv = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2HSV)
        gray = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2GRAY)
        mean_saturation = float(hsv[:, :, 1].mean()) / 255.0
        mean_brightness = float(hsv[:, :, 2].mean()) / 255.0
        green_fraction = float(np.mean((hsv[:, :, 0] > 28) & (hsv[:, :, 0] < 95) & (hsv[:, :, 1] > 55)))
        warm_fraction = float(np.mean((hsv[:, :, 0] < 25) & (hsv[:, :, 1] > 45) & (hsv[:, :, 2] < 235)))
        edge_fraction = float(np.mean(cv2.Canny(gray, 80, 160) > 0))

        scores = np.array([0.25, 0.25, 0.25, 0.25], dtype=np.float64)
        scores[0] += max(0.0, mean_saturation - 0.25) * 0.9
        scores[1] += max(0.0, 0.28 - mean_saturation) * 0.55 + edge_fraction * 0.15
        scores[2] += max(0.0, 0.35 - mean_saturation) * 0.5 + mean_brightness * 0.08
        scores[3] += green_fraction * 0.5 + warm_fraction * 0.14
        return scores
