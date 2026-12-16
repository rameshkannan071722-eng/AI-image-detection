"""Inference module: loads the exported artefacts and turns an image into a prediction.

Feature extraction is copied exactly from the notebook (sections 8-10) so the
application produces the same probabilities as Colab.
"""
import base64
import io
import json
import time
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, UnidentifiedImageError
from skimage.color import rgb2gray
from skimage.feature import hog


class InvalidInputError(ValueError):
    """Raised when the uploaded data is not a usable image. The message is shown to the user."""


class Detector:
    def __init__(self, artefact_dir="artefacts"):
        d = Path(artefact_dir)
        for name in ("svm_pipeline.joblib", "calibrator.joblib", "config.json"):
            if not (d / name).is_file():
                raise FileNotFoundError(
                    f"Missing artefact '{name}' in '{d}'. Unzip artefacts.zip from Colab into this folder."
                )
        self.config = json.loads((d / "config.json").read_text())
        self.pipeline = joblib.load(d / "svm_pipeline.joblib")
        self.calibrator = joblib.load(d / "calibrator.joblib")
        self.labels = {int(k): v for k, v in self.config["labels"].items()}
        self.size = tuple(self.config["image_size"])
        self.bins = self.config["colour_hist_bins"]

    # ---- feature extraction (identical to the notebook) -------------------
    def _hog(self, image):
        h = self.config["hog"]
        return hog(
            rgb2gray(image),
            orientations=h["orientations"],
            pixels_per_cell=tuple(h["pixels_per_cell"]),
            cells_per_block=tuple(h["cells_per_block"]),
            block_norm=h["block_norm"],
            transform_sqrt=h["transform_sqrt"],
            feature_vector=True,
        ).astype("float32")

    def _colour_hist(self, image):
        feats = []
        for c in range(3):
            hist, _ = np.histogram(image[:, :, c], bins=self.bins, range=(0, 256))
            hist = hist.astype("float32")
            hist = hist / (hist.sum() + 1e-8)
            feats.extend(hist)
        return np.array(feats, dtype="float32")

    def _features(self, pil_image):
        small = pil_image.convert("RGB").resize(self.size)
        arr = np.asarray(small, dtype=np.uint8)
        vec = np.concatenate([self._hog(arr), self._colour_hist(arr)]).astype("float32")
        return vec, small

    # ---- public API ------------------------------------------------------
    @staticmethod
    def open_image(data: bytes):
        if not data:
            raise InvalidInputError("The file is empty. Choose an image file.")
        try:
            img = Image.open(io.BytesIO(data))
            img.load()  # force full decode so corrupt files fail here, not later
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError):
            raise InvalidInputError(
                "That file could not be read as an image. Upload a JPG, PNG, BMP or WebP file."
            )
        return img

    def predict_image(self, img):
        t0 = time.perf_counter()
        vec, small = self._features(img)
        score = self.pipeline.decision_function(vec.reshape(1, -1)).reshape(-1, 1)
        p_fake = float(self.calibrator.predict_proba(score)[0, 1])
        p_real = 1.0 - p_fake
        pred = 1 if p_fake >= 0.5 else 0
        elapsed_ms = (time.perf_counter() - t0) * 1000

        buf = io.BytesIO()
        small.save(buf, format="PNG")
        return {
            "label": self.labels[pred],
            "confidence": max(p_real, p_fake),
            "prob_real": p_real,
            "prob_fake": p_fake,
            "model_view": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
            "elapsed_ms": round(elapsed_ms, 2),
        }

    def predict_bytes(self, data: bytes):
        return self.predict_image(self.open_image(data))

    def predict_path(self, path):
        return self.predict_bytes(Path(path).read_bytes())
