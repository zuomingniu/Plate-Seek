"""Fixed recognizers. The recognizer is chosen ONCE per dataset and then never
changed between methods, so differences in accuracy come from preprocessing.

Before freezing a recognizer, check its accuracy on CLEAN crops of that
dataset (scripts/run_experiment.py with no degradation and method `none`).
If clean accuracy is low, the OCR, not the image, is the bottleneck.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


class Recognizer:
    def __call__(self, images: Sequence[np.ndarray]) -> list[str]:  # RGB uint8 images
        raise NotImplementedError

    def predict(self, images: Sequence[np.ndarray]) -> list[tuple[str, np.ndarray]]:
        """Text + per-slot confidence (probability of the chosen character in each output slot)."""
        return [(t, np.ones(1, np.float32)) for t in self(images)]


class FastPlateOCR(Recognizer):
    """fast-plate-ocr (ONNX, CPU-friendly). The v2 global models cover Latin-script
    plates of 60+ regions, including the United States, Spain and Brazil (not China).
    pip install "fast-plate-ocr>=1.1" onnxruntime"""

    def __init__(self, model: str = "cct-s-v2-global-model", device: str = "cpu"):
        try:
            from fast_plate_ocr import LicensePlateRecognizer
        except ImportError:  # older layout
            try:
                from fast_plate_ocr.inference.plate_recognizer import LicensePlateRecognizer
            except ImportError as err:
                raise ImportError("Install the OCR: pip install fast-plate-ocr onnxruntime") from err
        self.model = LicensePlateRecognizer(model, device=device)

    def __call__(self, images):
        return [t for t, _ in self.predict(images)]

    def predict(self, images):
        if not len(images):
            return []
        preds = self.model.run(list(images), return_confidence=True)
        # fast-plate-ocr >= 1.1 returns PlatePrediction objects; older versions return str
        return [(p.plate, np.asarray(p.char_probs, np.float32)) if hasattr(p, "plate") else (str(p), np.ones(1, np.float32))
                for p in preds]


class ConstantOCR(Recognizer):
    """For tests and dry runs: always returns the same string."""

    def __init__(self, text: str = ""):
        self.text = text

    def __call__(self, images):
        return [self.text for _ in images]


def build_recognizer(cfg: dict) -> Recognizer:
    backend = cfg.get("backend", "fast_plate_ocr")
    if backend == "fast_plate_ocr":
        return FastPlateOCR(cfg.get("model", "cct-s-v2-global-model"), cfg.get("device", "cpu"))
    if backend == "constant":
        return ConstantOCR(cfg.get("text", ""))
    raise ValueError(f"Unknown OCR backend: {backend}")
