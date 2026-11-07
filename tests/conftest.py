import cv2
import numpy as np
import pytest

from alpr.data import Sample


def make_plate(text: str = "ABC1234", h: int = 96, w: int = 288) -> np.ndarray:
    img = np.full((h, w, 3), 235, np.uint8)
    cv2.rectangle(img, (4, 4), (w - 5, h - 5), (20, 20, 20), 3)
    cv2.putText(img, text, (18, int(h * 0.72)), cv2.FONT_HERSHEY_SIMPLEX, 1.9, (15, 15, 15), 5, cv2.LINE_AA)
    return img


@pytest.fixture
def plate() -> np.ndarray:
    return make_plate()


@pytest.fixture
def samples():
    out = []
    for i, text in enumerate(["ABC1234", "XYZ9876", "QWE4567"]):
        img = make_plate(text)
        h, w = img.shape[:2]
        corners = np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], np.float32)
        out.append(Sample(f"s{i}", img, text, text, "val", "synthetic", corners=corners))
    return out
