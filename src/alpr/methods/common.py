"""Methods shared by all artifacts."""

import numpy as np

from alpr.registry import register


@register("none")
def none(image: np.ndarray, aux: dict, **_) -> np.ndarray:
    """No preprocessing: the required 'without the proposed method' baseline."""
    return image
