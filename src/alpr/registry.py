"""Method registry.

Every preprocessing method has the SAME signature:

    @register("lowlight.clahe")
    def clahe(image: np.ndarray, aux: dict, **params) -> np.ndarray

image   RGB uint8 HxWx3 (input of this step)
aux     side information the experiment explicitly allows (see `oracle:` in
        configs), e.g. aux["psf"] or aux["corners"]. Methods that are not
        oracle methods must work when aux is empty. Geometry methods that warp
        the image should update aux["corners"] to stay consistent.
params  hyperparameters from the YAML config
returns RGB uint8 image (size may change, e.g. after rectification)

Never read ground-truth plate text inside a method.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

Method = Callable[..., np.ndarray]
_METHODS: dict[str, Method] = {}


def register(name: str) -> Callable[[Method], Method]:
    def decorator(fn: Method) -> Method:
        if name in _METHODS:
            raise KeyError(f"Method '{name}' registered twice")
        _METHODS[name] = fn
        fn.method_name = name  # type: ignore[attr-defined]
        return fn

    return decorator


def _load_all() -> None:
    import alpr.methods  # noqa: F401  (import registers everything)


def get_method(name: str) -> Method:
    _load_all()
    if name not in _METHODS:
        raise KeyError(f"Unknown method '{name}'. Available: {available_methods()}")
    return _METHODS[name]


def available_methods() -> list[str]:
    _load_all()
    return sorted(_METHODS)
