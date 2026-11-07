"""Importing this package registers every method.

File ownership (each owner reviews PRs touching their file):
    common.py    shared         `none` baseline
    motion.py    Kyna (Hoi-Lam Hui)   motion blur
    geometry.py  Lexie (Yuxin Xie)    perspective distortion
    lowlight.py  Alex (Zuoming Niu)   low light / noise
"""

from alpr.methods import common, geometry, lowlight, motion  # noqa: F401
