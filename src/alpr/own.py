"""Our own photos: file-name convention and EXIF handling (see docs/data_collection.md).

File name:  <W><NNN>_<code>[k].jpg|png  e.g. A012_c.jpg, A012_l2.jpg, K030_bp1.jpg
    W     who took it: A = Alex, K = Kyna, L = Yuxin Xie
    NNN   vehicle number of that person (001, 002, ...); also the pseudonymous plate_id
    code  c  clean reference (one per vehicle)      b  blur        p  perspective
          l  low light       bp blur+perspective    lb low light+blur    lp low light+perspective
          lbp low light+blur+perspective (frames taken from night videos)
    k     1, 2, ... for several photos of the same kind
"""

from __future__ import annotations

import io
import re

CODES = {
    "c": "clean",
    "b": "blur",
    "p": "perspective",
    "l": "lowlight",
    "bp": "blur+perspective",
    "lb": "lowlight+blur",
    "lp": "lowlight+perspective",
    "lbp": "lowlight+blur+perspective",
}
WHO = {"A": "Alex", "K": "Kyna", "L": "Yuxin Xie"}
NAME_RE = re.compile(r"^(?P<vehicle>[AKL]\d{3})_(?P<code>lbp|bp|lb|lp|c|b|p|l)(?P<k>\d*)$")


def parse_name(stem: str) -> dict | None:
    """'A012_lb2' -> {'vehicle': 'A012', 'code': 'lb', 'artifact': 'lowlight+blur'}; None if no match."""
    m = NAME_RE.match(stem)
    if not m:
        return None
    return {"vehicle": m["vehicle"], "code": m["code"], "artifact": CODES[m["code"]]}


def capture_info(data: bytes) -> dict:
    """Settings worth keeping (no time, no location): exposure_s, iso, f_number, camera model."""
    from PIL import Image

    try:
        top = Image.open(io.BytesIO(data)).getexif()
        exif = top.get_ifd(0x8769)  # Exif sub-IFD
    except Exception:  # noqa: BLE001
        return {}
    out = {"camera": str(top.get(0x0110, "")).strip()}
    for key, tag in [("exposure_s", 0x829A), ("iso", 0x8827), ("f_number", 0x829D)]:
        v = exif.get(tag)
        if v is not None:
            out[key] = float(v[0] if isinstance(v, tuple) else v)
    return out


def strip_exif(data: bytes) -> bytes:
    """Remove EXIF (time, GPS, device) from a JPEG.

    Lossless (APP1 segments dropped) when the photo needs no rotation; if the EXIF
    orientation tag says the camera was rotated, the image is rotated upright and
    re-encoded at quality 95, because without EXIF the tag would be lost.
    """
    from PIL import Image, ImageOps

    img = Image.open(io.BytesIO(data))
    if img.format != "JPEG":
        raise ValueError("only JPEG is supported (set the phone camera to 'Most Compatible' / JPEG)")
    if img.getexif().get(0x0112, 1) not in (1, None):
        buf = io.BytesIO()
        ImageOps.exif_transpose(img).save(buf, "JPEG", quality=95)
        return buf.getvalue()
    out, i = bytearray(data[:2]), 2  # SOI
    while i < len(data) - 1:
        if data[i] != 0xFF:
            raise ValueError("corrupt JPEG")
        marker = data[i + 1]
        if marker == 0xDA:  # start of scan: copy the rest unchanged
            out += data[i:]
            break
        length = int.from_bytes(data[i + 2 : i + 4], "big")
        seg = data[i : i + 2 + length]
        if not (marker == 0xE1 or marker == 0xED):  # drop APP1 (EXIF/XMP) and APP13 (IPTC)
            out += seg
        i += 2 + length
    return bytes(out)


def require_gui() -> None:
    """The labelling tools need OpenCV windows; the 'headless' OpenCV build has none."""
    import cv2

    try:
        cv2.namedWindow("_check", cv2.WINDOW_NORMAL)
        cv2.destroyWindow("_check")
    except cv2.error:
        raise SystemExit("This OpenCV build cannot open windows (opencv-python-headless is installed).\n"
                         "Fix once:  pip uninstall -y opencv-python-headless opencv-python\n"
                         "           pip install opencv-python") from None


def split_vehicles(ids, fractions=(0.6, 0.2, 0.2), seed: int = 253) -> dict[str, str]:
    """train/val/test per vehicle, drawn separately for each person (first letter of the id).

    Adding one person's vehicles never moves another person's vehicles to a different split,
    so a test set that was locked earlier stays the same.
    """
    import random

    groups: dict[str, list[str]] = {}
    for pid in sorted(set(ids)):
        groups.setdefault(pid[0] if re.match(r"^[AKL]\d{3}$", pid) else "?", []).append(pid)
    split_of = {}
    for members in groups.values():
        random.Random(seed).shuffle(members)
        n_train, n_val = round(len(members) * fractions[0]), round(len(members) * fractions[1])
        for i, pid in enumerate(members):
            split_of[pid] = "train" if i < n_train else "val" if i < n_train + n_val else "test"
    return split_of
