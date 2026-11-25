import io

import numpy as np
from PIL import Image

from alpr.own import capture_info, parse_name, strip_exif


def _jpeg(orientation=1, w=64, h=32):
    img = Image.fromarray(np.tile(np.arange(w, dtype=np.uint8), (h, 1))[..., None].repeat(3, -1))
    exif = Image.Exif()
    exif[0x0112] = orientation
    exif[0x010F] = "PhoneMaker"
    sub = exif.get_ifd(0x8769)
    sub[0x829A] = 1 / 30
    sub[0x8827] = 800
    sub[0x9003] = "2026:11:08 21:00:00"
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=95, exif=exif)
    return buf.getvalue()


def test_parse_name():
    assert parse_name("A012_c") == {"vehicle": "A012", "code": "c", "artifact": "clean"}
    assert parse_name("K030_bp1")["artifact"] == "blur+perspective"
    assert parse_name("L101_lb12")["artifact"] == "lowlight+blur"
    assert parse_name("A150_lbp")["artifact"] == "lowlight+blur+perspective"
    for bad in ["IMG_1234", "A12_c", "X012_c", "A012_q1", "A012_c_1"]:
        assert parse_name(bad) is None


def test_exif_removed_and_info_kept():
    data = _jpeg()
    info = capture_info(data)
    assert abs(info["exposure_s"] - 1 / 30) < 1e-6 and info["iso"] == 800
    clean = strip_exif(data)
    img = Image.open(io.BytesIO(clean))
    assert len(img.getexif()) == 0
    a = np.asarray(Image.open(io.BytesIO(data)))
    assert np.array_equal(np.asarray(img), a)  # lossless when no rotation is needed


def test_exif_rotation_applied():
    rotated = strip_exif(_jpeg(orientation=6))  # camera held sideways
    img = Image.open(io.BytesIO(rotated))
    assert len(img.getexif()) == 0 and img.size == (32, 64)


def test_split_per_person_is_stable():
    import random

    from alpr.own import split_vehicles

    a = [f"A{i:03d}" for i in range(1, 233)]
    old = sorted(a)  # previous rule: one shuffle over all vehicles (only A's existed)
    random.Random(253).shuffle(old)
    expected = {pid: "train" if i < 139 else "val" if i < 139 + 46 else "test" for i, pid in enumerate(old)}
    assert split_vehicles(a) == expected
    more = split_vehicles(a + [f"K{i:03d}" for i in range(1, 101)] + [f"L{i:03d}" for i in range(1, 81)])
    assert {p: more[p] for p in a} == expected
    k = [s for p, s in more.items() if p.startswith("K")]
    assert (k.count("train"), k.count("val"), k.count("test")) == (60, 20, 20)
