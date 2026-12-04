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


def test_prepare_own_skip_missing(tmp_path):
    """A labelled image that is missing stops prepare_own.py unless --skip-missing; with it the row is
    left out, but its vehicle still takes its place in the split, so the other vehicles keep theirs."""
    import os
    import subprocess
    import sys

    import cv2
    import pandas as pd

    from alpr.data import repo_root
    from alpr.own import split_vehicles

    raw = tmp_path / "own" / "raw" / "A"
    raw.mkdir(parents=True)
    rows = []
    for i in range(1, 11):
        vid = f"A{i:03d}"
        if i != 3:  # A003's frame is missing
            cv2.imwrite(str(raw / f"{vid}_l.png"), np.full((60, 120, 3), 128, np.uint8))
        rows.append({"image_id": f"own_{vid}_l", "path": f"own/raw/A/{vid}_l.png", "plate_text": f"TXT{i:03d}",
                     "plate_id": vid, "split": "", "source": "own", "artifact": "lowlight", "severity": "",
                     "corners": "40 20 80 20 80 40 40 40"})
    pd.DataFrame(rows).to_csv(tmp_path / "own" / "labels_A.csv", index=False)
    env = {**os.environ, "ALPR_DATA_ROOT": str(tmp_path)}
    cmd = [sys.executable, str(repo_root() / "scripts" / "prepare_own.py")]
    stop = subprocess.run(cmd, env=env, capture_output=True, text=True)
    assert stop.returncode != 0 and "missing" in stop.stderr
    assert not (tmp_path / "manifests" / "own_crops.csv").exists() and not (tmp_path / "own_crops").exists()
    ok = subprocess.run(cmd + ["--skip-missing"], env=env, capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    m = pd.read_csv(tmp_path / "manifests" / "own_crops.csv", dtype=str)
    assert len(m) == 9 and "own_A003_l" not in set(m.image_id)
    expected = split_vehicles([f"A{i:03d}" for i in range(1, 11)])
    assert dict(zip(m.plate_id, m.split)) == {k: v for k, v in expected.items() if k != "A003"}
