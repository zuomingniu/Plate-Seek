"""One-command downloads and a status check. No git needed (GitHub zip archives).

    python scripts/setup.py check       # what is installed / downloaded / prepared
    python scripts/setup.py openalpr    # OpenALPR benchmark -> data/raw, then crops + manifest
    python scripts/setup.py zerodce     # official Zero-DCE++ code + weights -> third_party/
    python scripts/setup.py nafnet      # official NAFNet code -> third_party/ (weights: see README)
    python scripts/setup.py uc3m        # UC3M-LP: manual download (bot protection), then crops

Everything lands inside the repo (data/, third_party/), both ignored by git.
"""

import argparse
import importlib
import io
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = Path(os.environ.get("ALPR_DATA_ROOT", ROOT / "data")) / "raw"  # same rule as alpr.data.data_root
SCRIPTS = ROOT / "scripts"

REPOS = {  # name -> (github owner/repo, branch, destination, sub-paths to keep)
    "openalpr": ("openalpr/benchmarks", "master", RAW / "openalpr-benchmarks", ("endtoend/",)),
    "zerodce": ("Li-Chongyi/Zero-DCE_extension", "main", ROOT / "third_party" / "Zero-DCE_extension", ("Zero-DCE++/",)),
    "nafnet": ("megvii-research/NAFNet", "main", ROOT / "third_party" / "NAFNet", ()),
}


def rel(p: Path) -> str:
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return str(p)


def fetch_github(repo: str, branch: str, dest: Path, keep: tuple[str, ...] = ()) -> None:
    """Download a GitHub branch as a zip and extract it into `dest`.
    keep: only extract these top-level paths of the repo (e.g. "endtoend/"); empty = all."""
    done = dest / ".download_complete"
    if done.exists():
        print(f"[skip] {rel(dest)} already downloaded")
        return
    url = f"https://codeload.github.com/{repo}/zip/refs/heads/{branch}"
    print(f"Downloading {url}")
    buf = io.BytesIO()
    with urllib.request.urlopen(url) as resp:
        while chunk := resp.read(1 << 20):
            buf.write(chunk)
            print(f"\r  {buf.tell() / 1e6:.0f} MB", end="", flush=True)
    print(f"\n  extracting to {rel(dest)}" + (f" (only {', '.join(keep)})" if keep else ""))
    with zipfile.ZipFile(buf) as zf:
        for info in zf.infolist():
            top, _, path = info.filename.partition("/")  # strip "<repo>-<branch>/"
            if not path or info.is_dir() or (keep and not path.startswith(keep)):
                continue
            target = dest / path
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)
    done.write_text(url)


def run(script: str, *args: str) -> None:
    subprocess.run([sys.executable, str(SCRIPTS / script), *args], check=True, cwd=ROOT)


def cmd_openalpr() -> None:
    fetch_github(*REPOS["openalpr"])
    run("prepare_openalpr.py")


def cmd_zerodce() -> None:
    fetch_github(*REPOS["zerodce"])
    w = REPOS["zerodce"][2] / "Zero-DCE++" / "snapshots_Zero_DCE++" / "Epoch99.pth"
    print("weights:", "OK" if w.exists() else f"missing ({w})")


def cmd_nafnet() -> None:
    fetch_github(*REPOS["nafnet"])
    print("NAFNet code ready. Download the GoPro weights (NAFNet-GoPro-width32.pth) from the links in "
          "third_party/NAFNet/README.md into weights/.")


def cmd_uc3m() -> None:
    dest = RAW / "UC3M-LP"
    if not (dest / "train").exists():
        print("UC3M-LP cannot be downloaded by script (the site uses bot protection).\n"
              "1. Open https://doi.org/10.21950/OS5W4Z in a browser and download the dataset (~4.5 GB).\n"
              f"2. Unzip it so that {dest}\\train and {dest}\\test exist (jpg + json files).\n"
              "3. Run this command again.\n"
              "Teammates: you do not need the full dataset. Copy the prepared folders\n"
              "data/uc3m_crops/ and data/manifests/uc3m_crops.csv from the shared Drive instead.")
        return
    run("prepare_uc3m.py")


def cmd_check() -> None:
    print(f"Python {sys.version.split()[0]}  ({sys.executable})")
    for mod, pip in [("numpy", "numpy"), ("cv2", "opencv-python"), ("skimage", "scikit-image"),
                     ("scipy", "scipy"), ("pandas", "pandas"), ("yaml", "pyyaml"),
                     ("fast_plate_ocr", "fast-plate-ocr"), ("onnxruntime", "onnxruntime"),
                     ("torch", "torch (optional, learned methods)")]:
        try:
            m = importlib.import_module(mod)
            print(f"  [ok]      {pip:<36}{getattr(m, '__version__', '')}")
        except ImportError:
            print(f"  [missing] {pip}")
    data = RAW.parent
    for name in ["openalpr_crops.csv", "uc3m_crops.csv", "own_crops.csv"]:
        p = data / "manifests" / name
        n = sum(1 for _ in open(p, encoding="utf-8")) - 1 if p.exists() else 0
        print(f"  {'[ok]     ' if p.exists() else '[missing]'} data/manifests/{name:<22}{n} rows" if p.exists()
              else f"  [missing] data/manifests/{name}")
    for name, (_, _, dest, _) in REPOS.items():
        if name != "openalpr":
            print(f"  {'[ok]     ' if dest.exists() else '[missing]'} {rel(dest)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="+", choices=["check", "openalpr", "zerodce", "nafnet", "uc3m"])
    for w in ap.parse_args().what:
        globals()[f"cmd_{w}"]()


if __name__ == "__main__":
    main()
