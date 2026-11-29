"""Fetch local datasets into data/ (never committed).

    python scripts/download_es_sample.py --tiny-imagenet       # Tiny ImageNet (~240MB)
    python scripts/download_es_sample.py --es-repo             # clone ImageNet-ES repo (camera-settings files)
    python scripts/download_es_sample.py --es-sample 100       # 100 ImageNet-ES photos per folder (~40MB total)

The full ImageNet-ES zip is 26 GB, so --es-sample reads its file list over
the internet and extracts only the photos it picks.
"""
import argparse
import random
import subprocess
import zipfile
from pathlib import Path

import requests
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
TINY_URL = "http://cs231n.stanford.edu/tiny-imagenet-200.zip"
ES_REPO_URL = "https://github.com/Edw2n/ImageNet-ES.git"
ES_ZIP_URL = "https://huggingface.co/datasets/edw2n/ImageNet-ES/resolve/main/ImageNet-ES.zip"
ES_FOLDERS = [
    "es-val/param_control",   # manual photos (training)
    "es-test/param_control",  # manual test photos (Test 1)
    "es-test/auto_exposure",  # auto-exposure test photos (headline test)
]


def download(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        total = int(r.headers.get("content-length", 0))
        with open(dest, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=dest.name) as bar:
            for chunk in r.iter_content(1 << 20):
                f.write(chunk)
                bar.update(len(chunk))
    return dest


def extract(archive: Path, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        z.extractall(out_dir)
    archive.unlink()


def es_sample(per_folder: int) -> None:
    """Pull a few photos per folder out of the 26 GB zip, without downloading it all."""
    from remotezip import RemoteZip

    out = DATA / "imagenet_es_sample"
    out.mkdir(parents=True, exist_ok=True)
    random.seed(0)  # same sample every run
    with RemoteZip(ES_ZIP_URL) as z:
        names = z.namelist()
        print(f"{len(names)} entries in the ImageNet-ES zip")
        for folder in ES_FOLDERS:
            photos = [n for n in names if f"/{folder}/" in n and n.lower().endswith((".jpg", ".jpeg"))]
            picked = random.sample(photos, min(per_folder, len(photos)))
            for n in tqdm(picked, desc=folder):
                z.extract(n, out)
            print(f"{folder}: saved {len(picked)} of {len(photos)} photos")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tiny-imagenet", action="store_true")
    p.add_argument("--es-repo", action="store_true")
    p.add_argument("--es-sample", type=int, default=0, help="ImageNet-ES photos per folder, e.g. 100")
    args = p.parse_args()

    if args.tiny_imagenet:
        if (DATA / "tiny-imagenet-200" / "train").exists():
            print("Tiny ImageNet already present.")
        else:
            extract(download(TINY_URL, DATA / "tiny-imagenet-200.zip"), DATA)

    if args.es_repo:
        repo = DATA / "imagenet-es-repo"
        if (repo / ".git").exists():
            subprocess.run(["git", "-C", str(repo), "pull"], check=True)
        else:
            if repo.exists() and not any(repo.iterdir()):
                repo.rmdir()
            subprocess.run(["git", "clone", "--depth", "1", ES_REPO_URL, str(repo)], check=True)

    if args.es_sample:
        es_sample(args.es_sample)

    if not (args.tiny_imagenet or args.es_repo or args.es_sample):
        p.print_help()


if __name__ == "__main__":
    main()