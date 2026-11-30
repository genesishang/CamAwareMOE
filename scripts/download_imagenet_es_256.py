"""Stream chosen ImageNet-ES folders from the 26 GB zip and keep small copies (a light alternative
to scripts/download_imagenet_es.sh, which keeps the full-size photos).

    uv sync --extra downloads
    uv run python scripts/download_imagenet_es_256.py                  # the six folders the baselines use
    uv run python scripts/download_imagenet_es_256.py --folders es-test/auto_exposure
    uv run python scripts/download_imagenet_es_256.py --check          # count what is on disk
    uv run python -m baselines.index --es-root imagenet_es_256         # then index these copies

Each folder is stored as one unbroken block inside the zip, so instead of
asking for photos one by one (slow: ~2 photos/s) we download big byte ranges
(~17 MB/s), cut the photos out in memory, shrink each so its short side is
256 px (JPEG quality 90) and save it. The zip itself is never written to disk.

Output has the layout of <data root>/imagenet_es (download_imagenet_es.sh), in <data root>/imagenet_es_256:
    <split>/<kind>/<light>/param_k/<wnid>/<file>
    <split>/sampled_tin_no_resize*/<wnid>/<file>

Resumable: photos that already exist are skipped (files are written to a
temporary name and renamed, so a half-written photo never counts as done).
"""
import argparse
import io
import os
import struct
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed

import requests
from PIL import Image
from tqdm import tqdm

from camawaremoe.utils.paths import resolve_data_path

URL = "https://huggingface.co/datasets/edw2n/ImageNet-ES/resolve/main/ImageNet-ES.zip"
FOLDERS = [
    "es-test/auto_exposure",           # headline test
    "es-val/param_control",            # train / tune scenes, manual settings
    "es-val/auto_exposure",            # train / tune scenes, auto exposure
    "es-val/sampled_tin_no_resize",    # clean originals of the es-val scenes
    "es-test/sampled_tin_no_resize2",  # clean originals of the es-test scenes
    "es-test/param_control",           # optional manual test
]
EXPECTED = {"es-test/auto_exposure": 10000, "es-val/param_control": 128000,
            "es-val/auto_exposure": 10000, "es-val/sampled_tin_no_resize": 1000,
            "es-test/sampled_tin_no_resize2": 1000, "es-test/param_control": 54000}
IMG_EXT = (".jpeg", ".jpg", ".png")


def list_zip(url):
    """(name, header_offset, compress_size, compress_type) for every photo in the zip."""
    from remotezip import RemoteZip
    with RemoteZip(url) as z:
        return [(i.filename, i.header_offset, i.compress_size, i.compress_type)
                for i in z.infolist() if i.filename.lower().endswith(IMG_EXT)]


def shrink(data, short_side, quality):
    img = Image.open(io.BytesIO(data)).convert("RGB")
    w, h = img.size
    s = short_side / min(w, h)
    if s < 1:
        img = img.resize((round(w * s), round(h * s)), Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=quality)
    return buf.getvalue()


def fetch_range(url, start, end, retries=5):
    """Bytes [start, end) of the remote file, retrying flaky connections."""
    for attempt in range(retries):
        try:
            r = requests.get(url, headers={"Range": f"bytes={start}-{end - 1}"}, timeout=120)
            r.raise_for_status()
            if r.status_code != 206 or len(r.content) != end - start:
                raise OSError(f"got {len(r.content)} bytes (status {r.status_code}), wanted {end - start}")
            return r.content
        except Exception as e:  # noqa: BLE001 - retry any network problem
            if attempt == retries - 1:
                raise
            print(f"  retry {attempt + 1} for bytes {start}-{end}: {e}", file=sys.stderr, flush=True)
            time.sleep(5 * (attempt + 1))


def do_chunk(url, entries, out_root, short_side, quality, zip_size):
    """Download one byte range holding several photos, shrink and save them."""
    start = entries[0][1]
    # last photo's local header (30 bytes + name + extra field) + its data, with slack
    end = min(entries[-1][1] + 30 + len(entries[-1][0].encode()) + 1024 + entries[-1][2], zip_size)
    blob = fetch_range(url, start, end)
    done = 0
    for name, off, csize, ctype in entries:
        o = off - start
        if blob[o:o + 4] != b"PK\x03\x04":
            raise OSError(f"bad local header for {name}")
        n_len, x_len = struct.unpack("<HH", blob[o + 26:o + 30])
        d0 = o + 30 + n_len + x_len
        raw = blob[d0:d0 + csize]
        data = zlib.decompress(raw, -15) if ctype == 8 else raw
        dest = out_path(out_root, name)
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        tmp.write_bytes(shrink(data, short_side, quality))
        os.replace(tmp, dest)
        done += 1
    return done


def make_chunks(entries, max_bytes):
    """Group photos (sorted by position in the zip) into ranges of about max_bytes,
    starting a new range wherever already-downloaded photos leave a gap."""
    chunks, cur, cur_start, last_idx = [], [], None, None
    for idx, e in entries:
        gap = last_idx is not None and idx != last_idx + 1
        if cur and (gap or e[1] + e[2] - cur_start > max_bytes):
            chunks.append(cur)
            cur = []
        if not cur:
            cur_start = e[1]
        cur.append(e)
        last_idx = idx
    if cur:
        chunks.append(cur)
    return chunks


def out_path(out_root, name):
    return out_root / name.split("/", 1)[1]


def count_on_disk(out_root, folder):
    d = out_root / folder
    return sum(1 for p in d.rglob("*") if p.suffix.lower() in IMG_EXT) if d.exists() else 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--folders", nargs="+", default=FOLDERS)
    p.add_argument("--out", default="imagenet_es_256", help="relative to the data root")
    p.add_argument("--short-side", type=int, default=256)
    p.add_argument("--quality", type=int, default=90)
    p.add_argument("--workers", type=int, default=6, help="parallel downloads (each also shrinks)")
    p.add_argument("--chunk-mb", type=int, default=48)
    p.add_argument("--check", action="store_true", help="only count photos on disk")
    p.add_argument("--url", default=URL)
    args = p.parse_args()
    out_root = resolve_data_path(args.out)

    if args.check:
        for f in args.folders:
            n, want = count_on_disk(out_root, f), EXPECTED.get(f)
            print(f"{f:34s} {n:7d} / {want}  {'OK' if n == want else 'MISSING ' + str(want - n)}")
        return

    print("Reading the zip's file list ...", flush=True)
    allfiles = sorted(list_zip(args.url), key=lambda e: e[1])
    zip_size = int(requests.head(args.url, allow_redirects=True, timeout=60).headers["Content-Length"])
    for folder in args.folders:
        prefix = f"ImageNet-ES/{folder}/"
        entries = [(i, e) for i, e in enumerate(allfiles) if e[0].startswith(prefix)]
        todo = [(i, e) for i, e in entries if not out_path(out_root, e[0]).exists()]
        size = sum(e[2] for _, e in todo) / 1e9
        print(f"{folder}: {len(entries)} photos, {len(entries) - len(todo)} already done, "
              f"{len(todo)} to fetch ({size:.2f} GB)", flush=True)
        if not todo:
            continue
        chunks = make_chunks(todo, args.chunk_mb * 1_000_000)
        failed = 0
        with ProcessPoolExecutor(args.workers) as ex, \
                tqdm(total=len(todo), desc=folder, unit="photo", mininterval=10) as bar:
            futs = {ex.submit(do_chunk, args.url, ch, out_root, args.short_side, args.quality, zip_size): ch
                    for ch in chunks}
            for f in as_completed(futs):
                try:
                    bar.update(f.result())
                except Exception as e:  # noqa: BLE001
                    failed += len(futs[f])
                    print(f"  chunk failed ({len(futs[f])} photos): {e}", file=sys.stderr, flush=True)
        n = count_on_disk(out_root, folder)
        print(f"{folder}: {n} photos on disk (expected {EXPECTED.get(folder)})"
              + (f", {failed} failed: re-run to retry" if failed else ""), flush=True)


if __name__ == "__main__":
    main()
