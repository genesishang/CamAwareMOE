#!/bin/bash
# Download ImageNet-ES (CVPR 2024: Tiny ImageNet photos re-shot under 2 lightings and many camera
# settings) into <data root>/imagenet_es/:
#
#   es-val/{auto_exposure,param_control}/{l1,l5}/param_<k>/<wnid>/*.JPEG   + sampled_tin_no_resize/
#   es-test/{auto_exposure,param_control}/{l1,l5}/param_<k>/<wnid>/*.JPEG  + sampled_tin_no_resize2/
#
# es-val: 139,000 images (19.2 GB); es-test: 65,000 (7.9 GB); all 200 Tiny ImageNet classes, 55 of
# them ours. es-train (the plain Tiny ImageNet photos) is skipped. The source is one 26.3 GB zip, so
# the peak disk use is ~54 GB; the zip is deleted once both splits are extracted and counted.
# es-test is for final evaluation only.
#
# Safe to re-run: the download resumes, extraction skips files already there, finished splits are
# skipped. Messages also go to <data root>/imagenet_es/download.log.
#
# Usage: scripts/download_imagenet_es.sh            download and extract es-val and es-test
#        scripts/download_imagenet_es.sh --status   what's on disk, free space, end of the log
set -Eeuo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

URL=https://huggingface.co/datasets/Edw2n/ImageNet-ES/resolve/main/ImageNet-ES.zip
ZIP_BYTES=26267837212
# split, JPEG count, extracted bytes
SPLITS=(
  "es-val 139000 19160000000"
  "es-test 65000 7890000000"
)

ROOT=$(uv run --quiet python -c 'from camawaremoe.utils.paths import data_root; print(data_root())')
E="$ROOT/imagenet_es"
# The camera settings tables live next to the images. They're in git under the repo's data/; with a
# data root elsewhere, copy them over (never overwriting).
mkdir -p "$E/settings"
for f in data/imagenet_es/settings/*; do
  [ -e "$E/settings/$(basename "$f")" ] || cp "$f" "$E/settings/"
done
LOG="$E/download.log"
ZIP="$E/downloads/ImageNet-ES.zip"
mkdir -p "$E/downloads"

count() {  # JPEGs on disk for a split
  { find "$E/$1" -name '*.JPEG' -type f 2>/dev/null || true; } | wc -l | tr -d ' '
}

if [ "${1:-}" = "--status" ]; then
  echo "ImageNet-ES in $E"
  for entry in "${SPLITS[@]}"; do
    read -r split expected _ <<<"$entry"
    done_mark=$([ -f "$E/$split/.complete" ] && echo "complete" || echo "not complete")
    echo "  $split: $(count "$split") of $expected images ($done_mark)"
  done
  if [ -f "$ZIP" ]; then
    have=$(stat -c %s "$ZIP" 2>/dev/null || stat -f %z "$ZIP")
    echo "  zip: $((have / 1000000000)) of $((ZIP_BYTES / 1000000000)) GB downloaded"
  fi
  echo "Free disk: $(df -Ph "$E" | awk 'NR==2 {print $4}') (a home folder quota can be lower: try 'quota -s')"
  if [ -f "$LOG" ]; then
    echo "Last lines of $LOG:"
    grep -v '^$' "$LOG" | tail -8 | sed 's/^/  /'
  fi
  exit 0
fi

say() { echo "$*" | tee -a "$LOG"; }

hint() {  # likely cause of a failed step, from its exit code
  case "$1" in
    23) echo "curl couldn't write the file: the disk or your quota is full (check: df -h ~; quota -s)." ;;
    74) echo "extraction ran out of space: the disk or your quota is full (check: df -h ~; quota -s)." ;;
    6|7|28|35|52|56) echo "network problem: run the same command again, it resumes." ;;
    22) echo "the server refused the request: run the same command again later." ;;
    *) echo "see the messages above." ;;
  esac
}
trap 'rc=$?; say "FAILED (exit $rc) at line $LINENO: $BASH_COMMAND"; say "Likely cause: $(hint $rc)"' ERR

command -v curl >/dev/null || { say "curl is not installed. On the remote: sudo apt install curl"; exit 1; }

say "=== $(date '+%Y-%m-%d %H:%M:%S') download_imagenet_es.sh into $E"

todo=()
need=0
for entry in "${SPLITS[@]}"; do
  read -r split _ bytes <<<"$entry"
  if [ -f "$E/$split/.complete" ]; then
    say "$split: already done."
  else
    todo+=("$split")
    need=$((need + bytes))
  fi
done

if [ ${#todo[@]} -gt 0 ]; then
  have=0
  if [ -f "$ZIP" ]; then have=$(stat -c %s "$ZIP" 2>/dev/null || stat -f %z "$ZIP"); fi
  # Room for the rest of the zip, the splits still to extract, and 1 GB to spare.
  need_kb=$(( (ZIP_BYTES - have + need) / 1024 + 1048576 ))
  free_kb=$(df -Pk "$E" | awk 'NR==2 {print $4}')
  if [ "$free_kb" -lt "$need_kb" ]; then
    say "Not enough disk: need ~$((need_kb / 1048576)) GB, $((free_kb / 1048576)) GB free."
    exit 1
  fi
  if [ "$have" != "$ZIP_BYTES" ]; then
    say "Downloading ImageNet-ES.zip ($((ZIP_BYTES / 1000000000)) GB) ..."
    curl -fL --progress-bar --retry 5 --retry-delay 10 -C - -o "$ZIP" "$URL"
  fi
  have=$(stat -c %s "$ZIP" 2>/dev/null || stat -f %z "$ZIP")
  if [ "$have" != "$ZIP_BYTES" ]; then
    say "The zip's size doesn't match the expected $ZIP_BYTES bytes. Delete $ZIP and re-run."
    exit 1
  fi

  for split in "${todo[@]}"; do
    say "$split: extracting ..."
    # Python's zipfile handles this >4 GB (zip64) archive and lets a re-run skip finished files.
    uv run --quiet python - "$ZIP" "$E" "$split" <<'EOF'
import errno, os, shutil, sys, zipfile

zip_path, dest, split = sys.argv[1:]
prefix = f"ImageNet-ES/{split}/"
with zipfile.ZipFile(zip_path) as z:
    members = [m for m in z.infolist() if m.filename.startswith(prefix) and not m.is_dir()]
    for n, m in enumerate(members, 1):
        out = os.path.join(dest, m.filename[len("ImageNet-ES/"):])
        if os.path.exists(out) and os.path.getsize(out) == m.file_size:
            continue
        os.makedirs(os.path.dirname(out), exist_ok=True)
        try:
            with z.open(m) as src, open(out + ".part", "wb") as dst:
                shutil.copyfileobj(src, dst, 1 << 20)
            os.replace(out + ".part", out)
        except OSError as e:
            if e.errno in (errno.ENOSPC, errno.EDQUOT):
                print(f"Out of disk space while extracting {m.filename}", file=sys.stderr)
                sys.exit(74)
            raise
        if n % 20000 == 0:
            print(f"  {n}/{len(members)} files", flush=True)
EOF
    read -r _ expected _ <<<"$(printf '%s\n' "${SPLITS[@]}" | grep "^$split ")"
    n=$(count "$split")
    if [ "$n" -ne "$expected" ]; then
      say "$split: expected $expected images in $E/$split, found $n."
      exit 1
    fi
    touch "$E/$split/.complete"
    say "$split: $n images."
  done
  rm -f "$ZIP"
fi

rmdir "$E/downloads" 2>/dev/null || true
say ""
say "ImageNet-ES is ready in $E."
say "Summary: uv run python -m camawaremoe.data.imagenet_es"
