#!/bin/bash
# Download Tiny ImageNet (CS231n: 200 ImageNet classes at 64x64) into <data root>/tiny_imagenet/:
#
#   train/<wnid>/images/<wnid>_<k>.JPEG     100,000 images, 500 per class
#   val/images/val_<k>.JPEG                 10,000 images, 50 per class
#   val/val_annotations.txt                 each val image's WordNet id
#   wnids.txt, words.txt                    the 200 classes and their names
#
# Only 55 of its 200 classes are ours (the same 55 as ImageNet-ES, which re-shoots Tiny ImageNet
# photos); the rest still serve where no class label is needed. The unlabelled test split is
# skipped. The zip (248 MB) is deleted once both splits are extracted and counted.
#
# Safe to re-run: the download resumes, extraction skips files already there, finished splits are
# skipped. Messages also go to <data root>/tiny_imagenet/download.log.
#
# Usage: scripts/download_tiny_imagenet.sh            download and extract train and val
#        scripts/download_tiny_imagenet.sh --status   what's on disk, free space, end of the log
set -Eeuo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

URL=https://cs231n.stanford.edu/tiny-imagenet-200.zip
ZIP_BYTES=248100043
# split, JPEG count, extracted bytes (with room to spare)
SPLITS=(
  "train 100000 300000000"
  "val 10000 30000000"
)

ROOT=$(uv run --quiet python -c 'from camawaremoe.utils.paths import data_root; print(data_root())')
T="$ROOT/tiny_imagenet"
LOG="$T/download.log"
ZIP="$T/downloads/tiny-imagenet-200.zip"
mkdir -p "$T/downloads"

count() {  # JPEGs on disk for a split
  { find "$T/$1" -name '*.JPEG' -type f 2>/dev/null || true; } | wc -l | tr -d ' '
}

if [ "${1:-}" = "--status" ]; then
  echo "Tiny ImageNet in $T"
  for entry in "${SPLITS[@]}"; do
    read -r split expected _ <<<"$entry"
    done_mark=$([ -f "$T/$split/.complete" ] && echo "complete" || echo "not complete")
    echo "  $split: $(count "$split") of $expected images ($done_mark)"
  done
  if [ -f "$ZIP" ]; then
    have=$(stat -c %s "$ZIP" 2>/dev/null || stat -f %z "$ZIP")
    echo "  zip: $((have / 1000000)) of $((ZIP_BYTES / 1000000)) MB downloaded"
  fi
  echo "Free disk: $(df -Ph "$T" | awk 'NR==2 {print $4}') (a home folder quota can be lower: try 'quota -s')"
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

say "=== $(date '+%Y-%m-%d %H:%M:%S') download_tiny_imagenet.sh into $T"

todo=()
need=0
for entry in "${SPLITS[@]}"; do
  read -r split _ bytes <<<"$entry"
  if [ -f "$T/$split/.complete" ]; then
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
  free_kb=$(df -Pk "$T" | awk 'NR==2 {print $4}')
  if [ "$free_kb" -lt "$need_kb" ]; then
    say "Not enough disk: need ~$((need_kb / 1048576 + 1)) GB, $((free_kb / 1048576)) GB free."
    exit 1
  fi
  if [ "$have" != "$ZIP_BYTES" ]; then
    say "Downloading tiny-imagenet-200.zip ($((ZIP_BYTES / 1000000)) MB) ..."
    curl -fL --progress-bar --retry 5 --retry-delay 10 -C - -o "$ZIP" "$URL"
  fi
  have=$(stat -c %s "$ZIP" 2>/dev/null || stat -f %z "$ZIP")
  if [ "$have" != "$ZIP_BYTES" ]; then
    say "The zip's size doesn't match the expected $ZIP_BYTES bytes. Delete $ZIP and re-run."
    exit 1
  fi

  for split in "${todo[@]}"; do
    say "$split: extracting ..."
    # The class lists come along with every split; a re-run skips files already there.
    uv run --quiet python - "$ZIP" "$T" "$split" <<'EOF'
import errno, os, shutil, sys, zipfile

zip_path, dest, split = sys.argv[1:]
top = "tiny-imagenet-200/"
wanted = (f"{top}{split}/", f"{top}wnids.txt", f"{top}words.txt")
with zipfile.ZipFile(zip_path) as z:
    members = [m for m in z.infolist() if m.filename.startswith(wanted) and not m.is_dir()]
    for n, m in enumerate(members, 1):
        out = os.path.join(dest, m.filename[len(top):])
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
      say "$split: expected $expected images in $T/$split, found $n."
      exit 1
    fi
    touch "$T/$split/.complete"
    say "$split: $n images."
  done
  rm -f "$ZIP"
fi

rmdir "$T/downloads" 2>/dev/null || true
say ""
say "Tiny ImageNet is ready in $T."
say "Summary: uv run python -m camawaremoe.data.tiny_imagenet"
