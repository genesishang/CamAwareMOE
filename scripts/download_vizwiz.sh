#!/bin/bash
# Download the VizWiz data used by img2img generation and evaluation into <data root>/vizwiz/:
#
#   images/{train,val,test}/VizWiz_*.jpg     all VizWiz images (18.8 GB of zips)
#   quality_issues/{train,val,test}.json     VizWiz-QualityIssues (train/val have flaw votes)
#   classification/annotations.json          VizWiz-Classification: the 8,900 test image names
#   classification/ground_truth.json         ...and their labels and quality flags
#
# Safe to re-run: finished parts are skipped and an interrupted download resumes. Each zip is
# deleted after unzipping, so the peak disk use is ~30 GB. Meant for the remote GPU machine,
# ideally inside tmux (the remote terminal UI's "Get VizWiz" does that).
# Usage: scripts/download_vizwiz.sh
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

BASE=https://vizwiz.cs.colorado.edu
# split, URL, size in bytes, image count (from the QualityIssues annotations)
SPLITS=(
  "train $BASE/VizWiz_final/images/train.zip 11298421598 23431"
  "val $BASE/VizWiz_final/images/val.zip 3488913457 7750"
  "test $BASE/VizWiz_final/images/test.zip 3975272799 8000"
)

for tool in curl unzip; do
  command -v "$tool" >/dev/null || { echo "$tool is not installed. On the remote: sudo apt install $tool" >&2; exit 1; }
done

ROOT=$(uv run --quiet python -c 'from camawaremoe.utils.paths import data_root; print(data_root())')
V="$ROOT/vizwiz"
mkdir -p "$V/images" "$V/quality_issues" "$V/classification" "$V/downloads"
echo "Downloading VizWiz into $V"

fetch() {  # fetch URL DEST: resumable, fails on HTTP errors, retries flaky connections
  curl -fL --progress-bar --retry 5 --retry-delay 10 -C - -o "$2" "$1"
}

# Small annotation files first (a few MB).
if [ ! -f "$V/quality_issues/val.json" ]; then
  fetch "$BASE/VizWiz_final/image_quality/annotations.zip" "$V/downloads/quality_issues.zip"
  unzip -oq "$V/downloads/quality_issues.zip" -d "$V/quality_issues"
  rm "$V/downloads/quality_issues.zip"
fi
[ -f "$V/classification/annotations.json" ] ||
  fetch https://storage.googleapis.com/vw-c/annotations.json "$V/classification/annotations.json"
[ -f "$V/classification/ground_truth.json" ] ||
  fetch "$BASE/VizWiz_all_answers/classification_gt.json" "$V/classification/ground_truth.json"
echo "Annotations ready."

# Images: one zip at a time, deleted once unzipped and counted.
for entry in "${SPLITS[@]}"; do
  read -r split url bytes count <<<"$entry"
  if [ -f "$V/images/$split/.complete" ]; then
    echo "$split: already done."
    continue
  fi
  zip="$V/downloads/$split.zip"
  have=$( [ -f "$zip" ] && stat -c %s "$zip" 2>/dev/null || echo 0 )
  # Room for the rest of the zip plus its unzipped images (about the zip's size again).
  need_kb=$(( (bytes - have + bytes) / 1024 + 1048576 ))
  free_kb=$(df -Pk "$V" | awk 'NR==2 {print $4}')
  if [ "$free_kb" -lt "$need_kb" ]; then
    echo "Not enough disk for $split: need ~$((need_kb / 1048576)) GB, $((free_kb / 1048576)) GB free." >&2
    exit 1
  fi
  if [ "$have" != "$bytes" ]; then  # (a finished zip is reused if unzipping was interrupted)
    echo "$split: downloading $((bytes / 1000000000)).$(( (bytes / 100000000) % 10 )) GB ..."
    fetch "$url" "$zip"
  fi
  if [ "$(stat -c %s "$zip" 2>/dev/null || stat -f %z "$zip")" != "$bytes" ]; then
    echo "$split: the zip's size doesn't match the expected $bytes bytes. Delete $zip and re-run." >&2
    exit 1
  fi
  echo "$split: unzipping ..."
  unzip -oq "$zip" -d "$V/images"
  n=$(( $(find "$V/images/$split" -maxdepth 1 -name 'VizWiz_*' -type f | wc -l) ))
  if [ "$n" -ne "$count" ]; then
    echo "$split: expected $count images in $V/images/$split, found $n. Check the zip's layout." >&2
    exit 1
  fi
  touch "$V/images/$split/.complete"
  rm "$zip"
  echo "$split: $n images."
done

rmdir "$V/downloads" 2>/dev/null || true
echo
echo "VizWiz is ready in $V."
echo "Next: uv run python -m camawaremoe.generation.sources --config configs/generate/schnell_i2i.yaml"
