#!/bin/bash
# Download the VizWiz data used by img2img generation and evaluation into <data root>/vizwiz/:
#
#   images/{train,val,test}/VizWiz_*.jpg     all VizWiz images (18.8 GB of zips)
#   quality_issues/{train,val,test}.json     VizWiz-QualityIssues (train/val have flaw votes)
#   classification/annotations.json          VizWiz-Classification: the 8,900 test image names
#   classification/ground_truth.json         ...and their labels and quality flags
#
# Safe to re-run: finished parts are skipped and an interrupted download resumes. Each zip is
# deleted after unzipping, so the peak disk use is ~30 GB. Messages also go to
# <data root>/vizwiz/download.log. Meant for the remote GPU machine, ideally inside tmux (the
# remote terminal UI's "Get VizWiz" does that).
#
# Usage: scripts/download_vizwiz.sh              everything
#        scripts/download_vizwiz.sh val test     only these image splits (plus the annotations)
#        scripts/download_vizwiz.sh --status     what's on disk, free space, end of the log
set -Eeuo pipefail
cd "$(dirname "$0")/.."
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

BASE=https://vizwiz.cs.colorado.edu
# split, URL, size in bytes, image count (from the QualityIssues annotations)
SPLITS=(
  "train $BASE/VizWiz_final/images/train.zip 11298421598 23431"
  "val $BASE/VizWiz_final/images/val.zip 3488913457 7750"
  "test $BASE/VizWiz_final/images/test.zip 3975272799 8000"
)

ROOT=$(uv run --quiet python -c 'from camawaremoe.utils.paths import data_root; print(data_root())')
V="$ROOT/vizwiz"
LOG="$V/download.log"
mkdir -p "$V/images" "$V/quality_issues" "$V/classification" "$V/downloads"

count() {  # images on disk for a split
  { find "$V/images/$1" -maxdepth 1 -name 'VizWiz_*' -type f 2>/dev/null || true; } | wc -l | tr -d ' '
}

if [ "${1:-}" = "--status" ]; then
  echo "VizWiz in $V"
  for entry in "${SPLITS[@]}"; do
    read -r split _ _ expected <<<"$entry"
    done_mark=$([ -f "$V/images/$split/.complete" ] && echo "complete" || echo "not complete")
    echo "  $split: $(count "$split") of $expected images ($done_mark)"
  done
  for f in quality_issues/train.json quality_issues/val.json classification/annotations.json \
           classification/ground_truth.json; do
    if [ -f "$V/$f" ]; then echo "  $f: present"; else echo "  $f: missing"; fi
  done
  partial=$(ls "$V/downloads" 2>/dev/null | tr '\n' ' ')
  if [ -n "$partial" ]; then echo "  partly downloaded: $partial"; fi
  echo "Free disk: $(df -Ph "$V" | awk 'NR==2 {print $4}') (a home folder quota can be lower: try 'quota -s')"
  if [ -f "$LOG" ]; then
    echo "Last lines of $LOG:"
    grep -v '^$' "$LOG" | tail -8 | sed 's/^/  /'
  fi
  exit 0
fi

# Which image splits to get: the ones named on the command line, or all.
WANT=("$@")
for w in ${WANT[@]+"${WANT[@]}"}; do
  case "$w" in train|val|test) ;; *) echo "Unknown split '$w': use train, val and/or test." >&2; exit 2 ;; esac
done

say() { echo "$*" | tee -a "$LOG"; }

hint() {  # likely cause of a failed curl/unzip, from its exit code
  case "$1" in
    23) echo "curl couldn't write the file: the disk or your quota is full (check: df -h ~; quota -s)." ;;
    50) echo "unzip ran out of space: the disk or your quota is full (check: df -h ~; quota -s)." ;;
    6|7|28|35|52|56) echo "network problem: run the same command again, it resumes." ;;
    22) echo "the server refused the request: run the same command again later." ;;
    *) echo "see the messages above." ;;
  esac
}
trap 'rc=$?; say "FAILED (exit $rc) at line $LINENO: $BASH_COMMAND"; say "Likely cause: $(hint $rc)"' ERR

for tool in curl unzip; do
  command -v "$tool" >/dev/null || { say "$tool is not installed. On the remote: sudo apt install $tool"; exit 1; }
done

say "=== $(date '+%Y-%m-%d %H:%M:%S') download_vizwiz.sh ${WANT[*]:-(all splits)} into $V"

fetch() {  # fetch URL DEST: resumable, fails on HTTP errors, retries flaky connections
  curl -fL --progress-bar --retry 5 --retry-delay 10 -C - -o "$2" "$1"
}

# Small annotation files first (a few MB).
if [ ! -f "$V/quality_issues/val.json" ]; then
  fetch "$BASE/VizWiz_final/image_quality/annotations.zip" "$V/downloads/quality_issues.zip"
  unzip -oq "$V/downloads/quality_issues.zip" -d "$V/quality_issues"
  rm "$V/downloads/quality_issues.zip"
fi
if [ ! -f "$V/classification/annotations.json" ]; then
  fetch https://storage.googleapis.com/vw-c/annotations.json "$V/classification/annotations.json"
fi
if [ ! -f "$V/classification/ground_truth.json" ]; then
  fetch "$BASE/VizWiz_all_answers/classification_gt.json" "$V/classification/ground_truth.json"
fi
say "Annotations ready."

# Images: one zip at a time, deleted once unzipped and counted.
for entry in "${SPLITS[@]}"; do
  read -r split url bytes count <<<"$entry"
  if [ ${#WANT[@]} -gt 0 ] && [[ ! " ${WANT[*]} " =~ " $split " ]]; then
    continue
  fi
  if [ -f "$V/images/$split/.complete" ]; then
    say "$split: already done."
    continue
  fi
  zip="$V/downloads/$split.zip"
  have=0
  if [ -f "$zip" ]; then have=$(stat -c %s "$zip" 2>/dev/null || stat -f %z "$zip"); fi
  # Room for the rest of the zip plus its unzipped images (about the zip's size again).
  need_kb=$(( (bytes - have + bytes) / 1024 + 1048576 ))
  free_kb=$(df -Pk "$V" | awk 'NR==2 {print $4}')
  if [ "$free_kb" -lt "$need_kb" ]; then
    say "Not enough disk for $split: need ~$((need_kb / 1048576)) GB, $((free_kb / 1048576)) GB free."
    exit 1
  fi
  if [ "$have" != "$bytes" ]; then  # (a finished zip is reused if unzipping was interrupted)
    say "$split: downloading $((bytes / 1000000000)).$(( (bytes / 100000000) % 10 )) GB ..."
    fetch "$url" "$zip"
  fi
  if [ "$(stat -c %s "$zip" 2>/dev/null || stat -f %z "$zip")" != "$bytes" ]; then
    say "$split: the zip's size doesn't match the expected $bytes bytes. Delete $zip and re-run."
    exit 1
  fi
  say "$split: unzipping ..."
  unzip -oq "$zip" -d "$V/images"
  n=$(count "$split")
  if [ "$n" -ne "$count" ]; then
    say "$split: expected $count images in $V/images/$split, found $n. Check the zip's layout."
    exit 1
  fi
  touch "$V/images/$split/.complete"
  rm "$zip"
  say "$split: $n images."
done

rmdir "$V/downloads" 2>/dev/null || true
say ""
say "VizWiz is ready in $V."
say "Next: uv run python -m camawaremoe.generation.sources --config configs/generate/schnell_i2i.yaml"
