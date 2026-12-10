#!/bin/bash
# On the server: delete OUR OWN trained GANs, to make room for Genesis's (scripts/replace_gan_checkpoint.sh, from the
# laptop). Run from the repo root:
#
#     bash scripts/remote_delete_own_gan.sh                  # both: cyclegan and gan1
#     bash scripts/remote_delete_own_gan.sh cyclegan         # or one
#
#     cyclegan  <data root>/synthetic/cyclegan_vizwiz_v1/model/
#     gan1      <data root>/synthetic/gan_es_v2/model/
#
# Deletes from model/: last.pt, the G_epoch*.pt snapshots and train_done.json (it marks our training as finished),
# only after checking last.pt is ours: our format (a "train" entry, no "args"; Genesis's code saves "args") and not
# the same weights as Genesis's file in the repo root. Lists every file and asks you to type "delete". Nothing else
# is touched: the generated image sets, index/, samples and configs stay. Can't be undone.
set -euo pipefail
cd "$(dirname "$0")/.."
WHICH=("$@")
[ ${#WHICH[@]} -eq 0 ] && WHICH=(cyclegan gan1)
DATA=$(uv run python -c 'from camawaremoe.utils.paths import data_root; print(data_root())')

FILES=()
for name in "${WHICH[@]}"; do
    case "$name" in
        cyclegan) run=cyclegan_vizwiz_v1; genesis=cyclegan_v1_last.pt; net=D_B ;;
        gan1)     run=gan_es_v2;          genesis=gan1_v2_last.pt;     net=D ;;
        *) echo "unknown GAN '$name': cyclegan or gan1"; exit 2 ;;
    esac
    dir="$DATA/synthetic/$run/model"
    echo "==== $name: $dir"
    if [ ! -e "$dir/last.pt" ]; then
        echo "  no last.pt: nothing to check"
    else
        # Ours? Refuses (exit 1) when it looks like Genesis's.
        uv run python - "$dir/last.pt" "$genesis" "$net" <<'EOF'
import sys
from pathlib import Path
import torch
path, genesis, net = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
ck = torch.load(path, map_location="cpu", weights_only=True)
print(f"  keys: {sorted(ck)}")
if "args" in ck or "train" not in ck:
    sys.exit(f"  REFUSED: {path} is in Genesis's format (args), not ours: not deleted")
if (Path(path).parent / "genesis_checkpoint.json").exists():
    sys.exit(f"  REFUSED: genesis_checkpoint.json says this last.pt was placed from Genesis's: not deleted")
if genesis.exists():
    g = torch.load(genesis, map_location="cpu", weights_only=True)
    if all(torch.equal(ck[net][n], g[net][n]) for n in ck[net]) and ck[net].keys() == g[net].keys():
        sys.exit(f"  REFUSED: {path} has the same {net} weights as {genesis}: not deleted")
print(f"  ours (train: res {ck['train'].get('res')}); Genesis's {net} differs" if genesis.exists() else
      f"  ours (train: res {ck['train'].get('res')})")
EOF
    fi
    while IFS= read -r f; do FILES+=("$f"); done < <(
        find "$dir" -maxdepth 1 -type f \( -name last.pt -o -name 'G_epoch*.pt' -o -name train_done.json \) | sort)
done

if [ ${#FILES[@]} -eq 0 ]; then
    echo "Nothing to delete."
    exit 0
fi
echo
echo "To delete:"
ls -la "${FILES[@]}"
read -r -p 'Type "delete" to delete these files: ' answer
if [ "$answer" != delete ]; then
    echo "Not deleted."
    exit 1
fi
rm -- "${FILES[@]}"
echo "Deleted ${#FILES[@]} files. Next, on the laptop: scripts/replace_gan_checkpoint.sh"
