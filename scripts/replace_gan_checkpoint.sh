#!/bin/sh
# On the laptop: put Genesis's GAN checkpoints (in the repo root here) on the server, where
# baselines.realism_report looks for them. Run after scripts/remote_delete_own_gan.sh on the server:
#
#     scripts/replace_gan_checkpoint.sh                      # robel@uno.mathcs.emory.edu
#     scripts/replace_gan_checkpoint.sh USER HOST
#
# 1. syncs the code (scripts/sync_to_remote.sh), so the server has scripts/place_genesis_gan.py
# 2. uploads cyclegan_v1_last.pt and gan1_v2_last.pt to ~/diffusion/ (rsync: only what changed)
# 3. on the server, scripts/place_genesis_gan.py: cyclegan -> synthetic/cyclegan_vizwiz_v1/model/last.pt,
#    gan1 -> synthetic/gan_es_v2/model/last.pt, with train.res added from args.res; stops rather than overwrite a
#    different last.pt; checks the report can load both
set -e
USER_=${1:-robel}
HOST=${2:-uno.mathcs.emory.edu}
cd "$(dirname "$0")/.."
for f in cyclegan_v1_last.pt gan1_v2_last.pt; do
    [ -f "$f" ] || { echo "$f is not in $(pwd)"; exit 1; }
done
echo "==== 1. code"
scripts/sync_to_remote.sh "$USER_" "$HOST" > /dev/null
echo "==== 2. upload"
rsync -avP -e 'ssh -p 8092' cyclegan_v1_last.pt gan1_v2_last.pt "$USER_@$HOST:diffusion/"
echo "==== 3. place"
ssh -p 8092 "$USER_@$HOST" 'cd ~/diffusion && uv run python scripts/place_genesis_gan.py cyclegan=cyclegan_v1_last.pt gan1=gan1_v2_last.pt'
echo "Done. Next, on the server: tmux new -s realism 'bash scripts/remote_realism.sh; exec bash'"
