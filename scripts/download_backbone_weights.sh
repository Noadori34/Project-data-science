#!/usr/bin/env bash
# Download the sprint's best ultrasound backbone (URFM + Stage 1 + last 2 blocks, notebook 11)
# from the GitHub release backbone-weights-v1 into results/checkpoints/foundation_backbones/
# (git-ignored; the Stage 1 backbone is 343 MB). Paths match results/foundation_backbones/best_backbone.json.
# With these files, `Classifier(make_backbone('URFM', 'stage1'))` works without the gated original URFM file.
set -euo pipefail
cd "$(dirname "$0")/.."

RELEASE="https://github.com/Noadori34/Project-data-science/releases/download/backbone-weights-v1"
DIR=results/checkpoints/foundation_backbones
mkdir -p "$DIR/stage1" "$DIR/stage2/URFM__stage1__last2"

fetch() {  # fetch <release asset> <local path>
  if [ ! -s "$2" ]; then
    echo "Downloading $1..."
    wget -q --show-progress -O "$2" "${RELEASE}/$1" \
    || { rm -f "$2"; echo "$1 download failed. See ${RELEASE%/download/*}/tag/backbone-weights-v1"; }
  fi
}
fetch URFM_stage1_backbone.pt "$DIR/stage1/URFM_backbone.pt"
for k in 0 1 2 3 4; do
  fetch "URFM__stage1__last2_fold${k}.pt" "$DIR/stage2/URFM__stage1__last2/fold_${k}.pt"
done
sha256sum -c --ignore-missing scripts/foundation_backbones.sha256

ls -lh "$DIR/stage1" "$DIR/stage2/URFM__stage1__last2"
