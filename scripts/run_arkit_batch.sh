#!/usr/bin/env bash
# Download ARKitScenes validation captures, run phase 1 and score scale against ARKit.
set -u
U=https://docs-assets.developer.apple.com/ml-research/datasets/arkitscenes/v1/raw/Validation
cd "$(dirname "$0")/.."
for V in "$@"; do
  D=data/arkitscenes/$V; mkdir -p $D
  for f in $V.mov ${V}_3dod_annotation.json ${V}_3dod_mesh.ply lowres_wide.traj; do
    [ -s $D/$f ] || curl -sfL $U/$V/$f -o $D/$f || echo "[$V] download failed: $f"
  done
  echo "=== $V"
  .venv/bin/real2sim recon $D/$V.mov runs/arkit_$V --n 40 2>&1 | grep -v WARN
  .venv/bin/python scripts/eval_arkit.py runs/arkit_$V $D/lowres_wide.traj > runs/arkit_$V/eval.log 2>&1 || echo "[$V] eval failed"
done
echo DONE
