#!/usr/bin/env bash
# All 11 scenes of Mip-NeRF 360 and Tanks and Temples, one after another (about 40-60 min each on one L40S).
# usage: bash run_all.sh <MIPNERF360_ROOT> <TANDT_ROOT> <OUT_ROOT>
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd); M=${1:?}; TT=${2:?}; O=${3:?}
for s in bicycle flowers garden stump treehill; do bash "$HERE/run_scene.sh" "$M/$s" images_4 "$O/$s"; done
for s in room counter kitchen bonsai; do bash "$HERE/run_scene.sh" "$M/$s" images_2 "$O/$s" indoor; done
for s in truck train; do bash "$HERE/run_scene.sh" "$TT/$s" images "$O/$s"; done
