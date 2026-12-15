#!/usr/bin/env bash
# One scene, exactly as in our reproduction: normals -> train 30k -> test metrics from train.log.
# usage: bash run_scene.sh <SCENE_DIR> <IMAGES> <OUT_DIR> [indoor]
#   Mip-NeRF 360 outdoor : IMAGES=images_4          (bicycle flowers garden stump treehill)
#   Mip-NeRF 360 indoor  : IMAGES=images_2, indoor  (room counter kitchen bonsai)
#   Tanks and Temples    : IMAGES=images            (truck train)
set -o pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd); MS=$HERE/mesh-splatting
DATA=$(realpath "${1:?scene dir}"); IMAGES=${2:?images folder}; OUT=$(realpath -m "${3:?output dir}"); FLAG=""
[ "${4:-}" = indoor ] && FLAG="--indoor"
[ -d "$DATA/$IMAGES" ] && [ -f "$DATA/sparse/0/cameras.bin" ] || { echo "FAILED: $DATA needs $IMAGES/ and sparse/0/cameras.bin"; exit 1; }
mkdir -p "$OUT"
NORMALS=$DATA/${IMAGES/images/normals}
n_img=$(ls "$DATA/$IMAGES" | grep -ci '\.jpe\?g$\|\.png$'); n_nrm=$(ls "$NORMALS" 2>/dev/null | grep -ci '\.png$')
if [ "$n_nrm" -lt "$n_img" ]; then
  echo "normals: $n_nrm / $n_img in $NORMALS -> extracting (Metric3D)"
  (cd "$MS" && python extract_normals.py -s "$DATA" -i "$IMAGES") > "$OUT/normals.log" 2>&1 || { echo "FAILED: normals, see $OUT/normals.log"; tail -5 "$OUT/normals.log"; exit 1; }
  n_nrm=$(ls "$NORMALS" | grep -ci '\.png$'); [ "$n_nrm" -ge "$n_img" ] || { echo "FAILED: only $n_nrm / $n_img normal maps"; exit 1; }
fi
echo "train: $DATA ($IMAGES) $FLAG -> $OUT"
(cd "$MS" && python train.py -s "$DATA" -i "$IMAGES" -r 1 --eval --data_device cpu -m "$OUT" --iterations 30000 $FLAG) > "$OUT/train.log" 2>&1 || { echo "FAILED: training, see $OUT/train.log"; tail -20 "$OUT/train.log"; exit 1; }
L=$(grep -h "\[ITER 30000\] Evaluating test" "$OUT/train.log" | tail -1)
echo "$(basename "$DATA") | $L" | tee -a "$(dirname "$OUT")/results.txt"
