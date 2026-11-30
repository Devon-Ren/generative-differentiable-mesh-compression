#!/usr/bin/env bash
# Run ONCE on a LOGIN node (needs internet). Installs: lpips (+VGG weights) into the main env; a separate DA3 env with
# its own torch/xformers (never touches the MeshSplatting env); downloads DA3-LARGE-1.1 weights into $HF_HOME.
source "$(dirname "$0")/env.sh"
echo "== [1/4] main env: lpips + scikit-image check"
main_env
python -c "import skimage, scipy, PIL; print('skimage', skimage.__version__, 'scipy', scipy.__version__)" || pip install scikit-image
python -c "import lpips" 2>/dev/null || pip install --no-deps lpips
python -c "import lpips, torch; lpips.LPIPS(net='vgg', verbose=False); print('lpips + VGG weights cached')" || fail "lpips warm-up"
echo "== [2/4] DA3 env at $DA3_ENV (separate; python 3.11). All installs use the explicit interpreter \$DP."
DP=$DA3_ENV/bin/python
if [ ! -x "$DP" ]; then source /scratch/zr2245/anaconda3/etc/profile.d/conda.sh; conda create -y -p $DA3_ENV python=3.11 || fail "conda create"; fi
$DP -m pip install torch==2.7.1 torchvision==0.22.1 xformers==0.0.31.post1 --index-url https://download.pytorch.org/whl/cu126 || fail "torch/xformers for DA3"
echo "== [3/4] DA3 code"
if [ ! -d $MM/Depth-Anything-3 ]; then git clone https://github.com/ByteDance-Seed/Depth-Anything-3 $MM/Depth-Anything-3 || fail "git clone DA3"; fi
$DP -m pip install -e $MM/Depth-Anything-3 || fail "pip install DA3"
$DP -m pip uninstall -y opencv-python opencv-python-headless
$DP -m pip install "opencv-python-headless==4.11.0.86" "numpy<2" || fail "opencv headless"
$DP -m pip install addict tqdm scipy matplotlib scikit-learn "numpy<2" || fail "DA3 undeclared deps"   # imported by DA3 but missing from its pyproject
echo "== [4/4] DA3 weights -> $HF_HOME"
$DP -c "from huggingface_hub import snapshot_download; p=snapshot_download('depth-anything/DA3-LARGE-1.1'); print('weights at', p)" || fail "weights download"
HF_HUB_OFFLINE=1 $DP -c "from depth_anything_3.api import DepthAnything3; DepthAnything3.from_pretrained('depth-anything/DA3-LARGE-1.1'); print('DA3 import + offline weights load OK')" || fail "DA3 import"
echo "== install_login.sh finished (check above for FAILED lines)"
