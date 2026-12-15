# MeshSplatting reproduction

This is the MeshSplatting code and the exact commands we used to reproduce its numbers on Mip-NeRF 360 and Tanks and Temples. Our test PSNR is within 0.18 dB of the paper on every scene we could compare, and the 9-scene Mip-NeRF 360 mean is 0.03 dB above it.

## What is in this folder

| Path | Content |
|---|---|
| `mesh-splatting/` | The official code (github.com/meshsplatting/mesh-splatting) with its three submodules, as used for training. |
| `UPSTREAM_PROVENANCE.json` | SHA-256 of every file of the original code (1,636 files). |
| `run_scene.sh` | One scene: normal maps, 30k iterations of training, test metrics. |
| `run_all.sh` | The 11 scenes of Mip-NeRF 360 and Tanks and Temples. |

The code is the official code. We changed three lines, none of them in the method:

- `submodules/diff-triangle-mesh-rasterization/setup.py` and `submodules/simple-knn/setup.py`: one added `library_dirs` entry pointing to `$CUDA_HOME/targets/x86_64-linux/lib` and `$CUDA_HOME/lib64`, so that the extensions link on our cluster. These are the only two files whose hash differs from `UPSTREAM_PROVENANCE.json`.
- `scene/dataset_readers.py`, line 315: `np.byte` changed to `np.uint8`. This line is in the NeRF-Synthetic loader only; with recent numpy, `np.byte` overflows and the images are wrong.

## Environment

We used Python 3.11.16, PyTorch 2.7.1 with CUDA 12.6, and one NVIDIA L40S per scene.

```bash
conda create -n mesh_splatting python=3.11
conda activate mesh_splatting
conda install nvidia/label/cuda-12.6.0::cuda
pip install torch==2.7.1 torchvision==0.22.1
pip install lpips plyfile mediapy opencv-python matplotlib tqdm trimesh mmengine mmcv-lite timm
export TORCH_CUDA_ARCH_LIST="8.9"   # the compute capability of your GPU; 8.9 is the L40S
cd mesh-splatting
pip install --no-build-isolation ./submodules/diff-triangle-mesh-rasterization
pip install --no-build-isolation ./submodules/simple-knn
pip install --no-build-isolation -e ./submodules/effrdel
```

We installed `mmcv-lite` in place of the `mmcv` of `requirements.txt`; the normal estimator runs with it. We did not install `fused_ssim`.

## Run

```bash
bash run_scene.sh /data/mipnerf360/garden images_4 /out/garden
bash run_scene.sh /data/mipnerf360/room images_2 /out/room indoor
bash run_scene.sh /data/tandt/truck images /out/truck
```

`run_scene.sh` extracts the normal maps if they are missing, then runs:

```bash
python train.py -s <SCENE> -i <IMAGES> -r 1 --eval --data_device cpu -m <OUT> --iterations 30000 [--indoor]
```

The metrics are the line `[ITER 30000] Evaluating test: ... PSNR ... SSIM ... LPIPS ...` that `train.py` prints at the end (LPIPS with VGG). Each run appends this line to `results.txt` next to the output folder. `run_all.sh` runs the 11 scenes.

## Five things that make a reproduction fail

1. **Indoor scenes need `--indoor`.** For room, counter, kitchen and bonsai, `train.py --indoor` changes 14 optimization settings. Without it, we were 0.26, 0.57, 0.97 and 0.90 dB below the paper on these four scenes, and LPIPS was about 0.07 to 0.14 higher. With it, the four scenes are within 0.09 dB. Outdoor scenes and Tanks and Temples use no flag.

2. **Missing normal maps are skipped without a message.** Training reads `normals_4/` when trained on `images_4` (and `normals_2/` for `images_2`, `normals/` for `images`). If the folder is missing, training runs without normal supervision. `extract_normals.py` writes to `normals/` unless it is given the same `-i` as the training, so `python extract_normals.py -s <SCENE>` followed by training on `images_4` leaves the normals unused. `run_scene.sh` passes the same `-i` to both and checks the count. The normal estimator (Metric3D) is downloaded through `torch.hub` on the first call, so run the first extraction on a node with internet access or with a filled `TORCH_HOME`.

3. **The GitHub "Download ZIP" has no submodules.** The three folders under `submodules/` are empty in it. Use `git clone --recursive`, or this folder.

4. **The scripts in `bash_scripts/` do not match `train.py`.** They pass options such as `--max_shapes`, `--outdoor` and `--lr_sigma` that this `train.py` does not define, so they stop with an argparse error. `full_eval.py` uses the same commands as `run_scene.sh`.

5. **Image resolution.** Mip-NeRF 360 outdoor scenes use `images_4`, indoor scenes `images_2`, Tanks and Temples `images`, always with `-r 1`.

## Our numbers

Test PSNR / SSIM / LPIPS after 30k iterations. Paper: the per-scene tables of the MeshSplatting supplementary material.

| scene | paper | ours | PSNR difference |
|---|---|---|---|
| bicycle | | 23.03 | |
| flowers | 19.34 / 0.480 / 0.417 | 19.45 / 0.492 / 0.409 | +0.11 |
| garden | 24.70 / 0.762 / 0.217 | 24.73 / 0.762 / 0.249 | +0.03 |
| stump | | 24.93 | |
| treehill | 20.53 / 0.540 / 0.428 | 20.39 / 0.539 / 0.427 | -0.14 |
| room (indoor) | 28.52 / 0.873 / 0.271 | 28.48 / 0.874 / 0.271 | -0.04 |
| counter (indoor) | 26.51 / 0.846 / 0.279 | 26.48 / 0.846 / 0.279 | -0.03 |
| kitchen (indoor) | 27.42 / 0.858 / 0.227 | 27.47 / 0.859 / 0.227 | +0.05 |
| bonsai (indoor) | 28.19 / 0.876 / 0.294 | 28.28 / 0.879 / 0.294 | +0.09 |
| truck | 22.32 / 0.799 / 0.237 | 22.39 / 0.807 / 0.226 | +0.07 |
| train | 18.72 / 0.693 / 0.337 | 18.90 / 0.712 / 0.319 | +0.18 |
| **Mip-NeRF 360, mean of 9** | 24.78 / 0.728 / 0.310 | 24.81 / 0.731 / 0.309 | +0.03 |
| **Tanks and Temples, mean of 2** | 20.52 / 0.745 / 0.287 | 20.64 / 0.759 / 0.272 | +0.12 |

Empty cells: we have not written down the paper's per-scene value for bicycle and stump, or our SSIM and LPIPS for them.

The final models have 1.9 M (truck) to 3.0 M (treehill) vertices and take 430 to 740 MB in 32-bit floats.
