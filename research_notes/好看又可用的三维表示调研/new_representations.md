# New 3D scene representations beyond plain 3DGS and plain meshes (2024-2026), for photorealistic real-scene capture

Notes compiled 2026-12-02. Conventions used throughout:

- "M360" = Mip-NeRF 360, "T&T" = Tanks and Temples, "DB" = Deep Blending.
- Numbers are copied from the cited paper's own tables (read through the arXiv HTML version). "not reported" = the paper page did not contain the number.
- **Reference numbers for 3DGS differ between papers** and must not be mixed: 27.21 PSNR / 0.815 SSIM / 0.214 LPIPS is the original 9-scene M360 average quoted by most 2025 papers; 28.69 is quoted by Radiant Foam and Gaussian Frosting (their per-scene tables list 7 scenes, so this is most likely the 7-public-scene subset; that reading is my inference); BBSplat and Textured Gaussians use their own re-trained baselines.
- **"Mesh-based NVS" (render the extracted opaque mesh) and "Gaussian-rendered NVS" (render the splats that the mesh came from) are different measurements.** Many "surface reconstruction" papers report only the latter for PSNR.
- Property flags (a) closed/watertight or true surface, (b) collision/physics, (c) standard engine / WebGL without sorted custom renderer, (d) thin/translucent/fuzzy content. A flag is marked [stated] when the paper says it and [inferred] when I derived it from the description of the method.

## 1. New primitives: Triangle Splatting, Triangle Splatting+, MeshSplatting, 3D Convex Splatting, Deformable Beta Splatting, 2DGS/surfels, GOF, RaDe-GS, PGSR, LinPrim, DiffSoup, Meshtryoshka

### Takeaway
The primitives that stay volumetric/semi-transparent (Triangle Splatting, 3DCS, DBS, LinPrim, and Gaussian-rendered 2DGS/GOF/RaDe-GS/PGSR) match or beat 3DGS on M360 (27.2-28.75 dB) but still need a sorted alpha-blending renderer; the ones that deliver opaque, engine-ready triangles (Triangle Splatting+, MeshSplatting, MiLo-as-mesh, Meshtryoshka, DiffSoup) sit at 24.1-25.2 dB on M360, i.e. 2-3 dB below 3DGS, and none of them guarantees a watertight scene.

### Cited Findings

**Opaque / mesh-delivering methods, mesh-rendered M360 and T&T (table shared by the Triangle Splatting+ and MeshSplatting papers)**

| Method | M360 PSNR / LPIPS / SSIM | M360 #verts | T&T PSNR / LPIPS / SSIM | T&T #verts | Connected? |
|---|---|---|---|---|---|
| 3DGS (reference, not a mesh) | 27.21 / 0.214 / 0.815 | - | 23.14 / 0.183 / 0.841 | - | - |
| Triangle Splatting (soft, reference) | 27.16 / 0.191 / 0.814 | - | 23.14 / 0.143 / 0.857 | - | no |
| 2DGS (mesh rendered) | 15.36 / 0.474 / 0.498 | 2M | 14.23 / 0.485 / 0.569 | 16M | yes |
| GOF (mesh rendered) | 20.78 / 0.465 / 0.573 | 33M | 21.69 / 0.326 / 0.690 | 12M | yes |
| RaDe-GS (mesh rendered) | 23.56 / 0.361 / 0.668 | 31M | 20.51 / 0.344 / 0.659 | 10M | yes |
| MiLo (mesh rendered) | 24.09 / 0.323 / 0.688 | 7M | 21.46 / 0.348 / 0.706 | 4M | yes |
| Triangle Splatting, opaque-only variant | 21.05 / 0.462 / 0.558 | 3M | 17.27 / 0.402 / 0.600 | 6M | no |
| Triangle Splatting+ | 25.21 / 0.294 / 0.742 | 2M | 20.91 / 0.249 / 0.773 | 2M | "semi" |
| MeshSplatting | 24.78 / 0.310 / 0.728 | 3M | 20.52 / 0.287 / 0.745 | 2M | yes |

— [Triangle Splatting+ arXiv 2509.25122](https://arxiv.org/html/2509.25122), [MeshSplatting arXiv 2512.06818](https://arxiv.org/html/2512.06818)

- **Triangle Splatting (arXiv 2505.19175, May 2025).** M360 outdoor 24.27 PSNR / 0.722 SSIM / 0.217 LPIPS, indoor 30.80 / 0.928 / 0.160, average LPIPS 0.191 at 97 FPS; T&T 23.14 / 0.857 / 0.143 at 165 FPS (3DGS in the same table: outdoor 24.64, indoor 30.41, 134 FPS; T&T 23.14, 154 FPS). Training 39 min, memory 795 MB (3DGS 42 min, 734 MB), measured on an NVIDIA A100. Primitive count not reported. — [arXiv 2505.19175](https://arxiv.org/html/2505.19175)
- Triangle Splatting, mesh-rasterizer speed for Garden with about 2M triangles: MacBook M4 500 / 370 / 160 FPS at HD / Full HD / 4K; RTX 4090 2,400 / 1,900 / 1,050 FPS. The paper is internally inconsistent on the laptop figure ("300+ FPS" in a figure, "500 FPS at HD" in the text). — [arXiv 2505.19175](https://arxiv.org/html/2505.19175)
- Triangle Splatting output is a "triangle soup" of unstructured, disconnected triangles; opacity and sharpness are learned and only pushed towards opaque in the final 5,000 iterations; triangles are depth-sorted by center per tile, which can cause popping. Stated limitations: a connected mesh needs extra steps, floaters outdoors, and game-engine visuals were not specifically optimized. — [arXiv 2505.19175](https://arxiv.org/html/2505.19175)
- **Triangle Splatting+ (arXiv 2509.25122, Sep 2025).** Training 39 min on M360 and 25 min on T&T (A100). Memory, file size and FPS not reported. About 80% of triangles connect to at least one other triangle; each vertex connects to about 1.5 triangles on average; watertightness is not claimed. Output is opaque coloured triangles loaded into Unity with the off-the-shelf non-convex mesh collider for physics interaction and walkable environments (PLY files and a Unity project released for Garden, Bicycle, Truck). — [arXiv 2509.25122](https://arxiv.org/html/2509.25122)
- Triangle Splatting+ ablation that isolates the cost of opacity (M360, baseline hard edge + opaque = 25.28 PSNR / 0.289 LPIPS / 0.751 SSIM): soft edge + opaque +0.31 dB; hard edge + free opacity +1.26 dB; soft + free +1.34 dB. Removing sigma decay costs -6.84 dB. — [arXiv 2509.25122](https://arxiv.org/html/2509.25122)
- Triangle Splatting+ stated limitations: incomplete geometry in sparse backgrounds; quality degrades outside the training-view orbit and opaque triangles make this "more pronounced"; transparent objects (glasses, bottles) are difficult with opaque triangles only; depends on the initial point cloud. — [arXiv 2509.25122](https://arxiv.org/html/2509.25122)
- **MeshSplatting (arXiv 2512.06818, Dec 2025).** Abstract claim: +0.69 dB PSNR over MiLo on M360, 2x faster training, 2x less memory. M360: training 48 min, 220 FPS HD / 190 FPS Full HD, 100 MB (MiLo: 106 min, 170 / 160 FPS, 253 MB; GOF 74 min, 1.5 GB, OOM; RaDe-GS 84 min, 1.1 GB, OOM). Training on NVIDIA A100 40GB; FPS on a consumer MacBook M4. — [arXiv 2512.06818](https://arxiv.org/html/2512.06818)
- MeshSplatting mesh statistics: connectivity via restricted Delaunay triangulation; per-vertex spherical-harmonic colour; mean 3.7 neighbours per triangle and under 2% isolated triangles on Garden; watertightness is not enforced and the mesh "remains not fully watertight"; zero overdraw after training; Unity demo with off-the-shelf non-convex mesh collider and "no post-processing". Vertex count vs. quality: 2M vertices 22.14 PSNR, 5M vertices +0.46 dB. DTU mean Chamfer 0.79 (MiLo 0.68, RaDe-GS 0.68, 2DGS 0.80, Triangle Splatting 1.06). — [arXiv 2512.06818](https://arxiv.org/html/2512.06818)
- MeshSplatting stated limitations: sparse backgrounds incomplete; quality degrades outside the training orbit; transparent objects are hard with opaque triangles; no guarantee against self-intersection/overlap. Ablation: removing SH costs -2.07 dB, removing stage 2 costs -8.56 dB. — [arXiv 2512.06818](https://arxiv.org/html/2512.06818)
- **Meshtryoshka (arXiv 2606.28622, Jun 2026; Charatan, Xu, Szeliski, Kopanas, Sitzmann).** Nested mesh shells extracted from an SDF every forward pass, each shell rasterized with an off-the-shelf non-differentiable rasterizer and alpha-composited; 5 shells by default at transmittance 0.9, 0.5, 0.1, 0.01, 0.001. M360: all layers 24.34 PSNR / 0.686 SSIM / 0.367 LPIPS; zero level set only (single opaque surface) 24.30 / 0.684 / 0.369; versus Zip-NeRF 28.54 / 0.828 / 0.189 and 3DGS 27.21 / 0.815 / 0.214. NeRF-Synthetic: 29.36 (all layers), 29.37 (zero level set), nvdiffrec-Flexicubes 29.22, NeuS2 29.72, Zip-NeRF 33.10. Training about 4 hours on one H200. Triangle count, memory and FPS not reported; the paper says its triangle count is larger than primitive-based methods. Stated limitations: more triangles, slower training, thin "floaters", high-frequency artifacts at low camera angles and in sparsely observed regions. — [arXiv 2606.28622](https://arxiv.org/html/2606.28622)
- **DiffSoup (arXiv 2603.27151, Mar 2026, rev. Aug 2026; Tojo, Bickel, Umetani).** Unstructured triangle soup with neural textures and binary opacity trained by stochastic opacity masking; rendered with standard depth testing plus a deferred MLP pass. M360 at 15K primitives for every method: DiffSoup 24.76 PSNR / 0.748 SSIM / 0.204 LPIPS; Textured Gaussians 24.80 / 0.697 / 0.270; 3DGS 23.72 / 0.664 / 0.420; Triangle Splatting 22.81 / 0.634 / 0.430. — [arXiv 2603.27151](https://arxiv.org/html/2603.27151)
- DiffSoup speed and size (M360): 1.96K FPS full resolution on RTX 4090 (CUDA), 146 FPS on a MacBook Pro M3 Pro; 67.5M parameters; storage 44.3 MB and memory 65.9 MB at 15K primitives (MobileNeRF 118 MB storage / 329 MB memory at 209K primitives; Textured Gaussians 576 MB at 15K); supplementary video reports an average of 51 FPS at 2K x 1K on an iPhone 15. Training 10,000 iterations, 8 min 40 s average on synthetic scenes. Typically fewer than 20,000 triangles. No WebGL claim is made. — [arXiv 2603.27151](https://arxiv.org/html/2603.27151)
- DiffSoup stated limitations: the opaque single-layer shading model cannot represent transparent objects well, nor thin structures such as hair and fur; it does not yet match volumetric pipelines such as Adaptive Shells; anti-aliasing of thin structures is future work. No connectivity or watertightness claim. — [arXiv 2603.27151](https://arxiv.org/html/2603.27151)
- **3D Convex Splatting (arXiv 2411.14974, CVPR 2025).** M360: 3DCS 27.29 PSNR / 0.802 SSIM / 0.207 LPIPS, 87 min, 25 FPS, 666 MB; light variant 26.66 / 0.769 / 0.266, 53 min, 47 FPS, 77 MB; 3DGS 27.21 / 0.815 / 0.214, 42 min, 134 FPS, 734 MB. T&T: 3DCS 23.95 / 0.851 / 0.157 (282 MB, 33 FPS) vs 3DGS 23.14 / 0.841 / 0.183 (411 MB, 154 FPS). DB: 29.81 vs 29.41. No mesh or surface extraction is reported; primitive counts not given numerically. Limitation: strengths "become less pronounced" outdoors, slower than 3DGS. — [arXiv 2411.14974](https://arxiv.org/html/2411.14974)
- **Deformable Beta Splatting (arXiv 2501.18630, SIGGRAPH 2025).** M360: DBS full 28.75 / 0.845 / 0.179, DBS 30K 28.60 / 0.844 / 0.182, vs 3DGS 27.20 / 0.815 / 0.214, 3DGS-MCMC 28.29 / 0.840 / 0.210, Zip-NeRF 28.54 / 0.828 / 0.189. T&T 24.85 / 0.870 / 0.140; DB 30.12 / 0.914 / 0.236. Storage 356.04 MB vs 797.06 MB for 3DGS, 123 FPS vs 116 FPS, training 16-22 min. Primitive count 3.11M (3DGS 3.35M). No mesh/surface results. Limitations: popping from depth-sorting errors, mirror-like highlights, flat geometry for distant backgrounds. — [arXiv 2501.18630](https://arxiv.org/html/2501.18630)
- **LinPrim (arXiv 2501.16312).** Octahedron/tetrahedron primitives bounded by triangular faces, but rendered as transparent homogeneous volumes sorted front-to-back per tile. M360: LinPrim 26.63 PSNR / 0.803 SSIM / 0.221 LPIPS with 1.79M primitives vs 3DGS 27.43 / 0.813 / 0.217 with 3.32M; tetrahedron variant 25.96 PSNR. Render time on RTX 3090, M360: LinPrim 34.6 ms (29 FPS), tetrahedra 15.2 ms (66 FPS), 3DGS 8.8 ms. File size on one ScanNet++ scene 81 MB vs 193 MB. Directly optimizing meshes is listed as future work. — [arXiv 2501.16312](https://arxiv.org/html/2501.16312)
- **2DGS, GOF, RaDe-GS, SuGaR, BakedSDF — Gaussian-rendered M360 as tabulated in the MiLo paper (indoor PSNR / outdoor PSNR):** 3DGS 30.41 / 24.64; Mip-Splatting 30.90 / 24.65; BakedSDF 27.06 / 22.47; SuGaR 29.43 / 22.93; 2DGS 30.40 / 24.34; GOF 30.79 / 24.82; RaDe-GS 30.74 / 25.17; MiLo base 29.96 / 24.47; MiLo dense 30.76 / 24.81. — [MiLo arXiv 2506.24096](https://arxiv.org/html/2506.24096v2)
- **PGSR (arXiv 2406.06521).** M360 average (Gaussian-rendered): PGSR 27.25 / 0.833 / 0.178; 3DGS 27.24 / 0.803 / 0.246; 2DGS 27.03 / 0.804 / 0.239; GOF 27.78 / 0.835 / 0.196; SuGaR 26.10 / 0.771 / 0.283. DTU mean Chamfer: PGSR 0.52 (0.5 h), 2DGS 0.80, GOF 0.74, SuGaR 1.33, Neuralangelo 0.61. T&T mean F1: PGSR 0.52, GOF 0.46, 2DGS 0.32, SuGaR 0.19, Neuralangelo 0.50. Limitations: missing-view regions, reflective surfaces, residual floaters. — [arXiv 2406.06521](https://arxiv.org/html/2406.06521)
- Mesh sizes of TSDF/tetrahedra-extracted meshes on T&T (averages): 2DGS 16.39M vertices / 557.1 MB; GOF 16.49M / 600.0 MB; RaDe-GS 14.75M / 592.0 MB; MiLo base 4.36M vertices, 8.97M triangles, 179.6 MB; MiLo dense 6.89M / 276.1 MB. — [MiLo arXiv 2506.24096](https://arxiv.org/html/2506.24096v2)

**Property flags for this family**

| Method | (a) closed / true surface | (b) collision / physics | (c) engine / WebGL without sorted renderer | (d) thin / translucent / fuzzy |
|---|---|---|---|---|
| Triangle Splatting | no, disconnected soup [stated] | not as delivered [inferred] | only after forcing opaque, with a visible quality drop [stated in MeshSplatting] | yes while soft/semi-transparent [inferred] |
| Triangle Splatting+ | semi-connected surface, not watertight [stated] | Unity non-convex mesh collider demo [stated] | yes, opaque triangles [stated] | no for transparent objects [stated] |
| MeshSplatting | connected, not fully watertight [stated] | Unity mesh collider demo [stated] | yes, zero overdraw [stated] | no for transparent objects [stated] |
| Meshtryoshka | SDF level sets; watertightness not stated | not discussed | zero-level-set mesh is a plain mesh; full model needs ordered compositing of 5 shells [inferred] | partly, via shells [inferred] |
| DiffSoup | no claim, unstructured soup [stated] | not discussed | depth test only, but needs neural-texture MLP deferred pass [stated] | no: transparent objects, hair, fur [stated] |
| 3DCS / DBS / LinPrim | no surface delivered [stated] | no [inferred] | no, sorted alpha blending [inferred / stated for LinPrim, DBS] | yes [inferred] |
| 2DGS / GOF / RaDe-GS / PGSR | mesh by post-hoc TSDF or tetrahedra extraction [stated] | via extracted mesh [inferred] | splats no; extracted mesh yes but at 15-24 dB [stated numbers above] | splats yes, mesh no [inferred] |

### Inferences
- The opacity constraint itself is worth about 1.3 dB on M360: Triangle Splatting+ gains +1.26 to +1.34 dB when opacity is freed (25.28 -> about 26.6), which leaves roughly 0.6 dB to 3DGS (27.21) attributable to other factors (connectivity, hard edges, pruning). This is computed by me from the ablation table, not stated by the authors.
- Enforcing connectivity costs a further ~0.4 dB at similar vertex budgets (Triangle Splatting+ 25.21 semi-connected vs MeshSplatting 24.78 connected), again my reading of the two papers' tables.
- Meshtryoshka's "all layers" and "zero level set" numbers are within 0.04 dB, so in its current form the extra shells add almost nothing over a single opaque surface on M360; the 24.3 dB level matches the other opaque-mesh methods.
- At an extreme budget (15K primitives, 44 MB) DiffSoup's 24.76 dB equals what MeshSplatting gets with 3M vertices / 100 MB, so textured large triangles are a far more compact way to reach the "opaque plateau" than vertex-coloured micro-triangles, but neither breaks through it.
- Per-vertex-colour meshes (Triangle Splatting+, MeshSplatting) need millions of vertices because appearance resolution is tied to geometric resolution.

### Gaps
- Triangle Splatting+ does not report file size, memory or FPS; Meshtryoshka does not report triangle counts, memory, FPS or T&T/DTU numbers.
- I did not open the original 2DGS, GOF and RaDe-GS papers; their numbers above are as re-tabulated by MiLo, PGSR, Triangle Splatting+ and MeshSplatting.
- Elastic Triangle Splatting (arXiv 2608.29106, Aug 2026; Shi, Qian, Cremers) proposes an "elastic" boundary kernel for triangle splats and claims to outperform existing kernels on most NVS benchmarks, but the abstract page gives no numbers and I did not read the full text. — [arXiv 2608.29106](https://arxiv.org/abs/2608.29106)

## 2. Textured / billboard primitives: BBSplat, Textured Gaussians, GStex, Gaussian Billboards

### Takeaway
Per-primitive textures buy the same PSNR with 3-10x fewer primitives (BBSplat 27.49 dB on M360 with 60K billboards in 38 MB), but every method in this family is still a semi-transparent, depth-sorted splat renderer that is slower than 3DGS; none delivers a surface, a collider, or a stock-engine asset.

### Cited Findings
- **BBSplat (arXiv 2411.08508).** Billboards with learned 16x16 RGB and alpha textures. Fixed-storage comparison on M360: BBSplat 27.49 PSNR / 0.8175 SSIM / 0.2336 LPIPS at 60K primitives, 38 MB, 96 FPS; 3DGS 25.25 / 0.7800 / 0.3179 at 160K, 38 MB, 866 FPS; 2DGS 23.85 at 160K, 37 MB. T&T at 19 MB: BBSplat 24.32 (30K) vs 3DGS 20.90 (80K). DTU at 7 MB: BBSplat 29.39 (15K) vs 3DGS 26.10 (30K). — [arXiv 2411.08508](https://arxiv.org/html/2411.08508)
- BBSplat at large budgets on M360: BBSplat 28.33 / 0.8450 / 0.1971 at 400K primitives, 239 MB, 28 FPS; 3DGS 28.97 / 0.8694 / 0.1845 at 3174K, 751 MB, 299 FPS; 2DGS 28.15 at 2278K, 530 MB, 51 FPS. T&T: BBSplat 25.12 (300K, 169 MB, 47 FPS) vs 3DGS 24.31 (1274K, 301 MB, 441 FPS). All on one RTX 4090. — [arXiv 2411.08508](https://arxiv.org/html/2411.08508)
- BBSplat: training about 40 min per scene versus about 5 min for 3DGS; DTU mesh-extraction Chamfer 0.91 (2DGS 0.80, SuGaR 1.33, 3DGS 1.96); stated weakness on outdoor M360 scenes with many small monochromatic details such as leaves, and over-fitting with more primitives outdoors. — [arXiv 2411.08508](https://arxiv.org/html/2411.08508)
- **Textured Gaussians (arXiv 2411.18625, CVPR 2025).** RGBA 4x4 texture per Gaussian. M360 at 100% / 10% / 1% of default Gaussian count: ours 27.35 / 26.32 / 23.73 PSNR versus re-trained 3DGS* 27.26 / 25.77 / 22.37. T&T: 24.26 / 23.41 / 21.10 vs 24.18 / 22.82 / 19.90. At matched model size on M360: 3DGS* 27.26 (4.4M Gaussians), alpha-only textures 27.37 (3.1M), RGBA 27.26 (3.5M). — [arXiv 2411.18625](https://arxiv.org/html/2411.18625)
- Textured Gaussians cost at equal Gaussian count (2.12M, averaged over 26 scenes): model 261.2 MB vs 125.3 MB for 3DGS; GPU memory 4.0 GB vs 2.4 GB; inference 0.123 s vs 0.073 s per frame; training about 2x 3DGS. Stated limitation: 2D diffuse textures assume content lies on a local surface and do not model spatially varying specular colour. — [arXiv 2411.18625](https://arxiv.org/html/2411.18625)
- In DiffSoup's 15K-primitive M360 comparison, Textured Gaussians reach 24.80 PSNR but render at 16.8 FPS (full resolution, RTX 4090) with 151M parameters and 576 MB, versus DiffSoup's 1.96K FPS and 44.3 MB. — [DiffSoup arXiv 2603.27151](https://arxiv.org/html/2603.27151)
- **Gaussian Billboards (arXiv 2412.12734).** NxN colour grid on 2DGS (N=4 recommended, capped at 8x8 by GPU shared memory). On a face capture, primitives drop from 90,566 to 64,461 at near-equal test PSNR (27.5 vs 27.6) with LPIPS 0.263 vs 0.273; training 95 vs 80 min. M360 results are only in a figure: better LPIPS than 2DGS on all scenes, better SSIM in 5 of 7. No 3DGS comparison, FPS or storage reported. — [arXiv 2412.12734](https://arxiv.org/pdf/2412.12734)
- **GStex (arXiv 2409.12954, WACV 2025).** Per-primitive texturing of 2D Gaussians so that "even a single Gaussian can be used to capture appearance details"; claims improved NVS over 2DGS at reduced primitive counts and supports appearance editing / re-texturing. The abstract page contains no numbers. — [arXiv 2409.12954](https://arxiv.org/abs/2409.12954)
- In Triangle Splatting's comparison table, BBSplat scores M360 outdoor 23.55 / indoor 30.62 PSNR at 25 FPS and 175 MB, T&T 25.12 PSNR at 66 FPS. — [Triangle Splatting arXiv 2505.19175](https://arxiv.org/html/2505.19175)

**Property flags:** (a) no closed surface; BBSplat can extract a mesh post hoc (DTU Chamfer 0.91) [stated]. (b) not addressed [none of the papers discusses collision]. (c) no: alpha-blended, sorted splats with custom rasterizers [inferred from the method descriptions; no engine claim found]. (d) yes, alpha textures handle thin and semi-transparent content [inferred], but BBSplat itself states outdoor foliage is its weak case.

### Inferences
- Textures decouple appearance from geometry and shrink primitive count by roughly 3-10x at equal PSNR, but increase per-primitive cost so that FPS falls below 3DGS (BBSplat 28 FPS vs 299 FPS at the high-quality setting). The family optimizes storage, not engine compatibility.
- A billboard with an alpha texture is geometrically an alpha-tested/alpha-blended quad, which a stock engine can draw, but with thousands of overlapping semi-transparent quads the result depends on sorting; this is my inference and no paper in this family reports a stock-engine deployment.

### Gaps
- GStex and Gaussian Billboards M360 numbers were not available in text form.
- No paper in this family reports collision, watertightness or engine deployment.

## 3. Volumetric-mesh hybrids: Radiant Foam, Radiance Meshes, Adaptive Shells, Gaussian Frosting, SuGaR, MiLo, mesh+Gaussian hybrids, Binary Opacity Grids, BakedSDF, MobileNeRF

### Takeaway
Hybrids that keep a volumetric component (Gaussian Frosting 28.38 dB vs 3DGS 28.69; Radiant Foam 28.47 vs 28.69; Radiance Meshes within 0.25-0.44 dB of 3DGS) nearly close the gap but the delivered asset still needs sorting, ray tracing or a splat pass; the baked opaque-mesh assets (BakedSDF, MobileNeRF, Binary Opacity Grids, MiLo-as-mesh) remain at 22-24 dB outdoors and 27-28 dB indoors.

### Cited Findings
- **Radiant Foam (arXiv 2502.01157, ICCV 2025).** 3D Voronoi diagram of learnable sites, ray traced through the dual Delaunay connectivity with no rasterization sort. M360: 28.47 PSNR / 0.83 SSIM / 0.21 LPIPS at 200 FPS; 3DGS 28.69 / 0.87 / 0.22 at 293 FPS; 3DGS-MCMC 29.72; 3DGRT 28.71 at 78 FPS. DB: 28.95 / 0.89 / 0.26 at 301 FPS vs 3DGS 29.41. Training about 70 min on Bonsai with an RTX 4090. Cell count and memory not reported. The paper does not describe surface-mesh extraction. Stated limitation: many small empty cells are needed to define a surface; triangulation fails with near-duplicate points; background degrades without SfM initialization. — [arXiv 2502.01157](https://arxiv.org/html/2502.01157)
- **Radiance Meshes (arXiv 2512.04076, CVPR 2026; Mai, Hedstrom, Kopanas, Kontkanen, Kuester, Barron).** Delaunay tetrahedra with constant density and linearly varying colour, rasterized as semi-transparent triangles. M360 outdoor: 24.38 PSNR / 0.721 SSIM / 0.292 LPIPS, 9.3M primitives, 240 FPS, 4.515 GPU-hours; 3DGS 24.63 / 0.729 / 0.271, 7.4M, 145 FPS, 0.609 GPU-hours. M360 indoor: 30.61 / 0.920 / 0.252, 4.2M, 384 FPS vs 3DGS 31.05 / 0.924 / 0.238, 1.5M, 251 FPS. T&T+DB: 26.45 vs 26.65. Radiant Foam re-run in this table: outdoor 23.90, indoor 30.66, T&T+DB 19.20. RTX 4090. — [arXiv 2512.04076](https://arxiv.org/html/2512.04076v1)
- Radiance Meshes: tetrahedra are sorted front to back by circumsphere power; OptiX ray tracing at 84 FPS (outdoor) / 190 FPS (indoor); about 15 million tetrahedra fit on a 24 GB RTX 4090 whereas Radiant Foam ran out of memory at about 3.3 million cells; the web viewer uses instanced rendering in JavaScript and WebGL; a surface mesh can be extracted by thresholding tetrahedra by peak contribution; xPBD physics simulation on the mesh vertices is demonstrated. The paper's FPS includes frame-buffer display time while baselines' do not. — [arXiv 2512.04076](https://arxiv.org/html/2512.04076v1)
- **MiLo (arXiv 2506.24096, SIGGRAPH Asia 2025).** Mesh extracted differentiably from Gaussians at every iteration (Gaussians as Delaunay pivots). Mesh-rendered NVS: M360 24.09 PSNR / 0.6885 SSIM / 0.3235 LPIPS with 0.46M Gaussians and 6.73M vertices; T&T 21.46 with 4.36M vertices; DB 28.04 with 5.40M vertices. Gaussian-rendered M360: base 29.96 indoor / 24.47 outdoor, dense 30.76 / 24.81. DTU Chamfer 0.68 in 25 min; T&T F1 0.47 (base, 50 min) to 0.49 (dense, 110 min). Mesh sizes in a figure: Stump 320 MB, Garden 301 MB, Barn 313 MB. FPS not reported. — [arXiv 2506.24096](https://arxiv.org/html/2506.24096v2)
- MiLo states its meshes are "watertight surfaces suitable for downstream tasks like physics simulation" and lightweight with an empty interior; no quantitative watertightness measure is given. Stated limitations: longer training than 3DGS, dependence on the initial Gaussian distribution, and the mesh-based NVS metric assumes dense test views. — [arXiv 2506.24096](https://arxiv.org/html/2506.24096v2)
- **Gaussian Frosting (arXiv 2403.14554, ECCV 2024).** Mesh plus an adaptive-thickness "frosting" layer of Gaussians bound to the mesh. M360 average, "with mesh" methods: Frosting 28.38 / 0.856 / 0.205; SuGaR 27.27 / 0.820 / 0.253; Adaptive Shells 26.61 / 0.758 / 0.330; BakedSDF 25.57 / 0.730 / 0.321; MobileNeRF 24.52 / 0.657 / 0.457; NeRFMeshing 23.15; reference 3DGS 28.69 / 0.870 / 0.182. 5 million Gaussians for real scenes; 45-90 min on one V100; FPS and mesh vertex count not reported. — [arXiv 2403.14554](https://arxiv.org/html/2403.14554)
- **SuGaR conflicting numbers.** SuGaR's M360 PSNR is 27.27 in the Frosting table, 26.10 in the PGSR table, and 29.43 indoor / 22.93 outdoor in the MiLo table; these are Gaussian-on-mesh hybrid renders under different scene subsets/settings, not opaque-mesh renders. — [Frosting](https://arxiv.org/html/2403.14554); [PGSR](https://arxiv.org/html/2406.06521); [MiLo](https://arxiv.org/html/2506.24096v2)
- **Adaptive Shells (arXiv 2311.10091, SIGGRAPH Asia 2023).** Delivered asset: two explicit triangle meshes (inner and outer shell) plus a hash-grid neural field with small MLP decoders evaluated inside the shell. M360 outdoor 23.17 / 0.606 / 0.389, indoor 29.19 / 0.872 / 0.285; 36.18 FPS at 1080p on an RTX 4090 with 17.05 samples per ray. Limitation: thin structures omitted from the shell cannot be recovered; backgrounds poorly resolved. — [arXiv 2311.10091](https://arxiv.org/html/2311.10091)
- **Binary Opacity Grids (arXiv 2402.12377, SIGGRAPH 2024).** M360 outdoor: BOG (SSAA) 23.94 / 0.680 / 0.263; BakedSDF 22.47 / 0.585 / 0.349; MobileNeRF 21.95 / 0.470 / 0.470; 3DGS 24.64 / 0.731 / 0.234; Zip-NeRF 25.68; SMERF 25.32. Indoor: BOG 27.71 / 0.873 / 0.227; BakedSDF 27.06; 3DGS 30.41; Zip-NeRF 32.65. — [arXiv 2402.12377](https://arxiv.org/html/2402.12377)
- Binary Opacity Grids asset: after simplification and culling, 7M vertices / 10M faces, mesh 0.20 GiB on disk, appearance model (triplanes + low-resolution voxel grid, not UV textures) 0.65 GiB, total 0.85 GiB disk / 0.94 GiB VRAM; outdoor face counts 13M vs 40M for BakedSDF. FPS on M360 outdoor: 67 on a Pixel 8 Pro (400x750), 448 on a MacBook M1 Pro (1280x720), 927 on an RTX 3090 (1080p); BakedSDF 19 / 81 / 412; 3DGS 176 on desktop. Training time not reported. Limitation: quality gap to volumetric methods is larger indoors; underconstrained background inflates the mesh. — [arXiv 2402.12377](https://arxiv.org/html/2402.12377)
- **MobileNeRF** at reduced budget collapses under naive decimation: MobileNeRF + QEM to 15K faces gives 8.44-17.35 PSNR on NeRF-Synthetic scenes versus 23.82-31.02 at 159K faces; its storage is 118 MB / 329 MB memory at 209K primitives and it exceeded the browser memory limit in DiffSoup's multi-object scene. — [DiffSoup arXiv 2603.27151](https://arxiv.org/html/2603.27151)
- **Hybrid Mesh-Gaussian for indoor scenes (arXiv 2506.06988, IJCAI 2025).** Textured opaque mesh (rendered with nvdiffrast) for flat regions, Gaussians in front of the mesh alpha-blended on top: final pixel = Gaussian colour + remaining transmittance x mesh colour. DB: 3DGS 29.55 PSNR with 2.634M Gaussians at 346 FPS; 3DGS + mesh 29.48 with 1.698M at 498 FPS. ScanNet++: 24.22 with 0.911M vs 24.28 with 0.742M. Replica upper bound: 36.32 PSNR with 0.295 (M) Gaussians at 446 FPS vs 35.96 with 1.667 at 122 FPS. Texture map 6.012 MB. Limitations: mesh vertices not optimized, mesh has no view-dependent effects, less effective in intricate scenes. — [arXiv 2506.06988](https://arxiv.org/html/2506.06988v1)
- **OMeGa (arXiv 2509.24308, Sep 2025).** Jointly optimizes an explicit triangle mesh and 2D Gaussian splats bound to the mesh frame for indoor scenes; claims 47.3% lower Chamfer-L1 than 2DGS with "competitive" NVS; no PSNR in the abstract. — [arXiv 2509.24308](https://arxiv.org/abs/2509.24308)
- **ADELE (arXiv 2609.06723, SIGGRAPH Asia 2026).** Optimizable Delaunay tetrahedral grid + hash grid, SDF extracted with Marching Tetrahedra "resulting in a watertight mesh". DTU mean Chamfer 0.53 (PGSR 0.53, MiLo 0.68, MeshSplatting 0.79, Triangle Splatting 1.06). NeRF-Synthetic PSNR native / mesh-only: ADELE 29.68 / 26.47; MiLo 31.85 / 24.43; PGSR 30.44 / 23.40. Primarily object-centric; in unbounded scenes it reconstructs only a region of interest and leaves the background unmodelled; no M360 numbers; about 32 GB peak GPU memory. — [arXiv 2609.06723](https://arxiv.org/html/2609.06723)

**Property flags for this family**

| Method | Delivered asset | (a) closed / surface | (b) collision | (c) stock engine / WebGL | (d) thin / fuzzy |
|---|---|---|---|---|---|
| Radiant Foam | Voronoi cells with density + SH | volumetric cells, no surface extraction described [stated] | not addressed | no, custom GPU ray tracer [stated] | yes [inferred] |
| Radiance Meshes | Delaunay tetrahedra | volumetric; surface extractable by thresholding [stated] | xPBD demo on vertices [stated] | WebGL viewer exists but tetrahedra are sorted semi-transparent triangles [stated] | yes [inferred] |
| Gaussian Frosting / SuGaR | mesh + bound Gaussians | mesh is a proxy for editing [stated] | via the mesh [inferred] | no, Gaussian splat pass required [inferred] | yes, thick frosting for fuzzy regions [stated purpose] |
| MiLo | Gaussians + extracted mesh | "watertight" claimed [stated] | claimed suitable for physics [stated] | mesh alone yes at 24.09 dB; splats no [stated numbers] | splats yes, mesh no [inferred] |
| Adaptive Shells | two shell meshes + neural field | shell bounds a volume, not a surface [stated] | not addressed | no, neural field ray marching [stated] | yes for fuzzy, loses thin structures outside shell [stated] |
| Binary Opacity Grids / BakedSDF / MobileNeRF | opaque mesh + feature textures/triplanes + small MLP | surface mesh; BOG is binary occupancy [stated] | not addressed in the cited tables | rasterizable with depth test on phone/laptop, but needs custom shader for view dependence [stated FPS; shader inferred] | thin structures partly via high-res binary grid + anti-aliasing; no translucency [inferred] |
| Hybrid Mesh-Gaussian (IJCAI 2025) | textured mesh + Gaussians + texture map | mesh only for flat regions [stated] | not addressed | no, two-pass custom compositing [stated] | yes via the Gaussians [inferred] |
| ADELE | watertight mesh (objects / region of interest) | watertight [stated] | not addressed | mesh yes [inferred] | no [inferred] |

### Inferences
- Among hybrids, PSNR tracks how much of the image is still produced by semi-transparent volumetric content: Frosting/Radiant Foam/Radiance Meshes (within ~0.2-0.45 dB of 3DGS) versus opaque bakes (2.5-3 dB below on outdoor scenes).
- MiLo is the clearest example of "one optimization, two assets with different quality": the same scene scores 24.47 (outdoor) / 29.96 (indoor) when its Gaussians are rendered and 24.09 (all-scene average) when only the mesh is rendered. The mesh is usable for physics; the splats carry the photorealism.
- The mesh+Gaussian hybrid for indoor scenes shows that a textured opaque mesh can absorb 18-35% of the Gaussians (and 82% on clean Replica data) at a PSNR cost of about 0.07 dB, i.e. flat regions are essentially free to move to mesh; the residual Gaussians carry the hard content.
- Radiance Meshes is "natively compatible with the real-time graphics ecosystem" in the sense that everything is a triangle, but it is not usable with a stock opaque z-buffer pipeline because the triangles are semi-transparent and ordered (my inference from the sorting description).

### Gaps
- Radiant Foam cell counts / file sizes and Frosting FPS / mesh sizes were not reported in the pages read.
- I did not open the BakedSDF, MobileNeRF and SuGaR papers directly; numbers are from the comparison tables in Binary Opacity Grids, Adaptive Shells, Frosting, PGSR and MiLo, which disagree with one another (for example BakedSDF M360 outdoor 22.47 in BOG vs 23.40 in Adaptive Shells; MobileNeRF outdoor 21.95 vs 22.90).
- No M360 PSNR was found for mesh+Gaussian hybrids (only DB, ScanNet++ and Replica).

## 4. Layered / image-based representations (LDI, MPI, multi-sphere images, layered panoramas, "3D photo")

### Takeaway
I found only a modest 2025-2026 revival: MPI is revisited for front-facing, lightweight view synthesis, and "layered" ideas mostly survive as layered Gaussian scenes generated from a single image or panorama; none of the sources found claims a closed/watertight scene or competes on M360.

### Cited Findings
- "Fast and Lightweight Novel View Synthesis with Differentiable Multiplane Image" (arXiv 2606.02068, Jun 2026) initializes an MPI from foundation-model point maps, optimizes it differentiably and uses one-step diffusion to fix holes; it is reported as 30.7% faster and 14.8% of the model size of a representative GS-based method, with "competitive synthesis quality on front-view scenarios". Datasets are not named in the abstract. — [arXiv 2606.02068](https://arxiv.org/abs/2606.02068)
- LayerPano3D (arXiv 2408.13252, revised Feb 2025) decomposes a generated panorama into depth layers and lifts them to 3D Gaussians for free exploration of a 360x180 scene from a text prompt. — [arXiv 2408.13252](https://arxiv.org/html/2408.13252v2)
- Scene4U (arXiv 2504.00387, CVPR 2025) reconstructs a hierarchical layered 3D scene from a single panorama, inpainting occluded regions per layer with diffusion and optimizing a 3DGS scene with a layered training strategy. — [arXiv 2504.00387](https://arxiv.org/html/2504.00387v2)
- Flash3D (arXiv 2406.04343) predicts a first layer of Gaussians at the estimated depth plus additional offset layers to complete content behind occlusions and truncations, an LDI-like feed-forward design. — [arXiv 2406.04343](https://arxiv.org/html/2406.04343v2)
- A Neural Networks journal article (Sep 2026 issue per the search listing) proposes consistency-guided MPI construction evaluated on the Spaces and Real Forward-Facing datasets; an IEEE paper presents a real-time single-image MPI network. Both seen only as search-result listings. — [ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0893608026004168); [IEEE Xplore](https://ieeexplore.ieee.org/document/11324036/)
- Meshtryoshka (Jun 2026) can be read as a learned multi-layer mesh representation for unbounded scenes: 5 nested iso-surface shells alpha-composited, 24.34 dB on M360. — [arXiv 2606.28622](https://arxiv.org/html/2606.28622)

### Inferences
- The layered idea has largely been absorbed into (i) feed-forward/generative pipelines that output layered Gaussians and (ii) shell-based methods such as Adaptive Shells and Meshtryoshka. Classic MPI/LDI work in 2026 targets forward-facing, small-baseline viewing, not walkable 360-degree scenes.
- Layered panoramas give coverage in every direction from one viewpoint, but nothing in the sources found guarantees closure once the camera moves away from the panorama centre; closure of disoccluded regions comes from generative inpainting, not from the representation.

### Gaps
- No 2026 paper on layered depth panoramas or multi-sphere images as a capture format was found; no source found that states a closed-scene guarantee for any layered representation. Searches were limited to two queries, so absence here is weak evidence.
- No information found on commercial "3D photo" products in 2025-2026.
- No M360 / T&T numbers exist for any layered method found, so the family cannot be placed on the same PSNR axis.

## 5. 2026 papers (especially Jul-Dec 2026) positioned as "renderable like splats and usable like meshes"

### Takeaway
The 2026 literature I could find does not contain a representation that is both at 3DGS-level PSNR and a stock-engine mesh; the trend is instead (i) better opaque-mesh optimizers (Meshtryoshka, ADELE, Elastic Triangle Splatting, MODL), (ii) honest "hybrid asset" packaging with a separate collision proxy (Manifold-GS, SplatXR, SplatBridge, scene-level physics pipelines), and (iii) a benchmark reporting that engine deployment degrades triangle-splat quality.

### Cited Findings
- **Manifold-GS (arXiv 2608.00214, Jul 2026, preliminary draft).** Hybrid bundle: observation-certified open surface patches + attached appearance Gaussians + residual Gaussians + a conservative collision candidate + manifest, packaged as a GLB with a transparent collision proxy node. Deliberately not watertight, arguing that forced watertight extraction invents collision surfaces in unobserved space. On three DTU scans, certified area 54.2% / 49.5% / 61.9%; collision "floater" area 18.3 / 0.9 / 1.5% versus 2DGS 21.1 / 13.7 / 11.4%, SuGaR 78.7 / 17.4 / 7.7% and Poisson 98.5 / 97.4 / 54.1%, at lower coverage (37.1 / 26.3 / 41.0% vs 2DGS 69.9 / 48.7 / 51.8%). Phantom-collision probe 0.00-0.10% vs SuGaR 0.05-3.58% and Poisson 2.90-6.50%. Engine-side physics validation and UV baking are stated as future work; object-scale evaluation only. — [arXiv 2608.00214](https://arxiv.org/html/2608.00214)
- **ObjectSplat (arXiv 2608.30423, Aug 2026).** "Decompose-before-reconstruct": segments instances, inpaints the background, reconstructs each instance and the background separately with mesh splatting and composes them; claims over 5% F-score gain in mesh fidelity plus improved NVS and object-wise interactivity. No PSNR, watertightness or collision detail in the abstract. — [arXiv 2608.30423](https://arxiv.org/abs/2608.30423)
- **ADELE (arXiv 2609.06723, Sep 2026, SIGGRAPH Asia 2026).** Mesh-native optimization giving a watertight mesh with the smallest native-to-mesh PSNR drop on NeRF-Synthetic (29.68 -> 26.47, versus MiLo 31.85 -> 24.43); object-centric, region-of-interest only for unbounded scenes. — [arXiv 2609.06723](https://arxiv.org/html/2609.06723)
- **MODL, "Watertight Mesh Optimization of Textured Objects" (arXiv 2611.25414, 19 Nov 2026).** Optimizes geometry and view-dependent appearance directly on a watertight triangle mesh using Laplacian preconditioning and curvature-adaptive remeshing, with no alpha blending; claims "competitive" NVS and "superior" intrinsic mesh quality; objects only; no numbers in the abstract. — [arXiv 2611.25414](https://arxiv.org/abs/2611.25414)
- **Meshtryoshka (Jun/Jul 2026)** explicitly positions itself as scaling mesh rasterization to unbounded real scenes "approaching" non-mesh methods, yet reports 24.34 dB vs 27.21 (3DGS) and 28.54 (Zip-NeRF) on M360. — [arXiv 2606.28622](https://arxiv.org/html/2606.28622)
- **Scene-level physics with splats (arXiv 2606.21753, Jun 2026).** Uses PGSR-based planar Gaussians and surface reconstruction to build one merged watertight static collision mesh, while the visible scene is the 3DGS capture rendered in Unreal Engine 5; offline, cinematic use; no quantitative metrics. — [arXiv 2606.21753](https://arxiv.org/html/2606.21753v1)
- **Robotics digital twin (arXiv 2601.03200, revised May 2026)** converts Gaussian splats into collision-ready meshes via pruning, clustering and alpha-shape meshing for motion planning (search-result summary only). — [arXiv 2601.03200](https://arxiv.org/html/2601.03200)
- **Engine tooling reported by radiancefields.com (search-result snippets, not opened):** SplatBridge 1.0.4 (10 Sep 2026) imports SOG, SPZ and 3DGS PLY into Unity 6 and bakes splats into a MeshCollider; SplatXR v0.1.0 (29 Oct 2026, Princeton) pairs each splat scene with an invisible generated mesh so that Unity physics and shadow mapping act on the proxy while only the splat is drawn. — [radiancefields.com SplatBridge tag](https://radiancefields.com/tags/splatbridge); [radiancefields.com SplatXR](https://radiancefields.com/splatxr-brings-interactive-gaussian-splats-to-quest-3)
- **MeshSplatBench (reported Sep 2026; authors listed as Kaixuan Zhang, Minxian Li, Mingwu Ren, Xiatian Zhu).** Secondary summaries say it benchmarks triangle/mesh-based neural rendering from native optimization through Unity deployment, finds that engine deployment can noticeably degrade quality even when output is rasterizable, that preserving fidelity with dedicated integration costs roughly 6-30x slowdown, and that explicit connectivity and shared indexing do not guarantee production-ready assets. **Unverified:** the only source was a gamedev.net news summary surfaced in search results; the host was not reachable from this session and I did not locate the arXiv ID. — [gamedev.net summary](https://gamedev.net/news/5477-meshsplatbench-a-unified-benchmark-for-triangle-based-neural-rendering/)
- MeshSplatting itself notes that when (soft) triangle splats are rendered in a game engine "a noticeable drop in visual quality occurs, as game engines assume triangles to be opaque" (as quoted in the search-result snippet of the paper). — [arXiv 2512.06818](https://arxiv.org/html/2512.06818v1)
- Other 2026 titles surfaced but not read: TopSDF (arXiv 2611.18708, mesh extraction from 3DGS via a topological SDF), Triangle Splatting SLAM (arXiv 2605.31419), "Real-Time Physics Simulation with Dynamic Mesh-Gaussian Reconstructions" (arXiv 2606.00444, fixed-topology physics mesh + Gaussian rendering), "Hybrid Latents: Geometry-Appearance-Aware Surfel Splatting" (arXiv 2604.14928). — [TopSDF](https://arxiv.org/pdf/2611.18708); [TS-SLAM](https://arxiv.org/pdf/2605.31419); [2606.00444](https://arxiv.org/html/2606.00444); [2604.14928](https://arxiv.org/pdf/2604.14928)

### Inferences
- As of the sources found (through Nov 2026 arXiv IDs), the practical industry and research answer to "splat-quality rendering + mesh usability" is a **two-asset bundle**: splats (or mesh-bound Gaussians) for pixels plus a separate, usually invisible mesh for collision/shadows (SplatXR, SplatBridge, MiLo, Manifold-GS, 2606.21753). No source found claims a single opaque asset at 3DGS-level PSNR.
- Manifold-GS introduces an argument against watertightness as a goal for captured scenes: closing unobserved regions creates phantom colliders. A representation that is "closed" therefore has to state how it treats unobserved space; this is a design consideration I derive from that paper's framing.
- The exact phrases "engine-ready", "game-ready" and "simulation-ready" did not surface a dedicated scene-representation paper in my searches; papers use "mesh-native", "directly usable in standard game engines" and "collision-ready" instead.

### Gaps
- MeshSplatBench details are second-hand and unverified (gamedev.net was unreachable; it would need to be allowed in the session's network settings, or the arXiv ID located).
- I did not read the full text of ObjectSplat, Elastic Triangle Splatting, MODL, TopSDF or 2606.00444, so their numbers are not reported.
- Search coverage of Oct-Dec 2026 is thin (two targeted queries); there may be relevant late-2026 papers I did not find.

## 6. Per family: is the PSNR gap to 3DGS on Mip-NeRF 360 closed?

### Takeaway
The gap is closed (or reversed) only for representations that remain semi-transparent and sorted or ray-traced; every representation that delivers a single opaque, stock-engine triangle asset still sits at about 24-25.2 dB on M360 against 27.2 dB for 3DGS, a gap of about 2-3 dB that has narrowed by roughly 1 dB since 2024 but is not closed as of the latest numbers found (Meshtryoshka, Jun 2026: 24.34 dB).

### Cited Findings

**M360 summary (all-scene average unless marked; each row uses the 3DGS number from the same paper)**

| Family / method | M360 PSNR | 3DGS in same table | Gap | Asset / renderer | Source |
|---|---|---|---|---|---|
| Deformable Beta Splatting | 28.75 | 27.20 | +1.55 | sorted splats | [2501.18630](https://arxiv.org/html/2501.18630) |
| 3D Convex Splatting | 27.29 | 27.21 | +0.08 | sorted convex splats | [2411.14974](https://arxiv.org/html/2411.14974) |
| Triangle Splatting (soft) | 27.16 | 27.21 | -0.05 | sorted semi-transparent triangle soup | [2512.06818](https://arxiv.org/html/2512.06818) |
| LinPrim | 26.63 | 27.43 | -0.80 | sorted transparent polyhedra | [2501.16312](https://arxiv.org/html/2501.16312) |
| PGSR (Gaussian-rendered) | 27.25 | 27.24 | +0.01 | sorted splats + post-hoc mesh | [2406.06521](https://arxiv.org/html/2406.06521) |
| GOF (Gaussian-rendered) | 27.78 | 27.24 | +0.54 | sorted splats + post-hoc mesh | [2406.06521](https://arxiv.org/html/2406.06521) |
| BBSplat, 400K billboards | 28.33 | 28.97 | -0.64 | sorted textured billboards | [2411.08508](https://arxiv.org/html/2411.08508) |
| BBSplat, 60K billboards, 38 MB | 27.49 | 25.25 (same 38 MB) | +2.24 at equal storage | sorted textured billboards | [2411.08508](https://arxiv.org/html/2411.08508) |
| Textured Gaussians, 100% | 27.35 | 27.26 | +0.09 | sorted textured splats | [2411.18625](https://arxiv.org/html/2411.18625) |
| Radiant Foam | 28.47 | 28.69 | -0.22 | Voronoi ray tracing | [2502.01157](https://arxiv.org/html/2502.01157) |
| Radiance Meshes | 24.38 outdoor / 30.61 indoor | 24.63 / 31.05 | -0.25 / -0.44 | sorted semi-transparent tetrahedra | [2512.04076](https://arxiv.org/html/2512.04076v1) |
| Gaussian Frosting | 28.38 | 28.69 | -0.31 | mesh + bound Gaussians (splat pass) | [2403.14554](https://arxiv.org/html/2403.14554) |
| SuGaR | 27.27 | 28.69 | -1.42 | mesh + bound Gaussians | [2403.14554](https://arxiv.org/html/2403.14554) |
| Adaptive Shells | 26.61 | 28.69 | -2.08 | shell meshes + neural field | [2403.14554](https://arxiv.org/html/2403.14554) |
| Triangle Splatting+ | 25.21 | 27.21 | -2.00 | opaque semi-connected triangles | [2509.25122](https://arxiv.org/html/2509.25122) |
| MeshSplatting | 24.78 | 27.21 | -2.43 | opaque connected mesh, vertex SH colour | [2512.06818](https://arxiv.org/html/2512.06818) |
| DiffSoup (15K triangles) | 24.76 | 23.72 (at 15K) | not comparable to full 3DGS | opaque textured soup + MLP | [2603.27151](https://arxiv.org/html/2603.27151) |
| Meshtryoshka | 24.34 | 27.21 | -2.87 | 5 composited shells (24.30 single surface) | [2606.28622](https://arxiv.org/html/2606.28622) |
| MiLo (mesh-rendered) | 24.09 | 27.21 | -3.12 | extracted mesh | [2509.25122](https://arxiv.org/html/2509.25122) |
| RaDe-GS / GOF / 2DGS (mesh-rendered) | 23.56 / 20.78 / 15.36 | 27.21 | -3.65 / -6.43 / -11.85 | post-hoc extracted mesh | [2509.25122](https://arxiv.org/html/2509.25122) |
| BakedSDF | 25.57 | 28.69 | -3.12 | opaque mesh + baked appearance | [2403.14554](https://arxiv.org/html/2403.14554) |
| MobileNeRF | 24.52 | 28.69 | -4.17 | alpha-tested polygons + features | [2403.14554](https://arxiv.org/html/2403.14554) |
| Binary Opacity Grids | 23.94 outdoor / 27.71 indoor | 24.64 / 30.41 | -0.70 / -2.70 | opaque mesh + triplane appearance | [2402.12377](https://arxiv.org/html/2402.12377) |

- Freeing opacity in Triangle Splatting+ recovers +1.26 dB (hard edges) or +1.34 dB (soft edges) from a 25.28 dB opaque baseline on M360. — [arXiv 2509.25122](https://arxiv.org/html/2509.25122)
- On T&T the opaque-mesh gap is similar: MeshSplatting 20.52, Triangle Splatting+ 20.91, MiLo mesh 21.46 versus 3DGS 23.14. — [arXiv 2512.06818](https://arxiv.org/html/2512.06818)
- Stock-engine physics demonstrations exist only for the opaque-triangle methods (Unity non-convex mesh collider with Triangle Splatting+ and MeshSplatting outputs), and both state the mesh is not watertight. — [arXiv 2509.25122](https://arxiv.org/html/2509.25122); [arXiv 2512.06818](https://arxiv.org/html/2512.06818)

### Inferences
- **No representation found is both at 3DGS-level PSNR and usable like a mesh as a single asset.** The representations split cleanly: "sorted/blended or ray-traced" (gap closed, not stock-engine, no collider) versus "opaque z-buffered triangles" (stock-engine and collider-capable, 2-3 dB short, cannot represent glass/hair/foliage well).
- The trade-off each family makes, in one line each:
  - Soft primitives (DBS, 3DCS, Triangle Splatting, LinPrim): maximum PSNR; give up surface, collision and stock-engine rendering.
  - Textured billboards (BBSplat, Textured Gaussians, GStex): fewer primitives / smaller files at equal PSNR; give up speed and still need sorting.
  - Opaque triangle optimizers (Triangle Splatting+, MeshSplatting, Meshtryoshka, DiffSoup): stock-engine rendering, colliders, high FPS on laptops/phones; give up 2-3 dB, translucency, thin structures, and watertightness is still not guaranteed.
  - Volumetric meshes (Radiant Foam, Radiance Meshes): near-3DGS PSNR with explicit connectivity (ray tracing, physics on vertices, extractable surface); give up opaque z-buffer rendering and train 3-7x longer.
  - Mesh + bound Gaussians (SuGaR, Frosting, MiLo, hybrid mesh-Gaussian, OMeGa): near-3DGS PSNR plus an editable/collidable mesh; give up single-asset simplicity, since pixels still come from a splat pass.
  - Baked opaque meshes (BakedSDF, MobileNeRF, BOG): phone-class FPS; give up 0.7-4 dB and require custom appearance shaders and 0.2-0.85 GiB.
  - Layered/shell methods (Adaptive Shells, Meshtryoshka, MPI): a middle ground on paper, but the reported numbers (26.61 with a neural field; 24.34 with pure shells) do not reach 3DGS.
- The ~1.3 dB attributable to opacity plus the ~2 dB lost when SH view dependence is removed (MeshSplatting ablation) suggest the remaining gap is mostly about (i) semi-transparent/sub-pixel content and (ii) appearance capacity per unit of geometry, rather than about triangles as a primitive (soft triangle soup already reaches 27.16). This is my synthesis, not a claim made by any single paper.
- Indoor scenes are much closer to closed than outdoor ones for hybrid approaches (IJCAI 2025 hybrid loses 0.07 dB on DB), while pure opaque bakes do worse indoors (BOG -2.70 dB indoor vs -0.70 dB outdoor), which BOG attributes to weak view-dependent appearance rather than geometry.

### Gaps
- Cross-paper comparisons are confounded by different 3DGS baselines (27.2 vs 28.7 vs re-trained), scene subsets, and resolution; the "Gap" column is only valid within each row.
- No paper found reports mesh-rendered M360 PSNR for Gaussian Frosting/SuGaR without the Gaussians, nor for Radiance Meshes' extracted surface mesh.
- Quantitative collision/physics quality is almost never measured; the only numeric collision evaluation found is Manifold-GS on three DTU objects.
- File sizes are missing for Triangle Splatting+, Radiant Foam, Radiance Meshes, Frosting and Meshtryoshka, so a complete size comparison cannot be assembled from the sources read.
