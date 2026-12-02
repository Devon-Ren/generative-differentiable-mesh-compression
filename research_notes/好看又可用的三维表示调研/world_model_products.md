# Generative 3D "world model" products and research systems (status as of 2026-12-02): internal representation and usability of the output as a real 3D asset

> Method note for the report writer. The research session had a restricted network: only `arxiv.org` and `raw.githubusercontent.com` could be fetched directly. `docs.worldlabs.ai`, `worldlabs.ai`, `research.nvidia.com`, `en.wikipedia.org`, `invideo.io`, `atlasworldmodel.com` all failed DNS resolution. Therefore:
> - **[F]** = I read the page itself (arXiv HTML/abs, GitHub raw README).
> - **[S]** = the claim comes from a web-search result summary/snippet of the cited URL; the page was not opened. Numbers marked [S] should be re-checked against the primary page before being quoted as verbatim.
> - "Vendor" = claim by the company/authors. "Independent" = third-party test or press.
> - The phrase "use splat export for cleanest visual quality" from the brief could NOT be confirmed verbatim; the closest confirmed wording is in the Marble section below.

---

## 1. World Labs Marble (through Marble 1.1 / 1.1 Plus, World API, Chisel) and its successor Atlas — representation, export, limits, and post-September-2026 changes

### Takeaway
Marble is a Gaussian-splat-native generator of static worlds: splats (SPZ/PLY, ~2M or ~500k) are the first-class output, and both meshes are derived from them — a coarse 100–200k-triangle collider GLB and a "high-quality" GLB (~600k tris textured or ~1M tris vertex-coloured) that takes up to ~1 hour and that one independent tester judged "of poor quality". The biggest late-2026 change: World Labs announced a new model, Atlas (1 Sep 2026), was acquired by AMD (announced 28 Sep, closed 13 Nov 2026), opened Atlas to everyone (12 Nov 2026) with a "Splats to Mesh" tool, and has announced that Marble and the Marble API will be discontinued on 8 January 2027.

### Cited Findings

**Timeline / versions**
- Timeline per a third-party roadmap page: Dec 2024 "Generating Worlds" preview; Oct 2025 RTFM real-time frame model; Nov 12, 2025 Marble announced ("Marble: A Multimodal World Model"); Jan 2026 public World API. [F] — [changh95 visual-slam-roadmap](https://raw.githubusercontent.com/changh95/visual-slam-roadmap/main/level-11-world-models-spatial-ai/world-labs-marble.md)
- World API launched January 21, 2026, with text, single-image, multi-image, panorama and video inputs. [S] — [aiwiki Marble](https://aiwiki.ai/wiki/marble_world_labs); [World Labs blog: Announcing the World API](https://worldlabs.ai/blog/announcing-the-world-api)
- Marble 1.1 and Marble 1.1 Plus were released April 2, 2026; 1.1 became the default; 1.1 Plus "dynamically expands the coverage of the 3D space" (auto-expanding "dynamic cubes") for larger scenes. [S] — [NYU Shanghai RITS](https://rits.shanghai.nyu.edu/ai/world-labs-releases-marble-1-1-auto-expanding-3d-world-generation); [Scenario help article](https://help.scenario.com/articles/4774055514-marble-by-world-labs-the-essentials)
- One guide (updated August 2026) lists four variants: Marble 1.1 Plus, 1.1, 1.0 (legacy), 1.0 Draft (fast tier). [S] — [invideo guide](https://invideo.io/blog/world-labs-marble-3d-worlds/)

**Inputs and internal representation**
- Inputs: text, a single image, multiple images (different views assigned to different parts of the world), video, or a coarse 3D layout. Output is a persistent, navigable 3D world, "not a 2D pixel stream"; the highest-fidelity output is Gaussian splats. The underlying model is undisclosed — no paper, equations or training details are public. [F] — [changh95 visual-slam-roadmap](https://raw.githubusercontent.com/changh95/visual-slam-roadmap/main/level-11-world-models-spatial-ai/world-labs-marble.md)
- Vendor framing (World Labs blog, Nov 2025): Gaussian splats are the highest-fidelity representation for Marble worlds; high-quality meshes are "intended to match the visual fidelity of Gaussian splats as closely as possible"; collider meshes are low-fidelity meshes for coarse physics simulation. [S] — [World Labs blog: Marble: A Multimodal World Model](https://worldlabs.ai/blog/marble-world-model)
- Chisel (experimental): users lay out coarse 3D geometry (boxes, planes, imported assets) for structure and a text prompt sets style — structure is decoupled from appearance. Other editing: local edits (remove/swap objects), region-selective expansion ("grows the world and adds detail where splats had degraded"), Composer mode to assemble several worlds. [F] — [changh95 visual-slam-roadmap](https://raw.githubusercontent.com/changh95/visual-slam-roadmap/main/level-11-world-models-spatial-ai/world-labs-marble.md)

**Export formats and specs (vendor docs, via search summaries)**
- Splats: SPZ and PLY, at about 2M splats (full) and about 500k splats (low-res). SPZ is "Marble's native splat format optimized for file size"; PLY is uncompressed and compatible with more splat software. File sizes for splats are not listed in the spec page. [S] — [Marble docs: Export file specs](https://docs.worldlabs.ai/marble/export/specs)
- Collider mesh: coarse GLB, 100–200k triangles, intended for physics; typical file around 3–4 MB; no UVs; included in the Standard plan; downloaded from the world viewer's download menu. [S] — [Marble docs: Mesh export](https://docs.worldlabs.ai/marble/export/mesh); [Smithery world-labs-export skill page (third-party restatement)](https://smithery.ai/skills/neversight/world-labs-export)
- High-quality mesh: two GLBs — one of ~600k triangles with texture information and one of ~1M triangles with vertex colors. Generation runs offline and "takes up to an hour"; rate-limited to 4 generation requests per hour per user, only for worlds you own; requires the Pro plan. [S] — [Marble docs: Export file specs](https://docs.worldlabs.ai/marble/export/specs); [Marble docs: Mesh export](https://docs.worldlabs.ai/marble/export/mesh); [Export options guide](https://docs.worldlabs.ai/guides/export-options/options)
- Vendor caveat in the mesh docs: meshes are derived from the world, so some reconstruction artifacts are expected; the docs recommend splats for visual quality. (This is the confirmed sense of the "use splat export for cleanest visual quality" guidance; the exact sentence was not verified.) [S] — [Marble docs: Mesh export](https://docs.worldlabs.ai/marble/export/mesh)
- File size of the high-quality mesh GLB: not documented in any source found.
- Video renders with pixel-accurate camera control are a third export; an optional "enhanced" mode adds dynamics (smoke, flames, flowing water) while keeping the camera path and 3D structure. [F] — [changh95 visual-slam-roadmap](https://raw.githubusercontent.com/changh95/visual-slam-roadmap/main/level-11-world-models-spatial-ai/world-labs-marble.md)

**Generation time**
- Official docs list: create world (from any input) ~5 min; draft ~20 seconds; high-quality mesh ~1 hour. [S] — [World Labs API rate limits](https://docs.worldlabs.ai/api/rate-limits); [Marble docs index](https://docs.worldlabs.ai/)
- Reseller listings give ~5 min for Marble 1.1 and for 1.1 Plus ("expanded coverage and post-processing can add time"). [S] — [Mint: Marble 1.1 Plus](https://mint.gg/models/marble-1-1-plus); [Mint: Marble 1.1](https://mint.gg/models/marble-1-1)

**Pricing**
- World API: pay-as-you-go, $1 = 1,250 credits ($5 minimum); about 1,500 credits per world (≈ $1.20); Marble 1.1 Plus costs 1,500 credits plus 300 for each additional block; third-party estimates: ~$0.12–0.20 per Draft world, ~$1.20–1.28 for Marble 1.0 or 1.1, up to ~$2.48 for a maximum-size 1.1 Plus world. API credits are separate from app credits. [S] — [invideo guide](https://invideo.io/blog/world-labs-marble-3d-worlds/); [Scenario help article](https://help.scenario.com/articles/4774055514-marble-by-world-labs-the-essentials); [hokai.io](https://hokai.io/hub/tools/marble)
- High-quality mesh export costs 3,500 credits ($2.80) per world (secondary source); PLY splat exports are free (official API reference). [S] — [invideo guide](https://invideo.io/blog/world-labs-marble-3d-worlds/); [World Labs API reference: Export a world](https://docs.worldlabs.ai/api/reference/worlds/export)
- App plans (third-party reports, some disagreement between sources): free tier; Standard $20/month (reported as 20,000 credits ≈ 12 worlds; includes splats and collider meshes); Pro $35/month (adds high-quality textured mesh export); Max $95/month. [S] — [The Rundown](https://www.therundown.ai/tools/marble); [hokai.io](https://hokai.io/hub/tools/marble)

**Engine integrations**
- Web: Spark, World Labs' open-source renderer integrated with THREE.js. [S]/[F] — [World Labs blog: Marble](https://worldlabs.ai/blog/marble-world-model); [changh95 visual-slam-roadmap](https://raw.githubusercontent.com/changh95/visual-slam-roadmap/main/level-11-world-models-spatial-ai/world-labs-marble.md)
- Official docs pages exist for Unity and Unreal splat import. The Unity FAQ says nothing inside Unity supports converting splats to meshes, so collision has to come from the exported collider mesh. The Unreal guide suggests exporting as SPZ and converting to PLY before import, and covers configuring collision and environment lighting. [S] — [Marble docs: Exporting to Unity](https://docs.worldlabs.ai/marble/export/gaussian-splat/unity); [Marble docs: Unreal](https://docs.worldlabs.ai/marble/export/gaussian-splat/unreal.md)
- Third-party guides say World Labs publishes guides for Unreal, Unity, Blender, Houdini and Three.js, including a WebXR preset for Quest 3 and Vision Pro (not confirmed on the official site). [S] — [invideo guide](https://invideo.io/blog/world-labs-marble-3d-worlds/)
- World Labs showcases a "Collider Builder" browser tool for authoring collision geometry directly inside splat scenes, and a third-person character controller example. [S] — [World Labs Labs: Collider Builder](https://www.worldlabs.ai/labs/showcase/collider-builder); [Interactive world examples](https://docs.worldlabs.ai/api/interactive-world-examples)

**Static vs dynamic; limitations**
- Marble generates static spaces: no characters or simulated dynamics inside the world; "the world itself simulates nothing", so physics is added in the engine via the collider mesh. [S] — [invideo guide](https://invideo.io/blog/world-labs-marble-3d-worlds/)
- Independent hands-on test (design4real): mesh results "have been of poor quality"; mesh export "is not a reliable substitute for classic modeling or a carefully produced 3D scan"; in Unity and Unreal display is possible "but in our tests it requires significant computing power"; problems with depth processing, Z-buffer behaviour and mesh collisions; "the quality outside the central area can be severely degraded". [S] — [design4real: World Labs Marble in practical testing](https://design4real.de/en/world-labs-marble-practical-test/)
- Technical review note: complex scenes can introduce overdraw, boundary artifacts and thin-surface leakage. [S] — [bdtechtalks substack](https://bdtechtalks.substack.com/p/what-to-know-about-world-labs-marble)
- Meta's WorldGen paper (a competitor) characterises Marble as a splat-based system whose output, unlike textured meshes, is not directly compatible with standard engines; this is a competitor's claim. [F] — [WorldGen, arXiv 2511.16825](https://arxiv.org/html/2511.16825v1)

**Updates after September 2026**
- Atlas announced September 1, 2026: an "omni world model" pretrained from scratch to operate natively on text, images, video and 3D; generates a minute of 1440p camera-controlled video; reconstructs scenes as 3D Gaussian splats; positioned for Real-to-Sim robotics workflows; a real-time, frame-by-frame variant was previewed about a week later with no frame rate, resolution, hardware or pricing published. Sources conflict on internals (one says same 3DGS representation as Marble, another calls it a multimodal autoregressive diffusion transformer). [S] — [World Labs blog: Atlas](https://worldlabs.ai/blog/atlas); [The AI Insider, 2026-09-04](https://theaiinsider.tech/2026/09/04/world-labs-unveils-atlas-world-model/); [Spatial Insiders](https://spatialinsiders.com/stories/world-labs-atlas-real-time-worlds); [Kingy AI deep dive](https://kingy.ai/blog/world-labs-atlas-world-model-deep-dive/)
- AMD agreed to acquire World Labs in an all-stock deal valued at about $8.2 billion (announced Sept 28, 2026); an SEC 8-K/A states the closing occurred November 13, 2026; Fei-Fei Li became AMD EVP and chief scientist. [S] — [Bloomberg 2026-09-28](https://www.bloomberg.com/news/articles/2026-09-28/amd-to-buy-fei-fei-li-s-world-labs-ai-startup-for-8-2-billion); [SEC 8-K/A](https://www.sec.gov/Archives/edgar/data/0000002488/000119312526462340/d105780d8ka.htm); [DCD](https://www.datacenterdynamics.com/en/news/amd-acquires-ai-research-firm-world-labs-in-all-stock-deal-worth-82bn/)
- Atlas opened to everyone on November 12, 2026 with four tools — Viewfinder, Chisel, Splats to Mesh, Relight — plus a developer API that outputs SPZ splats. Viewfinder: "Generate an entire world from a single image, or reconstruct a real-world environment from as many as 64 inputs. Export spatially consistent images, videos, or 3D Gaussian splats." [S] — [Radiance Fields](https://radiancefields.com/world-labs-opens-atlas-world-model-to-everyone); [World Labs on X](https://x.com/theworldlabs/status/2120942036371349591); [Auganix, 2026-11-16](https://www.auganix.org/xr-news-world-labs-atlas-world-model-apps-api/)
- Atlas "Splats to Mesh" converts the result into a GLB mesh "with a texture of up to 8192 pixels"; follow-up calls convert views into splats and splats into polygon meshes "complete with textures for display or simplified colliders for game engines and simulators". [S] — [Cinevva news 2026-11-14](https://app.cinevva.com/news/2026-11-14-world-labs-atlas-mesh-export); [The Batch issue 380](https://www.deeplearning.ai/the-batch/issue-380)
- Atlas pricing/time: one source reports the reconstruction guide lists 5,000 credits ($5) and an estimated 15 to 25 minutes for a splat reconstruction, credits at 1,000 per US dollar; other sources say no public price list for API tasks exists. Conflicting — treat as unconfirmed. [S] — [Cinevva](https://app.cinevva.com/news/2026-11-14-world-labs-atlas-mesh-export); contradicted by [Radiance Fields](https://radiancefields.com/world-labs-opens-atlas-world-model-to-everyone) and [The Inference](https://theinference.org/article/amd-s-8-2-billion-lab-is-switching-off-its-paid-world-api-on-january-8)
- Atlas terms (commentary): free accounts do not own outputs and cannot use them commercially; uploads and outputs can be used for training, with opt-out only for paid users. [S] — [blendedboris.com](https://blendedboris.com/our-blog/tpost/world-labs-atlas)
- Independent commentary on Atlas output: "splats are great for previs and backgrounds, but you'll probably still need retopology, collision and LODs before anything turns into a playable space." [S] — [VP Land](https://www.vp-land.com/stories/world-labs-atlas-world-model-opens-to-everyone-turning-photos-into-video-and-3d-gaussian-s)
- Marble shutdown: official Marble docs state "Marble and the Marble API will be discontinued on January 8, 2027"; credit purchases end first (reported December 8, 2026); world files remain at direct links until February 28, 2027, after which account content is deleted; unused credits refunded; Atlas is at atlas.worldlabs.ai with separate documentation. [S] — [Marble docs index](https://docs.worldlabs.ai/); [marble.worldlabs.ai](https://marble.worldlabs.ai/); [The Inference](https://theinference.org/article/amd-s-8-2-billion-lab-is-switching-off-its-paid-world-api-on-january-8)
- Blender 5.3 reportedly shipped native Gaussian-splat import on November 10, 2026, so .spz/.ply open without an add-on. [S] — [Radiance Fields](https://radiancefields.com/world-labs-opens-atlas-world-model-to-everyone)

### Inferences
- Both Marble meshes are post-hoc conversions of the splat scene (the docs call them "derived from the world" with "reconstruction artifacts"), and the up-to-one-hour HQ mesh time versus ~5 min for the world itself means the mesh is the expensive, lower-fidelity path. The vendor steers users toward a hybrid: render splats, collide against a hidden mesh.
- A collider of 100–200k triangles in a 3–4 MB untextured GLB is usable for physics but is not a "closed world by construction"; it is whatever surface the splat-to-mesh extraction produced.
- Anything built on Marble-specific exports/pricing has a hard end date (8 Jan 2027); the relevant product going forward is Atlas, whose mesh specs (triangle counts, time, price) are not yet reliably documented.
- Atlas's "reconstruct a real-world environment from as many as 64 inputs" moves World Labs from "imagine a world" toward "capture my real place from a few photos", but no independent fidelity measurements were found.

### Gaps
- Verbatim text of the Marble mesh docs and the exact phrase "use splat export for cleanest visual quality" — docs.worldlabs.ai was unreachable.
- File sizes of full SPZ/PLY splats and of the HQ GLB — not found in any source.
- Marble's mesh-extraction algorithm — not disclosed.
- Physical extent (metres) of a Marble 1.1 / 1.1 Plus world and the size of a "block" — not found.
- Atlas: mesh triangle counts, export time, collider specs, API prices, rate limits — sources conflict or say unpublished.

---

## 2. Google DeepMind Genie 3 and Genie 4 — 3D asset or generated video?

### Takeaway
Genie 3 and its successor Genie 4 (announced 27 Oct 2026) are real-time, action-conditioned video generators: the "world" exists only as frames generated on the fly, with consistency measured in minutes, and no source documents any 3D export (splat, mesh or point cloud).

### Cited Findings
- Genie 3 (announced August 5, 2025): text-prompted, real-time at 24 frames per second, "retaining consistency for a few minutes at a resolution of 720p". Vendor. [S] — [DeepMind blog](https://deepmind.google/blog/genie-3-a-new-frontier-for-world-models/); [TechCrunch 2025-08-05](https://techcrunch.com/2025/08/05/deepmind-reveals-genie-3-a-world-model-that-could-be-the-key-to-reaching-agi)
- Project Genie launched January 29, 2026 for Google AI Ultra subscribers in the US; sessions limited to 60 seconds. [S] — [9to5Google 2026-01-29](https://9to5google.com/2026/01/29/google-project-genie/)
- Genie 4 announced October 27, 2026: real-time interactive environments navigated with keyboard and reshaped with text prompts; first Genie model to generate audio natively (ambient sound, music, dialogue); TechCrunch reports it "can maintain a consistent scene for up to two minutes", described as double its predecessor's limit; Gemini acts as planner and frame-checker while Genie generates visuals; research preview for trusted testers, rollout planned for AI Ultra subscribers in Project Genie and early-access API partners. [S] — [TechCrunch 2026-10-27](https://techcrunch.com/2026/10/27/googles-genie-4-world-model-adds-audio-more-realistic-worlds-and-real-time-steering/); [DeepMind Genie model page](https://deepmind.google/models/genie/)
- Genie 4 resolution is not stated in the launch post; an aggregator lists 720p at 24 fps but flags it as unstated. [S] — [aiwiki Genie 4](https://aiwiki.ai/wiki/genie_4)
- A commentary notes the "two minutes … double" claim rests on one source and does not obviously square with Genie 3's "a few minutes". [S] — [kie.ai deep dive](https://kie.ai/blog/genie-4-world-model-architecture-capabilities)
- No search result described any export of Genie worlds as 3D assets; access is only through the hosted Project Genie experience. [S] — [9to5Google](https://9to5google.com/2026/01/29/google-project-genie/); [TechCrunch 2026-10-27](https://techcrunch.com/2026/10/27/googles-genie-4-world-model-adds-audio-more-realistic-worlds-and-real-time-steering/)
- A Genie Street View integration was reported as of late October 2026 (single low-reliability source). [S] — [CryptoBriefing](https://cryptobriefing.com/deepmind-genie-4-audio-realism-world-model/)

### Inferences
- Genie-class models have no persistent explicit 3D state to export; any consistency is emergent from frame memory. To obtain an asset one would have to record the video and run a separate reconstruction (the route Lyra / HY-World formalise). They are not candidates for "usable 3D asset" pipelines.

### Gaps
- No official statement found on whether Genie 4 exposes depth, camera poses or any 3D export — "not documented".
- Genie 4 resolution, frame rate, compute per session: not documented in sources found.

---

## 3. Other systems — representation and export, system by system

### Takeaway
The field splits into three families: (a) real-time video world models with no 3D export (Genie, Odyssey, Decart Oasis, Runway GWM-1, Microsoft Muse/WHAMM, NVIDIA Cosmos); (b) splat-first 3D generators/reconstructors whose meshes are derived afterwards (Marble/Atlas, HY-World 2.0, Lyra 2.0, SpAItial Echo, Matrix-3D, WonderWorld, Bolt3D, Apple SHARP, Hyperscape, Scaniverse); and (c) one mesh-native system, Meta WorldGen, which is research-only.

### Cited Findings

**Meta WorldGen (research; arXiv 20 Nov 2025; CVPR 2026 poster)**
- Input: a single text prompt. Output: a scene composed of individual objects, each a fully textured 3D mesh with UV texture — "explicit geometry that supports collision and navigation", "immediately deployable in game engines" such as Unreal and Unity, "unlike Gaussian splats". Vendor/authors. [F] — [arXiv 2511.16825](https://arxiv.org/html/2511.16825v1); [CVPR 2026 poster](https://cvpr.thecvf.com/virtual/2026/poster/39770)
- Pipeline: (I) planning — procedural blockout, navmesh extraction (Recast), reference image; (II) image-to-3D reconstruction of the whole scene as a single textured mesh conditioned on the navmesh (TRELLIS-based texture, described as lower resolution); (III) decomposition into objects with a modified AutoPartGen (ground first, then connected components; about one minute, down from ten); (IV) per-object refinement with textures from ten back-projected orthographic views plus UV inpainting. [F] — [arXiv 2511.16825](https://arxiv.org/html/2511.16825v1)
- Scale and time: scenes of roughly 50 × 50 m; the full pipeline takes about five minutes "assuming enough GPUs are available for parallel submodules". Triangle counts are not stated. [F] — [arXiv 2511.16825](https://arxiv.org/html/2511.16825v1); [Meta blog](https://www.meta.com/en-gb/blog/worldgen-3d-world-generation-reality-labs-generative-ai-research/)
- Stated failure modes: low-resolution stage-II reconstruction; per-object enhancement can change object orientation, omit or hallucinate geometric detail, or misplace overlays. [F] — [arXiv 2511.16825](https://arxiv.org/html/2511.16825v1)
- Status: research-stage, not a shipped product; Meta says it targets larger worlds in future. [S] — [UploadVR](https://www.uploadvr.com/meta-worldgen-ai-generates-3d-worlds/); [Meta blog](https://www.meta.com/en-gb/blog/worldgen-3d-world-generation-reality-labs-generative-ai-research/)

**Meta Horizon Hyperscape Capture (product, capture not generation)**
- Scan a real room with Quest 3/3S in a few minutes; cloud processing then takes hours ("after two to four hours" per Heise); representation is Gaussian splatting; originally cloud-rendered and streamed, later versions render on-device with apparently lower splat density. [S] — [UploadVR](https://uploadvr.com/meta-horizon-hyperscape-photorealistic-scene-capture-quest-3); [Heise](https://heise.de/-10661056); [UploadVR hands-on](https://uploadvr.com/horizon-hyperscape-worlds-hands-on-teleporting-into-my-bosss-home-with-vr)
- No file export: a capture cannot leave Meta's cloud. [S] — [Radiance Fields: Meta platform page](https://radiancefields.com/platforms/meta)
- Meta's help page: sharing Hyperscape worlds and inviting others in Horizon Worlds is "no longer available" as of May 12, 2026; captures are "view only" in the Hyperscape Capture (Beta) and Meta Horizon Preview apps. [S] — [Meta help centre](https://www.meta.com/help/quest/1088536553019177/)
- Separately, Meta's Spatial SDK has an experimental splat feature (Quest 3/3S only, one splat at a time, .ply and .spz) — a playback path, not an export from Hyperscape. [S] — [Radiance Fields: Meta platform page](https://radiancefields.com/platforms/meta)

**Tencent HunyuanWorld 1.0 → HY-World 2.0 / WorldMirror 2.0 (open source)**
- HunyuanWorld 1.0 (July 2025): generates a 360° panorama then reconstructs layered 3D mesh representations; mesh export was a headline feature. [S] — [arXiv 2507.21809](https://arxiv.org/abs/2507.21809)
- HY-World 2.0 (arXiv 2604.14268; code releases April 16, May 11, May 18, 2026): inputs are text, single-view image, multi-view images, video. Generation pipeline = HY-Pano 2.0 (panorama) → WorldNav (trajectory planning) → WorldStereo 2.0 (keyframe-based world expansion) → WorldMirror 2.0 (composition), producing "navigable 3D Gaussian Splatting (3DGS) scenes". Multi-view/video input goes straight to WorldMirror 2.0 for reconstruction. [F] — [arXiv 2604.14268 abstract](https://arxiv.org/abs/2604.14268); [HY-World-2.0 README](https://raw.githubusercontent.com/Tencent-Hunyuan/HY-World-2.0/main/README.md)
- WorldMirror 2.0: feed-forward model (~1.2B params) predicting depth, normals, cameras, point clouds and 3DGS attributes in one forward pass. [F] — [HY-World-2.0 README](https://raw.githubusercontent.com/Tencent-Hunyuan/HY-World-2.0/main/README.md)
- Outputs listed in README: meshes, 3DGS and point clouds; importable into Blender, Unity, Unreal Engine and Isaac; export file formats are deferred to DOCUMENTATION.md (not read). The paper has a "Mesh Extraction" subsection (7.2) whose content I could not read. [F] — [HY-World-2.0 README](https://raw.githubusercontent.com/Tencent-Hunyuan/HY-World-2.0/main/README.md); [arXiv 2604.14268 HTML](https://arxiv.org/html/2604.14268v1)
- WorldLens (renderer): engine-agnostic 3DGS rendering platform with automatic IBL lighting, "efficient collision detection", and character support; README mentions "physics-based collision" in first-/third-person modes and a Recast navmesh extension for trajectory planning. [F] — [arXiv 2604.14268 abstract](https://arxiv.org/abs/2604.14268); [HY-World-2.0 README](https://raw.githubusercontent.com/Tencent-Hunyuan/HY-World-2.0/main/README.md)
- Authors claim "results comparable to the closed-source model Marble". Vendor. [F] — [arXiv 2604.14268 abstract](https://arxiv.org/abs/2604.14268)
- "HY World 2.1" appears as a July 2026 news entry in the README with no details. [F] — [HY-World-2.0 README](https://raw.githubusercontent.com/Tencent-Hunyuan/HY-World-2.0/main/README.md)
- Model sizes as summarised from the README: HY-Pano 2.0 "~80B params" and WorldStereo 2.0 "~17B params" — these figures came from an automated summary and look implausibly large for the panorama model; verify before quoting. [F, low confidence] — [HY-World-2.0 README](https://raw.githubusercontent.com/Tencent-Hunyuan/HY-World-2.0/main/README.md)

**NVIDIA: Lyra / Lyra 2.0, GEN3C, Cosmos**
- Lyra 1.0 (released 2025-09-23): self-distillation that distils the implicit 3D knowledge of a camera-controlled video diffusion model (GEN3C) into explicit 3DGS. [S] — [nv-tlabs/lyra README](https://raw.githubusercontent.com/nv-tlabs/lyra/main/README.md)
- Lyra 2.0 (arXiv 2604.13036; released 2026-04-15; GUI and training code 2026-07-20; Apache 2.0): input is a single image plus a user-defined camera trajectory (optional text prompt); it generates camera-controlled walkthrough video (832×480, 80 frames per autoregressive step) and lifts it to 3DGS with a fine-tuned Depth Anything v3 feed-forward reconstructor. [F] — [arXiv 2604.13036](https://arxiv.org/html/2604.13036); [S] [Hugging Face nvidia/Lyra-2.0](https://huggingface.co/nvidia/Lyra-2.0)
- Lyra 2.0 mesh extraction: hierarchical sparse grid (OpenVDB), fine cells near generation viewpoints and coarse in the background; rasterise median Gaussian depth per view, normals from depth gradients, build an SDF, run marching cubes, stitch levels and decimate. The 3DGS and meshes "can be directly exported to physics engines"; a demo imports scenes into NVIDIA Isaac Sim for robot navigation. [F] — [arXiv 2604.13036](https://arxiv.org/html/2604.13036)
- Lyra 2.0 compute: about 194 seconds per autoregressive step (80 frames, 35 denoising steps with CFG) on one NVIDIA GB200 GPU; DMD-distilled 4-step variant about 15 seconds per step; trained on 64 GB200 GPUs. Built on a WAN-14B video model (per HF mirror). [F] — [arXiv 2604.13036](https://arxiv.org/html/2604.13036)
- Lyra 2.0 limitations (authors): static environments only; inherits exposure variation from DL3DV, causing photometric inconsistencies and artifacts in the feed-forward 3DGS. [F] — [arXiv 2604.13036](https://arxiv.org/html/2604.13036)
- Cosmos 3 (2026): open world foundation model family (Nano 16B, Super 64B parameters); "Text | Video in and Video out" — 2D video generation for physical-AI data; no 3D output mentioned. [S] — [NVIDIA developer blog](https://developer.nvidia.com/blog/develop-physical-ai-reasoning-world-and-action-models-with-nvidia-cosmos-3); [NVIDIA blog](https://blogs.nvidia.com/blog/cosmos-3-physical-ai-open-world-foundation-model/)

**SpAItial Echo / Echo-2 / Echo-3**
- Echo-2 (released April 28, 2026): text or image → full 3D world exported as a Gaussian splat (.ply); API has a splat download endpoint and a "mesh-simplified" export endpoint. [S] — [Radiance Fields: Echo-2](https://radiancefields.com/spaitial-ai-announces-new-model-echo-2); [risenW/segment-3gs README](https://github.com/risenW/segment-3gs)
- Echo-3 (2026): reconstructs metric-scale Gaussian-splat scenes from a few minutes of iPhone video capture (cloud processing), "filling in missed regions"; SPZ, SOG and mesh export; API outputs spz by default with sog and ply available plus a floorplan export; priced at 900 credits plus 1 per frame. Vendor calls it state of the art but has not published benchmark figures. [S] — [Radiance Fields: Echo-3](https://radiancefields.com/spaitial-echo-3-turns-iphone-scans-into-3d-worlds); [Radiance Fields: Echo-3 API](https://radiancefields.com/spaitial-echo-3-api-opens-to-every-developer-account)

**Odyssey, Decart, Runway (real-time video world models)**
- Odyssey: Odyssey-2 (Oct 2025), Odyssey-2 Pro with developer API (Jan 2026); a tracker reports Odyssey-3 unveiled September 15, 2026 (14B parameters) with a browser preview in October. Output is a video stream; "not suited to exporting what you generated as 3D assets or game data". [S] — [ai-deck.app](https://ai-deck.app/blog/odyssey/); [livegen.ai tracker](https://livegen.ai/best/real-time-ai-video-models)
- Decart: Oasis began as a 2024 playable Minecraft-style demo; a tracker lists Oasis 3 (June 2026) for driving/robotics simulation via API at $0.02 per second. Output is video. [S] — [livegen.ai tracker](https://livegen.ai/best/real-time-ai-video-models)
- Runway GWM-1 (dated December 11, 2025 by a tracker): up to 2 min, 1280 × 720, 24 fps; Worlds and Avatars on the web, Robotics SDK on request; no 3D export documented. [S] — [livegen.ai tracker](https://livegen.ai/best/real-time-ai-video-models)

**Microsoft**
- Muse / WHAMM (April 2025): real-time generated Quake II gameplay at 10+ frames per second; context length 0.9 seconds (9 frames at 10 fps), so objects out of view longer than that are forgotten. Frames only; no 3D output. No 2026 update found. [S] — [Microsoft Research: WHAMM](https://microsoft.com/en-us/research/articles/whamm-real-time-world-modelling-of-interactive-environments)
- TRELLIS.2 (object-level, not a world model; relevant as a mesh-native generator and as WorldGen's texture ancestor): 4B-parameter flow-matching transformer with sparse-voxel 3D VAE; single image → mesh with PBR materials; about 17 seconds at 1024³ and about 60 seconds at 1536³ on an H100; raw meshes "may occasionally contain small holes or minor topological discontinuities". [S] — [Hugging Face microsoft/TRELLIS.2-4B](https://huggingface.co/microsoft/trellis.2-4b)

**Matrix-3D (Skywork AI, arXiv Aug 2025, open source)**
- Single image or text → trajectory-guided panoramic video → panorama reconstruction model lifts to 3D (3DGS), enabling omnidirectional exploration. Mesh export: not documented in sources found. [S] — [arXiv 2508.08086](https://arxiv.org/html/2508.08086v1); [GitHub SkyworkAI/Matrix-3D](https://github.com/SkyworkAI/Matrix-3D)

**WonderWorld (Stanford/Google, CVPR 2025)**
- Single image → Fast Layered Gaussian Surfels (FLAGS); each new connected scene generated "in less than 10 seconds on a single A6000 GPU". Authors' limitations: scenes have only frontal-facing surfaces, so the view-synthesis range is limited to an area around the camera; it is "an interactive 3D world prototyping method, rather than a full end-to-end solution". [S] — [arXiv 2406.09394](https://arxiv.org/abs/2406.09394)
- WonderJourney: not researched in this session.

**Bolt3D (Google Research / DeepMind / Oxford VGG, ICCV 2025)**
- Feed-forward latent diffusion that directly samples a 3D scene "in less than seven seconds on a single GPU"; representation is pixel-aligned 3D Gaussians ("Splatter Images"); up to 300× lower inference cost than multi-view-generation-plus-optimisation pipelines; synthesises unobserved regions. No public release reported; mesh export not documented. [S] — [arXiv 2503.14445](https://arxiv.org/abs/2503.14445v1)

**Apple SHARP and Spatial Scenes**
- SHARP (arXiv 2512.10685; ICLR 2026; open source): regresses a 3D Gaussian representation from a single photo "in less than a second on a standard GPU via a single feedforward pass", yielding "high-resolution photorealistic images for nearby views". [S] — [arXiv 2512.10685](https://arxiv.org/pdf/2512.10685v2); [Apple ml-sharp project page](https://apple.github.io/ml-sharp)
- Spatial Scenes (visionOS/iOS/iPadOS 26) allow slight perspective changes; the range of motion is "relatively limited". Third-party visionOS app Splat Studio ran SHARP on-device in "around 20 seconds" in UploadVR's test. Independent. [S] — [UploadVR](https://uploadvr.com/apple-sharp-open-source-on-device-gaussian-splatting)

**Niantic Spatial (Scaniverse) — capture, not generation**
- Scaniverse exports SPZ, PLY (splats) and GLB, FBX (meshes; an earlier listing also OBJ, USDZ, LAS). Niantic says SPZ can cut splat file size by 90%. [S] — [App Store listing](https://apps.apple.com/app/id1541433223); [Scaniverse SPZ announcement](https://scaniverse.com/news/spz-gaussian-splat-open-source-file-format)
- July 2026: Scaniverse web turns a 360 video capture into a simulation-ready USDZ for NVIDIA Isaac Sim, combining a Gaussian splat with an automatically generated and aligned mesh whose depth is computed from the splat. [S] — [Niantic Spatial blog: USDZ](https://nianticspatial.com/blog/usdz-scaniverse); [Robotics & Automation News 2026-07-07](https://roboticsandautomationnews.com/2026/07/07/niantic-spatial-adds-usdz-export-to-scaniverse-to-streamline-robotics-simulation-workflows/103116/)
- Niantic's Large Geospatial Model is described as trained on 30+ billion posed real-world images; 360° footage can reconstruct areas "up to thousands of square meters" as splats. Vendor. [S] — [Niantic Spatial](https://www.nianticspatial.com); [Niantic Spatial blog: Scaniverse](https://nianticspatial.com/blog/scaniverse)

**Luma**
- Older Luma capture products produced Gaussian splats with PLY export and an embeddable interactive Video-to-3D scene; a secondary profile says Luma evolved "from a NeRF-based 3D scanning utility" into a generative (video) world-model company by 2026. No primary 2026 source on a Luma 3D world-export product was found. [S] — [MSF AI report page](https://grigb.github.io/msf/aim/reports/ai-generative-virtual-environments/implementations/luma-ai); [Radiance Fields: Luma Video-to-3D API](https://radiancefields.com/luma-ai-announces-video-to-3d-api)

### Inferences
- Summary table (derived from the findings above; "n.d." = not documented in sources found):

| System | Input | Internal / output representation | Persistent 3D? | Native mesh? | Export |
|---|---|---|---|---|---|
| Marble 1.1/1.1 Plus | text, 1 image, multi-image, pano, video, coarse 3D | 3DGS | yes, static | no (derived) | SPZ/PLY; collider GLB; HQ GLB |
| Atlas (Nov 2026) | text, 1 image, up to 64 images, video | video + 3DGS (internals unclear) | yes (splat export) | no (Splats to Mesh tool) | images, video, SPZ; GLB via tool |
| Genie 3 / 4 | text (+ image) | generated frames | no | no | none documented |
| Meta WorldGen | text | textured tri-meshes + navmesh | yes | **yes** | research only, engine-ready meshes |
| Hyperscape | Quest scan | 3DGS | yes (real place) | no | none |
| HY-World 2.0 | text, 1 image, multi-view, video | 3DGS (+ depth/normals/points); mesh extracted | yes | no (derived) | mesh, 3DGS, point cloud |
| Lyra 2.0 | 1 image + trajectory | video → 3DGS; mesh via SDF + marching cubes | yes, static | no (derived) | 3DGS, mesh → Isaac Sim |
| SpAItial Echo-2/3 | text/image; iPhone video | 3DGS | yes | no (derived) | SPZ/SOG/PLY; simplified mesh |
| Odyssey / Decart / Runway GWM-1 / Muse | text/image/actions | generated frames | no | no | none |
| NVIDIA Cosmos 3 | text/video | video | no | no | video |
| Matrix-3D | text/image | pano video → 3DGS | yes | n.d. | 3DGS |
| WonderWorld | 1 image | layered Gaussian surfels | partially (frontal only) | no | n.d. |
| Bolt3D | 1+ images | pixel-aligned Gaussians | yes (small scenes) | no | not released |
| Apple SHARP | 1 image | 3DGS | nearby views only | no | splat (open source) |
| Scaniverse | phone / 360 video | 3DGS + mesh derived from splat | yes (real place) | derived | SPZ/PLY/GLB/FBX/USDZ |

### Gaps
- WonderJourney, GEN3C internals, HunyuanWorld-Mirror (v1) specifics, HunyuanWorld 1.5/Voyager: not researched or not found.
- HY-World 2.0: mesh-extraction method, generation time, GPU memory, Gaussian counts, DOCUMENTATION.md export formats, limitations section — in parts of the paper/repo I did not read.
- Lyra 2.0 physical scene extent: not stated in the paper.
- Luma's 2026 product line: no reliable primary source found.

---

## 4. Native mesh output versus conversion from splats — methods, quality loss, time cost

### Takeaway
Of the systems surveyed only Meta WorldGen (research) generates meshes natively; every shipping product (Marble, Atlas, Echo, Scaniverse) and the open models (HY-World 2.0, Lyra 2.0) produce splats first and derive meshes afterwards, typically via depth/SDF fusion and marching cubes, with vendor-acknowledged artifacts and, for Marble, up to an hour of extra processing.

### Cited Findings
- WorldGen: objects are textured meshes generated by an image-to-3D model conditioned on a navmesh; no splat stage. [F] — [arXiv 2511.16825](https://arxiv.org/html/2511.16825v1)
- HunyuanWorld 1.0 reconstructed panoramas into layered 3D meshes (mesh-oriented), whereas HY-World 2.0 moved to 3DGS scenes with meshes as an additional output. [S]/[F] — [arXiv 2507.21809](https://arxiv.org/abs/2507.21809); [arXiv 2604.14268](https://arxiv.org/abs/2604.14268)
- Marble: HQ mesh "up to an hour" versus ~5 min for the world; docs say meshes are derived from the world and carry reconstruction artifacts; conversion method undisclosed. [S] — [Marble docs: Mesh export](https://docs.worldlabs.ai/marble/export/mesh); [Marble docs: Export file specs](https://docs.worldlabs.ai/marble/export/specs)
- Atlas: a separate "Splats to Mesh" tool yields a GLB with a texture of up to 8192 pixels, or simplified colliders. [S] — [Cinevva](https://app.cinevva.com/news/2026-11-14-world-labs-atlas-mesh-export); [The Batch 380](https://www.deeplearning.ai/the-batch/issue-380)
- Lyra 2.0: median Gaussian depth → normals → SDF on a hierarchical OpenVDB sparse grid → marching cubes → stitch → decimate. [F] — [arXiv 2604.13036](https://arxiv.org/html/2604.13036)
- Scaniverse: mesh depth is computed from the splat "for smoother surfaces", then aligned with the splat in one USDZ. [S] — [Niantic Spatial blog: USDZ](https://nianticspatial.com/blog/usdz-scaniverse)
- General research framing: extracting surfaces only after photometric optimisation gives "blurred edges, inflated planar regions, and loss of fine geometric details" (SplatSurf, July 2026); feed-forward post-processors such as AnyGS2Mesh aim to remove floaters and fill incomplete surfaces. [S] — [SplatSurf, The Visual Computer](https://link.springer.com/article/10.1007/s00371-026-04639-z); [AnyGS2Mesh, arXiv 2609.03304](https://arxiv.org/pdf/2609.03304)
- Consumer tools use density-field + marching cubes and warn the mesh "may look 'blobby'"; a capture-industry comparison calls splat-derived meshes "a lossy approximation". [S] — [polyvia3d splat-to-mesh](https://www.polyvia3d.com/splat-to-mesh); [captures.studio](https://www.captures.studio/blogs/gaussian-splatting-vs-3d-mesh)
- Independent: Marble mesh results "of poor quality" (design4real). [S] — [design4real](https://design4real.de/en/world-labs-marble-practical-test/)

### Inferences
- The dominant production pattern in late 2026 is a dual asset: splat for appearance + derived mesh for physics. No vendor publishes a quantitative fidelity gap (PSNR/Chamfer) between its splat and its exported mesh.
- A mesh that both looks as good as the splat and is engine-ready is not delivered by any shipping generative world product; this is exactly the open niche for a "looks good and usable" representation.

### Gaps
- No vendor-published quantitative comparison of splat render vs exported mesh render quality was found.
- Marble's and Atlas's mesh extraction algorithms are undisclosed.

---

## 5. Closed / walkable worlds with collision by construction — and how collision geometry is obtained

### Takeaway
No surveyed system guarantees a closed, walkable, collidable world for its final output; WorldGen comes closest by conditioning generation on a navmesh (guaranteed walkable only at the blockout stage), while splat-based systems obtain collision after the fact from a derived coarse mesh, voxelisation, or manual authoring.

### Cited Findings
- WorldGen: "The explicit procedural generation process guarantees that the entire area is navigable" — this applies to the blockout; the final mesh only "adheres closely" to the navmesh (navmesh Chamfer distance 0.022 vs 0.038–0.042 for baselines); the navmesh is re-extracted from the generated mesh after stage II. [F] — [arXiv 2511.16825](https://arxiv.org/html/2511.16825v1)
- Marble: collision comes from the exported coarse collider GLB (100–200k triangles, no UVs); Unity cannot convert splats to meshes itself; World Labs also offers a manual "Collider Builder" tool. [S] — [Marble docs: Mesh export](https://docs.worldlabs.ai/marble/export/mesh); [Marble docs: Unity](https://docs.worldlabs.ai/marble/export/gaussian-splat/unity); [Collider Builder](https://www.worldlabs.ai/labs/showcase/collider-builder)
- HY-World 2.0: WorldLens advertises "efficient collision detection"; WorldNav plans trajectories on a panoramic mesh with a Recast navmesh and ray-casting to avoid clipping. How collision geometry is derived from the final 3DGS is not described in the portion read. [F] — [arXiv 2604.14268](https://arxiv.org/html/2604.14268v1); [HY-World-2.0 README](https://raw.githubusercontent.com/Tencent-Hunyuan/HY-World-2.0/main/README.md)
- Lyra 2.0: extracted SDF/marching-cubes mesh is exported with the splats to Isaac Sim for robot navigation. [F] — [arXiv 2604.13036](https://arxiv.org/html/2604.13036)
- Third-party tooling: PlayCanvas splat-transform has a collision-mesh option that voxelises the splat, flood-fills empty space and exports a watertight `.collision.glb`; KIRI Engine 3DGS-to-Mesh 3.0 (April 2026) outputs a collision-ready mesh to be hidden under the splat. [S] — [top3d.ai guide](https://www.top3d.ai/learn/gaussian-splatting-playable-game-engines-2026)
- Independent: design4real reported problems with mesh collisions in Marble exports. [S] — [design4real](https://design4real.de/en/world-labs-marble-practical-test/)
- Video world models (Genie, Odyssey, Oasis, GWM-1) have no explicit geometry, hence no collision geometry at all; see sections 2 and 3. [S] — [TechCrunch on Genie 4](https://techcrunch.com/2026/10/27/googles-genie-4-world-model-adds-audio-more-realistic-worlds-and-real-time-steering/)

### Inferences
- The only "watertight by construction" collision route found is voxelise-and-flood-fill tooling applied after generation, which guarantees closedness of the collider but not agreement with the visible surface.
- Enclosure (a room with no holes to fall through) is nowhere stated as a guarantee by any vendor.

### Gaps
- No vendor documents hole/leak rates in colliders or navmesh coverage of exported worlds.

---

## 6. Faithfulness to input photos (real-place identity) versus plausibility; "capture my real room from a few photos"

### Takeaway
Systems now sit on a spectrum: pure capture (Hyperscape, Scaniverse — dense scans, hours of processing, faithful), few-shot generative reconstruction that hallucinates the unseen (Atlas with up to 64 photos, SpAItial Echo-3 from iPhone video, HY-World 2.0 WorldMirror, Marble multi-image), and pure imagination from one image or text; none of the generative-reconstruction vendors publishes independent fidelity numbers.

### Cited Findings
- Atlas Viewfinder: "reconstruct a real-world environment from as many as 64 inputs"; with footage "from as few as three cameras" Atlas can freeze time and reframe shots; marketed for Real-to-Sim robotics. Accuracy claims rest mostly on World Labs' own tests. [S] — [World Labs on X](https://x.com/theworldlabs/status/2120942036371349591); [World Labs blog: Atlas](https://worldlabs.ai/blog/atlas); [blendedboris.com](https://blendedboris.com/our-blog/tpost/world-labs-atlas)
- Marble accepts multiple images with different views assigned to different parts of the world. [F] — [changh95 visual-slam-roadmap](https://raw.githubusercontent.com/changh95/visual-slam-roadmap/main/level-11-world-models-spatial-ai/world-labs-marble.md)
- SpAItial Echo-3: metric-scale splat from a few minutes of iPhone capture, "filling in missed regions" by combining the capture with learned priors; no benchmark figures published. [S] — [Radiance Fields: Echo-3](https://radiancefields.com/spaitial-echo-3-turns-iphone-scans-into-3d-worlds)
- HY-World 2.0: multi-view images or video go to WorldMirror 2.0 for feed-forward reconstruction (depth, normals, cameras, points, 3DGS). [F] — [arXiv 2604.14268](https://arxiv.org/abs/2604.14268)
- Meta Hyperscape: explicitly a real-room capture product — minutes of headset scanning, hours of cloud processing, no export. [S] — [UploadVR](https://uploadvr.com/meta-horizon-hyperscape-photorealistic-scene-capture-quest-3); [Radiance Fields](https://radiancefields.com/platforms/meta)
- Niantic Scaniverse: capture-based splats and derived meshes of real places, up to thousands of square metres from 360° footage. [S] — [Niantic Spatial blog](https://nianticspatial.com/blog/scaniverse)
- Apple SHARP: single-photo splat, faithful for nearby views only. [S] — [Apple ml-sharp](https://apple.github.io/ml-sharp)
- Bolt3D: "synthesizes detailed 3D scene content, even in ambiguous regions that are not observed in any input image" — i.e. plausibility over fidelity for unseen areas. [S] — [arXiv 2503.14445](https://arxiv.org/abs/2503.14445v1)
- An arXiv study (Nov 2026) explicitly examines world models and Gaussian splatting for digital twins from in-the-wild video (not read). [S] — [arXiv 2611.10013](https://arxiv.org/pdf/2611.10013)

### Inferences
- "Capture my real room from a few photos" is now a marketed target (Atlas Viewfinder, Echo-3, WorldMirror 2.0), but the generated portions are unverifiable hallucination, and no vendor separates observed from invented regions in the exported asset.
- Faithful capture products (Hyperscape, Scaniverse) need dense input and long processing; Hyperscape additionally locks the asset in.

### Gaps
- No independent benchmark of identity preservation for Atlas / Echo-3 / Marble multi-image was found.
- Whether any product exposes per-region confidence (observed vs hallucinated): not documented.

---

## 7. Compute requirements and pricing

### Takeaway
Hosted splat-world generation costs on the order of $1–$5 and 5–25 minutes per world, with mesh conversion as an extra paid, slow step; open research models need datacentre GPUs and minutes per video chunk; only single-image feed-forward models (SHARP, Bolt3D, WonderWorld) run in seconds, and only SHARP has been shown on-device.

### Cited Findings
- Marble: ~5 min per world, ~20 s draft, ~1 hour HQ mesh; ~1,500 credits (≈ $1.20) per world at $1 = 1,250 credits; +300 credits per additional block for 1.1 Plus; HQ mesh 3,500 credits ($2.80); PLY export free. [S] — [World Labs API rate limits](https://docs.worldlabs.ai/api/rate-limits); [invideo guide](https://invideo.io/blog/world-labs-marble-3d-worlds/); [World Labs API: Export a world](https://docs.worldlabs.ai/api/reference/worlds/export)
- Atlas: 5,000 credits ($5) and 15–25 minutes for a splat reconstruction per one source; unconfirmed, other sources say pricing unpublished. [S] — [Cinevva](https://app.cinevva.com/news/2026-11-14-world-labs-atlas-mesh-export)
- SpAItial Echo-3 API: 900 credits plus 1 credit per frame. [S] — [Radiance Fields: Echo-3 API](https://radiancefields.com/spaitial-echo-3-api-opens-to-every-developer-account)
- WorldGen: about five minutes per 50 × 50 m scene given enough GPUs for parallel submodules. [F] — [arXiv 2511.16825](https://arxiv.org/html/2511.16825v1)
- Lyra 2.0: ~194 s per 80-frame step on one GB200 (full), ~15 s distilled. [F] — [arXiv 2604.13036](https://arxiv.org/html/2604.13036)
- Hyperscape: two to four hours of cloud processing per capture. [S] — [Heise](https://heise.de/-10661056)
- SHARP: under one second on a standard GPU; ~20 s on-device in a third-party Vision Pro app. [S] — [arXiv 2512.10685](https://arxiv.org/pdf/2512.10685v2); [UploadVR](https://uploadvr.com/apple-sharp-open-source-on-device-gaussian-splatting)
- Bolt3D: under seven seconds on a single GPU. WonderWorld: under 10 seconds per scene on a single A6000. [S] — [arXiv 2503.14445](https://arxiv.org/abs/2503.14445v1); [arXiv 2406.09394](https://arxiv.org/abs/2406.09394)
- TRELLIS.2 (object mesh): ~17 s at 1024³, ~60 s at 1536³ on an H100. [S] — [Hugging Face](https://huggingface.co/microsoft/trellis.2-4b)
- Decart Oasis 3 API: $0.02 per second of generated stream. [S] — [livegen.ai tracker](https://livegen.ai/best/real-time-ai-video-models)

### Inferences
- Per-world cost is not the bottleneck; the bottleneck is asset usability. The mesh step is priced at more than twice the world generation itself in Marble.

### Gaps
- Underlying GPU-hours per Marble/Atlas world: not disclosed.
- HY-World 2.0 runtime and VRAM: not read.
- Genie 3/4 compute per session: not disclosed.

---

## 8. Independent reviews and developer reports (2026) on usability of exported assets in engines / VR

### Takeaway
Independent evidence is thin and mostly negative on meshes: the one detailed hands-on test found Marble's mesh export poor and splat rendering heavy in Unity/Unreal, and commentators on Atlas say retopology, collision and LODs are still needed; no independent VR performance report on generated-world exports was found.

### Cited Findings
- design4real practical test of Marble: mesh quality poor; not a substitute for modelling or a careful scan; heavy compute for splats in Unity/Unreal; depth/Z-buffer and collision issues; quality degrades away from the central area; recommends walking through each world to check geometry, textures, collisions, thin surfaces, reflective areas and camera paths. [S] — [design4real](https://design4real.de/en/world-labs-marble-practical-test/)
- VP Land on Atlas: splats suit previs and backgrounds; retopology, collision and LODs still needed for a playable space. [S] — [VP Land](https://www.vp-land.com/stories/world-labs-atlas-world-model-opens-to-everyone-turning-photos-into-video-and-3d-gaussian-s)
- A Kingy AI review titles Atlas "A Serious Spatial Generator That Has Not Yet Proved It Can Simulate the World". [S] — [Kingy AI](https://kingy.ai/blog/world-labs-atlas-world-model-deep-dive/)
- UploadVR on Hyperscape's on-device rendering: splat density appears lower, blurring finer details. [S] — [UploadVR](https://uploadvr.com/horizon-hyperscape-worlds-hands-on-teleporting-into-my-bosss-home-with-vr)
- Community guidance for Unity: add a mesh collider from the exported GLB and hide the visual mesh, rendering the splat on top. [S] — [Skywork blog](https://skywork.ai/blog/?p=41023); [top3d.ai guide](https://www.top3d.ai/learn/gaussian-splatting-playable-game-engines-2026)
- Platform lock-in risk: Marble and its API are being discontinued on January 8, 2027 after the AMD acquisition, with files deleted after February 28, 2027. [S] — [The Inference](https://theinference.org/article/amd-s-8-2-billion-lab-is-switching-off-its-paid-world-api-on-january-8); [Marble docs](https://docs.worldlabs.ai/)

### Inferences
- The practical consensus workflow is "splat for looks, hidden mesh for physics"; exported meshes are not accepted as final visual assets.
- Product volatility (Marble's end-of-life 14 months after GA; Hyperscape removing sharing) is itself a usability risk for anyone depending on a vendor-specific export path.

### Gaps
- No independent frame-rate / memory measurements of Marble or Atlas splats on Quest 3 or Vision Pro were found.
- No developer-forum threads (Unreal/Unity forums, Reddit) were surfaced; search results were dominated by SEO explainers of uncertain reliability.
- The design4real article's date and the Marble version it tested were not verified (page not opened).
