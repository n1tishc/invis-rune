# Real-time video object removal: evidence check

Research date: 2026-08-24

## Bottom line

The proposed clean-plate path is the right first product slice for an M2 Mac. A stronger segmenter can improve the removal mask, but it does not recover pixels that were never observed. General video inpainting can recover plausible content, but the primary-source performance evidence does not support putting ProPainter, MiniMax-Remover, or a comparable generative remover in a 30 FPS M2 webcam loop.

One part of the original framing needs updating: **real-time video object removal has now been reported on high-end NVIDIA hardware**. RT-Remover reports 33.06 FPS at 480 x 832 on an RTX 5090. This is a provisional research result, not evidence of M2 feasibility: the paper is an ICLR 2026 submission, its 0.12 s latency is still several 30 FPS frame intervals, and no official Apple benchmark or Apple deployment is provided.

The defensible claim is therefore:

> High-quality general removal is usually clip-oriented/offline today. A recent research system reports real-time throughput on an RTX 5090, but real-time M2 performance is unvalidated. For an M2 live demo, use segmentation/tracking plus a clean plate; treat generative inpainting as an asynchronous fallback or research spike.

## Reported performance

These numbers are not directly interchangeable unless noted. Resolution, frame count, hardware, precision, and the definition of latency all matter.

| System | Method / execution model | Reported input | Reported hardware | Reported performance | What it establishes |
| --- | --- | --- | --- | --- | --- |
| ProPainter (official ICCV 2023 paper) | RAFT optical flow + flow completion + propagation + sparse video transformer | Evaluation frames are 432 x 240 | Paper reports training on 8 x Tesla V100; the extracted primary text does not clearly attach an inference GPU to its 0.083 s/frame result | 0.083 s/frame in the paper's efficiency table, about 12 FPS if inverted | Faster than many older inpainters at low resolution, but not 30 FPS. Do not label the 12 FPS figure as an M2 or full-resolution result. [Paper](https://openaccess.thecvf.com/content/ICCV2023/papers/Zhou_ProPainter_Improving_Propagation_and_Transformer_for_Video_Inpainting_ICCV_2023_paper.pdf) |
| ProPainter (RT-Remover standardized comparison) | Same class of clip-based flow/transformer inpainter | 81 frames, 480 x 832 | RTX 5090 | 2.25 FPS throughput; 35.89 s latency to an output under the comparison's batch-method definition | On a common modern GPU/setup, ProPainter is decisively offline for an interactive camera. [RT-Remover paper](https://openreview.net/pdf/76f1e193a3deee641abb1469404583abae8dcc80.pdf) |
| MiniMax-Remover | 1.3B diffusion-transformer remover distilled to 6 sampling steps, without CFG | 81 frames, 480p | RTX 4090 | About 24 s per clip, about 3.38 effective FPS; about 14 GB peak GPU memory | Six diffusion steps are still clip-oriented rather than live on this hardware. [NeurIPS 2025 paper](https://papers.nips.cc/paper_files/paper/2025/file/6d255ddeb1f4a5ebb8e448b3998bb8e5-Paper-Conference.pdf), [official repo](https://github.com/zibojia/MiniMax-Remover) |
| RT-Remover | Joint tracking/removal, autoregressive diffusion, KV cache, two distilled sampling steps, faster VAE | 81 frames, 480 x 832 | RTX 5090 | 33.06 FPS, 0.1200 s latency, 12.4 GB memory at window size 5 | Real-time throughput is possible on a top-end discrete GPU in a specialized recent system; low end-to-end latency and edge deployment are not thereby established. [Paper](https://openreview.net/pdf/76f1e193a3deee641abb1469404583abae8dcc80.pdf) |

### ProPainter deployment constraints

The official ProPainter repository specifies CUDA >= 9.2 and offers no supported MPS/Core ML/ANE path. Its own memory table estimates, for 50/80-frame subvideos in fp32/fp16:

- 320 x 240: 3/2 GB and 4/3 GB
- 720 x 480: 11/7 GB and 13/8 GB
- 1280 x 720: 28/19 GB and OOM/25 GB

The repository also exposes quality/speed/memory tradeoffs: lower resolution, fewer local neighbors, fewer global reference frames, fp16, and shorter subvideos. These make experiments more feasible, but none constitutes a real-time Apple benchmark. The implementation expects frame-wise masks as inputs, reinforcing that inpainting is downstream of segmentation/tracking rather than a replacement for it. [Official repository](https://github.com/sczhou/ProPainter)

## What can and cannot be said about M2

### Supported by primary sources

- A standard M2 Mac GPU can run PyTorch through the MPS backend; Apple describes the backend as mapping PyTorch graphs to MPS Graph and tuned Metal kernels. [Apple MPS/PyTorch documentation](https://developer.apple.com/metal/pytorch/)
- Core ML can schedule supported model work across CPU, GPU, and Neural Engine, but a PyTorch model must first be converted and profiled. It is not valid to assume an arbitrary CUDA repository automatically runs on the ANE. [Core ML documentation](https://developer.apple.com/documentation/CoreML)
- M2 MacBook Air configurations support up to 24 GB unified memory with 100 GB/s bandwidth. That is shared system memory, not dedicated VRAM. [Apple M2 MacBook Air announcement](https://www.apple.com/newsroom/2023/06/apple-introduces-the-15-inch-macbook-air/)

### Not supported by available primary evidence

- There is no official ProPainter, MiniMax-Remover, or RT-Remover M2 FPS/latency benchmark.
- There is no official Core ML/ANE conversion for these complete pipelines in the cited repositories.
- GPU-memory fit does not imply adequate throughput. Conversely, saying these models **definitely cannot** run on M2 is too strong without measurement. The justified conclusion is that 30 FPS on M2 is unsubstantiated and unlikely enough that it should not be the product plan.

An M2 spike would require, at minimum, checking every operator on MPS, replacing CUDA-specific paths, bounding temporal state, measuring camera-to-display latency (not just frames divided by clip runtime), and likely converting/quantizing submodels. That is a separate optimization project.

## Commercial tools: what first-party material actually supports

Adobe describes After Effects Content-Aware Fill as a process that analyzes frames over time, synthesizes pixels from current and surrounding frames, and generates a new fill layer while showing separate analysis and rendering progress. Adobe also recommends user-painted Photoshop reference frames for difficult footage. This clearly documents an offline render workflow, but Adobe publishes no general seconds-per-frame figure, so the claim that it "takes seconds per frame" should not be presented as a sourced universal number. [Adobe documentation](https://helpx.adobe.com/after-effects/desktop/remove-objects-from-your-videos/content-aware-fill.html)

Runway documents upload-and-generate object removal/editing for finite clips and returns completed outputs through task-style workflows. Its first-party public pages do not provide a reproducible FPS or latency benchmark for removal. It is fair to call it a cloud/offline generation workflow; it is not fair to attach an uncited seconds-per-frame number. [Runway Edit Studio documentation](https://help.runwayml.com/hc/en-us/articles/51683104370451-Creating-with-Edit-Studio)

## Product recommendation

1. **Ship fixed-camera clean-plate compositing first.** The fill is real observed background, per-frame work is just mask refinement plus compositing, and performance is predictable. Keep the current ADR direction.
2. **Treat mask quality and fill quality as separate interfaces.** A future segmenter swap should produce the same stable temporal mask contract; it should not force a rewrite of the compositor.
3. **Measure end-to-end latency.** Report capture-to-display p50/p95, mask cadence, dropped frames, and composite cadence separately. Throughput alone can hide multi-second clip latency, as the RT-Remover comparison illustrates.
4. **Add temporal mask post-processing before changing inpainters.** Conservative dilation, feathering, confidence hysteresis, and shadow/attachment handling will often improve the illusion more cheaply than generative fill.
5. **For limited camera motion, align the plate and fail visibly when alignment confidence drops.** Homography works only for approximately planar scenes or rotation-dominant viewpoint changes; parallax and newly revealed surfaces require depth/multiple plates or reconstruction.
6. **Keep generative removal asynchronous.** It can be an optional high-quality export or repair pass over short disocclusions. Do not put it on the live critical path until a target-device benchmark demonstrates the required latency, memory, thermal behavior, and visual stability.
7. **If exploring RT-Remover, run it as a separate research branch.** Reproduce its RTX 5090 result first, verify code/model availability and licensing, then test an Apple port. Its reported result invalidates the blanket statement that real-time removal is impossible, but does not yet change the M2 architecture decision.

## Corrections to the supplied research note

- **Correct:** segmentation and inpainting solve different problems; a better mask does not reconstruct the hidden background.
- **Correct for the M2 product plan:** clean-plate compositing is much more feasible than general generative inpainting for a live vanish effect.
- **Too absolute:** "real-time video inpainting isn't solved, even on data-center GPUs." RT-Remover reports 33 FPS on an RTX 5090, though the result is recent/provisional and not an M2 result.
- **Too broad:** "the clean tools take seconds per frame." Primary evidence supports offline clip rendering, but ProPainter and MiniMax report sub-second effective compute per frame on high-end NVIDIA GPUs while still taking tens of seconds per clip. Adobe and Runway do not publish a universal per-frame timing.
- **Unproven:** "definitely not on an M2's GPU/ANE." No cited target-device benchmark exists. Say "not supported by official implementations and not demonstrated at webcam rate on M2."
