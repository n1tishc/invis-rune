# SAM 3 feasibility for live masking on Apple M2

Research date: 2026-08-24. Scope: official Meta repositories, papers, and
model cards only.

## Conclusion

SAM 3 is real and publicly released, with gated weights, and SAM 3.1 is also
public. It is a segmentation/detection/tracking model, not an inpainting model.
For this repo's live, user-selected, single-object mask on an Apple M2, replacing
EdgeTAM with SAM 3 is **not presently a feasible route to the 15 FPS target**:
Meta's supported runtime requires a CUDA GPU, the model has 848M parameters,
Meta supplies no Core ML/ANE export, and the documented video path consumes a
pre-existing JPEG directory or MP4 rather than a continuous webcam source. This
is a substantially less deployable starting point than EdgeTAM, which was built
for edge hardware and has an official Core ML export.

SAM 3 may be worth an offline mask-quality experiment on CUDA hardware if text
selection or exhaustive multi-instance concept segmentation is a product goal.
Those are not the current bottleneck for a single lasso-selected target, and SAM
3 still cannot synthesize the pixels that should replace the removed object.

## What is public

- Meta released the public `facebookresearch/sam3` inference/fine-tuning code,
  the paper, and gated `facebook/sam3` checkpoints in November 2025. The official
  paper defines SAM 3 as a unified model that detects, segments, and tracks
  objects in images and videos. [Meta repository](https://github.com/facebookresearch/sam3),
  [paper](https://arxiv.org/abs/2511.16719),
  [model card](https://huggingface.co/facebook/sam3)
- Meta released SAM 3.1 checkpoints on 2026-03-27. Its Object Multiplex change
  accelerates *many-object* tracking (about 7x at 128 objects on one H100); the
  release does not claim a comparable single-object or Apple-device speedup.
  [SAM 3.1 release notes](https://github.com/facebookresearch/sam3/blob/main/RELEASE_SAM3p1.md)
- Checkpoints are not anonymous downloads: Meta requires requesting access and
  authenticating with Hugging Face. [SAM 3 README, Getting Started](https://github.com/facebookresearch/sam3#Getting-Started)

## Capabilities and outputs

SAM 3 supports two related tasks:

1. Promptable Visual Segmentation (the SAM/SAM 2 behavior): points, boxes, or
   masks identify a particular object, which the video tracker follows.
2. Promptable Concept Segmentation: a short noun phrase and/or image exemplars
   find all matching instances, returning instance/semantic masks while
   preserving identities over video.

The image API explicitly returns `masks`, `boxes`, and `scores`; the paper's task
definition returns segmentation masks and unique identities. The tracker shares a
vision encoder with a DETR-based detector and inherits the SAM 2 transformer
encoder-decoder architecture. Meta reports 848M total parameters.
[SAM 3 README: usage and model](https://github.com/facebookresearch/sam3#basic-usage),
[SAM 3 paper](https://arxiv.org/abs/2511.16719)

The documented Meta video API starts a session from a JPEG directory or MP4,
adds text/visual prompts at a frame, and propagates results. The official base
predictor has a generator-style `handle_stream_request`, but it propagates over
the session's already-loaded resource; the README does not document incremental
webcam-frame ingestion. A live pipeline would therefore need additional input and
state integration rather than being a drop-in backend.
[README video example](https://github.com/facebookresearch/sam3/blob/main/README.md#basic-usage),
[base predictor source](https://github.com/facebookresearch/sam3/blob/main/sam3/model/sam3_base_predictor.py)

## It does not inpaint

Nothing in Meta's stated task, architecture, or output API predicts replacement
RGB pixels. SAM 3 returns masks/detections/identities; it has no documented image
or video generation/inpainting head. Therefore a better SAM 3 mask can improve
the boundary fed into a removal pipeline, but cannot determine or synthesize the
occluded background. Clean-plate compositing or a separate inpainting model is
still required. This is a direct consequence of the official output contract,
not a benchmark judgment.
[SAM 3 README](https://github.com/facebookresearch/sam3/blob/main/README.md),
[SAM 3 paper](https://arxiv.org/abs/2511.16719)

## Apple M2 deployment

Meta's prerequisites are Python 3.12+, PyTorch 2.7+, and a CUDA-compatible GPU
with CUDA 12.6+; the suggested accelerated path also uses FlashAttention 3 and
CUDA-specific code. Apple M2 has no CUDA. The official repository documents no
Core ML export, ANE runtime, ONNX export, quantized Apple checkpoint, or Apple
latency measurement. Consequently there is no Meta-supported SAM 3 path to Core
ML/ANE, and no primary-source evidence that it can approach webcam rate on M2.
[SAM 3 installation](https://github.com/facebookresearch/sam3#installation)

An experimental PyTorch/MPS port would not answer the product question by itself:
it would still be an unsupported port of an 848M-parameter model, would run on the
GPU rather than the ANE, and would need a new live-frame adapter plus measurement.
Given this repo's measured EdgeTAM result of 9.7 displayed FPS at 256x256 on M2,
SAM 3 has no evidence-backed path to recover the missing 35% throughput margin.
The 9.7 FPS figure is this repo's recorded evidence, not a Meta claim.
[local M2 qualification](../evidence/03-live-m2-temporal-qualification.md)

## Comparison with EdgeTAM and SAM 2

| Property | EdgeTAM | SAM 2.1 | SAM 3 / 3.1 |
|---|---|---|---|
| Current-task output | Prompted object masks and temporal tracking | Prompted object masks and temporal tracking | Same PVS behavior, plus text/exemplar concept detection and tracking |
| Inpainting / replacement pixels | No | No | No |
| Parameter / speed evidence | Designed as an on-device SAM 2 variant; Meta reports 16 FPS on iPhone 15 Pro Max and 22x over SAM 2 | 38.9M–224.4M parameters; official FPS is measured on A100 | 848M parameters; no Apple speed published; 3.1's published speedup is for 128 objects on H100 |
| Official Apple deployment | Core ML export for image encoder, prompt encoder, and mask decoder; Meta says hardware acceleration on iOS/macOS | No official Core ML workflow in the SAM 2 README | No official Core ML/ANE/export workflow; CUDA is a prerequisite |
| License | Apache 2.0 | Apache 2.0 | Custom SAM License; weights gated |

Sources: [EdgeTAM README](https://github.com/facebookresearch/EdgeTAM/blob/main/README.md),
[EdgeTAM paper](https://arxiv.org/abs/2501.07256),
[SAM 2 README](https://github.com/facebookresearch/sam2/blob/main/README.md),
[SAM 2 license](https://github.com/facebookresearch/sam2/blob/main/LICENSE),
[EdgeTAM license](https://github.com/facebookresearch/EdgeTAM/blob/main/LICENSE),
[SAM 3 license](https://github.com/facebookresearch/sam3/blob/main/LICENSE).

Two caveats matter when interpreting this comparison:

- EdgeTAM's official Core ML export covers three image-prompt/mask components.
  It does not, by itself, prove that Meta exports the temporal memory pipeline;
  this repo already records that integration gap.
- Published FPS figures are not apples-to-apples: EdgeTAM's mobile number is an
  iPhone 15 Pro Max measurement, while SAM 2's table is A100 and SAM 3.1's speedup
  is H100 at 128 objects. They establish deployment intent and order-of-magnitude
  risk, not an exact M2 forecast.

## Recommendation

1. Keep the mask backend seam so another tracker can be benchmarked later, but do
   not switch the live M2 implementation to SAM 3.
2. Treat clean-plate capture/alignment/compositing as the vanish implementation;
   segmentation quality and missing-background synthesis are separate concerns.
3. If mask quality remains a visible defect, run an **offline, recorded-video,
   CUDA** A/B test of EdgeTAM versus SAM 3 PVS using the same initial lasso-derived
   prompt. Measure boundary accuracy, temporal stability, initialization latency,
   steady-state latency, and memory. Do not assume SAM 3's PCS/text feature helps
   a user-selected single object.
4. Reconsider live SAM 3 only after Meta publishes an official lightweight model
   or a Core ML/ANE temporal export with Apple latency, or after the hardware and
   frame-rate contract changes.
