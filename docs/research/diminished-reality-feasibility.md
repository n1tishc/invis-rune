# Diminished-reality feasibility for Magician's Eraser

Research date: 2026-08-24

## Verdict

The proposed fixed-camera clean-plate effect is the right near-term architecture. It
is not generative video inpainting: the hidden background has already been observed,
so Vanish can be a cheap per-pixel composite driven by a moving Target mask. The
compositor is highly feasible on an M2. The unresolved feasibility risk remains
real-time temporal masking, not filling the hole; the repository's accepted live
measurements reached only 9.7 displayed FPS with EdgeTAM at 256 px and 1.1 FPS with
SAM 2.1 Tiny at 1024 px, below the 15 FPS gate
([local evidence](../evidence/03-live-m2-temporal-qualification.md)). A better mask
model may improve mask quality, but it does not make clean-plate replacement cheaper
and does not by itself satisfy the measured throughput gate.

The three proposed slices should therefore be revised:

1. **Fixed camera: feasible and recommended.** Build and validate clean-plate
   compositing independently of the eventual tracker.
2. **Handheld camera: a separate product/research track, not a small ORB add-on.** A
   single homography is credible only for a nearly planar background or nearly pure
   camera rotation. General 6-DoF motion needs multi-view scene capture plus pose and
   geometry, such as RGB-D SLAM or a pre-captured 3D representation.
3. **Dynamic hidden backgrounds: defer.** Once the true background changes while
   occluded, neither a frozen plate nor registration can reveal its current state.
   Prediction/inpainting becomes necessary and is both compute-heavy and inherently
   uncertain.

## Why the fixed-camera slice works

For a calibrated, immobile camera, a clean plate `B`, current camera frame `F`, and
soft Target alpha mask `A` share one pixel coordinate system. Vanish is simply:

```text
output = A * B + (1 - A) * F
```

This uses observed scene pixels rather than inventing missing content. It directly
matches the DR literature's keyframe-propagation idea: DR systems propagate restored
pixels from a keyframe into later views; InpaintFusion describes that as the
state-of-the-art real-time baseline before extending it to non-planar RGB-D scenes
([InpaintFusion preprint](https://arbook.icg.tugraz.at/schmalstieg/Schmalstieg_380.pdf)).
With a fixed camera, the transform is the identity, so the expensive registration,
SLAM, and generative filling stages disappear.

The compositor itself should be comfortably real time. Its important failure modes
are visual and operational rather than computational:

- a camera bump, autofocus/focal-length change, or rolling stabilization breaks pixel
  correspondence;
- auto-exposure, auto-white-balance, lighting changes, monitor flicker, and moving
  shadows make plate pixels disagree with the live scene;
- a tight binary mask leaves colored Target fringes, while excessive dilation erases
  nearby live content;
- the Target's shadow, reflection, refraction, and indirect illumination remain unless
  they receive their own masks;
- a live hand in front of the Target must remain foreground. Replacing the entire
  Target mask with the plate will incorrectly erase any hand pixels included by the
  tracker;
- any scene element moved after calibration becomes stale in the clean plate.

Recommended hardening:

- expose an explicit `CALIBRATING -> READY` plate-capture gate and reject calibration
  while motion is detected;
- lock exposure, white balance, focus, resolution, crop, mirroring, and stabilization
  where the camera API permits it, and otherwise detect photometric drift;
- keep the plate at display resolution while running mask inference at its smallest
  qualified resolution;
- derive a soft removal alpha with small configurable dilation and edge feathering;
- maintain a separate live-foreground/hand occlusion mask and subtract it from the
  removal alpha;
- add a registration watchdog over unmasked background pixels. On camera motion or
  low confidence, fail visibly and require Reset instead of showing a plausible but
  wrong replacement;
- validate the compositor first with recorded or synthetic perfect masks. That
  separates clean-plate quality from tracker quality and gives a working vertical
  slice even while model selection is blocked.

## Why the proposed handheld slice is underspecified

OpenCV's own homography documentation defines a homography as a mapping between
planes; its camera-motion examples cover a planar surface or a rotating camera (a
plane at infinity), not arbitrary translational motion through a 3D room
([OpenCV homography concepts](https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html)).
Its ORB/AKAZE tracking tutorial likewise calls the method **planar tracking** and uses
descriptor matching, RANSAC, and an inlier threshold
([OpenCV planar tracking](https://docs.opencv.org/4.x/dc/d16/tutorial_akaze_tracking.html)).

Consequently, ORB + one homography can be a useful *camera-bump tolerance* experiment
for a flat wall/table, but it is not a general handheld solution. Translation creates
depth-dependent parallax, so a near edge and far background cannot both align under
one transform. Moreover, a single clean plate contains no pixels for surfaces newly
exposed by a changed viewpoint. Visual odometry estimates pose; it does not synthesize
those missing observations.

If a limited homography experiment is still desired, make its contract explicit:

- nearly planar calibrated background, small motion, no large translation/parallax;
- detect and match features only outside a dilated Target/hand mask;
- require a minimum inlier count, inlier ratio, spatial coverage, reprojection error,
  and bounded transform change;
- use keyframe-to-current registration (or a small keyframe mosaic), not unrestricted
  frame-to-frame accumulation that drifts;
- freeze/fail when confidence falls rather than composite a bad warp;
- measure seam error separately near the mask boundary, where a small registration
  error is most noticeable.

For true handheld 6-DoF, require a deliberate pre-capture scan and choose a scene
representation: multi-plane/multi-keyframe RGB, RGB-D surfels/mesh, or 3D Gaussian
splats. That is a new calibration and rendering architecture, not Slice 2 of the fixed
webcam MVP.

## The DimSplat and InpaintFusion speed claim

The combined claim that “DimSplat, InpaintFusion hit up to 60 FPS without generative
inpainting” is misleading.

### DimSplat

DimSplat does report **30–60 FPS** on mobile. However, its own method diagram starts
from a **pre-captured scene**, builds an octree over a **3D Gaussian Splatting scene**,
uses dynamic frustum culling, and overlays culled splats in Mobile WebXR. It reports up
to a 20x reduction in rendered splats
([authors' IEEE VR 2025 presentation](https://mediated-reality.github.io/rf4xr/vr25tutorial/pdf/IEEEVR-2025-T2-3min_Waldow.pdf),
[paper DOI](https://doi.org/10.1109/VRW66409.2025.00332)). This validates real-time
rendering of a prepared 3D representation. It does **not** validate single-clean-frame
warping, ORB/homography alignment, live reconstruction, or an end-to-end monocular
masking pipeline at 60 FPS.

### InpaintFusion

InpaintFusion reports approximately **31.16 Hz**, not 60 FPS. The test system was a
Windows notebook with an external NVIDIA GTX 1080 Ti and an RGB-D sensor at 640x480.
Its main thread took 31.16 ms with GPU ICP; the OpenCV tracking variant took 137.88 ms
(about 7.3 Hz). Keyframe inpainting ran asynchronously and the first inpainting took
about 4.4 seconds. The method uses RGB-D SLAM, color-and-depth inpainting, and fusion
into a surfel map
([InpaintFusion preprint, Tables 2–3 and Section 4.4](https://arbook.icg.tugraz.at/schmalstieg/Schmalstieg_380.pdf),
[authors' project page](https://immersive-technology-lab.github.io/projects/inpaintfusion/)).
It is valuable evidence that prepared/async 3D DR can render interactively, but it is
not evidence for a 60 FPS M2 monocular webcam implementation.

Older work does support the narrower planar claim. PixMix reports a real-time DR
pipeline with homography-based tracking for almost-planar backgrounds, including
nonlinear camera movement
([Fraunhofer publication record](https://publica.fraunhofer.de/entities/publication/3eea03c2-d1d5-4659-a2f7-6972c28e51f3)).
That wording—*almost planar*—is the important constraint the proposed slice omitted.

## EdgeTAM Core ML is not an end-to-end temporal path

The official EdgeTAM repository clearly separates its PyTorch video predictor from
its Core ML export. Video tracking uses `build_sam2_video_predictor`, an inference
state, and `propagate_in_video`. The Core ML workflow exports only three models:
image encoder, prompt encoder, and mask decoder
([official README](https://github.com/facebookresearch/EdgeTAM#video-prediction),
[Core ML section](https://github.com/facebookresearch/EdgeTAM#coreml-export-for-iosmacos-deployment)).

The official exporter confirms the gap in code. It defines and converts only those
three wrappers; it exports no memory encoder, memory attention, video predictor, or
temporal-state transition. More sharply, the current prompt wrapper accepts `boxes`
and `mask_input` arguments but invokes the SAM prompt encoder with `boxes=None` and
`masks=None`, so only point prompts actually reach that exported wrapper
([official export source](https://github.com/facebookresearch/EdgeTAM/blob/main/coreml/export_to_coreml.py#L73-L92)).

Therefore “EdgeTAM (Core ML, ANE) gives a live mask each frame” is not an available
drop-in configuration. The exported static components may use ANE/GPU acceleration,
but reproducing EdgeTAM's temporal behavior requires exporting/implementing memory
components and state bookkeeping, or accepting a different per-frame prompting
algorithm and revalidating identity stability. EdgeTAM's official 15.7 FPS iPhone VOS
number is a published benchmark, not proof that the provided Core ML export implements
that temporal path
([official performance table](https://github.com/facebookresearch/EdgeTAM#video-object-segmentation-vos)).

## Recommended revised vertical slices

### Slice A — compositor proof, no ML dependency

Capture and freeze a clean plate, then composite it through a synthetic or manually
animated mask at 720p. Add feathering, Reset, camera-drift detection, and metrics.
Acceptance: 30 FPS or camera-rate throughput, correct coordinates, no persistence of
frames, and obvious failure after a camera bump.

### Slice B — one stationary Target acquisition

Use the lasso to acquire one Target and show a stationary vanish using its accepted
mask. Keep this explicitly separate from moving-target claims. Acceptance focuses on
mask edge quality, hand preservation, and the 250 ms transition.

### Slice C — moving Target with a qualified lightweight tracker

Integrate a temporal backend only after it independently passes the M2 throughput and
identity gates. Keep the compositor unchanged behind a `TargetMask` interface. Model
selection should optimize the full latency/quality contract, not mask quality alone.
If no backend reaches 15 FPS, change hardware, resolution/frame-rate contract, or
backend explicitly; do not call static per-frame Core ML decoding temporal EdgeTAM.

### Slice D — fixed-camera robustness

Add a foreground/hand occlusion layer, photometric compensation in the plate region,
shadow policy, and reset triggers. Test repeated camera sessions and lighting drift.

### Separate research track — constrained camera motion

Prototype ORB/RANSAC homography only for a declared planar scene and compare seam
error against the fixed-camera baseline. Stop there unless the product accepts a
pre-capture scan, pose tracking, a multi-view/3D scene representation, and the much
larger calibration UX implied by DimSplat or InpaintFusion.

### Deferred research — dynamic hidden content

First define the exact promise. A background object that continues moving while
occluded has no observable current pixels; neural inpainting can generate a plausible
guess but cannot recover ground truth. Evaluate offline quality and temporal
consistency before treating this as a live M2 feature.

## Bottom line

Clean-plate diminished reality substantially improves the plan because it solves the
right rendering problem for the confirmed fixed-camera contract. It does not rescue
the currently failed M2 tracker gate. Keep the clean-plate compositor, treat the mask
backend as replaceable, split compositing from temporal tracking so progress is
testable, and avoid using DimSplat/InpaintFusion performance as evidence for an ORB
handheld slice: their geometry, sensors, preprocessing, hardware, and measured rates
are materially different.
