# Magician's Eraser v1

Status: ready-for-agent

## Problem Statement

A performer wants to create a convincing live camera illusion in which one physical object disappears from the displayed scene and remains absent while the performer moves it. Existing static erasure techniques can cover the object's original location, but they do not preserve the illusion when the physical object translates, rotates, changes scale, or is briefly occluded. They can also erase unrelated parts of the scene, switch to a similar object, or accumulate enough processing delay to make the interaction feel disconnected from the performer.

The experience must therefore keep track of one specific physical Target, replace only its visible pixels with a previously captured view of the real scene, preserve visible hands in front of it, and fail honestly when the Target can no longer be tracked. It must run locally and interactively on the tested M2 Mac without retaining webcam imagery during normal operation.

## Solution

Build a local Python camera application for a fixed camera and a single Target. Before the Target enters the frame, the performer captures and confirms a frozen Clean Plate representing the Calibrated Scene. The performer then pinch-traces a Lasso around an opaque, rigid, non-living object. The application converts the Lasso into segmentation prompts, validates the resulting pixel mask, assigns the physical instance a Target identity, and initializes a temporal video segmenter.

After a 250 ms dissolve, the compositor replaces the tracked Target with corresponding Clean Plate pixels. The Target remains vanished as it moves, rotates, or changes apparent scale within the frame. Currently visible hand pixels are protected and restored over the replacement. An open-palm side-to-side Reveal Gesture, made away from the Target by either hand, restores the Target at its current tracked position over 250 ms.

The application uses bounded latest-frame processing to prevent growing latency. If Target identity or location becomes unreliable, if full occlusion lasts longer than 0.5 seconds, or if the Target exits the frame, the application ends Vanish, restores the raw camera view, displays “Tracking lost — lasso again,” and requires a new Lasso. It never substitutes a fixed mask, bounding box, polygon, or GrabCut erasure for successful temporal tracking.

## User Stories

1. As a performer, I want to capture a real Clean Plate before introducing a Target, so that Vanish reveals authentic pixels from the Calibrated Scene.
2. As a performer, I want clear calibration instructions, so that I know when the scene is ready for the illusion.
3. As a performer, I want Clean Plate capture to use a stable burst rather than one arbitrary frame, so that transient camera noise does not weaken the illusion.
4. As a performer, I want the application to reject an unstable Clean Plate capture, so that I do not begin with an unusable reference.
5. As a performer, I want an explicit confirmation when calibration succeeds, so that I know when I may introduce the Target.
6. As a performer, I want the Clean Plate to remain frozen during the illusion, so that the application never learns the foreground object into the replacement image.
7. As a performer, I want to Reset after the camera, lighting, or persistent scene changes, so that the Clean Plate continues to represent the Calibrated Scene.
8. As a performer, I want Reset to end any active illusion, so that stale Target state cannot leak into a newly calibrated session.
9. As a performer, I want to select a Target by pinch-tracing a Lasso around it, so that selection feels like part of the magic performance.
10. As a performer, I want either visible hand to be able to start a Lasso, so that the interaction does not depend on a preconfigured dominant hand.
11. As a performer, I want the hand that starts the pinch to become the Controlling Hand, so that a second hand cannot hijack the active Lasso.
12. As a performer, I want the Lasso trail displayed while I draw, so that I can see whether the intended Target is enclosed.
13. As a performer, I want the Lasso to close automatically when I release the pinch, so that selection does not require a separate gesture.
14. As a performer, I want very brief, short, tiny, or degenerate Lassos rejected, so that accidental pinches do not select a Target.
15. As a performer, I want loss of the Controlling Hand to cancel the Lasso, so that an incomplete path is never interpreted as intentional selection.
16. As a performer, I want to cancel an active Lasso with Escape, so that I can recover immediately from a poor trace.
17. As a performer, I want the actual Lasso geometry to guide segmentation, so that it is more precise than a surrounding rectangle.
18. As a performer, I want a poor initial Target mask rejected with a retry message, so that the application does not erase unrelated scene pixels.
19. As a performer, I want the Target to stay visible when acquisition is rejected, so that failure is safe and unsurprising.
20. As a performer, I want to keep the Target stationary and unobstructed during acquisition and dissolve, so that tracking begins from a reliable identity and mask.
21. As a performer, I want one specific physical instance to remain the Target, so that the tracker does not switch to a similar nearby object.
22. As a performer, I want the selected Target to disappear completely after acquisition, so that recognizable Target pixels do not reveal the method.
23. As a performer, I want Vanish to follow the Target as it translates within the frame, so that moving the physical object does not reveal its original location.
24. As a performer, I want Vanish to follow Target rotation, so that turning the object preserves the illusion.
25. As a performer, I want Vanish to follow apparent scale changes, so that moving the Target toward or away from the camera preserves the illusion.
26. As a performer, I want a slightly expanded, feathered removal boundary, so that complete disappearance is prioritized without a harsh cutout edge.
27. As a performer, I want the Target's shadows and reflections to remain outside the removal contract, so that the live effect has a clear and achievable promise.
28. As a performer, I want visible hand pixels preserved when a hand passes in front of or grips the Target, so that the illusion does not erase large parts of my hand.
29. As a performer, I want the application to avoid pretending it can reconstruct fingers hidden behind the Target, so that its limitations remain physically honest.
30. As a performer, I want ordinary gripping and Target movement not to trigger Reveal, so that the Target stays vanished until I intentionally reveal it.
31. As a performer, I want either hand to perform Reveal, so that I can choose the hand best suited to the performance.
32. As a performer, I want Reveal to require an open-palm side-to-side gesture away from the Target, so that it is intentional and visually distinct from object handling.
33. As a performer, I want Reveal to act globally on the sole Target, so that I do not have to aim the gesture at an invisible object.
34. As a performer, I want the Target restored at its current physical location, so that Reveal remains spatially convincing after movement.
35. As a performer, I want a short Reveal transition, so that the Target returns as a deliberate visual effect rather than an abrupt glitch.
36. As a performer, I want brief occlusion to receive a small recovery window, so that momentary hand coverage does not end the trick unnecessarily.
37. As a performer, I want uncertain replacement to stop during an occlusion, so that the system does not erase speculative scene regions.
38. As a performer, I want prolonged occlusion or frame exit to cause Tracking Loss, so that the tracker never guesses where the Target went.
39. As a performer, I want the raw camera view restored on Tracking Loss, so that failure does not leave a false or dangerous mask on screen.
40. As a performer, I want a concise “Tracking lost — lasso again” message, so that I know exactly how to recover.
41. As a performer, I want Tracking Loss to require a new Lasso, so that the application cannot silently reacquire the wrong object.
42. As an audience member, I want Presentation Mode to show only performance-essential feedback, so that technical overlays do not spoil the illusion.
43. As an audience member, I want the displayed experience to sustain at least 15 FPS, so that movement looks live rather than like a slideshow.
44. As an audience member, I want capture-to-display latency at or below 150 ms at p95, so that the displayed motion feels connected to the performer.
45. As an audience member, I want the displayed camera image at 1280 × 720, so that the effect remains clear enough to inspect.
46. As an operator, I want Debug Mode to expose landmarks, masks, states, rejection reasons, and timing, so that I can diagnose the live pipeline without changing audience-facing defaults.
47. As an operator, I want keyboard controls for Clean Plate capture, Reset, Lasso cancellation, Debug Mode, and quit, so that setup and recovery are dependable.
48. As an operator, I want camera and model preflight checks, so that missing devices or assets fail before a performance begins.
49. As an operator, I want model installation to be explicit, checksummed, and repeatable, so that startup never performs a surprise download.
50. As an operator, I want the application to discard stale frames when inference falls behind, so that latency remains bounded instead of growing over time.
51. As an operator, I want clean shutdown and model-resource cleanup, so that repeated sessions do not leave the camera or memory in a bad state.
52. As an operator, I want the effective configuration visible in Debug Mode, so that a test result can be tied to the thresholds and backend actually used.
53. As a developer, I want temporal trackers hidden behind one application-owned interface, so that EdgeTAM and SAM 2.1 Tiny can be benchmarked without coupling the rest of the application to either library.
54. As a developer, I want Target identity included in lifecycle events even though runtime capacity is one, so that a future multi-Target design does not require redefining every event.
55. As a developer, I want session, Lasso, and Target lifecycles modeled independently, so that unrelated state transitions remain understandable and testable.
56. As a developer, I want timestamped frames, observations, masks, and metrics, so that stale results cannot be applied to unrelated camera frames.
57. As a developer, I want all coordinate transforms explicit, so that model-resolution masks map correctly to mirrored 720p display coordinates.
58. As a developer, I want safety and gesture thresholds centralized in typed configuration, so that test runs are reproducible and tuning is reviewable.
59. As a developer, I want a machine-readable benchmark report, so that tracker selection is based on measured latency, memory, quality, and Tracking Loss behavior.
60. As an evaluator, I want every agreed basic Target-and-scene trial to pass, so that the prototype demonstrates its supported contract consistently.
61. As an evaluator, I want at least 10 of 12 stress trials to pass, so that the prototype demonstrates useful tolerance of motion, scale, rotation, and brief occlusion.
62. As an evaluator, I want crashes, deadlocks, recognizable residual Target pixels, severe unrelated erasure, and wrong-object reacquisition to block completion, so that the prototype cannot pass through cosmetic success alone.
63. As a privacy-conscious user, I want all inference to run locally, so that live camera data does not leave the computer.
64. As a privacy-conscious user, I want normal operation to retain no frames, masks, Clean Plates, or rendered video, so that using the illusion does not silently create recordings.
65. As a developer, I want fixture recording to require an explicit option and visible indicator, so that diagnostic footage is created only intentionally.
66. As a developer, I want recorded fixtures stored locally and excluded from version control by default, so that personal camera data is not published accidentally.
67. As a maintainer, I want the project to report the moving-Target experience as blocked if both supported trackers fail the gates, so that an inferior static substitute is never presented as the promised feature.

## Implementation Decisions

- The first version is a live, local Python terminal application tested only on an M2 Apple Silicon Mac with the pinned Python 3.12 patch version. It uses a native 1280 × 720 OpenCV display rather than a packaged macOS application.
- The camera is fixed for the duration of a session. The application mirrors captured frames once and treats mirrored 720p coordinates as the canonical space for interaction, validation, compositing, and display.
- The Calibrated Scene is represented by an explicitly captured, validated Clean Plate. Clean Plate capture uses a stable frame burst and produces a frozen reference; no live background learning, generated fill, or silent recalibration is allowed.
- Runtime capacity is exactly one Target. A supported Target is opaque, rigid, non-living, fully visible, stationary during acquisition, visually separable from the Calibrated Scene, and initially contained within the frame.
- Every persistent scene element that may appear behind the moving Target must be present in the Clean Plate. A newly introduced foreground object or body part cannot be plausibly reconstructed behind the Target.
- Hand observation uses asynchronous MediaPipe Hand Landmarker processing with up to two hands. Observations include handedness, landmarks, a stable session identity where possible, normalized pinch measurements, open-palm state, timestamps, and frame identifiers.
- Pinch recognition uses palm-relative distances, separate on/off thresholds, and temporal hysteresis. The first stable pinching hand owns the Lasso as the Controlling Hand until completion or cancellation.
- The Lasso records a resampled index-tip path, closes on pinch release, and must pass configurable duration, path-length, area, and geometric-validity checks. Escape or loss of the Controlling Hand cancels it.
- Initial segmentation uses the Lasso polygon as meaningful input. The application derives an allowed region, tight box, positive interior points, and negative points outside the traced boundary. It never treats the Lasso polygon, its bounding box, or a GrabCut result as the removal mask.
- Candidate masks are validated for Lasso containment, plausible relative area, frame-boundary contact, connected-component sanity, hand overlap, and stability across initial stationary frames. Rejection leaves the object visible and requests another Lasso.
- Temporal Target propagation is isolated behind one application-owned `TemporalSegmenter` interface. The interface supports candidate proposal, initialization from a validated mask and Target identity, per-frame tracking, and reset. Backend-specific tensors, predictors, and quality signals remain inside adapters.
- EdgeTAM on PyTorch MPS is benchmarked first, including lower internal inference resolutions. EdgeTAM Core ML is considered only if it can provide the required temporal state without creating a separate integration project. SAM 2.1 Tiny on MPS is the fallback candidate.
- Tracker selection is an evidence gate, not a predetermined dependency choice. The selected backend must satisfy live latency, displayed FPS, mask safety, identity preservation, memory, and trial requirements on the actual M2 webcam pipeline.
- The system uses immutable or explicitly owned timestamped values for camera frames, hand observations, Lasso candidates, mask results, Target sessions, lifecycle events, and metrics. Large image arrays have explicit ownership to avoid accidental copying and memory growth.
- Capture, inference, and display communicate through bounded latest-value slots with capacity one. Workers consume the newest unprocessed input, discard superseded work, count drops, and reject results that do not correspond to the correct frame.
- Session, Lasso, and Target behavior are three independent state machines connected through named value events. Modules publish events to an application coordinator and never directly mutate another lifecycle.
- The session lifecycle owns calibration and Reset. Lasso is blocked until a Clean Plate has been accepted. Reset ends any active Target and returns the experience to calibration.
- The Lasso lifecycle owns Controlling Hand assignment, drawing, validation, acquisition, cancellation, and retry. Only one Lasso can be active.
- The Target lifecycle owns dissolve, Vanish, Reveal, Tracking Loss, and cleanup. Although capacity is one, Target-related events carry identity to preserve a future extension seam.
- Temporal mask validation checks empty masks, area jumps, implausible motion, fragmentation, backend quality, hand-protection disagreement, occlusion duration, and frame exit. Backend quality values are interpreted within their adapter rather than treated as universally calibrated scores.
- Complete occlusion receives at most 0.5 seconds of grace. Speculative replacement stops during uncertainty. Failure to recover within the grace period, unreliable identity, or frame exit produces Tracking Loss and prohibits automatic reacquisition.
- Vanish uses a slightly dilated and feathered validated Target mask to prioritize complete disappearance. It replaces the Target with pixels from the frozen Clean Plate and does not modify the Clean Plate.
- Visible-hand preservation primarily relies on the temporal segmenter's visible Target boundary. A conservative safety layer uses narrow finger-bone capsules and a compact palm region; it does not use a large hand convex hull that could restore Target pixels between fingers.
- Vanish and Reveal transitions each last 250 ms and must not block capture or input. Vanish uses a stable per-Target dissolve field, while Reveal restores the raw Target at its current tracked location.
- Reveal is recognized only while the Target is vanished and after a cooldown. It requires an open palm, side-to-side motion with sufficient amplitude and reversals, separation from the current Target mask, and may be performed by either hand.
- Tracking Loss immediately ends speculative erasure, restores the raw view with only a safe brief fade when applicable, clears temporal Target state, preserves the current Clean Plate, and instructs the performer to Lasso again.
- Presentation Mode is the default and contains only calibration, Lasso, acquisition, transition, retry, and Tracking Loss feedback needed for the performance. Debug Mode exposes hand, mask, state, backend, configuration, timing, drop, and rejection diagnostics.
- Keyboard controls are `c` for Clean Plate capture, `r` for Reset, Escape for active Lasso cancellation, `d` for Debug Mode, and `q` for clean quit. Only Lasso and Reveal are gesture-driven.
- Typed configuration centralizes camera settings, model selection, gesture thresholds, Lasso validation, mask validation, compositing, occlusion grace, transition duration, calibration, and metrics. Command-line overrides are limited to operational choices such as camera, backend, model asset location, diagnostics, and explicit fixture recording.
- Model and hand-landmarker assets are installed before application startup through an explicit setup workflow using pinned versions, URLs or immutable revisions, and checksums. Startup validates assets and prints a corrective setup command; it never downloads silently.
- Normal operation performs all inference locally and persists no frames, masks, Clean Plates, or output. Numerical metrics may be written only when enabled. Development fixture recording is explicit, visibly indicated, local, and excluded from version control by default.
- Work proceeds through evidence gates: prove temporal tracking first; then build capture and calibration; two-hand Lasso interaction; validated acquisition; Vanish and Reveal; Tracking Loss and latency hardening; and finally fixture, acceptance, and presentation readiness.
- If neither EdgeTAM nor SAM 2.1 Tiny can provide a credible path through all gates, implementation stops and reports measured blockers. Changing the Target contract, hardware, or interaction requires an explicit new decision.

## Testing Decisions

- A good test asserts behavior visible outside a module: rendered output, lifecycle events, user messages, metrics, persistence, and resource cleanup. Tests must not depend on private state-machine fields, tracker-library tensor shapes, thread scheduling accidents, or internal call order.
- The primary automated seam is the complete application coordinator running without a physical camera. It receives recorded frame sequences plus scripted key input, hand observations, tracker outputs, and monotonic time; it produces composed frames, public lifecycle events, Presentation/Debug feedback, metrics, and persistence effects. This is the one preferred seam for end-to-end behavioral coverage.
- The coordinator seam covers successful calibration, valid and invalid Lasso flows, Controlling Hand ownership, acquisition rejection, Target acquisition, dissolve, moving Vanish, visible-hand preservation, intentional Reveal, Reset, brief occlusion recovery, prolonged occlusion loss, frame exit, stale-result rejection, bounded frame dropping, missing assets, clean shutdown, and the absence of normal-operation recordings.
- Recorded-fixture tests replay consented local clips through the real selected temporal segmenter to cover translation, rotation, scale change, two similar objects, hand occlusion, hand-in-front behavior, identity preservation, and mask drift. Fixture recording is never enabled implicitly by a test run.
- The second accepted seam is live M2 hardware acceptance. It uses the real webcam, selected model backend, asynchronous hand tracker, compositor, display, and performer gestures. This seam is required because fixture replay cannot prove webcam latency, real hand interaction, MPS/Core ML performance, camera behavior, or presentation quality.
- Live performance passes only when 1280 × 720 display sustains at least 15 FPS and p95 capture-to-display latency is at or below 150 ms during a 30-second Vanish run. Latency must not grow over time, and a five-minute soak must show no unbounded memory growth.
- Basic acceptance uses six representative Targets—mug, hardcover book, cereal box, opaque bottle, ball, and remote control—against two contrasting Calibrated Scenes. All 12 combinations must complete calibration, Lasso, acquisition, slow movement, Vanish, and Reveal.
- Stress acceptance repeats the 12 Target-and-scene combinations while distributing faster translation, rotation, apparent scale change, occlusion no longer than 0.5 seconds, and movement near the frame boundary. At least 10 of 12 trials must complete without Tracking Loss.
- Every acceptance run records pass/fail reason, capture-to-display p50/p95, displayed FPS, tracker inference p50/p95, dropped-frame counts, peak memory, acquisition retries, Tracking Loss count, and severe unrelated-region erasure. Video is retained only under explicit development recording.
- Focused tests support the two high seams where failures need precise localization. They cover coordinate transforms, capacity-one latest-value behavior, public state transitions, Lasso geometry validation, prompt construction, mask validation, bounded dilation and feathering, occlusion timing, Reveal gating, and privacy defaults.
- Tracker-adapter contract tests run the same initialization, tracking, reset, timestamp, full-frame mask, quality-signal, and cleanup expectations against every candidate backend. They test the application-owned contract rather than backend implementation internals.
- Severe erasure of a hand or unrelated Calibrated Scene region, recognizable Target residue after stabilization, wrong-object reacquisition, silent continuation after unreliable identity, silent asset download, application crash or deadlock, frame persistence in normal operation, or any static-erasure fallback is an unconditional release blocker.
- This is a greenfield repository with no existing automated-test prior art. The confirmed coordinator replay seam establishes the project's highest-level testing convention; future features should extend it before adding lower-level seams.

## Out of Scope

- More than one simultaneous Target.
- Concurrent temporal trackers, Target overlap arbitration, or spatially aimed Reveal.
- Automatic Target reacquisition after prolonged Tracking Loss or frame exit.
- A claim that literally any physical object is supported.
- Transparent, mirrored, refractive, smoky, flaming, hairy, living, or deformable Targets.
- Camera movement, handheld capture, camera registration, parallax reconstruction, or changing viewpoints.
- Generated background, live background learning, scene reconstruction, or inpainting of surfaces absent from the Clean Plate.
- Reconstructing fingers, people, or objects physically hidden behind the Target.
- Removing or synthesizing the Target's shadows, reflections, or refractions.
- Supporting a Target crossing newly introduced foreground elements that were not in the Clean Plate.
- Manual brush correction or accepting a bounding box, Lasso polygon, fixed mask, or GrabCut output as a removal substitute.
- Offline high-quality video inpainting presented as the live experience.
- A packaged macOS application, installer, menu-bar application, or signed distribution.
- Performance or compatibility claims for Intel Macs, other Apple Silicon generations, Windows, Linux, or untested Python versions.
- Cloud inference, telemetry upload, remote footage storage, or automatic model downloads.
- Production-scale accessibility, localization, onboarding, or consumer support work beyond the prototype's clear visual instructions and keyboard controls.

## Further Notes

- The canonical product language is Target, Lasso, Controlling Hand, Clean Plate, Calibrated Scene, Vanish, Reveal, Reveal Gesture, Tracking Loss, Reset, Presentation Mode, and Debug Mode. Implementations and user-facing text should avoid competing terms that weaken those meanings.
- The fixed-camera Clean Plate, temporal mask propagation, independent lifecycle state machines, stale-frame dropping, and refusal to substitute static erasure are established architectural decisions and are constraints on implementation.
- There is no calendar deadline. Progress is gate-driven, and the largest uncertainty—whether a supported temporal tracker can satisfy M2 quality and performance—must be tested before the full interaction is built.
- Published model benchmarks may prioritize experiments but do not prove this product's performance. Only measurements from the complete tested M2 pipeline count toward acceptance.
- The Clean Plate contains only what the camera has actually seen. Staging remains part of the product contract: persistent scene elements must already exist in the Calibrated Scene, and visible hands should remain in front of or at the edge of the Target when their preservation matters.
- Passing the one-Target gates is a prerequisite for discussing multiple Targets, spatial Reveal, camera registration, richer person segmentation, difficult materials, shadow removal, packaging, additional platforms, or offline rendering. Each is a separate design branch.
