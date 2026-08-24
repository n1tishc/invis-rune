# Magician's Eraser — implementation plan

## Status and sources of truth

This repository is still in planning. No application code, environment, pinned dependency file, model weights, or automated tests exist yet.

This plan implements the shared design recorded in:

- [CONTEXT.md](./CONTEXT.md) for canonical product language.
- [ADR 0001](./docs/adr/0001-use-a-fixed-camera-clean-plate.md) for fixed-camera scene replacement.
- [ADR 0002](./docs/adr/0002-use-temporal-mask-propagation.md) for moving-Target tracking.
- [ADR 0003](./docs/adr/0003-separate-session-lasso-and-target-lifecycles.md) for state ownership.
- [ADR 0004](./docs/adr/0004-drop-stale-frames-to-bound-latency.md) for bounded latency.
- [ADR 0005](./docs/adr/0005-fail-instead-of-substituting-static-erasure.md) for honest failure.

If this plan and those documents disagree, update the plan to match the glossary and ADRs rather than silently inventing a third design.

## Outcome

Build a live, local camera illusion for the tested M2 Mac. A performer:

1. Captures a Clean Plate of a fixed Calibrated Scene.
2. Places one supported physical object in view.
3. Pinch-traces a Lasso around it.
4. Waits while the Target locks and dissolves.
5. Moves the physical Target within the frame while it remains absent from the displayed scene.
6. Makes a global Reveal Gesture.
7. Sees the Target reappear at its current physical position.

The experience must fail visibly and safely when Target identity is lost. It must never substitute static erasure and claim that moving-object tracking succeeded.

## Product contract

### Supported Target

The first version supports one specific physical Target at a time. A supported Target is:

- opaque;
- rigid;
- non-living;
- fully visible and stationary during Lasso acquisition;
- visually separable from the Calibrated Scene; and
- contained within the frame when tracking begins.

The claim is deliberately not “literally any object.” Transparent glass, mirrors, smoke, flames, hair, deformable objects, people, and objects without a separable silhouette are unsupported.

### Scene contract

- The camera remains fixed for the session.
- Every persistent scene element that might appear behind the moving Target is present in the Clean Plate.
- Lighting and the Calibrated Scene remain stable.
- The Target is introduced only after the Clean Plate is captured.
- During Vanish, the Target may move across the Calibrated Scene.
- The Target must not cross newly introduced objects or body parts that are expected to appear behind it; those hidden pixels were never captured.
- A camera bump, moved scene prop, or material lighting change requires Reset and a new Clean Plate.

### Visual contract

- Vanish removes the Target itself from the displayed frame.
- The Target remains vanished while translating, rotating, or changing apparent scale within the frame.
- Shadows, reflections, and refractions are not removed.
- Currently visible hand pixels should remain visible when a hand passes in front of or grips the Target.
- Fingers or body parts physically hidden behind the Target are not reconstructed.
- A slightly expanded, feathered removal mask is preferred over leaving recognizable Target pixels.

### Explicit non-goals

- Multiple simultaneous Targets.
- Spatially aimed Reveal.
- Reacquiring a Target after frame exit or prolonged Tracking Loss.
- Camera motion, scene reconstruction, or generated scene fill.
- Removing shadows, reflections, or transparent materials.
- Manual brush-based mask correction.
- Offline video inpainting as a substitute for the live experience.
- A packaged macOS application or installer.
- Support claims for Intel Macs, Windows, Linux, or untested Python versions.

## Acceptance gates

The prototype is complete only when all gates pass on the tested M2 Mac.

### Live performance

- Display resolution: 1280 × 720.
- Sustained displayed frame rate: at least 15 FPS during Vanish.
- Capture-to-display latency: p95 at or below 150 ms during a 30-second run.
- No unbounded frame queue and no steadily increasing delay.
- A 250 ms Vanish transition and 250 ms Reveal transition complete without blocking capture or input handling.

Inference may run at a lower model-native resolution. Masks are scaled back to the 720p display coordinates before validation and compositing.

### Basic trial matrix

Run all six Target types against two contrasting Calibrated Scenes, for 12 trials total:

- mug;
- hardcover book;
- cereal box;
- opaque bottle;
- ball; and
- remote control.

Every basic trial must complete calibration, Lasso, acquisition, slow movement, Vanish, and Reveal successfully.

### Stress trial matrix

Run another 12 trials across the same Target/scene pairs. Distribute these conditions across the matrix:

- faster translation;
- rotation;
- apparent scale change toward and away from the camera;
- brief hand occlusion no longer than 0.5 seconds; and
- movement near, but not outside, the frame boundary.

At least 10 of 12 stress trials must complete without Tracking Loss.

### Release blockers

Any of the following blocks release:

- application crash or deadlock;
- severe erasure of an unrelated hand or Calibrated Scene region;
- Target pixels remaining recognizable after the mask stabilizes;
- automatic reacquisition of the wrong object;
- silently continuing after unreliable Target identity;
- silent model-weight downloads;
- persisted webcam frames during normal operation; or
- fallback to GrabCut, a fixed mask, or bounding-box erasure.

If neither temporal tracker meets these gates, stop and report the measured blocker. Revisit the contract or hardware explicitly.

## Tested platform and technology

| Concern | Planned choice | Notes |
|---|---|---|
| Platform | M2 Mac, Apple Silicon | Other platforms are unsupported until tested |
| Runtime | Python 3.12 | Pin the exact tested patch version |
| Capture/display | OpenCV | Direct webcam input and a native 720p window |
| Frame/mask operations | NumPy + OpenCV | Coordinate transforms, validation, morphology, compositing |
| Hand landmarks | MediaPipe Hand Landmarker | LIVE_STREAM mode, up to two hands |
| Primary Target tracker | EdgeTAM | Benchmark first; do not assume published non-M2 performance |
| Fallback tracker candidate | SAM 2.1 Tiny | Benchmark only if EdgeTAM misses a gate |
| Compute backend | PyTorch MPS initially | Evaluate EdgeTAM Core ML only if it provides a viable end-to-end temporal path |
| Tests | pytest | Unit, recorded-fixture integration, and live acceptance scripts |
| Configuration | One typed Python module | Small CLI override surface |

Official implementation references:

- [EdgeTAM](https://github.com/facebookresearch/EdgeTAM) provides promptable video tracking, pretrained weights, and Core ML export tooling.
- [SAM 2](https://github.com/facebookresearch/sam2) provides mask-seeded video propagation and the SAM 2.1 Tiny fallback candidate.
- [MediaPipe Hand Landmarker for Python](https://developers.google.com/edge/mediapipe/solutions/vision/hand_landmarker/python) provides asynchronous live-stream inference, timestamps, handedness, and 21 landmarks per detected hand.
- [PyTorch MPS notes](https://docs.pytorch.org/docs/stable/notes/mps.html) describe the Apple GPU backend used for the initial benchmark.

Published benchmark numbers are useful for ordering experiments, not for claiming this application meets its gates. Only measurements from the actual M2 webcam pipeline count.

## Model-selection gate

Model selection happens before the full application is built.

### Candidate order

1. EdgeTAM with PyTorch MPS and a live-frame adapter.
2. EdgeTAM at lower internal inference resolutions.
3. EdgeTAM Core ML only if the exported components can support the required temporal state without building a second project.
4. SAM 2.1 Tiny with PyTorch MPS.

Do not benchmark larger SAM 2 checkpoints until the Tiny candidate demonstrates that the live adapter is functionally correct; larger checkpoints are unlikely to solve an M2 latency failure.

### Temporal segmenter boundary

Every backend implements the same application-owned interface:

~~~python
class TemporalSegmenter(Protocol):
    def propose(
        self,
        frame: FramePacket,
        prompt: TargetPrompt,
    ) -> list[MaskCandidate]: ...

    def initialize(
        self,
        frame: FramePacket,
        target_id: TargetId,
        initial_mask: np.ndarray,
    ) -> MaskResult: ...

    def track(self, frame: FramePacket) -> MaskResult: ...

    def reset(self) -> None: ...
~~~

The adapter owns:

- model loading and device selection;
- resizing, normalization, and tensor conversion;
- inference state and temporal memory;
- conversion back to a full-frame mask;
- backend-specific quality signals; and
- resource cleanup.

The rest of the application must not import tracker-specific tensors, configuration types, or predictor classes.

### Benchmark artifact

The benchmark command must emit a machine-readable report containing:

- backend and model checksum;
- Python and dependency versions;
- compute backend;
- inference resolution;
- warm-start and steady-state latency;
- end-to-end capture-to-display latency;
- displayed FPS;
- peak process memory;
- mask validation failures;
- Tracking Loss count; and
- fixture identifier.

Select the first candidate that passes every acceptance gate. A faster model that produces unsafe masks does not pass.

## System architecture

~~~text
Camera producer
    │ timestamped 720p FramePacket
    ▼
Latest-frame slot (capacity 1)
    ├──────────────► Hand Landmarker (async, up to 2 hands)
    │                    │ HandObservation
    │                    ▼
    │              Gesture recognition
    │                    │ Lasso / Reveal events
    │                    ▼
    └──────────────► Application coordinator
                         │
                         ├── SessionStateMachine
                         ├── LassoStateMachine
                         ├── TargetStateMachine
                         │
                         ├── CleanPlateStore
                         ├── InitialMaskBuilder
                         └── TemporalSegmenter worker
                                  │ timestamped MaskResult
                                  ▼
                         Mask validation + hand protection
                                  │
                                  ▼
                         Compositor + presentation/debug UI
                                  │
                                  ▼
                         Latest-output slot (capacity 1)
                                  │
                                  ▼
                         OpenCV display on main thread
~~~

All cross-thread data is immutable or copied at ownership boundaries. Every frame, hand observation, mask, event, and metric carries a monotonic timestamp and frame identifier.

### Latency policy

- Capture, tracking, and display never share an unbounded queue.
- A worker consumes the newest available unprocessed frame.
- Superseded unprocessed frames are discarded and counted.
- A MaskResult is never applied to an older or unrelated frame.
- The UI displays the newest fully composed output.
- Tracking Loss is safer than allowing latency to grow without bound.

MediaPipe LIVE_STREAM mode already follows a compatible policy: it returns immediately and ignores a new frame when its worker is busy. The application still owns timestamp correlation and stale-result rejection.

## State ownership

Three independent state machines communicate through named events.

### Session lifecycle

~~~text
CALIBRATING ──[CleanPlateCaptured]──► READY
READY ──[ResetRequested]────────────► CALIBRATING
CALIBRATING ──[ResetRequested]──────► CALIBRATING
~~~

Responsibilities:

- own the accepted Clean Plate;
- block Lasso until calibration succeeds;
- end any active Target when Reset occurs; and
- expose calibration progress and errors.

### Lasso lifecycle

~~~text
IDLE ──[StablePinchStarted]─────────► DRAWING
DRAWING ──[PinchReleased + valid]───► ACQUIRING
DRAWING ──[hand lost / Esc / invalid]► IDLE
ACQUIRING ──[TargetAcquired]────────► IDLE
ACQUIRING ──[AcquisitionRejected]───► IDLE
~~~

Responsibilities:

- assign the Controlling Hand;
- collect normalized index-tip points;
- auto-close the path on release;
- reject paths that are too short, brief, or small;
- build the initial segmentation prompt; and
- prevent a second hand from mutating the active Lasso.

### Target lifecycle

~~~text
NONE ──[TargetAcquired]─────────────► DISSOLVING
DISSOLVING ──[250 ms complete]──────► VANISHED
VANISHED ──[RevealRequested]────────► REVEALING
REVEALING ──[250 ms complete]───────► NONE
DISSOLVING ──[TrackingLost]─────────► LOST
VANISHED ──[TrackingLost]───────────► LOST
REVEALING ──[TrackingLost]──────────► LOST
LOST ──[raw view restored]──────────► NONE
any active state ──[ResetRequested]─► NONE
~~~

The runtime capacity is one Target. The Target receives an identity and every lifecycle event includes that identity, but v1 does not implement multiple trackers, overlap arbitration, or spatial Reveal.

### Core events

- CleanPlateCaptureRequested
- CleanPlateCaptured
- ResetRequested
- LassoStarted
- LassoCompleted
- LassoCancelled
- AcquisitionRejected
- TargetAcquired
- VanishCompleted
- RevealRequested
- RevealCompleted
- TrackingLost

Events are values. Modules publish them to the coordinator; modules do not mutate another state machine directly.

## Core data

~~~python
@dataclass(frozen=True)
class FramePacket:
    frame_id: int
    captured_at_ns: int
    bgr: np.ndarray

@dataclass(frozen=True)
class HandObservation:
    frame_id: int
    observed_at_ns: int
    hand_id: str
    handedness: str
    landmarks_xy: np.ndarray
    pinch_ratio: float
    is_pinching: bool
    is_open_palm: bool

@dataclass(frozen=True)
class LassoCandidate:
    points_xy: np.ndarray
    polygon_mask: np.ndarray
    started_at_ns: int
    completed_at_ns: int

@dataclass(frozen=True)
class MaskResult:
    target_id: str
    frame_id: int
    captured_at_ns: int
    mask: np.ndarray
    backend_score: float | None
    inference_ms: float

@dataclass
class TargetSession:
    target_id: str
    state: TargetState
    last_confident_mask: np.ndarray
    last_confident_at_ns: int
    transition_started_at_ns: int
~~~

Large arrays are not copied casually. The implementation must make ownership explicit and measure memory before optimizing.

## Processing behavior

### 1. Capture and coordinate system

- Open the selected webcam through OpenCV.
- Request 1280 × 720 capture and verify the actual dimensions.
- Mirror each frame once, immediately after capture.
- Treat mirrored 720p coordinates as the canonical UI and compositing space.
- Perform all model resizing through explicit transforms that can map points and masks back to canonical coordinates.
- Timestamp frames with a monotonic clock at capture.
- Fail clearly if the webcam cannot open or does not return frames.

### 2. Clean Plate calibration

The operator arranges every persistent scene element, removes potential Targets, and presses c.

Calibration then:

1. Captures a short burst of frames.
2. Rejects the burst if camera motion, scene motion, blur, or exposure instability exceeds configured limits.
3. Produces a robust per-pixel median Clean Plate from accepted frames.
4. Shows the accepted plate and a brief “Calibrated” confirmation.
5. Freezes the plate for the session.

The system cannot prove that a generic Target is absent; that remains an operator responsibility. It can only validate image stability and capture quality.

The Clean Plate is never updated silently. Pressing r ends the active illusion, clears temporal model state, and returns to calibration.

### 3. Hand observations

Use MediaPipe Hand Landmarker in LIVE_STREAM mode with num_hands set to 2.

- Use normalized landmarks rather than absolute-pixel gesture thresholds.
- Derive pinch distance relative to palm scale.
- Apply separate pinch-on and pinch-off thresholds plus short temporal hysteresis.
- Preserve handedness and a stable per-session hand identifier where possible.
- Reject stale callbacks whose timestamps precede the latest applied observation for that hand.

The first hand to begin a stable pinch while Lasso is IDLE becomes the Controlling Hand.

### 4. Lasso

While the Controlling Hand remains pinched:

- append index-tip coordinates after distance-based resampling;
- render the anti-aliased path in Presentation Mode;
- retain enough points for a smooth path without storing duplicates; and
- ignore selection input from the second hand.

On pinch release:

- join the final point to the first;
- rasterize the polygon at canonical resolution;
- reject self-degenerate paths and paths below configurable duration, path-length, and area limits;
- enter ACQUIRING only for a valid polygon.

If the Controlling Hand disappears or Esc is pressed during DRAWING, discard the candidate and return to IDLE. Hand loss never completes a Lasso.

### 5. Initial Target mask

The Lasso is meaningful segmentation input, not decorative input reduced to a rectangle.

Build prompts from its geometry:

- use the polygon as the allowed Target region;
- derive a tight box from the polygon;
- choose positive prompt points from deep inside the polygon;
- choose negative points immediately outside the traced boundary; and
- request candidate masks from the selected segmenter’s image/prompt path.

Choose and validate a candidate using:

- containment within the Lasso with only a small configured tolerance;
- plausible area relative to the Lasso;
- limited contact with the frame boundary;
- connected-component sanity without rejecting legitimate holes;
- no catastrophic overlap with protected visible-hand regions; and
- stability across the first few stationary frames.

If no candidate passes, publish AcquisitionRejected, leave the object visible, show “Try the lasso again,” and return to IDLE. Do not fall back to the Lasso rectangle or polygon as the removal mask.

### 6. Temporal tracking

Seed the TemporalSegmenter with the accepted pixel mask and Target identity. The Target remains stationary until initialization completes and the 250 ms dissolve ends.

For every processed frame:

1. Propagate the Target mask.
2. Transform it to canonical coordinates.
3. Validate it against recent confident masks.
4. Update temporal confidence and occlusion duration.
5. Publish a timestamped MaskResult or TrackingLost.

Validation considers:

- empty or near-empty masks;
- implausible area jumps;
- implausible centroid or boundary motion for the elapsed time;
- sudden fragmentation;
- model-provided quality signals, treated as backend-specific rather than universally calibrated;
- full frame exit; and
- disagreement with visible-hand protection.

A completely occluded Target receives up to 0.5 seconds of grace. During uncertain frames, do not erase speculative regions. If confidence does not recover within the grace period, or the Target fully exits the frame, publish TrackingLost and do not reacquire it automatically.

### 7. Visible-hand protection

The Target tracker’s visible-object mask is the primary occlusion boundary. Do not assume a hand convex hull is pixel-accurate.

As a conservative safety layer:

- build narrow capsules along detected finger bones;
- build a compact palm polygon;
- feather this protection mask;
- restore protected raw-frame pixels after Target replacement; and
- avoid filling the entire hand convex hull, which would restore Target pixels between fingers.

This preserves currently visible hand pixels only. The system does not synthesize fingers physically hidden behind the Target.

### 8. Vanish compositing

For a confident Target mask:

1. Apply small configurable dilation to prioritize complete removal.
2. Feather the expanded edge.
3. During DISSOLVING, reveal Clean Plate pixels through a stable per-Target dissolve field over 250 ms.
4. During VANISHED, replace the full protected mask with Clean Plate pixels.
5. Restore visible-hand protection from the raw frame.
6. Draw only Presentation Mode feedback after compositing.

The dissolve field is stored only for the Target’s current mask extent or generated deterministically by coordinates. Do not allocate a full 720p noise image per historical Target.

The compositor never learns from live foreground frames and never mutates the Clean Plate.

### 9. Reveal Gesture and transition

Recognize Reveal only while Target state is VANISHED:

- an open palm;
- side-to-side motion with configured amplitude and direction reversals;
- performed away from the current Target mask;
- from either tracked hand; and
- after a short cooldown following Vanish.

Ordinary Target movement while gripping it must not qualify as Reveal.

On RevealRequested, transition from Clean Plate replacement to the raw Target at its currently tracked location over 250 ms. When complete, clear the Target session and reset the temporal segmenter.

### 10. Tracking Loss

On TrackingLost:

- stop speculative replacement immediately;
- restore the raw camera view, using a brief safe fade only if the last confident mask is still applicable;
- show “Tracking lost — lasso again”;
- clear Target temporal state; and
- return Lasso to IDLE while keeping the current Clean Plate.

If the Calibrated Scene itself changed, the operator presses r and captures a new Clean Plate.

## Controls and user interface

### Keyboard controls

| Key | Action |
|---|---|
| c | Capture a Clean Plate while calibrating |
| r | Reset the illusion and return to calibration |
| Esc | Cancel an active Lasso |
| d | Toggle Debug Mode |
| q | Quit cleanly |

Only Lasso and Reveal are gesture-driven.

### Presentation Mode

Default audience-facing output:

- calibration instructions and progress;
- “Calibrated” confirmation;
- Lasso trail;
- brief acquisition feedback;
- Vanish and Reveal effects;
- concise retry or Tracking Loss feedback; and
- no hand skeleton, raw mask, FPS counter, or confidence graph.

### Debug Mode

Operator-facing overlays:

- hand landmarks and handedness;
- Controlling Hand identifier;
- pinch ratio and gesture state;
- Lasso polygon and prompt points;
- raw, validated, expanded, and hand-protected masks;
- each state-machine state;
- tracker backend and inference resolution;
- capture, inference, composition, and end-to-end timing;
- displayed FPS and dropped-frame counts; and
- reasons for mask rejection or Tracking Loss.

## Configuration

Put typed defaults in one module. Do not scatter thresholds across feature modules.

Configuration groups:

- camera identifier and requested resolution;
- tracker backend, model path, device, and inference resolution;
- hand detection and tracking confidence;
- normalized pinch-on and pinch-off ratios;
- pinch hysteresis;
- Lasso duration, length, area, and resampling distance;
- initial-mask containment and stability thresholds;
- mask dilation and feather radius;
- occlusion grace period;
- Vanish and Reveal durations;
- Reveal Gesture timing and amplitude;
- latest-frame buffer capacity, fixed at one unless an ADR changes it;
- calibration burst size and stability limits; and
- debug/metrics settings.

Allow CLI overrides only for operational choices such as camera ID, tracker backend, model path, debug mode, and fixture recording. Gesture and safety tuning should change through reviewed configuration defaults so test runs remain reproducible.

Debug Mode displays the effective configuration.

## Model and asset setup

Model installation is explicit and occurs before application startup.

Planned workflow:

~~~bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/setup_models.py --backend edgetam
python scripts/benchmark_trackers.py --backend edgetam
python main.py
~~~

Phase 0 begins with exact candidate versions in requirements.txt, including immutable repository commits where a package has no suitable release. Benchmarking may change those pins; the winning backend's complete tested set becomes the final lock. Every runnable revision uses explicit versions rather than floating minimums.

The setup script must:

- download only the requested model and hand-landmarker assets;
- use pinned URLs or release identifiers;
- verify checksums;
- report download size and final disk usage;
- write under a documented local model directory excluded from Git; and
- be safely repeatable.

Application startup validates required assets and exits with a clear setup command if anything is missing. It never downloads weights.

## Privacy and diagnostics

Normal operation:

- does not save raw frames, masks, Clean Plates, or rendered output;
- may write numerical timing and failure metrics to a local JSON report when explicitly enabled; and
- performs all inference locally.

Development-only fixture recording:

- requires an explicit command-line option;
- clearly displays that recording is active;
- writes locally under a Git-ignored fixture directory;
- records the Clean Plate and raw input needed for repeatable tests; and
- never uploads footage.

Curated, consented fixture clips may later be copied into a test-data location deliberately. Personal ad hoc recordings remain ignored.

## Proposed repository structure

~~~text
invis-rune/
├── CONTEXT.md
├── plan.md
├── README.md
├── requirements.txt
├── main.py
├── docs/
│   └── adr/
├── src/
│   └── magicians_eraser/
│       ├── app.py
│       ├── config.py
│       ├── events.py
│       ├── models.py
│       ├── capture.py
│       ├── clean_plate.py
│       ├── hands.py
│       ├── gestures.py
│       ├── lasso.py
│       ├── initial_mask.py
│       ├── mask_validation.py
│       ├── compositor.py
│       ├── ui.py
│       ├── metrics.py
│       ├── latest_slot.py
│       ├── state/
│       │   ├── session.py
│       │   ├── lasso.py
│       │   └── target.py
│       └── trackers/
│           ├── base.py
│           ├── edgetam.py
│           └── sam2.py
├── scripts/
│   ├── setup_models.py
│   ├── benchmark_trackers.py
│   └── run_acceptance.py
└── tests/
    ├── unit/
    ├── integration/
    └── fixtures/
~~~

main.py is a thin entry point. app.py wires dependencies and owns shutdown. Feature modules do not import the entry point or mutate global state.

## Implementation sequence

There is no calendar deadline. Work proceeds through gates; later phases do not conceal failure in earlier ones.

### Phase 0 — prove temporal tracking on the M2

Build only enough infrastructure to answer the largest risk:

- explicit EdgeTAM setup with pinned weights;
- a minimal webcam or fixture-frame adapter;
- initialization from a supplied binary mask;
- temporal mask propagation for one identity;
- a simple mask overlay;
- benchmark instrumentation; and
- safe shutdown and memory cleanup.

Test translation, rotation, scale change, and a 0.5-second occlusion with two representative opaque objects.

Exit criteria:

- mask follows the moving physical instance;
- no static-location erasure;
- no unbounded memory growth over a five-minute run;
- credible path to the 15 FPS and 150 ms gates.

If EdgeTAM fails, repeat with lower internal resolution and then SAM 2.1 Tiny. If no candidate has a credible path, stop according to ADR 0005.

### Phase 1 — application shell and calibration

Implement:

- pinned environment after backend selection;
- camera capture and canonical mirrored coordinates;
- latest-frame and latest-output slots;
- OpenCV display on the main thread;
- configuration and CLI parsing;
- session lifecycle;
- explicit Clean Plate burst capture and validation;
- c, r, d, and q controls; and
- numerical performance metrics.

Exit criteria:

- stable 720p raw display;
- explicit calibration and Reset;
- no silent Clean Plate updates;
- clean shutdown after repeated reset cycles.

### Phase 2 — two-hand observation and Lasso

Implement:

- MediaPipe Hand Landmarker in LIVE_STREAM mode;
- up to two timestamped HandObservations;
- normalized pinch detection with hysteresis;
- Controlling Hand ownership;
- Lasso drawing, resampling, auto-close, validation, and Esc cancellation;
- open-palm classification; and
- Presentation/Debug visualization for gesture state.

Exit criteria:

- either hand can initiate a Lasso;
- the second hand cannot hijack selection;
- hand loss cancels rather than completes selection;
- gesture behavior remains consistent across distance from the camera.

### Phase 3 — acquisition and tracker integration

Implement:

- Lasso-derived positive, negative, and box prompts;
- initial candidate-mask selection;
- initial-mask validation;
- Target identity and events;
- selected TemporalSegmenter adapter;
- Target acquisition and stationary lock feedback; and
- AcquisitionRejected retry flow.

Exit criteria:

- actual Lasso geometry affects the mask;
- bad masks request a retry;
- no rectangle or polygon fallback;
- Target tracking begins only from a validated pixel mask.

### Phase 4 — Vanish, hand protection, and Reveal

Implement:

- expanded and feathered removal masks;
- Clean Plate compositing;
- conservative visible-hand protection;
- deterministic 250 ms dissolve;
- global open-palm Reveal Gesture;
- 250 ms Reveal at the current position; and
- tracker cleanup after Reveal.

Exit criteria:

- the Target remains absent during supported motion;
- visible hands do not develop large missing regions;
- ordinary gripping motion does not trigger Reveal;
- the raw Target returns at its current location.

### Phase 5 — Tracking Loss and latency hardening

Implement:

- temporal mask sanity checks;
- 0.5-second occlusion grace;
- frame-exit detection;
- no automatic reacquisition;
- bounded capture/inference/display flow;
- stale-result rejection;
- Tracking Loss UI and raw-view restoration; and
- five-minute memory and latency soak tests.

Exit criteria:

- p95 capture-to-display latency stays at or below 150 ms;
- displayed FPS stays at or above 15;
- delay does not grow over time;
- uncertain masks stop erasing rather than spreading.

### Phase 6 — fixtures, acceptance, and demo readiness

Implement:

- explicit local fixture recording;
- deterministic replay through the tracking pipeline;
- unit tests for state machines, transforms, Lasso validation, and mask validation;
- integration tests for reset, loss, and reveal flows;
- acceptance runner and JSON report;
- final Presentation Mode polish; and
- operator README.

Run the complete 12 basic and 12 stress trials. Do not call the prototype complete until every release gate passes.

## Test strategy

### Unit tests

- coordinate transforms round-trip between canonical and inference spaces;
- latest-frame slot overwrites stale input without blocking;
- each state machine accepts and rejects the intended events;
- Reset terminates any Target state;
- hand loss cancels DRAWING;
- Lasso auto-close and geometry validation;
- prompt generation respects the Lasso;
- mask dilation and feathering remain bounded;
- visible-hand protection uses narrow shapes rather than a convex hull;
- stale hand and mask callbacks are ignored;
- occlusion grace expires at the configured duration;
- frame exit prevents reacquisition;
- Reveal cooldown and global gesture gating; and
- normal operation creates no frame files.

### Recorded-fixture integration tests

- Clean Plate plus stationary Target acquisition;
- translation, rotation, and scale change;
- brief occlusion recovery;
- prolonged occlusion causing Tracking Loss;
- full frame exit causing Tracking Loss;
- two similar objects without identity switching;
- hand in front of the Target;
- invalid initial Lasso;
- camera/scene Reset;
- Reveal at the current Target position;
- slow tracker with dropped frames and bounded latency; and
- missing model assets with a clear startup error.

### Live acceptance

Use the agreed Target/scene matrices. Record:

- pass/fail and reason;
- capture-to-display p50 and p95;
- displayed FPS;
- tracker inference p50 and p95;
- dropped capture and inference frames;
- maximum memory;
- acquisition retries;
- Tracking Loss count; and
- severe unrelated-region erasure.

Keep the numerical report. Retain video only when the explicit development recording option was enabled.

## Risk register

| Risk | Consequence | Planned response |
|---|---|---|
| EdgeTAM misses M2 latency or quality gates | Core contract cannot be met | Lower internal resolution, benchmark SAM 2.1 Tiny, then stop honestly if both fail |
| Live-frame adapter conflicts with model’s clip-oriented API | Integration cost or excess memory | Prove streaming behavior in Phase 0 behind the adapter boundary |
| Target mask drifts | Calibrated Scene or hand is erased | Temporal validation, short occlusion grace, Tracking Loss instead of guessing |
| Initial Lasso includes excess scene pixels | Tracker learns the wrong region | Use Lasso-derived prompts and reject unstable/poorly contained masks |
| Hand protection restores Target pixels | Trick leaks between fingers | Prefer tracker occlusion boundary and use narrow landmark shapes, not a hull |
| Hand remains physically behind Target | Missing pixels cannot be reconstructed | Make the limitation explicit and stage hands in front or at edges |
| Target crosses a new foreground object | Clean Plate cannot reveal that object | Require persistent scene elements to exist in the Clean Plate |
| Camera or lighting changes | Clean Plate seams become visible | Fixed setup and explicit Reset; no silent adaptation |
| Processing falls behind | Interaction becomes delayed | Capacity-one latest-frame slots and stale-frame dropping |
| Reveal fires during object movement | Target returns unexpectedly | Require open palm, side-to-side intent, no Target overlap, and cooldown |
| Model assets are absent or corrupt | Demo fails at startup | Explicit setup, checksum validation, and preflight check |
| Webcam footage is retained unexpectedly | Privacy failure | No persistence by default; explicit local fixture recording only |

## Demo procedure

1. Lock the laptop and camera position.
2. Arrange every persistent scene element and stable lighting.
3. Start the application in Presentation Mode.
4. Press c and wait for the Clean Plate confirmation.
5. Introduce one supported Target.
6. Pinch-trace a clear Lasso and release.
7. Keep the Target stationary through acquisition and the 250 ms dissolve.
8. Move and rotate the physical Target while observing that it remains vanished.
9. Avoid crossing newly introduced foreground objects.
10. Put the Target down or move the revealing palm away from its mask.
11. Perform the open-palm side-to-side Reveal Gesture.
12. Show the Target returning at its current position.
13. If tracking is lost, demonstrate the honest retry flow rather than concealing it.

For recording, use an external screen recorder or the explicit development fixture option. Presentation Mode remains free of landmarks and performance overlays.

## After v1

Only after the one-Target acceptance gate passes:

- multiple Target identities and concurrent temporal state;
- overlap arbitration and spatial Reveal;
- camera registration against the Clean Plate;
- richer hand or person segmentation;
- shadow and reflection handling;
- transparent/deformable Target research;
- packaged macOS UI;
- supported-platform expansion; and
- optional offline high-quality rendering clearly labeled as a separate mode.

These are new design branches, not hidden work inside v1.
