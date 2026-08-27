# Magician's Eraser

Magician's Eraser is a local, fixed-camera illusion that makes one moving physical
Target disappear from the displayed scene. Tickets 01 and 02 provide the explicit
EdgeTAM setup and recorded propagation. The revised Ticket 03 proves the independent
Clean Plate renderer at 720p while retaining the earlier live M2 tracker bakeoff as
blocked engineering evidence: neither supported temporal backend reached the required
15 displayed FPS on the tested M2. Ticket 04 adds the bounded, mirrored live-camera
foundation used by the remaining interaction slices. Ticket 05 adds explicit,
motion-validated Clean Plate calibration before Target interaction can begin. Ticket
06 adds explicit Reset and reliable recalibration after the Calibrated Scene changes.
Ticket 07 adds asynchronous, palm-relative observation of up to two performer hands.
Ticket 08 adds a validated, single-owner Controlling Hand Lasso interaction. Ticket
09 turns that Lasso into segmentation prompts and accepts only a safe, stable,
pixel-accurate Target mask. Ticket 10 assigns that accepted physical Target one
identity and begins temporal tracking from its validated pixels. Ticket 11 dissolves
that moving Target into the frozen Clean Plate. Ticket 12 preserves visible hands
crossing the Vanish without filling the gaps between fingers. Ticket 13 lets either
hand Reveal the sole vanished Target with a deliberate open-palm side-to-side wave.
Ticket 14 ends the illusion safely when tracking becomes untrustworthy. Ticket 16 adds
explicitly opted-in, private development fixture recording; it does not enable
recording during ordinary camera use. Ticket 17 replays those raw, private fixtures
through the same camera-session coordinator with scripted interaction and temporal
results, retaining no imagery unless the existing explicit recorder is enabled.
Ticket 18 adds a live, 12-combination acceptance matrix: its retained report contains
only measurements and explicit operator assessments, never camera imagery. Ticket 19
adds the matching stress matrix and final v1 readiness gate; it reports `blocked`
until the measured stress, performance, and soak requirements all pass.

## Prepare the pinned environment

The tested interpreter is CPython 3.12.6 on Apple Silicon macOS. The complete
transitive environment is frozen in `uv.lock`; EdgeTAM itself is installed from the
immutable upstream revision `7711e012a30a2402c4eaab637bdb00a521302c91`.

```bash
uv venv --python 3.12.6
uv sync --active --frozen
```

`uv sync` prepares Python packages but does not install model weights.

## Install EdgeTAM assets explicitly

Only this explicit command accesses the pinned asset URLs:

```bash
.venv/bin/python scripts/setup_models.py --backend edgetam
```

The command announces the expected transfer, installs the 53.5 MiB EdgeTAM checkpoint
under `.models/edgetam/edgetam.pt` and the 7.5 MiB Hand Landmarker task under
`.models/mediapipe/hand_landmarker.task`, verifies each pinned byte size and SHA-256
digest, and reports resulting disk usage. `.models/` is excluded from Git. Re-running
the command verifies and reuses valid assets without downloading them.

If an installed checkpoint is corrupt, setup leaves it untouched and prints a
recovery command using `--repair`. A downloaded file is promoted atomically only
after verification; an invalid partial file is removed.

## Run download-free preflight

Application startup must use this check before loading EdgeTAM:

```bash
.venv/bin/python scripts/preflight.py --backend edgetam
```

Preflight performs no download. It first checks CPython 3.12.6, exact installed
package versions, and imports for EdgeTAM, MediaPipe, PyTorch, and torchvision. It
also confirms that EdgeTAM's installed source metadata names the pinned immutable
commit. It then succeeds only when every requested asset is present and matches the
manifest. Otherwise it distinguishes a missing asset from a checksum-invalid asset
and prints the corrective setup command.

All inference and asset storage are local. The project has no upload, cloud
inference, telemetry, or automatic model-download path.

## Run the stable camera foundation

Keep the camera fixed, then launch the default webcam from the pinned environment:

```bash
.venv/bin/run-camera --camera 0
```

The command requests 1280 × 720, reports the camera's actual capture dimensions, and
normalizes the native mirrored display to 1280 × 720. Presentation Mode is the
default and contains no technical overlay. Remove potential Targets from the scene,
keep the camera and scene still, then press `c`. The application captures a 12-frame
burst, validates motion, sharpness, and exposure stability, and either shows
`Calibrated` or asks you to retry. Target interaction remains unavailable until the
burst is accepted.

Press `d` to toggle Debug Mode, which shows the effective configuration, capture and
display dimensions, frame timing, end-to-end timing, dropped-frame counters,
calibration measurements, and any rejection reasons. Press `q` to quit cleanly. The
accepted Clean Plate is a frozen per-pixel median of the burst; subsequent live
frames never update it silently. If the camera, lighting, or scene changes, press `r`
to discard the obsolete plate and return to calibration. Target interaction remains
blocked until you explicitly press `c` and a new burst is accepted.

The camera session loads the checksummed local MediaPipe Hand Landmarker task and
observes up to two hands in live-stream mode. Presentation Mode does not show hand
skeletons or raw gesture diagnostics. Debug Mode adds normalized landmarks, stable
session hand identities, handedness, palm-relative pinch ratios and stable pinch
states, open-palm classification, source frame identity, and callback timing. These
appear in a source-frame-labeled diagnostic panel; delayed landmarks are never
overlaid as though they belong to a newer live frame. The states remain observations
until calibration succeeds. In a Ready session, pinch with either hand to make it the
Controlling Hand, trace around the intended Target with the index tip, and release the
pinch to auto-close the yellow Lasso. A second hand cannot alter or finish the active
trace. Press Escape to cancel; losing the Controlling Hand also cancels safely. Brief,
short, tiny, and self-intersecting traces are rejected with retry feedback. Debug Mode
adds Lasso ownership, sampled-point count, measured duration/path length/area, geometric
validity, configured thresholds, and rejection or cancellation reason.

After a valid release, remove both hands from the Target and keep the Target still while
the application evaluates several current frames. The Lasso supplies a tight box,
deep-interior positive prompts, immediate-outside negative prompts, and an allowed
region to EdgeTAM. A safe, stable result shows `Target acquired` and previews the
accepted Target pixels with a translucent green overlay. If containment, area,
frame-edge contact, connected components, hand overlap, or stability is unsafe, the
live object remains fully visible and `Try the lasso again` invites a fresh trace.
No polygon, box, or other synthetic mask is substituted for a rejected result.

Debug Mode additionally shows the Lasso allowed-region outline, prompt points,
candidate and accepted mask outlines, stability evidence, acquisition frame/drop
counts, thresholds, and rejection reasons. Startup verifies and loads the checksummed
local EdgeTAM checkpoint on MPS; `--inference-resolution` can select 256, 512, 768, or
1024 (the default). Ticket 09 stops after validated-mask preview: it does not yet
erase the Target or implement Vanish or Reveal.

Ticket 10 immediately assigns a successful acquisition an identity such as
`target-1` and initializes the same local EdgeTAM temporal state from the accepted
pixel mask. While it initializes, Presentation Mode says `Keep the Target still —
initializing temporal tracking`; after that, the green preview follows the tracked
Target during its initial movement. Only one Target can be active: a second Lasso is
ignored until Reset or a failed initialization returns the session to a new Lasso
attempt. Debug Mode reports the Target identity, EdgeTAM backend, result source-frame
identity, mask outline, quality signal, and inference time. A result is rendered only
on its own source frame; mismatched, stale, or unrelated results clear temporal state
and leave the object visible. Pressing `r` clears the Target identity and temporal
state as well as the Clean Plate.

Ticket 11 automatically starts a deterministic 250 ms `Vanishing…` dissolve when
temporal tracking has locked the Target. There is no capture or input pause: each
frame-correct tracked mask replaces the Target's current pixels with corresponding
pixels from the immutable accepted Clean Plate, so the replacement follows
translation, rotation, and apparent scale rather than the original Lasso location.
The replacement mask uses the conservative configured dilation and feathering; pixels
outside it, including shadows, reflections, and refractions, remain live. During the
active Vanish, only frames paired to a validated tracked result are presented, so a
newer unpaired live frame cannot accidentally reveal the Target. Presentation Mode
shows the intentional dissolve and concise state feedback. Debug Mode additionally
labels the raw, validated, expanded, feathered, and composed mask stages.
Use `--hand-model /path/to/hand_landmarker.task` only to select another local copy of
the same pinned, checksummed task asset.

Ticket 12 keeps a currently visible hand intact when it crosses or grips the vanished
Target. It restores raw-frame pixels only in a conservative, feathered layer made from
narrow finger-bone capsules and a compact palm region; it deliberately does not use a
whole-hand convex hull. The remaining gaps between fingers therefore stay replaced by
the Clean Plate, and the application makes no claim to synthesize fingers or body
parts physically hidden behind the Target. Debug Mode separately outlines the tracked
Target, hand-protection, and final protected-Vanish masks.

Ticket 13 enables Reveal only after the Target has finished Vanishing and a short
post-Vanish cooldown has elapsed. Wave either open palm side-to-side away from the
Target; the gesture requires a configured horizontal amplitude and direction reversals,
so ordinary handling, pinching, an overlapping hand, and a stationary open palm do not
trigger it. The Target returns at its currently tracked position through a deterministic
250 ms transition, then its identity and temporal tracking state are cleared for a new
Lasso. Presentation Mode shows only the `Revealing…` transition. Debug Mode adds the
Vanish lifecycle plus per-hand open-palm, Target-separation, amplitude, reversal, and
cooldown evidence.

Ticket 14 never composites an uncertain Target region. An empty tracked mask presents
the raw camera frame during a monotonic 500 ms occlusion grace window; a confident,
frame-correlated result inside that window continues the same Target identity. Empty
tracking after the grace window, an apparent full frame exit, stale or identity-mismatched
results, poor backend quality, fragmented masks, or implausible area/motion changes end
the Vanish immediately and restore the raw view. Presentation Mode then says
`Tracking lost — lasso again`; the Target's temporal state is cleared, the Clean Plate
is retained, and a later Vanish requires a new Lasso and validated acquisition. Debug
Mode displays the remaining grace time and, when applicable, the Tracking Loss reason.

Ticket 15 keeps every live handoff capacity-one and measures the live Vanish instead
of allowing stale work to build up. A tracker result is composited only for its exact
source frame and only while it is within the 150 ms capture-to-display budget; an
otherwise frame-correct late result ends the Vanish as Tracking Loss. Debug Mode shows
p50/p95 capture-to-display, temporal-inference, and composition timings along with
capture, processing, display, hand, and tracking drops. Add
`--report /tmp/magicians-eraser-vanish.json` to `run-camera` to write one explicit
JSON report containing those stage timings, displayed FPS, and process-memory
peak/growth. It refuses to overwrite an existing file and never retains live frames,
masks, or rendered video.

Capture, temporal inference, composition, and display use bounded latest-value
handoffs. If downstream work falls behind, stale frames are replaced and counted
instead of accumulating latency. The final terminal summary reports numerical
capture, display, processing, end-to-end, and drop metrics. No webcam frame, mask, or
rendered image is written to disk unless the explicit numerical report is requested.

## Record a private development fixture

Normal `run-camera` sessions retain no camera imagery, masks, Clean Plates, or
rendered video. To record a repeatable development fixture, explicitly choose a new
directory under the Git-ignored `local-recordings/` directory:

```bash
.venv/bin/run-camera --camera 0 \
  --record-fixture local-recordings/cube-2026-08-26
```

The window carries a persistent red `RECORDING DEVELOPMENT FIXTURE` banner in both
Presentation and Debug Modes for the entire run. A clean quit publishes the chosen
directory with lossless raw, timestamped camera PNGs, every accepted Clean Plate, and
`development-recording.json`. That manifest contains camera geometry, tracker
resolution, recorded command timings, frame timestamps, and Clean Plate acceptance
times needed to replay the session deterministically. The recorder writes neither
masks nor rendered video, and it performs no upload, telemetry, cloud inference, or
background synchronization. If startup or the session fails, its private staging
directory is discarded rather than published.

`--report /path/report.json` remains a separate, explicit numerical-only option. It
does not retain frames; it may be combined with fixture recording when both artifacts
are wanted.

## Run the basic acceptance matrix

Ticket 18 requires every one of the six supported Targets (mug, hardcover book,
cereal box, opaque bottle, ball, and remote control) against exactly two contrasting
Calibrated Scenes. For each combination, copy
[`docs/basic-trial-assessment.example.json`](docs/basic-trial-assessment.example.json),
and use it as the post-session operator checklist. The command asks for each answer
only after the live session exits. A true release-blocker answer records a failed
trial; do not change it merely to complete the matrix.

Run one physical trial at a time. The command always starts the same camera-0,
EdgeTAM-on-MPS, two-hand, composited Presentation Mode session used by `run-camera`:

```bash
.venv/bin/run-basic-acceptance \
  --target mug \
  --scene light-detailed \
  --report /path/to/basic-acceptance.json
```

Calibrate, draw the Lasso, complete validated acquisition, slowly move the Vanished
Target, and deliberately Reveal it at its current position before quitting. After
quitting, declare the two scene labels together and answer the operator prompts from
the checklist. Repeat with the same report path for every combination. The report retains every attempt,
uses the latest attempt for each Target/scene pair, and remains `blocked` (the command
returns exit code 1) until all 12 current trials pass. A failed combination therefore
cannot disappear from the report without a corrected rerun. The report includes
capture-to-display and tracker p50/p95 values, displayed FPS, every drop counter,
peak memory, acquisition retries, Tracking Loss count, pass/fail reasons, and the
operator's safety/visual observations. It contains no raw frames, masks, or video.
Use `--record-fixture local-recordings/...` only when a separate explicit private
development recording is needed.

## Run stress acceptance and the v1 demo

Ticket 19 repeats the exact 12 Target × Calibrated Scene combinations from the
complete Ticket 18 report, but distributes fast translation, rotation, apparent-scale
change, complete occlusion of no more than 0.5 seconds, and near-frame-boundary
motion across the matrix. Run one live stress trial at a time, always retaining the
same basic report and final-report path:

```bash
.venv/bin/run-stress-acceptance \
  --target mug \
  --scene light-detailed \
  --basic-report /path/to/basic-acceptance.json \
  --report /path/to/final-acceptance.json
```

The operator answers the assessment only after the session exits. Record the longest
complete occlusion honestly: only an occlusion greater than zero and no longer than
0.5 seconds qualifies for the stress condition. A Tracking Loss is permitted in at
most two current trials only when the raw view returns and a new Lasso is required;
at least ten trials must complete without it. One passing run must measure at least
30 seconds at 1280 × 720 with at least 15 displayed FPS and no more than 150 ms p95
capture-to-display latency. One passing run must also be a five-minute soak with no
growing delay, unbounded memory, crash/deadlock, or camera/model-worker leak.

The final JSON embeds the retained basic and stress matrices and lists every release
blocker explicitly. It returns `ready` only when both matrices are complete, the
combinations match, every stress condition is covered, and the performance/soak gates
pass. It contains no raw frames, masks, or video. Development recording remains a
separate, explicit `--record-fixture local-recordings/...` choice.

### Performer and operator guide

Use the tested Apple Silicon setup only: a fixed camera on ID `0`, 1280 × 720,
locally installed and preflighted EdgeTAM and Hand Landmarker assets, consistent
lighting, and a detailed fixed Calibrated Scene. Supported Targets are opaque, rigid,
non-living objects with separable outlines: mug, hardcover book, cereal box, opaque
bottle, ball, and remote control. Do not use multiple Targets, camera motion,
difficult materials, shadow removal, packaging, other platforms, or other after-v1
experiments for the demo.

Demo sequence: remove the Target, press `c` and wait for `Calibrated`; return the
Target; pinch-trace a Lasso with one Controlling Hand; keep the Target still until
acquisition/tracking complete; move it within the supported scene; let it Vanish;
then use the separated open-palm Reveal Gesture. Use `r` after any camera, lighting,
or Calibrated Scene change, Escape to cancel a Lasso, `d` for operator diagnostics,
and `q` to quit. On `Tracking lost — lasso again`, do not guess or wait for automatic
reacquisition: present the raw view, draw a new Lasso, and reacquire the Target.

Presentation Mode must show only calibration, Lasso, acquisition, Vanish, Reveal,
retry, and Tracking Loss feedback. Debug Mode is for the operator and exposes the
effective configuration, hands, Lasso, prompts, masks, lifecycle, backend/inference
resolution, timing, dropped frames, and rejection/loss reasons. Normal operation
retains no camera imagery; private recording requires visible consent and the explicit
development option above. Shadows, reflections, and refractions can remain visible;
hidden fingers/body parts are not reconstructed.

Private recordings are not shared test data. After obtaining consent from everyone
and for every visible scene, curate one with the deliberately separate command:

```bash
.venv/bin/curate-development-fixture \
  --source local-recordings/cube-2026-08-26 \
  --output /path/to/shared-test-fixtures/cube-2026-08-26 \
  --confirm-consent
```

The curation command refuses to run without that confirmation and never uploads the
fixture. It copies only to the explicitly named local destination.

## Replay a supplied Target mask

A replay fixture is a read-only directory containing numeric JPEG frames, a binary
initial mask at the first frame's full resolution, and `recording.json`:

```text
book-motion/
├── recording.json
├── initial_mask.png
└── frames/
    ├── 000000.jpg
    ├── 000001.jpg
    └── 000002.jpg
```

```json
{
  "schema_version": 1,
  "fixture_id": "book-translation-rotation-scale",
  "target_id": "target-book",
  "initial_mask": "initial_mask.png",
  "frames": [
    {"file": "frames/000000.jpg", "frame_id": 100, "captured_at_ns": 1000000000},
    {"file": "frames/000001.jpg", "frame_id": 101, "captured_at_ns": 1033333333},
    {"file": "frames/000002.jpg", "frame_id": 102, "captured_at_ns": 1066666666}
  ]
}
```

Frame identities and monotonic capture timestamps must increase. Frames must share
one canonical size, and `initial_mask.png` must be non-empty and match that size.
This bypasses the future Lasso interaction only at initialization; EdgeTAM then owns
temporal propagation.

Run the visible overlay replay into a new directory outside the source fixture:

```bash
.venv/bin/python scripts/replay_tracker.py \
  --recording /path/to/book-motion \
  --output /path/to/book-motion-overlay \
  --backend edgetam
```

The command verifies the pinned runtime and local checksummed assets before loading
the model. It performs no download, never modifies the recording, and writes only
because `--output` was explicitly supplied. The output contains one PNG overlay per
frame plus `results.json`, whose application-owned results carry Target identity,
source frame identity, capture timestamp, backend quality when available, inference
duration, and mask pixel count. Reset clears temporal state, and shutdown releases
the predictor and its device cache.

The adapter maps every model result back to the full canonical frame with nearest-
neighbor mask resizing. Its proposal, initialization, tracking, Reset, and cleanup
surface exposes NumPy application values only; EdgeTAM predictors, tensors, and
inference state stay inside the backend adapter.

## Prove fixed-camera Clean Plate compositing

The compositor accepts exactly three aligned application values: a frozen 1280 × 720
uint8 BGR Clean Plate, a 1280 × 720 uint8 BGR live frame, and a 1280 × 720 Boolean
Target mask. It does not resize, mirror, register, learn, or generate pixels. The
configured expansion becomes an exact Clean Plate replacement core; feathering blends
only its narrow outer edge. Reset permanently discards that compositor instance's
plate.

A reproducible synthetic fixture uses an opaque cube-like Target to exercise a
stationary mask plus translation, rotation, and scale. Creating it is an explicit
development action:

```bash
.venv/bin/python scripts/create_compositor_fixture.py \
  --output /tmp/magicians-eraser-compositor-fixture
```

The resulting read-only input has this shape:

```text
compositor-fixture/
├── compositing.json
├── clean_plate.png
├── frames/
│   ├── 000000.png
│   └── ...
└── masks/
    ├── 000000.png
    └── ...
```

Run the 720p compositor proof with numerical output only:

```bash
.venv/bin/python scripts/benchmark_compositor.py \
  --fixture /tmp/magicians-eraser-compositor-fixture \
  --report /tmp/magicians-eraser-compositor-report.json \
  --session-id m2-synthetic-cube
```

The report refuses overwrite and records p50/p95/max composition latency, effective
FPS, peak process memory, total and steady-state memory growth, resolution,
fixture/session identities, observed motion geometry, and exact expansion/feather
settings. The default proof soaks for at least 30 seconds. It qualifies only when the
fixture geometrically demonstrates stationary, translation, rotation, and scale,
reaches at least 30 FPS, stays within both memory-growth gates, and uses conservative
expansion/feather values no larger than 32 pixels.

Normal compositor execution writes no frames, masks, Clean Plate, or rendered output.
To inspect the actual vanish sequence during development, opt in with a new output
directory outside the fixture:

```bash
.venv/bin/python scripts/benchmark_compositor.py \
  --fixture /tmp/magicians-eraser-compositor-fixture \
  --report /tmp/magicians-eraser-compositor-visible-report.json \
  --session-id m2-synthetic-cube-visible \
  --development-output /tmp/magicians-eraser-compositor-rendered
```

Those PNGs should show the original background exactly through the cube's supplied
mask at every current position. This demonstrates renderer and coordinate behavior;
it does not claim temporal identity, physical-Target tracking, occlusion recovery,
hand protection, or end-to-end 15 FPS.

## Verify implemented tickets

The automated workflow tests use only temporary local files:

```bash
.venv/bin/python -m pytest -q
.venv/bin/mypy src scripts tests
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

`tests.integration.test_tracker_replay` covers read-only fixture loading, proposal
conversion, supplied-mask initialization, full-frame coordinate alignment, a 250 ms
full-occlusion/recovery sequence, Reset identity isolation, explicit overlay output,
and clean shutdown through the application-owned boundary. Live M2 performance and
physical-webcam qualification use the workflow below.

## Qualify EdgeTAM on the live M2 pipeline

Supply a binary 1280 × 720 PNG aligned to the mirrored camera view, or use
`--select-mask` to create a fresh seed from the current camera setup. Selection first
shows a live native-size preview while camera exposure settles. When it reports
“Exposure ready,” press `c` to freeze the desired frame, hold the left mouse button
to trace tightly around the stationary Target, release, and press Enter. White mask
pixels must designate only that Target. The exact frozen frame initializes the
tracker with the traced mask, preventing a frame/mask race. The mask is an initial
temporal seed, never a static erasure fallback. Keep the Target stationary until the
overlay appears.

Run the planned 1024-pixel EdgeTAM setting first:

```bash
.venv/bin/python scripts/benchmark_trackers.py \
  --backend edgetam \
  --camera 0 \
  --select-mask \
  --output /path/to/book-1024-qualification.json \
  --session-id m2-book-1024 \
  --target-id target-book \
  --inference-resolution 1024 \
  --motion translation \
  --motion rotation \
  --motion scale \
  --motion occlusion \
  --identity-preserved
```

During the five-minute window, exercise translation, rotation, apparent scale
change, and one complete occlusion no longer than 0.5 seconds. Press `q` to stop;
ending early produces a blocked report. Repeat with a second representative opaque
Target. The operator must omit `--identity-preserved` if the overlay switches to a
different physical instance.

Only after a 1024 report misses a gate, repeat in order with
`--inference-resolution 768`, `512`, and `256`. These are the tested EdgeTAM model
shapes. The command accepts only PyTorch MPS, verifies the pinned assets before model
load, and never downloads at startup. SAM 2.1 Tiny is available as the ordered
fallback through `--backend sam2.1-tiny` after explicit asset setup.

The M2 camera boundary probe returned 1920 × 1080, while accepted qualification
runs honored the 1280 × 720 request. The source records the actual dimensions,
resizes once when needed, and mirrors once before tracking and display. A background
capture worker continuously drains the camera into a capacity-one latest-frame slot;
superseded frames are discarded and counted so latency cannot grow behind inference.
Only the explicitly requested numerical JSON report is written by default; the
command does not retain live frames, masks, or rendered video and refuses to
overwrite an existing report. `--selected-mask-output` is the explicit
development-only exception for reusing a binary seed across performance trials.

Each report includes the backend revision and checkpoint checksum, exact environment
versions, compute backend, capture/display/inference resolutions, warm-start and
steady-state timings, end-to-end timing, displayed FPS, peak process memory, memory
growth, bounded temporal-state size, dropped capture/inference frames, acquisition
retries, severe unrelated-region erasure, validation failures, Tracking Loss count,
and session/Target identities. See
`docs/evidence/03-live-m2-temporal-qualification.md` and the machine-readable
`docs/evidence/03-m2-tracker-selection.json` for the blocked selection outcome.
