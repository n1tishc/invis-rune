# Manual acceptance tests through Ticket 19

Use this checklist on the supported Apple Silicon Mac before declaring the v1
prototype ready. It covers behavior that automated tests cannot establish reliably: the
physical camera, native window, perceived mirroring and latency, calibration and
gesture feedback, and the visual quality of the live illusion.

## Baseline and scope

Run from the repository root with the camera fixed at its intended demo position.
Use a stable, detailed background, even lighting, and no intended Target in view
during calibration. For the interaction tests, use one distinct, opaque Target such
as a coloured cube or bottle; have a visually similar distractor available for M13.

```bash
.venv/bin/python scripts/preflight.py --backend edgetam
.venv/bin/python -m pytest -q
.venv/bin/mypy src scripts tests
.venv/bin/ruff check .
.venv/bin/ruff format --check .
```

All five commands must pass before manual testing. Tickets 01 and 02 otherwise have
no required physical manual gate here: their asset and adapter behavior is covered
by automated checks and the recorded evidence under `docs/evidence/`.

Record for the run:

- Date and commit:
- Mac model and macOS version:
- Camera ID and camera model:
- Actual capture resolution printed at startup:
- Tester:

## Manual run sheet

This is the complete manual scope through Ticket 19. Mark every item before
calling the release candidate ready; the detailed procedure and pass criteria for
each item follow below.

| Area | Required tests | Result / notes |
| --- | --- | --- |
| Camera, presentation, calibration | M01–M08 | |
| Reset, hands, Lasso, acquisition, tracking | M09–M13 | |
| Vanish, hand protection, Reveal, repeated flow | M14–M17 | |
| Tracking Loss and live performance | M18–M19 | |
| Explicit private fixture recording | M20 | |
| Basic acceptance matrix (six Targets × two scenes) | M21 | |
| Stress matrix, performance gate, soak, and demo readiness | M22 | |

For any failure, record the test ID, exact command, date/time, commit, observed
message, relevant Debug Mode values, and report path. Keep failed acceptance
reports: a later pass for the same matrix cell is a rerun, not a reason to delete
the prior evidence.

## Tomorrow's execution order

Run the tests in this order. It minimizes scene changes and ensures that a failure is
recorded at the gate where it first occurs.

1. Run the five-command automated baseline above, record the run details, then perform
   M01–M08 in a normal camera session. M05 deliberately rejects a Clean Plate; M06
   must then be a fresh, stable acceptance.
2. In a new stable session, perform M09–M17 in order. Keep the similar distractor
   ready for M13 and an opaque card ready for M18.
3. Perform M18 and M19. M19's explicit 30-second report and five-minute soak are
   still required even though M22 also collects final performance and soak evidence.
4. Perform M20 only when everyone visible in the recording has consented. This is the
   privacy/recording test; ordinary tests must run without `--record-fixture`.
5. Complete all 12 M21 cells with one unchanged basic-report path. Do not start M22
   until that report says `complete`.
6. Complete all 12 M22 cells with the same two scene labels. Use one cell for the
   30-second measurement and one for the five-minute soak. Finish with the short demo
   rehearsal in M22 step 7.

Stop and record a failure immediately if the window crashes/freezes, the camera is
not live/mirrored, a release blocker appears, normal operation creates imagery, or a
required report is missing numerical metrics. A `blocked` matrix report is normal
until every required current cell passes; preserve it and rerun only the failed cell
after correcting the underlying issue.

## Required tests

### M01 — Launch and Presentation Mode

1. Run `.venv/bin/run-camera --camera 0`.
2. Grant camera permission if macOS requests it.
3. Do not press any keys for ten seconds.

Pass when:

- The terminal reports requested `1280x720`, the actual camera resolution, and
  canonical `1280x720`.
- A responsive native camera window appears and continues updating.
- The default view has no timing/debug overlay.
- The only instructional message is `Remove the Target, then press c to capture the
  Clean Plate`.
- Startup performs no model download and creates no webcam image files.

### M02 — Exactly-once mirroring

1. While the session is running, raise your right hand and move it toward your
   physical right.
2. Hold up a page with asymmetric text or a large arrow.

Pass when the display behaves like a normal mirror: your right hand appears on the
right side of the displayed person and follows the same perceived direction. Text
is mirror-reversed. A non-mirrored view or a twice-flipped view fails.

### M03 — Debug Mode does not disturb the session

1. Press `d` once.
2. Observe the display while moving slowly for at least ten seconds.
3. Press `d` again.

Pass when:

- The first press shows camera/configuration, capture and display resolution,
  changing frame/timing values, drop counters, session/calibration state, burst
  count, and calibration thresholds.
- The camera remains responsive and does not visibly restart or change geometry.
- The second press removes the diagnostic overlay and returns to Presentation Mode.

### M04 — Bounded live latency

1. Enable Debug Mode.
2. Run the uncalibrated view for 60 seconds.
3. Every few seconds, make a sharp hand movement and compare physical motion with
   the display.
4. Note end-to-end timing and drop counters near the beginning and end.

Pass when the view does not become progressively farther behind real motion, the
window remains responsive, and end-to-end timing does not show a sustained upward
trend. Non-zero drop counters are allowed: stale frames are intentionally discarded
to prevent an accumulating queue.

### M05 — Reject an unstable Clean Plate and allow retry

1. Return to Presentation Mode if desired.
2. Press `c`, then immediately wave a large object through the scene or move a scene
   prop throughout the short 12-frame capture.
3. Wait for validation to finish.
4. Enable Debug Mode and inspect the calibration state and reason.

Pass when:

- Capture/validation feedback appears and the native window does not freeze.
- The result says `Calibration rejected — Retry with a still, well-lit scene`.
- Debug Mode remains in session `calibrating`, shows calibration `rejected`, reports
  measurements, and includes `motion or scene instability` among the reasons.
- Pressing `c` again starts a new capture attempt.

If deliberate motion is not rejected, record the debug motion score and fail the
test. The configured passing maximum is `4.00`.

### M06 — Accept a stable Clean Plate

1. Remove all intended Targets and hands from the view.
2. Keep camera, scene, and lighting still and press `c`.
3. Do not move until validation completes.

Pass when:

- The UI progresses through capture and validation feedback. The 12-frame capture
  may be too quick to read every count, but it must not appear hung.
- A successful capture briefly displays the frozen accepted plate with
  `Calibrated` for about one second.
- The live view then resumes and the calibration message disappears.
- Debug Mode reports session `ready`, calibration `calibrated`, `burst=0/12`, and
  motion at or below `4.00`, sharpness at or above `35.00`, and exposure range at or
  below `8.00`.

Record the three measured calibration values:

- Motion:
- Minimum sharpness:
- Exposure range:

### M07 — The accepted plate is frozen and cannot be silently replaced

1. Immediately after the stable capture succeeds, introduce a brightly colored
   object while the one-second `Calibrated` confirmation is still visible.
2. Confirm that the briefly displayed frozen plate does not contain the new object.
3. After live video resumes, leave the object in view for at least ten seconds.
4. Press `c` once while the session is Ready.

Pass when the object appears only after the UI returns to the live view, no new
capture/validation cycle starts, and Debug Mode remains `ready`/`calibrated` with the
same calibration measurements. Ticket 05 intentionally ignores `c` after a plate is
accepted; replacing it will be the explicit Reset flow in Ticket 06.

### M08 — Clean quit and repeat launch

1. Press `q`.
2. Check the terminal summary.
3. Launch and quit the camera session two more times.

Pass when:

- Each window closes promptly without a crash or hang.
- The terminal prints displayed frames, capture/processing/display drops, p50
  timing, end-to-end p50/p95, and final session state.
- Every relaunch can open the same camera immediately; no previous process retains
  the camera or leaves a background worker/window behind.

## Recommended visual regression for Ticket 03

Run this if compositor code, OpenCV/NumPy versions, or mask settings changed since
the recorded Ticket 03 evidence. Choose new output paths because these commands
refuse to overwrite existing output.

```bash
.venv/bin/python scripts/create_compositor_fixture.py \
  --output /tmp/invis-rune-manual-fixture

.venv/bin/python scripts/benchmark_compositor.py \
  --fixture /tmp/invis-rune-manual-fixture \
  --report /tmp/invis-rune-manual-compositor.json \
  --session-id manual-through-ticket-05 \
  --development-output /tmp/invis-rune-manual-rendered
```

Inspect the four rendered PNGs for stationary, translated, rotated, and scaled
poses. Pass when the colored cube is absent at every pose, the corresponding Clean
Plate pattern is aligned through the removed region, no recognizable colored fringe
remains, and unrelated pixels are unchanged. The report must say `qualified: true`,
show canonical `1280x720`, at least 30 effective FPS, and passing memory-growth
gates.

## Optional rejection diagnostics

These are useful for threshold tuning but are not required to proceed if M05 already
proved physical rejection and the automated suite passes:

- Blur: keep a detailed scene completely still but deliberately defocus or softly
  cover the lens during capture. Debug Mode should include `image is too blurry` and
  report sharpness below `35.00`.
- Exposure: keep geometry still but change a lamp or bright screen during the burst.
  Debug Mode should include `exposure instability` and report a range above `8.00`.

Multiple rejection reasons are acceptable when the physical setup changes more than
one measured property.

## Required interaction tests (Tickets 06–13)

### M09 — Reset discards the Calibrated Scene

1. Complete M06 and place the Target in view.
2. Press `r`, then enable Debug Mode.
3. Try to begin a Lasso before capturing another Clean Plate.
4. Press `c` with the Target still in view, then press `r` again while the capture or
   validation message is visible.
5. Remove the Target and capture a fresh, stable Clean Plate. Place the Target back
   in view.

Pass when:

- Reset immediately returns Presentation Mode to `Remove the Target, then press c to
  capture the Clean Plate`; Debug Mode is no longer `ready`/`calibrated`.
- No Lasso trail or Target interaction can start before the new plate is accepted.
- Reset during capture/validation safely returns to the waiting-for-calibration state;
  it does not leave duplicate feedback, a frozen window, or a later surprise success.
- The fresh capture succeeds normally and live compositing never uses pixels from the
  obsolete Calibrated Scene.
- Repeating the reset/capture cycle leaves the view and counters responsive.

### M10 — Hand observation is useful, stable, and presentation-safe

1. With a Calibrated Scene, leave Debug Mode off. Show one hand, then both hands, in
   the camera view for several seconds.
2. Turn on Debug Mode. Move each hand toward and away from the camera, open and close
   it, and make and release a thumb-to-index pinch several times.
3. Move a hand rapidly out of view and back in, then turn Debug Mode off.

Pass when:

- Presentation Mode never shows landmarks, skeletons, handedness labels, or raw
  gesture values.
- Debug Mode shows at most two observed hands with an identity, handedness, pinch
  ratio/state, open-palm state, source-frame information, and callback timing.
- Pinch becomes active only after a deliberate pinch and does not chatter repeatedly
  while the hand stays still. It releases only after a clear release.
- Moving a hand closer or farther away does not make an unchanged open hand look like
  a pinch. A lost hand safely disappears from the diagnostic state.
- The live camera remains responsive; delayed diagnostic observations must not appear
  as a visibly misplaced hand on a newer frame.

### M11 — Draw, own, cancel, and reject a Lasso

1. With the Target well inside the frame, pinch with one hand and trace a slow,
   clearly closed loop around it with the index fingertip. Release the pinch.
2. On a fresh attempt, start the trace with one hand, then use the other hand to move,
   pinch, and release elsewhere while keeping the first hand pinched.
3. Start another trace and press Escape. Start one more and move the Controlling Hand
   completely out of view before releasing.
4. Try a very brief/tiny trace and a crossed, self-intersecting trace.
5. Use Debug Mode for one successful and one rejected attempt.

Pass when:

- A yellow, smooth Lasso trail appears only after the first stable pinch; releasing
  auto-closes a valid loop.
- The initiating hand is the Controlling Hand. The second hand neither adds points nor
  finishes or hijacks the trace.
- Escape and loss of the Controlling Hand discard the candidate and return to idle;
  neither path is accepted.
- Tiny, short, or self-intersecting paths remain non-destructive and receive concise
  retry feedback.
- Debug Mode reports owner, sampled points, geometry/thresholds, and the applicable
  rejection or cancellation reason.

### M12 — Acquire only a safe Target mask

1. Make one broad but valid Lasso around the stationary, unobstructed Target. Release
   it, remove both hands from the Target area, and keep the Target still while the
   application evaluates it.
2. Repeat with a deliberately poor Lasso: include a large amount of background,
   let a hand overlap the Target while it evaluates, or put the Target at the frame
   edge.
3. Inspect both attempts in Debug Mode.

Pass when:

- A successful attempt briefly says `Target acquired` and shows a translucent green
  preview that follows the actual Target pixels rather than merely the Lasso box.
- A rejected attempt leaves the physical object fully visible, says `Try the lasso
  again`, and returns to a fresh Lasso attempt. It must not Vanish from a rectangle,
  polygon, or other substitute mask.
- Debug Mode exposes the Lasso allowed region, positive/negative prompts, candidate
  and accepted mask outlines, stability evidence, and any rejection reasons.

### M13 — Lock one Target identity and follow it

1. Acquire the Target as in M12 and hold it still until the temporal-initialization
   message finishes.
2. During acquisition/initialization, use Debug Mode to observe a `target-*` identity
   and its source-frame/inference information. Observe a live tracking result when it
   becomes available.
3. Move the Target slowly left/right, rotate it, and move it a little nearer/farther
   from the camera. Keep a similar distractor nearby but do not Lasso it.
4. Attempt to draw another Lasso while the first Target is active. Then press `r`.

Pass when:

- Presentation Mode asks to keep the Target still while temporal tracking initializes.
- The green preview, then the later Vanish, stays with the selected physical Target;
  it does not jump to the nearby distractor or remain at the original Lasso location.
- A second Lasso cannot start a second Target while the first is active.
- Reset clears the Target identity/tracking state and permits a new calibration and
  later acquisition.

### M14 — Vanish follows the moving Target

1. Acquire the Target and wait for the `Vanishing…` transition to complete.
2. Move, rotate, and change the apparent scale of the Target slowly while it remains
   in the camera frame.
3. Compare the Target's former/current position with the frozen Clean Plate and turn
   on Debug Mode.

Pass when:

- Vanishing is a visibly smooth, short (about 250 ms) transition with no camera,
  input, or display freeze.
- The Target is replaced by the corresponding Clean Plate at its *current* tracked
  location as it moves; the original Lasso location is not permanently replaced.
- There is no recognizable Target-coloured edge left around the replacement. Shadows,
  reflections, and refractions outside the mask may remain live and are not failures.
- Debug Mode shows Vanish lifecycle and the raw, validated, expanded, feathered, and
  composed mask stages advancing with the Target.

### M15 — Keep visible hands in front of the Vanish

1. With the Target Vanished, pass an open hand slowly in front of its current tracked
   position. Repeat with both hands.
2. Grip the Target area so fingers lie across it, then spread the fingers apart and
   move away. Inspect Debug Mode once.

Pass when:

- Clearly visible finger and palm pixels remain visible and do not develop large
  missing chunks when crossing the Vanish.
- The gaps between separated fingers remain replaced by the Clean Plate rather than
  restoring a large recognizable region of the Target.
- Debug Mode separately outlines the tracked Target, conservative hand-protection
  layer, and final protected-Vanish mask.
- Do not fail the test because a finger or body part genuinely hidden behind the
  Target is not reconstructed; that is intentionally unsupported.

### M16 — Reveal is deliberate and clears the session

1. With the Target Vanished, wait for the short post-Vanish cooldown. In Debug Mode,
   wait until the Reveal cooldown reaches zero.
2. Keeping either open palm well away from the Target, make a broad horizontal wave:
   left → right → left → right (or the reverse). Use roughly 160 pixels or more of
   side-to-side travel and two clear reversals.
3. Observe the `Revealing…` transition, then try to start a new Lasso.
4. Repeat the setup and verify that none of these trigger Reveal: ordinary Target
   movement, gripping/pinching, a stationary open palm, an open-palm wave overlapping
   the Target, or the same wave before cooldown ends.

Pass when:

- Either hand can Reveal the Target only after the cooldown and only with the
  separated, deliberate open-palm wave.
- Reveal restores the Target at its current tracked location over about 250 ms, not
  at the original Lasso location.
- On completion, Target identity/tracking is cleared and a fresh Lasso can start.
- Debug Mode shows Vanish lifecycle `vanished` → `revealing` → `revealed`, along with
  cooldown, per-hand open/separated evidence, amplitude, and direction reversals.
- The false-trigger cases do not change the Vanish lifecycle or make the Target
  reappear.

### M17 — Repeat the complete interaction

1. Run this sequence twice without relaunching: calibrate → acquire/track → Vanish →
   Reveal → fresh Lasso.
2. Press `r`, capture a new Clean Plate after changing a harmless background prop,
   and run the sequence once more.
3. Press `q`, review the terminal summary, then relaunch once.

Pass when every cycle remains responsive, starts from the expected idle interaction
state, uses the newly accepted Clean Plate after Reset, and releases the camera cleanly
for the relaunch.

### M18 — End Vanish safely on Tracking Loss

1. With the Target Vanished, completely cover it with an opaque card or otherwise
   cause a brief complete occlusion for less than 0.5 seconds. Return the Target to
   the same visible position.
2. Repeat, but keep it fully occluded for longer than 0.5 seconds. Then bring it back
   into view without drawing another Lasso.
3. On another attempt, move the Target to a frame edge and fully out of the frame.
   Inspect Debug Mode for each case.

Pass when:

- During the brief occlusion, the display presents the raw camera frame rather than
  erasing an uncertain or expanding region. Returning within the grace window resumes
  the same Vanish without switching to another object.
- Prolonged occlusion and frame exit immediately end the active Vanish, restore the
  raw view, and display `Tracking lost — lasso again`.
- Debug Mode shows the 500 ms grace countdown during uncertainty and records a
  Tracking Loss reason after the terminal case.
- After Tracking Loss, the Clean Plate remains accepted but Target temporal state is
  clear. Returning the Target does not automatically reacquire or Vanish it: perform
  a new Lasso and validated acquisition before another Vanish can begin.

### M19 — Sustain bounded live Vanish performance

1. Choose a new report path and run
   `.venv/bin/run-camera --camera 0 --report /tmp/invis-rune-vanish-30s.json`.
2. Calibrate, acquire the Target, wait for Vanish, then keep it moving gently for at
   least 30 seconds. Include a short Reveal and a second Vanish if practical; do not
   intentionally occlude it for more than 0.5 seconds during the measured portion.
3. Turn on Debug Mode for the beginning and end of the run. Make several sharp hand
   movements away from the Target, then quit and inspect the JSON report.
4. For the soak gate, repeat with a fresh report path for five minutes. Note peak
   process memory and growth from the report at the end; never reuse a report path
   because the command refuses overwrites.

Pass when:

- Debug Mode continues to update p50/p95 capture-to-display, temporal-inference, and
  composition timings, along with capture/processing/display/hand/tracking drops. The
  window accepts input and Capture does not visibly stall while the Target is Vanished
  or Revealed.
- The 30-second report records at least `15` displayed FPS and p95
  `capture_to_display_ms` at or below `150`. Values must not trend upward from the
  beginning to the end of the run. The dissolve and Reveal remain about 250 ms rather
  than waiting behind tracking work.
- The JSON has `stage_timings`, `displayed_fps`, `dropped_frames`, and `memory` with
  p50/p95/maximum timing values. Non-zero drops are allowed and expected when work is
  superseded; delayed frames must never surface later as a delayed Vanish.
- If Tracking Loss occurs during overload, the raw live view and
  `Tracking lost — lasso again` win over a delayed or speculative replacement.
- Across the five-minute soak, process memory, Debug Mode counters, and perceived
  latency remain bounded rather than rising continuously. Record a failure with the
  report and time of onset; the report is evidence, not a claim that an unmeasured M2
  has passed the gate.

### M20 — Record a private development fixture deliberately

1. Confirm that `local-recordings/` is ignored by Git with `git check-ignore -v
   local-recordings/fixture-check`.
2. Start a fresh session with
   `.venv/bin/run-camera --camera 0 --record-fixture local-recordings/manual-ticket-16`.
   Do not use a directory that already exists.
3. Before calibration, toggle Debug Mode once. Verify that the red `RECORDING
   DEVELOPMENT FIXTURE` banner stays visible in Presentation Mode and Debug Mode.
4. Capture an accepted Clean Plate, then make a few normal camera movements, issue a
   Reset, capture a second accepted Clean Plate, and quit normally with `q`.
5. Inspect `local-recordings/manual-ticket-16/development-recording.json`. Check that
   the listed raw PNG frames open, their frame IDs and `captured_at_ns` values increase,
   command timings include Capture, Reset, and Quit, and two Clean Plate PNG files are
   listed. Confirm there are no masks or rendered-video files.
6. Start and quit a normal `.venv/bin/run-camera --camera 0` session separately.
   Confirm it creates no new directory or camera-image file under `local-recordings/`.
7. Attempt a curation command without `--confirm-consent`; it must fail without a
   destination. Only for a fixture that has the required consent, repeat with
   `--confirm-consent` and a fresh local destination; it must copy only then.

Pass when:

- Fixture recording never starts unless the explicit `--record-fixture` option is
  given, and its presentation/debug indicator remains visible for the full session.
- A clean quit produces timestamped raw inputs, each accepted Clean Plate, and only
  the metadata needed for replay in the chosen Git-ignored local directory. Recording
  never uploads or synchronizes data.
- Reports remain opt-in and numerical-only unless fixture recording was independently
  requested. Ordinary launch, calibration, Reset, Vanish, Reveal, Tracking Loss, and
  quit produce no imagery files.
- Shared-fixture curation is impossible without the distinct consent-confirmed command.

### M21 — Complete the 12-trial basic acceptance matrix

1. Prepare two fixed, contrasting Calibrated Scenes. For each one, keep the camera
   position, lighting, and persistent background elements fixed for that scene. Name
   them consistently, for example `light-detailed` and `dark-minimal`.
2. Review `docs/basic-trial-assessment.example.json` before each trial. It is the
   post-session operator checklist; the command asks these questions only after the
   live run ends. For every pair, enter the same two scene labels when prompted, which
   records one explicit operator confirmation that the pair is contrasting.
3. Run the following command for each Target/scene pair, changing the Target and
   scene but keeping the same acceptance-report path:

   ```bash
   .venv/bin/run-basic-acceptance \
     --target mug \
     --scene light-detailed \
     --report /tmp/invis-rune-basic-acceptance.json
   ```

4. In every run: capture a Clean Plate, use either hand to draw a valid Lasso, wait
   for validated acquisition and temporal lock, slowly move the Vanished Target, and
   make the deliberate Reveal Gesture away from it. Observe two hands at some point
   and keep Debug Mode off for the judged performance.
5. After quitting, answer only what happened in that trial. Mark a blocker `yes` for
   recognizable Target residue after stabilization, wrong-object reacquisition, severe
   hand, Calibrated Scene, or unrelated-region erasure, crash/deadlock, growing delay,
   any silent download, normal-operation image persistence, or a static fallback.
   Shadows and reflections are not Target-residue failures.
6. Inspect the cumulative report after each command. It must contain the exact
   measurements for that run: capture-to-display p50/p95, tracker-inference p50/p95,
   displayed FPS, drop counters, peak memory, acquisition retries, Tracking Loss
   count, and the pass/fail reason. It must contain no raw frame, mask, or video data.
   A numerical report is retained independently; add `--record-fixture` only if an
   explicitly opted-in private development fixture is needed.
7. If any trial fails, leave the report in place. Correct the underlying behavior and
   rerun that same Target/scene combination with a new honest assessment. The prior
   attempt remains in the report history and only the latest result is considered
   current.

Use this grid while performing the matrix. Replace the example scene labels with
the exact pair entered in the report; do not mix scene names between commands.

| Target | Scene A: __________ | Scene B: __________ |
| --- | --- | --- |
| Mug | ☐ pass / ☐ fail | ☐ pass / ☐ fail |
| Hardcover book | ☐ pass / ☐ fail | ☐ pass / ☐ fail |
| Cereal box | ☐ pass / ☐ fail | ☐ pass / ☐ fail |
| Opaque bottle | ☐ pass / ☐ fail | ☐ pass / ☐ fail |
| Ball | ☐ pass / ☐ fail | ☐ pass / ☐ fail |
| Remote control | ☐ pass / ☐ fail | ☐ pass / ☐ fail |

Before accepting each cell as a pass, verify all of the following rather than
relying only on the command exit code:

- The run was live on camera `0`, with the selected temporal backend, two-hand
  observation, compositor, display, and Presentation Mode.
- Clean Plate capture, valid Lasso, validated acquisition, slow supported movement,
  Vanish, and Reveal at the Target's current position all occurred.
- No release blocker occurred: recognizable Target residue, wrong Target
  reacquisition, severe hand/Calibrated Scene/unrelated-region erasure,
  crash/deadlock, growing delay, silent download, normal-operation image retention,
  or static fallback. Shadows and reflections alone are allowed.
- The cumulative JSON contains non-null measurements for capture-to-display p50/p95,
  tracker-inference p50/p95, displayed FPS, dropped-frame counts, peak memory,
  acquisition retries, and Tracking Loss count, with no camera imagery.

Pass when the report status is `complete`, with two named contrasting scenes and all
12 current combinations passing. A command returning `1` with `Matrix status:
blocked` is expected until that final condition holds. Do not declare Ticket 18
complete from a partial matrix or from an unmeasured replay.

### M22 — Complete stress acceptance and prepare the demo

1. Complete M21 first. Keep its complete basic report as `/tmp/invis-rune-basic-acceptance.json`.
   Use the same two Calibrated Scene labels for all of the following stress trials.
2. Repeat all 12 Target/scene cells with:

   ```bash
   .venv/bin/run-stress-acceptance \
     --target mug \
     --scene light-detailed \
     --basic-report /tmp/invis-rune-basic-acceptance.json \
     --report /tmp/invis-rune-final-acceptance.json
   ```

3. In every trial, complete Clean Plate capture, a valid Lasso, validated acquisition,
   Vanish, and Reveal at the current Target position. Across the 12 trials, distribute
   all five stress conditions: fast translation, rotation, apparent-scale change,
   complete occlusion of more than zero and no more than 0.5 seconds, and motion near
   the frame boundary. Mark each condition only in the trial where it really occurred.
4. For every Tracking Loss, verify the raw view returns and `Tracking lost — lasso
   again` requires a new Lasso. Do not count it as a passing no-loss trial. At least
   10 of the 12 current stress trials must complete without Tracking Loss.
5. Designate at least one passing stress trial as the performance measurement. Keep it
   active for at least 30 seconds at 1280 × 720, then enter the measured duration.
   The report must show at least 15 displayed FPS and p95 capture-to-display at or
   below 150 ms.
6. Designate a passing stress trial as a five-minute soak (it can also be the
   performance trial). Observe the beginning and end in Debug Mode, then enter at
   least 300 seconds. Confirm no growing delay, unbounded memory, crash/deadlock, or
   camera/model-worker leak after quit.
7. During a separate short demo rehearsal, confirm Presentation Mode contains only
   calibration, Lasso, acquisition, Vanish, Reveal, retry, and Tracking Loss feedback.
   Confirm Debug Mode exposes effective configuration, hands, Lasso, prompts, masks,
   lifecycle states, backend/inference resolution, timing, drop counters, and any
   rejection or Tracking Loss reason.
8. Inspect `/tmp/invis-rune-final-acceptance.json`. It must contain both basic and
   stress matrices, all previous attempts, numerical metrics and explicit blockers,
   but no raw frames, masks, or video. Failed cells remain current until honestly
   rerun and corrected.

Use this suggested worksheet before starting. It guarantees the five required stress
conditions are covered while reserving explicit cells for the two time-based gates.
You may move a condition to a different cell, but update the worksheet and the
post-run answers honestly.

| Target | Scene A | Scene B |
| --- | --- | --- |
| Mug | Fast translation; **30-second measurement** ☐ | Rotation ☐ |
| Hardcover book | Apparent-scale change ☐ | Complete occlusion `>0` and `≤0.5 s` ☐ |
| Cereal box | Near-frame-boundary motion ☐ | Fast translation + rotation ☐ |
| Opaque bottle | Apparent-scale change + near boundary ☐ | Brief complete occlusion ☐ |
| Ball | Rotation ☐ | Apparent-scale change ☐ |
| Remote control | Fast translation + near boundary ☐ | **Five-minute soak** ☐ |

For a cell containing complete occlusion, enter the longest observed duration in
seconds after quit. If Tracking Loss happens, confirm the safe raw view and new-Lasso
behavior, draw that new Lasso, and finish acquisition → Vanish → Reveal before ending
the same trial. That cell does not count toward the required 10 no-Tracking-Loss
completions.

Pass when the final report says `status: ready`. A `blocked` result is the required
outcome whenever any basic/stress matrix cell, condition-coverage, safety/privacy,
30-second performance, or five-minute soak gate is unmet. Do not claim v1 readiness
from a replay, a partial matrix, or an unmeasured physical run.

## Go/no-go decision

Declare the v1 prototype ready only when M01–M22 pass and the automated baseline is
green. Log
any failure with its test ID, terminal output, a photo/screenshot if useful, and Debug
Mode measurements.

Do not treat this as a performance certification beyond the observed test hardware.
The retained Ticket 03 evidence shows the fastest supported live tracker at 9.7
displayed FPS, below the 15 FPS product gate. Record the actual displayed performance
and any tracking failures rather than accepting a visually laggy or unstable demo.
