# 03 — Prove fixed-camera Clean Plate compositing at 720p

**What to build:** Deliver the first complete Vanish rendering slice without making
it depend on a qualified temporal model. Accept a frozen 1280 × 720 Clean Plate, a
canonical live or fixture frame, and a supplied synthetic or manually animated
Target mask; replace only the masked pixels with aligned Clean Plate pixels. This
ticket proves that diminished-reality compositing is fast, deterministic, and
visually coherent while temporal tracker selection remains a separate blocked gate.

**Blocked by:** 02 — Propagate a supplied Target mask through recorded frames.

**Status:** done

- [x] A small public compositor boundary accepts an immutable live frame, immutable
  Clean Plate, and canonical binary Target mask, and returns an application-owned
  1280 × 720 BGR frame without mutating any input.
- [x] Target pixels are replaced by the corresponding observed Clean Plate pixels;
  no generative inpainting, continuously learned background, fixed box, or polygon
  fill is introduced.
- [x] A configurable, conservative mask expansion and feathered alpha edge removes
  obvious Target-colored fringes while leaving pixels outside the blend region
  unchanged.
- [x] A recorded-fixture demonstration uses a synthetic or manually animated mask
  to show that the vanished region follows mask translation, rotation, and scale
  rather than remaining at its initialization location.
- [x] A stationary-mask demonstration visibly removes one opaque representative
  Target against its matching fixed-camera Clean Plate.
- [x] Clean Plate, frame, and mask coordinate mismatches fail explicitly; the
  compositor never resizes, mirrors, or guesses coordinate transforms internally.
- [x] The Clean Plate is frozen for the run and cannot be updated from frames that
  may contain the Target.
- [x] Numerical evidence records composite p50/p95 latency, effective FPS, peak
  process memory, input resolution, fixture/session identity, and configuration.
- [x] Compositing alone sustains at least 30 FPS at 1280 × 720 on the target M2 and
  shuts down cleanly without unbounded process-memory growth.
- [x] Normal operation retains no camera frames, Clean Plate images, masks, or
  rendered output unless an explicit development-output path is supplied.
- [x] Coordinator-level tests verify aligned replacement, feathering, moving-mask
  behavior, input immutability, deterministic Reset, and clear rejection of invalid
  inputs through public interfaces.
- [x] The existing temporal-tracker blocker remains explicit: this slice does not
  claim moving physical-Target identity, occlusion recovery, hand preservation, or
  end-to-end 15 FPS qualification.
- [x] SAM 3 is not added to the live M2 path. Its official 848M-parameter CUDA
  runtime has no supported Core ML/ANE deployment and supplies masks—not replacement
  pixels. Any SAM 3 comparison is an offline, recorded-video research experiment.

## Prior tracker evidence retained

The earlier Ticket 03 tracker bakeoff remains valid engineering evidence rather than
being erased by this sequencing change. The accepted latest-frame M2 trials reached
9.7 displayed FPS with EdgeTAM at 256 × 256 and 1.1 FPS with SAM 2.1 Tiny at
1024 × 1024, below the required 15 FPS. No temporal backend is selected. See
`docs/evidence/03-m2-tracker-selection.json` and
`docs/evidence/03-live-m2-temporal-qualification.md`.

This ticket intentionally proves the renderer behind a supplied `TargetMask` seam.
A later moving-Target slice may connect a lightweight tracker only after that backend
independently passes the M2 throughput, latency, identity, occlusion, and memory
gates.

## Research basis

- `docs/research/diminished-reality-feasibility.md`
- `docs/research/video-inpainting-reality.md`
- `docs/research/sam3-feasibility.md`
