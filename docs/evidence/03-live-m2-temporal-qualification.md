# Ticket 03 — live M2 temporal qualification evidence

Status: blocked — no supported backend meets the live M2 performance gate

Performance was measured first because a backend that cannot display 15 FPS cannot
qualify regardless of later mask-quality results. Both supported candidates failed
that unconditional gate, so the trial stopped before the five-minute soak and second
physical Target rather than spending additional operator time on a foreclosed
decision.

## Fixed inputs

- Host: Apple Silicon `arm64`, macOS 26.5.1.
- Runtime: CPython 3.12.6, PyTorch 2.7.1, MPS built and available outside the test
  sandbox.
- Backend: EdgeTAM revision
  `7711e012a30a2402c4eaab637bdb00a521302c91`.
- Checkpoint SHA-256:
  `ed2d4850b8792c239689b043c47046ec239b6e808a3d9b6ae676c803fd8780df`.
- Camera 0 was observed at 1920 × 1080 during the boundary probe and at the requested
  1280 × 720 during corrected trials; canonical display remained 1280 × 720.
- All checks ran with `HF_HUB_OFFLINE=1`; no model download occurred.

## Incremental MPS measurements

On 2026-08-24, application-owned in-memory frames exercised the pinned checkpoint
through the same incremental runtime used by the webcam command. These short runs
are engineering evidence, not live qualification reports.

| Internal resolution | Warm initialization | Early tracking | Warm tracking | Result |
|---|---:|---:|---:|---|
| 1024 × 1024 | 9515.8 ms | 2845.6 ms | 185.5 ms | Functionally aligned; no 15 FPS headroom |
| 768 × 768 | 1198.6 ms | not measured in the short shape check | not measured | Model shape and supplied mask initialize on MPS |
| 512 × 512 | 1409.9 ms | 462.9/137.3 ms | 72.2 ms | Functional, requiring live measurement |

A separate 22-frame 512 × 512 run continued tracking after crossing the temporal
retention boundary. Retained temporal frames rose to 16 and then remained at 16;
later measured inference samples were 70.9, 74.7, and 50.9 ms. Full-frame output
masks remained aligned with the moving synthetic Target. This proves bounded model
state for the implemented loop, not the required five-minute process-memory soak.

## Corrected live performance gate

The operator supplied an in-memory mouse-traced Target seed for a Rubik's cube. Two
measurement defects were found and removed before accepting evidence: selection time
was initially included in the smoke duration, and the camera was initially consumed
synchronously. The accepted runner continuously drains the camera into a capacity-one
latest-frame slot, timestamps frames at capture, discards superseded input, and records
the drop count. Earlier serialized-camera numbers are discarded. The two accepted
runs are sufficient because 256 × 256 is EdgeTAM's fastest supported setting and SAM
2.1 Tiny is the specified fallback.

| Backend | Internal resolution | Displayed FPS | p95 inference | p95 end-to-end | Dropped capture | Gate |
|---|---:|---:|---:|---:|---:|---|
| EdgeTAM MPS | 256 × 256 | 9.7 | 94.4 ms | 142.0 ms | 127 | blocked |
| SAM 2.1 Tiny MPS | 1024 × 1024 | 1.1 | 424.7 ms | 489.2 ms | 161 | blocked |

The fastest result is 9.7 FPS, 35% below the required 15 FPS. SAM 2.1 Tiny is
substantially slower. These short performance runs are sufficient to reject both
candidates; a five-minute soak can reveal growth but cannot turn either measured
throughput into 15 FPS.

## Candidate-order decision

EdgeTAM Core ML is not a contained temporal candidate at the pinned revision. The
[official export workflow](https://github.com/facebookresearch/EdgeTAM/blob/7711e012a30a2402c4eaab637bdb00a521302c91/tools/README.md#coreml-export-for-iosmacos-deployment)
exports image encoder, prompt encoder, and mask decoder components, but no video
predictor, memory attention, or incremental temporal-state component. Preserving the
required Target memory would therefore create a separate integration project, so
Core ML is not inserted into this ticket's candidate sequence.

SAM 2.1 Tiny was evaluated only after the fastest supported EdgeTAM resolution missed
the performance gate. Its official checkpoint is pinned by SHA-256 and its configuration
comes from immutable official SAM 2 revision
`2b90b9f5ceec907a1c18123530e92e794ad901a4`. The live result also failed decisively.
Both candidates execute through the pinned EdgeTAM temporal runtime revision listed
under fixed inputs.

## Decision

No backend is selected. The moving-Target experience is blocked on the tested M2
under the confirmed 15 FPS contract. The extended two-Target motion matrix and
five-minute soak were intentionally not run after this earlier gate failed. Per ADR
0005, the implementation contains no fixed mask, box, polygon, or GrabCut erasure
substitute. Resuming later tickets requires an explicit hardware, performance-gate,
or backend decision.

Acquisition retries and severe unrelated-region erasure are explicitly `null` in the
machine-readable artifact because the run stopped at the unconditional performance
gate. No completed inference result was superseded, so dropped inference frames are
zero; stale capture drops are reported per trial.
