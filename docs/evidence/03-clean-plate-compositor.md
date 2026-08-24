# Ticket 03 — fixed-camera Clean Plate compositor evidence

Ticket 03's supplied-mask renderer qualified on 2026-08-24 on the local target:

- MacBook Pro `Mac14,9`
- Apple M2 Pro, 10 CPU cores
- 16 GB unified memory
- arm64
- CPython 3.12.6 with the three compositor package pins verified independently of
  the temporal-model stack

The compositor-only soak processed 4,118 canonical 1280 × 720 frames over 30.00
seconds without writing development images. Its fixture supplied geometrically
validated masks for a stationary opaque cube and for translation, rotation, and
scale:

| Measurement | Result | Gate |
| --- | ---: | ---: |
| Effective throughput | 137.2 FPS | at least 30 FPS |
| Composite latency p50 | 7.22 ms | recorded |
| Composite latency p95 | 7.70 ms | recorded |
| Composite latency maximum | 16.64 ms | recorded |
| Peak process RSS | 157,007,872 bytes | recorded |
| Total process RSS growth | 37,715,968 bytes | at most 67,108,864 bytes |
| Second-half process RSS growth | 0 bytes | at most 8,388,608 bytes |

The machine-readable report is
[`03-clean-plate-compositor.json`](03-clean-plate-compositor.json). The exact command
was:

```bash
.venv/bin/python scripts/benchmark_compositor.py \
  --fixture /private/tmp/invis-rune-compositor-rerun.ZXdSsx/fixture \
  --report /private/tmp/invis-rune-compositor-rerun.ZXdSsx/soak-report.json \
  --session-id m2-pro-clean-compositing-soak \
  --iterations 400 \
  --duration-seconds 30
```

A separate explicit-output run wrote four development PNGs. Visual inspection found
an initial fixture defect: thick cube decoration extended beyond its declared mask.
The generator was corrected to clip all Target pixels to that mask, an exact
full-frame equality assertion was added, and all four corrected renders visibly
matched the patterned Clean Plate at their stationary, translated, rotated, and
scaled locations.

This evidence qualifies diminished-reality composition behind a supplied mask only.
It does not select a temporal model or claim physical-Target identity, occlusion
recovery, hand preservation, or end-to-end webcam throughput.
