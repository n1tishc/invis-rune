# Ticket 02 — recorded EdgeTAM propagation evidence

Recorded on 2026-08-24 with CPython 3.12.6, the pinned EdgeTAM revision and
checkpoint, and `HF_HUB_OFFLINE=1`. This is functional CPU evidence for the recorded
adapter, not the live M2 performance qualification owned by Ticket 03.

Two deterministic opaque development Targets, a hardcover book silhouette and an
opaque mug silhouette, were replayed for six 240 × 160 frames each. Across each
sequence the Target translated, rotated, and changed apparent scale. Frame 3 fully
occluded the Target for 250 ms, after which it reappeared at its next position.

The explicit overlay command completed both sequences, emitted six full-frame PNG
overlays and one numerical JSON report per sequence, and left every source file
unchanged. Visual inspection showed that the overlay moved with each Target, became
empty during full occlusion, and recovered on the following frame rather than
remaining at the starting position.

Because these fixtures have deterministic visible masks, alignment could also be
checked numerically. Non-occluded mask IoU against that independent truth was
0.982–1.000 for the book and 0.974–1.000 for the mug. EdgeTAM returned an empty mask
during the 250 ms full occlusion for both Targets and a non-empty aligned mask on the
next frame. CPU inference totaled 3292.1 ms for the six-frame book sequence and
3264.3 ms for the six-frame mug sequence; these timings are deliberately not used to
claim the 15 FPS or 150 ms live gates.

The real proposal path was also exercised offline on the initial book frame. It
returned three application-owned full-frame `(160, 240)` candidates with EdgeTAM
quality values 0.662, 0.896, and 0.847. No backend tensor or predictor crossed the
adapter boundary.
