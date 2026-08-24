# 02 — Propagate a supplied Target mask through recorded frames

**What to build:** Demonstrate that EdgeTAM can accept a supplied binary mask for one Target, propagate that Target through recorded movement, and return aligned full-frame masks through the application-owned temporal segmenter boundary.

**Blocked by:** 01 — Install and verify EdgeTAM assets.

**Status:** ready-for-agent

- [ ] A recorded frame source supplies timestamped frames and a valid initial binary Target mask without requiring the future Lasso interaction.
- [ ] The EdgeTAM adapter implements the application-owned proposal, initialization, tracking, and reset contract without leaking backend-specific tensors or predictor types to callers.
- [ ] Returned results include Target identity, source frame identity, capture timestamp, a full-frame mask, backend quality information when available, and inference duration.
- [ ] A visible overlay demonstrates that the mask follows the same Target during translation, rotation, and apparent scale change rather than remaining at its starting location.
- [ ] Two representative opaque Targets are exercised, including a full occlusion lasting no more than 0.5 seconds.
- [ ] Masks remain aligned after resizing between model-native and canonical frame coordinates.
- [ ] Reset clears temporal memory so a subsequent Target run does not inherit the previous identity or mask.
- [ ] Contract tests exercise the adapter through application-owned values and observable results rather than EdgeTAM internals.
- [ ] The run shuts down cleanly and releases model resources without writing source frames during normal execution.
