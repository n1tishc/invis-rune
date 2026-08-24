# 08 — Draw and validate a Controlling Hand Lasso

**What to build:** Let either hand pinch-trace one visible Lasso around an object after calibration, while ensuring the initiating Controlling Hand owns the interaction until a valid auto-closed path completes or is cancelled.

**Blocked by:** 06 — Reset and recalibrate the session; 07 — Observe two hands consistently.

**Status:** ready-for-agent

- [ ] A stable pinch can begin a Lasso only when the session is Ready and the Lasso lifecycle is idle.
- [ ] The hand whose pinch begins the interaction becomes the Controlling Hand for that Lasso.
- [ ] While pinched, normalized index-tip points are distance-resampled and rendered as a smooth visible trail in Presentation Mode.
- [ ] Input from the second hand cannot add points, release, complete, or otherwise hijack the active Lasso.
- [ ] Pinch release joins the final point to the first and produces a canonical polygon mask only when duration, path length, area, and geometric validity pass configured limits.
- [ ] Brief, tiny, short, or self-degenerate paths are rejected with concise retry feedback.
- [ ] Loss of the Controlling Hand and Escape both discard the candidate and return the Lasso lifecycle to idle; hand loss never completes a path.
- [ ] Debug Mode exposes ownership, sampled points, polygon geometry, thresholds, and the rejection reason.
- [ ] Coordinator tests assert public Lasso events, visible feedback, ownership, completion, and cancellation without inspecting private lifecycle fields.
