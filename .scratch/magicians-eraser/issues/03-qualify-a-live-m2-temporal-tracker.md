# 03 — Qualify a temporal tracker on the live M2 pipeline

**What to build:** Run mask-seeded Target propagation against the actual M2 webcam pipeline, measure its live behavior, and select the first viable temporal backend in the agreed candidate order. If no candidate has a credible path to the product gates, publish the measured blocker and stop.

**Blocked by:** 02 — Propagate a supplied Target mask through recorded frames.

**Status:** ready-for-agent

- [ ] A supplied binary mask can initialize one Target from live timestamped webcam frames and drive an aligned live overlay.
- [ ] EdgeTAM on PyTorch MPS is measured first at the planned internal resolution and then at lower internal resolutions when required.
- [ ] EdgeTAM Core ML is considered only when it can preserve the required temporal state without creating a separate integration project.
- [ ] SAM 2.1 Tiny on PyTorch MPS is evaluated only if EdgeTAM misses the Phase 0 quality or performance gate.
- [ ] Translation, rotation, scale change, and an occlusion no longer than 0.5 seconds are exercised with two representative opaque Targets.
- [ ] A machine-readable report records backend and model checksum, environment versions, compute backend, inference resolution, warm-start and steady-state timing, end-to-end timing, displayed FPS, peak memory, validation failures, Tracking Loss count, and fixture or session identity.
- [ ] A five-minute run shows no unbounded temporal-memory or process-memory growth and shuts down cleanly.
- [ ] The selected backend preserves the physical Target instance and demonstrates credible headroom toward 15 displayed FPS and 150 ms p95 end-to-end latency.
- [ ] The winning tested dependency and asset set becomes the pinned default for later tickets.
- [ ] If no candidate qualifies, the report declares the moving-Target experience blocked and no fixed mask, box, polygon, or GrabCut substitute is introduced.
