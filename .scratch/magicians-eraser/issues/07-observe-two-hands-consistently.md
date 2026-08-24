# 07 — Observe two hands consistently

**What to build:** Observe up to two performer hands asynchronously and expose stable, timestamped pinch and open-palm intent that later Lasso and Reveal interactions can consume without depending on absolute hand size.

**Blocked by:** 04 — Run a stable mirrored 720p camera session.

**Status:** ready-for-agent

- [ ] MediaPipe Hand Landmarker runs in live-stream mode with capacity for two hands and does not block the camera/display loop.
- [ ] Each observation carries the source frame identity, observation timestamp, per-session hand identity where possible, handedness, and normalized landmarks.
- [ ] Pinch distance is normalized to palm scale and uses separate on/off thresholds plus temporal hysteresis.
- [ ] Open-palm classification is exposed for each observed hand without yet triggering Reveal.
- [ ] Observations from older frames or older callbacks are ignored rather than applied to the current view.
- [ ] Behavior remains consistent as the same hand moves toward and away from the camera.
- [ ] Presentation Mode shows no skeleton or raw gesture diagnostics.
- [ ] Debug Mode shows landmarks, handedness, hand identity, normalized pinch ratio, stable pinch state, open-palm state, and callback timing.
- [ ] Scripted coordinator tests verify two-hand identity, hysteresis, scale invariance, hand loss, and stale-callback behavior through public observations.
