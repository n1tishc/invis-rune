# 15 — Keep Vanish latency and memory bounded

**What to build:** Keep the live Vanish responsive when tracking is slower than capture by discarding stale work, correlating results precisely, and exposing enough measurements to enforce the agreed M2 frame-rate, latency, and memory gates.

**Blocked by:** 11 — Vanish a moving Target.

**Status:** ready-for-agent

- [ ] Capture, temporal inference, composition, and display use bounded latest-value communication with no unbounded queue.
- [ ] Superseded unprocessed frames are discarded and counted rather than presented later.
- [ ] Hand observations and Target masks are applied only when their timestamps and frame identities are valid for the composed output.
- [ ] A deliberately slow tracker demonstrates bounded delay and stale-result rejection through the coordinator seam.
- [ ] A 30-second live Vanish at 1280 × 720 sustains at least 15 displayed FPS on the tested M2.
- [ ] Capture-to-display latency during that run is at or below 150 ms at p95 and does not rise steadily over time.
- [ ] The 250 ms Vanish and Reveal transitions remain time-correct without blocking input or capture under load.
- [ ] A five-minute soak shows no unbounded process, frame-buffer, or temporal-state memory growth.
- [ ] Debug Mode and the machine-readable report expose p50/p95 stage timing, displayed FPS, dropped-frame counts, and peak memory.
- [ ] If uncertainty caused by dropped work makes replacement unsafe, the application prefers Tracking Loss over delayed or speculative erasure.
