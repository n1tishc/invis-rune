# 19 — Pass stress acceptance and prepare the demo

**What to build:** Prove the illusion remains useful under the agreed stress conditions, finish the performer and operator experience, and declare the M2 prototype ready only when its measured behavior satisfies the complete v1 contract.

**Blocked by:** 18 — Pass the 12 basic acceptance trials.

**Status:** ready-for-agent

- [ ] Another 12 trials cover the same Target and Calibrated Scene combinations while distributing faster translation, rotation, apparent scale change, complete occlusion no longer than 0.5 seconds, and motion near the frame boundary.
- [ ] At least 10 of 12 stress trials complete without Tracking Loss, while any Tracking Loss that occurs follows the safe raw-view and re-Lasso behavior.
- [ ] The final 30-second performance measurement satisfies at least 15 displayed FPS and no more than 150 ms p95 capture-to-display latency at 1280 × 720.
- [ ] The final five-minute soak shows no growing latency, unbounded memory, crash, deadlock, or leaked camera/model worker.
- [ ] Presentation Mode contains only calibration, Lasso, acquisition, Vanish, Reveal, retry, and Tracking Loss feedback needed for the performance.
- [ ] Debug Mode exposes the effective configuration, hands, Lasso, prompts, masks, lifecycle states, backend, inference resolution, timing, dropped frames, and rejection or loss reasons.
- [ ] Operator guidance documents tested setup, explicit model installation, calibration, supported Target and scene contracts, controls, demo sequence, privacy defaults, recovery behavior, and known limitations.
- [ ] The final acceptance report includes both basic and stress matrices and identifies every release blocker explicitly.
- [ ] If a required performance, safety, privacy, or trial gate remains unmet, the prototype is reported as blocked with measured evidence rather than declared complete.
- [ ] Multiple Targets, camera motion, difficult materials, shadow removal, packaging, additional platforms, and other after-v1 branches remain excluded.
