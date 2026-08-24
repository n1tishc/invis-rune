# 17 — Replay complete illusion flows deterministically

**What to build:** Exercise the complete application coordinator deterministically with recorded camera frames and scripted interaction, then verify rendered behavior, public events, messages, metrics, privacy, and cleanup without depending on a physical performance.

**Blocked by:** 12 — Preserve visible hands during Vanish; 13 — Reveal the Target intentionally; 14 — End Vanish safely on Tracking Loss; 15 — Keep Vanish latency and memory bounded; 16 — Record development fixtures explicitly and privately.

**Status:** ready-for-agent

- [ ] The replay seam supplies recorded frames, monotonic time, key input, hand observations, and temporal segmenter results to the same coordinator used by the live application.
- [ ] Replay observes composed frames, public lifecycle events, Presentation and Debug feedback, numerical metrics, persistence effects, and resource cleanup.
- [ ] Tests cover accepted and rejected Clean Plate capture, Reset, valid and invalid Lasso, Controlling Hand ownership, acquisition acceptance and retry, moving Vanish, visible-hand preservation, intentional Reveal, and Reveal false triggers.
- [ ] Tests cover brief occlusion recovery, prolonged occlusion Tracking Loss, full frame exit, similar-object identity preservation, stale observations, stale masks, and bounded dropping with a slow tracker.
- [ ] Real selected-backend fixture runs cover translation, rotation, apparent scale change, brief hand occlusion, a hand in front of the Target, and two similar objects.
- [ ] Missing or corrupt model assets produce the clear startup behavior established by setup rather than a download attempt.
- [ ] Normal replay and live defaults are verified not to persist camera imagery; explicit fixture recording remains separately controlled.
- [ ] Assertions target rendered output, public events, user messages, reports, and files rather than private state fields, internal call order, or backend tensor shapes.
- [ ] Repeated deterministic runs produce equivalent lifecycle outcomes and metrics within documented timing tolerances.
- [ ] Reset and quit tests verify complete temporal, worker, display, and recording cleanup.
