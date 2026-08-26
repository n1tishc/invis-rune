# 13 — Reveal the Target intentionally

**What to build:** Let either hand intentionally Reveal the sole vanished Target with an open-palm side-to-side gesture away from it, restoring the Target at its current tracked position without false triggers from ordinary handling.

**Blocked by:** 11 — Vanish a moving Target.

**Status:** done

- [x] Reveal recognition is enabled only while the Target lifecycle is Vanished and after the configured post-Vanish cooldown.
- [x] Either observed hand can request Reveal without becoming a spatially aimed or Target-specific controller.
- [x] A valid Reveal Gesture requires an open palm, sufficient side-to-side amplitude, the configured direction reversals, and separation from the current Target mask.
- [x] Ordinary Target translation, gripping, pinching, and an open palm held still do not trigger Reveal.
- [x] A valid gesture emits a public Reveal request for the active Target identity.
- [x] Reveal restores the raw Target at its current tracked location over a non-blocking deterministic 250 ms transition.
- [x] Completion clears the Target session and temporal segmenter so a later Lasso starts cleanly.
- [x] Presentation Mode shows only the intended transition; Debug Mode exposes gesture evidence, cooldown, separation, and lifecycle state.
- [x] Coordinator tests cover either hand, false-trigger cases, cooldown, Target overlap, current-position restoration, transition timing, and cleanup.
