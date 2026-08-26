# 14 — End Vanish safely on Tracking Loss

**What to build:** Stop the illusion and restore a safe raw view whenever the application can no longer trust the Target's identity or location, while allowing only a short recovery window for brief complete occlusion.

**Blocked by:** 11 — Vanish a moving Target.

**Status:** done

- [x] Temporal validation detects empty masks, implausible area or motion changes, fragmentation, backend-quality failures, identity uncertainty, and full frame exit.
- [x] A completely occluded Target receives no more than 0.5 seconds of grace measured with monotonic time.
- [x] During uncertain frames, speculative regions are not erased or allowed to spread across the Calibrated Scene.
- [x] Confidence recovery within the grace period may continue the same Target identity without a visible switch to another object.
- [x] Prolonged occlusion, unreliable identity, or full frame exit emits Tracking Loss and ends the active Vanish.
- [x] Tracking Loss restores the raw camera view immediately, using a brief safe fade only while the last confident mask remains applicable.
- [x] Presentation Mode displays “Tracking lost — lasso again,” clears Target temporal state, and returns the Lasso lifecycle to idle while preserving the Clean Plate.
- [x] No automatic reacquisition occurs after Tracking Loss; another Vanish requires a new Lasso and validated acquisition.
- [x] Coordinator tests cover brief recovery, grace expiry, frame exit, similar-object confusion, stale masks, raw-view restoration, message text, and mandatory re-Lasso behavior.
