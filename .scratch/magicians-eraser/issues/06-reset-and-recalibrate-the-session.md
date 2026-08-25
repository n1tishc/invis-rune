# 06 — Reset and recalibrate the session

**What to build:** Let the performer explicitly discard an obsolete Calibrated Scene, return to calibration, and capture a new Clean Plate reliably after a camera, lighting, or scene change.

**Blocked by:** 05 — Capture and confirm a Clean Plate.

**Status:** done

- [x] Pressing `r` while Ready discards the accepted Clean Plate and returns the session to calibration.
- [x] Pressing `r` while already calibrating safely restarts calibration without creating duplicate work or invalid state.
- [x] Reset is represented by a public event owned by the session lifecycle rather than direct mutation from the keyboard handler.
- [x] After Reset, Target interaction remains blocked until a new Clean Plate is explicitly captured and accepted.
- [x] No previous Clean Plate pixels appear after a new calibration succeeds.
- [x] Repeated capture and Reset cycles leave capture, display, metrics, and configuration responsive.
- [x] Presentation Mode explains the required next action after Reset, while Debug Mode exposes the current session state.
- [x] Coordinator tests cover Reset from each currently reachable session state and verify that no silent recalibration occurs.
