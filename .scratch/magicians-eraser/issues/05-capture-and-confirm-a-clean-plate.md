# 05 — Capture and confirm a Clean Plate

**What to build:** Let the performer explicitly capture a stable Clean Plate of the fixed Calibrated Scene and receive clear rejection, progress, or confirmation feedback before Target interaction becomes available.

**Blocked by:** 04 — Run a stable mirrored 720p camera session.

**Status:** ready-for-agent

- [ ] The session begins in calibration and prevents Target selection until a Clean Plate has been accepted.
- [ ] Pressing `c` while calibrating captures a configured burst of canonical frames rather than a single arbitrary frame.
- [ ] Burst validation rejects material motion, instability, or other conditions that make the reference unreliable and tells the performer to retry.
- [ ] A successful burst produces a stable representative Clean Plate and emits the public calibration-complete event.
- [ ] Presentation Mode shows concise capture progress and a clear “Calibrated” confirmation without diagnostic overlays.
- [ ] Debug Mode exposes calibration measurements and rejection reasons.
- [ ] The accepted Clean Plate remains frozen and cannot be updated silently by subsequent live foreground frames.
- [ ] The display continues running without blocking while capture and validation occur.
- [ ] Coordinator-level tests assert the visible feedback and public lifecycle events for accepted and rejected captures rather than private calibration implementation details.
