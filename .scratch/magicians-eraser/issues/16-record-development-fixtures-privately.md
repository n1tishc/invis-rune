# 16 — Record development fixtures explicitly and privately

**What to build:** Let a developer intentionally record the Clean Plate and raw local camera input needed for repeatable testing, while making recording unmistakable and proving that normal operation retains no imagery.

**Blocked by:** 06 — Reset and recalibrate the session.

**Status:** ready-for-agent

- [ ] Recording is disabled by default and can begin only through an explicit development command-line option.
- [ ] Presentation and Debug output clearly indicate for the entire session when fixture recording is active.
- [ ] An enabled recording captures the accepted Clean Plate, raw timestamped input, and minimal session metadata required for deterministic replay.
- [ ] Personal recordings are written only to a documented local location excluded from version control by default.
- [ ] Recording performs no upload, telemetry, cloud inference, or background synchronization.
- [ ] Numerical metrics can be saved separately when explicitly requested without forcing frame retention.
- [ ] Normal launch, calibration, Reset, Vanish, Reveal, Tracking Loss, and quit create no raw-frame, mask, Clean Plate, or rendered-video files.
- [ ] Curating a consented fixture into shared test data requires a deliberate operation distinct from ordinary recording.
- [ ] Automated checks assert the visible recording indicator, enabled artifacts, disabled-state non-persistence, and clean closure of recording resources.
