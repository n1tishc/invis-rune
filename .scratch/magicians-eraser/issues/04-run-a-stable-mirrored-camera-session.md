# 04 — Run a stable mirrored 720p camera session

**What to build:** Let an operator launch a local camera session, see a stable mirrored 1280 × 720 view with basic diagnostics, toggle Debug Mode, and quit cleanly while the application keeps processing latency bounded.

**Blocked by:** 03 — Prove fixed-camera Clean Plate compositing at 720p.

**Status:** done

- [x] Launch uses the selected pinned backend environment and a small operational command-line surface backed by centralized typed configuration.
- [x] The selected webcam is requested at 1280 × 720 and the actual dimensions are verified and reported.
- [x] Each frame is mirrored once, assigned a monotonic timestamp and frame identifier, and treated as canonical display coordinates.
- [x] Capture and display communicate through capacity-one latest-value slots, replacing superseded work instead of building an unbounded queue.
- [x] The native display runs on the main thread and remains responsive while background workers operate.
- [x] Presentation Mode is the default; `d` toggles timing, effective configuration, resolution, and dropped-frame diagnostics without changing processing behavior.
- [x] `q` stops capture, workers, display, and selected model resources cleanly.
- [x] Numerical capture, display, and end-to-end timing can be observed without persisting webcam imagery.
- [x] The application coordinator accepts replaceable frame, time, and output boundaries so later tests can drive the same behavior without a physical camera.
- [x] Repeated launch and quit cycles do not leave the camera locked or background workers running.
