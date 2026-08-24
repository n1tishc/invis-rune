# 01 — Install and verify EdgeTAM assets

**What to build:** Give the operator one explicit, repeatable way to prepare the pinned Python environment and requested EdgeTAM assets, then confirm before launch whether the machine is ready. Missing or corrupt assets must produce corrective guidance rather than a surprise download.

**Blocked by:** None — can start immediately.

**Status:** ready-for-agent

- [ ] The tested Python 3.12 patch version and all initially required dependencies are pinned reproducibly, using immutable revisions where no suitable release exists.
- [ ] The setup command downloads only the requested backend assets from pinned locations and verifies each checksum before declaring success.
- [ ] Setup reports the expected download size, installed location, and resulting disk usage.
- [ ] Re-running setup with valid existing assets is safe and does not redownload or corrupt them.
- [ ] Missing and checksum-invalid assets are distinguished and reported with an actionable recovery command.
- [ ] Application preflight never downloads model weights and exits clearly when required assets are unavailable.
- [ ] Model assets are stored locally outside version control, and setup performs no upload or cloud inference.
- [ ] Automated checks cover successful, missing, repeat, and checksum-failure setup behavior without relying on network access during the test.
