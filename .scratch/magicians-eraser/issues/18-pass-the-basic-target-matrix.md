# 18 — Pass the 12 basic acceptance trials

**What to build:** Demonstrate the complete Magician's Eraser experience with every agreed basic Target and Calibrated Scene combination, recording objective results and refusing completion when any release blocker appears.

**Blocked by:** 17 — Replay complete illusion flows deterministically.

**Status:** ready-for-agent

- [ ] The acceptance runner records results for a mug, hardcover book, cereal box, opaque bottle, ball, and remote control against two contrasting Calibrated Scenes.
- [ ] All 12 trials complete Clean Plate capture, Lasso, validated acquisition, slow supported movement, Vanish, and Reveal at the current Target position.
- [ ] Every trial uses the live M2 webcam, selected temporal backend, two-hand observation, compositor, display, and normal Presentation Mode behavior.
- [ ] The report records pass/fail reason, capture-to-display p50/p95, displayed FPS, tracker inference p50/p95, dropped frames, peak memory, acquisition retries, Tracking Loss count, and severe unrelated-region erasure.
- [ ] Recognizable Target residue after stabilization, wrong-object reacquisition, severe hand or Calibrated Scene erasure, crash, deadlock, growing delay, silent asset download, normal-operation image persistence, or static fallback fails the run.
- [ ] Shadows and reflections are not counted as Target-removal failures, consistent with the product contract.
- [ ] Video is retained only when explicit development recording was enabled; the numerical acceptance report is retained independently.
- [ ] A failed combination remains reported as failed until corrected and rerun; completion cannot be declared from a partial matrix.
- [ ] All 12 basic combinations pass before this ticket is complete.
