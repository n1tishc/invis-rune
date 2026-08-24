# 12 — Preserve visible hands during Vanish

**What to build:** Keep currently visible hand pixels intact when a hand passes in front of or grips the vanished Target, without broadly restoring the Target between fingers or pretending to reconstruct body parts hidden behind it.

**Blocked by:** 11 — Vanish a moving Target.

**Status:** ready-for-agent

- [ ] The temporal segmenter's visible Target mask remains the primary occlusion boundary.
- [ ] A conservative protection layer uses narrow finger-bone capsules and a compact palm region derived from current hand landmarks.
- [ ] Protected visible-hand pixels are restored from the raw frame after Clean Plate replacement.
- [ ] The protection layer is feathered and does not use a broad hand convex hull.
- [ ] A hand passing in front of the Target does not develop severe missing regions.
- [ ] A hand gripping the Target does not restore large recognizable Target regions between fingers.
- [ ] Fingers and body parts physically hidden behind the Target are not synthesized or presented as supported behavior.
- [ ] Debug Mode separately visualizes the tracked Target mask, conservative hand-protection mask, and final protected removal mask.
- [ ] Recorded output tests cover hand-in-front, two visible hands, gripping, and no-hand cases and fail on severe unrelated hand erasure.
