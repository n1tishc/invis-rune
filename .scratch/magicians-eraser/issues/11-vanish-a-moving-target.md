# 11 — Vanish a moving Target

**What to build:** Dissolve the acquired Target into the frozen Clean Plate and keep it completely absent from the displayed scene while that same physical Target moves, rotates, and changes apparent scale.

**Blocked by:** 10 — Assign and temporally track one Target identity.

**Status:** done

- [x] A successful acquisition enters a deterministic 250 ms dissolve without blocking capture, tracking, display, or input.
- [x] The removal mask applies a small configured dilation and feathering so recognizable Target pixels are not left at the edge.
- [x] During Vanish, the compositor replaces the current validated Target region with corresponding pixels from the frozen Clean Plate.
- [x] The accepted Clean Plate is never learned from, updated, or mutated by live foreground frames.
- [x] The same Target remains absent while translating, rotating, and changing apparent scale within the frame.
- [x] Replacement moves with the tracked Target and does not remain fixed at the original Lasso location.
- [x] Target shadows, reflections, and refractions remain outside the replacement mask and are not claimed as removed.
- [x] Presentation Mode shows only the intentional dissolve and essential state feedback; Debug Mode can distinguish raw, validated, expanded, feathered, and composed masks.
- [x] Coordinator replay tests verify transition timing, current-position compositing, complete removal, and Clean Plate immutability through rendered output.
