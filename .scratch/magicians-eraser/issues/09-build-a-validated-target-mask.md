# 09 — Build a validated Target mask from the Lasso

**What to build:** Turn the performer's Lasso into meaningful segmentation prompts, accept a stable pixel-accurate Target mask when it is safe, and otherwise leave the object visible with a clear request to try again.

**Blocked by:** 08 — Draw and validate a Controlling Hand Lasso.

**Status:** ready-for-agent

- [ ] The Lasso polygon defines the allowed Target region and contributes geometry beyond a bounding rectangle.
- [ ] Prompt construction derives a tight box, positive points from deep inside the Lasso, and negative points immediately outside its boundary.
- [ ] Candidate masks are requested through the application-owned temporal segmenter boundary.
- [ ] Candidate selection checks Lasso containment, plausible relative area, frame-edge contact, connected-component sanity, visible-hand overlap, and stability across initial stationary frames.
- [ ] The Target must remain stationary and unobstructed while the initial mask is evaluated.
- [ ] An accepted candidate is visibly previewed and emits the public Target-acquisition input needed by the next slice.
- [ ] If no candidate passes, the object remains fully visible, “Try the lasso again” is shown, and the Lasso lifecycle returns to idle.
- [ ] A box, Lasso polygon, fixed mask, or GrabCut result is never substituted for a rejected pixel mask.
- [ ] Debug Mode shows prompt points, allowed region, candidate and accepted masks, stability evidence, and rejection reasons.
- [ ] Tests demonstrate that changing the Lasso geometry changes the prompts and can change candidate acceptance.
