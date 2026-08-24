# 10 — Assign and temporally track one Target identity

**What to build:** Assign the accepted physical instance a Target identity, initialize temporal state from its validated mask, and visibly follow that same instance across frames while the performer waits for a reliable lock.

**Blocked by:** 09 — Build a validated Target mask from the Lasso.

**Status:** ready-for-agent

- [ ] Every accepted Target receives an identity included in initialization, mask results, and public Target lifecycle events.
- [ ] Runtime capacity remains one Target; a second Lasso cannot initialize another Target while one is active.
- [ ] The selected temporal segmenter initializes only from the validated pixel mask and returns timestamped masks in canonical frame coordinates.
- [ ] Presentation Mode tells the performer to keep the Target stationary until temporal initialization completes.
- [ ] Debug Mode displays the Target identity, backend, source frame identity, mask, backend quality signal, and inference timing.
- [ ] Tracking follows the selected physical instance during initial motion and does not switch to a similar nearby object in the recorded scenario.
- [ ] A mask result is applied only to its corresponding frame; stale or unrelated Target results are rejected.
- [ ] Initialization failure clears partial temporal state, keeps the object visible, and returns the performer to a new Lasso attempt.
- [ ] Reset clears Target identity and temporal state without affecting the ability to acquire a later Target.
- [ ] Coordinator and adapter-contract tests assert observable identity preservation, result correlation, failure cleanup, and single-Target capacity.
