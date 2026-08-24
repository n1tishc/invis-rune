# Magician's Eraser

Magician's Eraser is a camera illusion in which a person selects a physical object and makes it disappear from the displayed scene.

## Language

**Target**:
The one specific physical object selected for the illusion. A Target is opaque, rigid, non-living, and has a visually separable silhouette.
_Avoid_: VanishedObject, selected object, any object

**Lasso**:
A path traced around an object by the Controlling Hand and closed automatically when the pinch is released. A valid Lasso designates that object as the Target.
_Avoid_: Boundary, box, rectangle

**Controlling Hand**:
The hand whose pinch begins the active Lasso. It exclusively controls that Lasso until selection completes or is cancelled.
_Avoid_: Dominant hand, active hand

**Clean Plate**:
A view of the Calibrated Scene captured while no potential Target is present. It represents the real background used by the illusion.
_Avoid_: Running background, generated background

**Calibrated Scene**:
The fixed camera view and persistent background elements represented by the Clean Plate. It must remain unchanged while an illusion is active.
_Avoid_: Background, live background

**Vanish**:
The illusion state in which the Target itself is absent from the displayed scene, including while it moves within the frame. The Target's shadows and reflections may remain visible.
_Avoid_: Delete, remove, hide at the original position

**Reveal**:
The transition that restores the Target at its currently tracked position. For a single Target, Reveal is global rather than spatially aimed.
_Avoid_: Restore at the original position, reveal region

**Reveal Gesture**:
An open-palm side-to-side wave made away from the Target while it is vanished. It globally triggers Reveal for the sole Target.
_Avoid_: Wave over the object, targeted reveal

**Tracking Loss**:
The end of a Vanish caused by losing confidence in the Target's identity or location. The Target returns to view and must be designated with a new Lasso.
_Avoid_: Best guess, silent recovery

**Reset**:
The action that ends any active illusion and returns the experience to Clean Plate capture after the Calibrated Scene changes.
_Avoid_: Background refresh, silent recalibration

**Presentation Mode**:
The default audience-facing view containing only feedback essential to performing the illusion.
_Avoid_: Normal mode, production mode

**Debug Mode**:
An operator-facing view that exposes tracking, segmentation, performance, and gesture diagnostics.
_Avoid_: Developer overlay, verbose mode
