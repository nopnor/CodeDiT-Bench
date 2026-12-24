# Photoreal footage with exact HUD graphics

Use this workflow when the scene should have natural photographic texture but telemetry, labels, or a timer must be crisp and exact.

1. Plan separate layers: base footage, any scene-anchored elements, and screen-space HUD. Fix the output resolution, frame rate, duration, and timebase before generation.
2. Use a suitable `dit-tool` reference-conditioned video workflow for the photographic layer. Keep prompts focused on scene, camera, and material behavior; avoid asking generation to render small exact text.
3. Render HUD elements deterministically at final resolution. Specify literal strings, units, decimal precision, placement, contrast, margins, and timer mapping from frame index to displayed time. Use one shared frame clock for all layers.
4. Composite in a consistent color/alpha space. Check that text remains within safe margins and that important scene content does not collide with it. For scene-attached graphics, use a tracked transform; for screen-space UI, keep coordinates fixed.
5. Review native-size crops of the smallest text and the scene/HUD boundary at early, middle, and late frames. Check timer values on exact boundary frames and confirm the footage does not visibly jump beneath a stationary overlay.
6. Decode and inspect the final encoded file. A readable HUD over an unrelated or visibly discontinuous base does not pass.
