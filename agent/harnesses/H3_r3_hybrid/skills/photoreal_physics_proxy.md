# Photoreal motion with a deterministic physics proxy

Use this workflow when the output must look photographic while a physical quantity or object motion must remain controlled. A hand-built Blender scene is useful for geometry and timing but can look diagrammatic; unconstrained generation can look natural while violating measured motion. Separate those responsibilities.

1. Convert the requested motion into a coordinate-and-time table before rendering. State initial conditions, units, sample times, expected position/velocity/angle, and tolerances. Derive equations from the stated conditions; do not add an invented pause, impact, or braking phase.
2. Build a deterministic proxy for object position, camera framing, occlusion, and timing. Use it to validate that the motion is continuous and lands where required. If supplied geometry exists, retain it in the actual render path and measure against its coordinate frame.
3. For natural appearance, use a reference-conditioned `dit-tool` video workflow, with the proxy or suitable frames as visual conditioning where supported. Do not use locally drawn geometry as a substitute for required real material appearance.
4. Keep exact trajectories and simple overlays deterministic when possible. Align generated appearance to the proxy by a documented coordinate/time map; avoid letting the generated layer move labels or measured objects independently.
5. Inspect a decoded sequence at early, middle, late, and transition frames. Track the relevant object center/edge in each sample, compare with the predicted positions, and inspect native-size contact/shadow/occlusion regions.

If no reference-conditioned route can meet the visual requirement, preserve the measured geometry and disclose the approximation in the artifact review rather than silently presenting an illustrative result as physical.
