# Deterministic graphics, typography, and kinematics

Use for explicitly graphic diagrams, technical drawings, CAD animation, and precision layers inside a photographic scene.

- Build a parameter record for dimensions, units, coordinate axes, text, font, and timebase. Use one value-to-position/angle mapping for both scale ticks and indicator. Document whether image y grows down or world y grows up. Test endpoints and an interior value visually before full rendering.
- Measure actual text bounding boxes. Separate labels, units, tick numerals, and moving geometry. Check all required indicator positions and the sweep between them for collisions; do not move a label later when preservation is required. Use `box_collisions` as a coarse check, followed by actual rendered mask/crop review.
- Render vector/3D geometry at sufficient sampling, then downsample once. Preserve aspect ratio when fitting a required size. Reuse provided textures/meshes where required and measure their transforms; never silently replace an asset with a vaguely similar primitive.
- Compute animation from physical time t=i/fps. Use `frame_count_for_duration` to reject nonintegral duration/fps combinations instead of silently rounding, then `frame_times` for sample times. When an endpoint is a progress state rather than physical time, map progress i/(N-1) explicitly (for N>1). Never use this endpoint mapping to alter specified physical acceleration.
- Use `motion_report` on decoded tracked positions and known scale for motion checks. Inspect initial rest, monotonicity where required, acceleration, contact events, and stops separately. Simulator formulas and keyframes are implementation evidence, not output measurements.
- Read text at native delivery scale and inspect after encoding. Check complete expected strings in their intended regions, not just one numeral appearing somewhere on the frame. A valid format, high sharpness, or constant background does not establish task completion.

Pure code is appropriate for a graphic request. For photographic material or organic motion, retain this route for the precision layer and combine it with the matching photographic skill.
