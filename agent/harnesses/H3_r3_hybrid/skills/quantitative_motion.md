# Quantitative motion and kinematics

Use this workflow for diagrams, gauges, mechanisms, or object motion whose timing and coordinates matter more than photographic texture.

1. Translate the request into a constraint table: start/end positions, angles, direction, event times, units, tolerances, and any required stationary intervals. Resolve coordinate conventions explicitly.
2. Derive a continuous trajectory from the constraints. For constant acceleration, use the stated initial conditions and acceleration throughout the valid interval; introduce phase changes only when requested or physically implied. Check position and velocity continuity at phase boundaries.
3. Compute positions from absolute time, not accumulated per-frame increments, to avoid drift. Use one camera and one coordinate transform for every frame.
4. Render simple geometry and typography deterministically. Preserve supplied geometry and labels when they define the measurement reference. Avoid visual embellishments that obscure scale marks or imply a different quantity.
5. Sample representative frames and measure the rendered object's center, tip, or angle against expected values. Confirm monotonicity/direction and endpoint placement. OCR or inspect exact labels at native size.
6. Recheck the encoded output after any resizing or retiming, since those operations can change apparent timing or alignment.
