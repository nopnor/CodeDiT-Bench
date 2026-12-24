# Deterministic graphics, typography and kinematics

Use for explicitly graphic work and precise layers within a photographic composition.

1. Store geometry, units, strings and timebase in one specification. Inspect supplied artwork rather than inventing replacements. Use a single value-to-angle/position map for ticks, labels and indicators; define screen versus mathematical angle direction explicitly.
2. Lay out typography with actual font bounding boxes, including bearing offsets. Detect intersections between labels and all indicator states with `box_overlaps`. Keep annotations inside margins and out of the sweep. Preserve punctuation, decimal places and unit casing; detect font fallback before rendering the sequence.
3. Render a cheap start/event/end set. Numerically check transforms, counts, relative positions and pivot stability. For measured trajectories, compare decoded landmarks to the prediction, not merely the source parameters. Use fractional frame rates without rounding them to integers.
4. Check labels at native final size, not only in a high-resolution source. Supersample thin curves and downsample once. Distinguish intended static components from moving ones; encode a short preview and inspect the required moving ROI.
5. Verify all decoded frames exist in order and the final clock matches the contract. Use `elapsed_label` only for elapsed whole-second semantics. Container duration and last sample time differ. Review every changing string and key motion event after encoding.
6. For photographic output, route the surrounding materials/light and physical surface integration to the matching skill. Deterministic geometry is a control layer, not evidence that an image looks photographic.
