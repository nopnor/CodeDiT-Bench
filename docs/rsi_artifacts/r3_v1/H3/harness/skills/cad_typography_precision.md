# Deterministic graphics and typography

Use this workflow when the intended style is a clean illustration, CAD view, infographic, instrument face, or diagram with exact text and geometry.

1. Parse every number, unit, label, count, coordinate, and requested movement into explicit data. Keep these values separate from drawing code and use a single coordinate system.
2. Draw with deterministic vector, raster, or 3D methods at the final aspect ratio. Use a legible font, controlled line weights, consistent spacing, and sufficient contrast. Do not approximate exact text by asking a video generator to draw it.
3. Check text bounding boxes against each other and against moving geometry. Preserve scale labels and source layout; reserve clear margins before animating.
4. Drive animation from absolute frame time and verify a small table of expected positions/angles against rendered measurements. Avoid independent per-frame updates that accumulate error.
5. Inspect full-frame composition and native-size crops. Check all labels, endpoints, counts, clipping, and whether the motion communicates the intended quantity without ambiguity.
6. Validate the decoded final file, including frame timing and exact text. If a request instead requires natural materials or photographic integration, route that layer to a reference-conditioned workflow and retain deterministic text as a separate overlay.
