---
name: constraint-preview
description: Check measured geometry, motion, and visible evidence before committing to a complete visual render.
---

# Constraint preview

Use for exact visual requirements. Apply only the relevant branches below. These checks supplement the user's constraints; they do not invent scene content or impose one aesthetic.

## 1. Contract and evidence

Write a compact table with columns `requirement | source of truth | evidence | tolerance/status`. Populate it from the current request and supplied assets, never from assumptions about a task category. Separate hard requirements from artistic freedom. Record any permitted hold, slow motion, crop, or geometry change explicitly.

Examples of evidence types: transformed vertex positions for contact, measured state at actual frame times for motion, rendered native-resolution crops for readable detail, and matched before/after crops for preserved regions. A numeric check cannot prove that the required feature is visible; a good-looking thumbnail cannot prove exact geometry.

## 2. Cheap scene-state checks

**Imported geometry.** Establish source units and axes. Inspect world-space vertices and bounds after import and after each origin/parent/rotation change. Apply one deliberate coordinate conversion; avoid compensating offsets based only on a bad preview. Identify parts by geometry, not selection order. Preserve the source topology/shape when required.

**Contact.** Derive the support offset from the transformed geometry, not an assumed half-size. For a plane with outward unit normal n and point p, signed gap is `min(dot(v - p, n))` over the object's world vertices. A negative gap indicates penetration, a positive gap indicates separation. The plane test alone does not establish support on a finite surface: also check the contact footprint lies within its boundary. Curved surfaces and articulated mechanisms need appropriate collision/clearance tests. Evaluate deformed geometry when modifiers matter.

**Coupled or periodic motion.** Derive rates and initial phases from the actual geometry and constraints. Check both position/phase and velocity consistency at interacting surfaces. Correct speed ratios alone do not establish correct engagement. Repeated objects can share an orientation when symmetry permits; do not add arbitrary phase offsets. Check representative phases over a local contact cycle, not only full revolutions. Use unwrapped angles for speed and turn counts; use wrapped residuals only for periodic alignment. Inspect the rendered silhouette for clipping, overlap, gaps, and obscured contact.

**Finite motion.** Use actual presentation timestamps (`i / fps` for constant-rate video), distinguish clip duration from the last frame timestamp, and derive event times before rendering. For an accelerated path, check available travel against the path law over the requested time. A clamp changes velocity discontinuously and creates a hold. Use it only when the requested event supports that behavior. If travel ends early, choose a physically and contractually valid continuation or adjust an unconstrained parameter; do not silently change acceleration, stretch time, or extend the clip. If constraints are incompatible, state the conflict.

Export evaluated positions/orientations or measured rendered tracks for checks. Do not feed the same expected formula into both sides of a comparison. Compare independently evaluated state to the intended law; finite differences can expose interpolation or clipping errors. Track object motion rather than global pixel change, which may come from reflections or a camera.

## 3. Preview at two scales

Before full animation rendering, produce a small overview sequence including start, middle, end, and neighbors of relevant events. If geometry is periodic, include phases between repeated silhouettes to avoid stroboscopic aliasing. Preview contact and required detail at final pixel density even when the overview uses reduced samples or resolution.

For each critical feature, inspect a native 1:1 crop with enough surrounding context to show both sides of the contact or seam. Follow moving features with per-frame crop boxes; keep a fixed full-frame overview to reveal trajectory and framing. Never judge fine detail only after enlarging a thumbnail. Inspect at least a short consecutive-frame sequence near transitions when a contact sheet is ambiguous.

Check that small labels, grooves, highlights, and requested contextual objects are actually visible in the required camera. Material parameter names do not prove appearance. Adjust lighting, contrast, feature dimensions, or allowed framing when detail is lost. Do not rotate a required fixed camera simply to expose a hidden feature. Decoration should not occlude the evidence needed to understand the mechanism or motion.

## 4. Local helpers

Resolve `lib/precision_checks.py` and `lib/review_images.py` relative to this skill's parent directory. Import them locally using the existing environment; no installation or tool replacement is required. Numeric functions use the Python standard library. Image assembly requires Pillow already available in the environment; if unavailable, use existing local image tools and follow the same inspection procedure.

- `sample_indices(frame_count, fps, event_times=...)` selects overview frames and adjacent event frames. Add faster phase samples yourself when needed.
- `residual_report(observed, expected, tolerance=...)` compares scalar sequences and identifies the worst sample. Use separate calls for coordinates or constraint residuals.
- `periodic_residual(observed, expected, period=...)` returns a signed wrapped difference. It does not check turn counts or motion between samples.
- `motion_report(times, positions, stationary_speed=..., expected_moving=...)` returns interval speeds, consecutive-interval acceleration estimates, and time ranges unexpectedly stationary during declared moving intervals. Positions are vectors in consistent units. This is a diagnostic, not a physics certificate.
- `support_gap(vertices, plane_point, normal)` measures signed distance to an infinite plane. Pass world-space vertices and check finite support separately.
- `native_roi_sheet(images, boxes, labels)` returns a Pillow image with one unscaled crop per input. Boxes are pixel `(left, top, right, bottom)` tuples; one box per frame permits object tracking. Save it locally, then open and inspect it. It neither decodes video nor evaluates image quality.

## 5. Repair and finish

Record the worst residual, time/sample, and visible defect instead of just a pass label. Fix the smallest responsible part, then rerun its checks and preservation checks. After final encoding, repeat critical visual inspection on decoded output frames so stale frames, frame-rate changes, and compression cannot invalidate the preview. Export metadata is a separate requirement. If evidence remains inconclusive, say so; generating a sheet is not the same as inspecting it.
