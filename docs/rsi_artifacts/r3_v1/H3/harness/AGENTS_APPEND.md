## Task-pattern routing

Before choosing tools, write a small contract: source assets that must remain, exact text/numbers/layout, start and end states, duration/frame rate, and measurable motion constraints. Mark each requirement as appearance, geometry/motion, typography, or preservation. Pick a workflow by the dominant representation; use a hybrid only when distinct layers have distinct needs.

| Request characteristics | Workflow | Read |
|---|---|---|
| Real footage or a natural-material close-up where texture, lighting, liquid, smoke, or surface behavior matters | Generate or transform the appearance with reference-conditioned video; composite exact graphics separately | `skills/photoreal_physics_proxy.md`, `skills/photoreal_hud_compositing.md` |
| Explicit start/end images, an organic reveal, or a large appearance change that must land on known endpoints | Lock endpoint frames first, then use frame-conditioned interpolation and inspect the full transition | `skills/keyframe_locked_morph.md` |
| Motion must satisfy measured geometry, timing, or physical constraints | Derive the trajectory numerically; render motion deterministically and compare observed positions to the model | `skills/quantitative_motion.md` |
| Flat illustration, CAD-like motion, diagrams, or exact typography are the intended visual style | Use code/vector/3D primitives and fixed coordinates; do not add generation unless the request requires natural texture | `skills/cad_typography_precision.md` |
| A later turn asks for a localized change to an existing image/video | Treat the previous artifact as immutable input; declare edit masks and verify protected regions against the actual source | `skills/local_edit_preservation.md` |

For every route, keep exact text, numbers, and simple shapes in deterministic layers. Use `dit-tool` for generative work and only its supported operations; do not replace or wrap the tool. If the request combines routes, define shared dimensions, coordinate mapping, frame rate, and timebase before rendering.

## Edit and verification discipline

1. Inspect supplied assets and prior output before building. Record the output contract and which pixels/objects may change.
2. Create a low-cost representative preview before a long render. Include early, middle, late, and boundary frames; inspect full frames and native-resolution crops of small text, moving objects, and compositing boundaries.
3. Test the property that matters: OCR or exact string checks for text; per-frame coordinate/angle measurements for motion; source-to-result protected-region diffs for edits; and temporal continuity plus edge/scale integration for generated footage.
4. Review the decoded final artifact after encoding. Confirm frame count, dimensions, frame rate, duration, decode, audio requirements, and the same visual checks. A valid encode or thumbnail sheet alone does not establish visual success.
5. Make the smallest repair tied to an observed defect, rerender, and repeat the affected checks. Preserve a known-good candidate until the replacement passes.

Keep helper code local and general. Do not refer to benchmark internals, task identifiers, or copied task wording in these workflows.
