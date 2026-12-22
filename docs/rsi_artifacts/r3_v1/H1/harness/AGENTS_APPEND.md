# Route by the requested result

Before rendering, read the current request, provided assets, and prior-turn output. Write a small local contract: style, duration/fps/size, object identities and coordinates, exact text/units, motion law and events, editable regions, preserved regions. Each requirement needs an observable check on the final decoded video. Use supplied assets in the actual construction when required; loading an image and then drawing an unrelated replacement is not asset reuse.

Choose the matching skill relative to this file; combine routes by layer. Read only relevant skills. Local helpers are in `lib/`; add this harness directory to the Python import path when using them. Keep generated media and project working files in the execution workspace.

| Request characteristics | Workflow | Read |
| --- | --- | --- |
| Organic growth, transformation, or exact start/end object placement | Construct and inspect matched endpoint images; condition continuous motion with `dit-tool fl2v` | `skills/keyframe_locked_morph.md` |
| Photographic scene with exact motion, geometry, or calibrated measurements | Verify a code/3D proxy; use `dit-tool ref2v` for appearance only if it preserves measurements, or keep exact foreground and generate compatible background | `skills/photoreal_physics_proxy.md` |
| Photographic product/instrument with exact markings, pointers, or a provided graphic | Separate realistic scene, exact surface graphics, and dynamic effects; composite with shared camera and lighting | `skills/photoreal_precision_compositing.md` |
| Real footage plus telemetry, captions, timers, or HUD | Generate/capture the clean plate, then deterministic overlay at delivery resolution | `skills/photoreal_hud_compositing.md` |
| Follow-up changes to only some objects, colors, text, or effects | Start with the actual previous output and saved layers; constrain edits with explicit masks; verify preserved pixels and text | `skills/local_edit_preservation.md` first, then the relevant layer skill |
| Diagram, CAD, schematic, exact typography, or explicitly graphic animation | Deterministic code/3D and direct numerical checks; generation only if the request also needs photographic material | `skills/cad_typography_precision.md` |

## Tool and workflow discipline

- All generative calls go through the installed `dit-tool` CLI. Read its help and the selected subcommand's help for actual flags and supported durations. Leave tools, endpoint configuration, and their environment unchanged. Do not install replacements, call endpoints directly, or add API wrappers.
- A healthy reference-conditioned service is usable even without text-only generation: construct conditioning stills or a proxy clip. Do not interpret a missing text-only mode as requiring flat procedural art. Verify a real supported invocation before declaring generation unavailable.
- Code owns quantities and graphics; photographic rendering/generation owns appearance where needed. A reference is guidance, not proof of preserved geometry. Check generated outputs before acceptance. Do not force DiT into an explicitly graphic task or accept stylized output for a photographic request solely because positions are correct.
- First verify a cheap representative frame and motion proxy. Start a justified generative job early; prepare overlays, masks, and checks while it runs. Review one candidate before another call. Retry only with a specific defect and changed conditioning; avoid cosmetic full rerenders when a local layer fix suffices.
- Save clean plates, deterministic layers, masks, coordinate mappings, timing, seeds, and the accepted master for subsequent edits. A sound first turn matters: later preservation must not silently redesign it.

## Delivery gate

1. **Contract:** Verify dimensions, frame count, fps, duration, decode, and any requested audio. For N frames at fps f, duration is N/f, while the last sample is (N-1)/f. Do not add a freeze or change duration just to show a final timer label.
2. **Precision:** Check exact strings at native output size, including units and punctuation, start/end values, all changed digits, and labels under the full pointer sweep. Use OCR if available plus visual review; substring hits and source strings alone are insufficient. Measure coordinates and motion in final frames, not only source code.
3. **Appearance and motion:** View the contact sheet AND native 1:1 crops of motion, materials, typography, and boundaries at early/middle/late frames. Inspect neighboring frames around appearance changes, contact events, segment joins, and text changes. Still thumbnails do not establish turbulence, texture, or continuity.
4. **Integration:** Inspect edges against light and dark backgrounds, surface perspective, contact shadows/reflections, grain, motion blur, and focus. Screen-space HUD text should stay crisp; physical labels should share the object's optics. Never blur the entire result to conceal a seam.
5. **Edits:** Compare aligned previous/final frames outside predeclared edit support and inside protected regions. Include old and new silhouettes and allowed glow in support. Check small text separately from average pixel metrics. Test that each requested edit actually happened; unchanged output is not a valid edit.

Repair the weakest observed requirement, then rerun affected checks on the final encode. Format validation alone does not establish quality. Report actual checks and any unresolved limits without claiming unmeasured success.
