# Choose the construction from the requested result

Resolve the paths below relative to this harness directory. Read only the relevant skill(s). Use the existing tool instructions for actual CLI syntax. Keep working media in the task workspace.

| Request pattern | Construction | Skill |
| --- | --- | --- |
| Local change to a prior output, with other details identical | Decode actual prior output; patch saved layers within fixed edit support | `skills/local_edit_preservation.md` FIRST |
| Organic growth or transformation with controlled endpoints | Inspect realistic endpoints; animate continuous intermediate states with `dit-tool fl2v`, or a staged proxy with `ref2v` | `skills/keyframe_locked_morph.md` |
| Photographic product with exact markings or supplied artwork | Photographic body/light + supplied surface graphic + separate effects | `skills/photoreal_precision_compositing.md` |
| Footage with exact screen text, telemetry, or timers | Clean moving photographic plate + deterministic final-resolution HUD | `skills/photoreal_hud_compositing.md` |
| Photographic scene with measured motion, scale, or contact | Calibrated code/3D motion; photographic materials or verified `dit-tool ref2v` appearance | `skills/photoreal_physics_proxy.md` |
| Explicit diagram, CAD, schematic, typography or mathematical animation | Deterministic graphics/3D with numerical and visual checks | `skills/cad_typography_precision.md` |

Combine workflows by layer. Exact positioning does not imply an illustrated style. A photoreal request needs photographic depth, materials and light; flat polygons with grain do not supply them. Conversely, do not generate an exact diagram merely to use a generative tool.

## Three checkpoints

1. **Contract before construction.** Write `contract.json` in the task workspace with output size/fps/frame count, requested style, assets and actual use, exact strings and units, layout/anchors, motion/events, and protected/editable regions. For every requirement, name the final observable check. Use user-provided tolerances; otherwise record a justified resolution-based tolerance before looking at results. Include both the active-motion interval and any intentional holds. Inspect supplied images/meshes before replacing or transforming them.
2. **Appearance AND motion preview before full rendering.** Inspect a representative frame at delivery size and native crops of subject material, exact detail and contact edges. Encode and decode a short representative motion preview, including the difficult event. Confirm required movement is visible in its own ROI, not merely a changing timer, camera, or noise. If the frame is flat, text overlaps, or motion disappears after encoding, fix that layer now. For generated footage, the completed first clip is this preview: inspect it before another call. Do not use cartoon conditioning endpoints as final photographic endpoints.
3. **Final decoded gate.** Decode the entire deliverable, check format/timing and inspect start/middle/end plus neighboring event frames. Save a contact sheet AND 1:1 crops. Measure exact detail, motion and edit preservation from final pixels, not source comments. Repair the failed layer and repeat affected checks. A successful codec check is only a format check.

Use `lib/media_review.py` for streaming decode, ROI motion diagnostics, review sheets and native crops; `lib/precision_checks.py` for measured tracks and clock math; `lib/local_layers.py` for bounded compositing and drift reports. NumPy/Pillow are needed; video review also needs OpenCV. These helpers are diagnostics, not semantic quality judges. Read their docstrings and use task-specific tolerances. Native crops must actually be viewed.

## Finish reliably

- Start the appropriate generation early, after its inputs and local encode path are ready. Prepare masks, overlays and checks while it runs. Preserve completed candidates under unique paths. Never overwrite the only deliverable with an untested revision.
- Use installed `dit-tool --help` and the selected command's help. All generation goes through that fixed CLI. Leave installed tools, service configuration and controller environment untouched; no wrappers, direct API calls or replacements. Missing a text-only mode does not rule out reference-conditioned modes. Health is not proof of a completed generation.
- A running job is not a failed job. Monitor the existing process through completion using normal tool facilities; do not cancel and resubmit simply because it takes minutes. Retry after a real failure or a diagnosed visual defect, with a changed input. When a deadline is provided, reserve time for encoding and final review, and avoid starting another job that cannot finish within it.
- If an approach is unavailable or too slow, preserve a complete moving candidate and simplify only discretionary detail. Use a verified local render or existing permitted footage when appropriate. Never substitute a repeated still, synthetic noise or a frozen endpoint for requested action. State unresolved limitations honestly.
- Use one final spatial transform and one timebase for plate, graphics, masks, tracking and audio. Do not stretch measured motion or append a frozen tail to satisfy a label. Duration is N/fps; the last sample time is (N-1)/fps.
- Save accepted plate, clean face/background, layer sequences, alpha, seeds, transform, timing and final master. Keep previous outputs immutable for later edits. Retest protected text separately from large-region averages; improved appearance cannot excuse lost markings or changed numbers.
