# Local edits with protected-region preservation

Use this workflow when a new turn asks to alter a specific region or property of an existing artifact.

1. Locate and inspect the actual prior-turn output. Treat it as the immutable baseline; do not redraw or regenerate the full scene merely because the source is inconvenient.
2. Translate the requested change into an explicit spatial/temporal mask and list protected content such as text, geometry, framing, color, and motion. If the requested object moves, define its allowed path as well as its mask.
3. Prefer a local deterministic edit for exact shapes, text, or trajectories. Use the supported `dit-tool` inpainting/editing operation only for appearance changes that need synthesis, with the source and mask supplied as conditioning.
4. Compare before and after at matched frames. Measure pixel or perceptual differences outside the allowed mask and inspect crops on both sides of its boundary. Recheck all protected text and layout.
5. Verify temporal consistency: the edit should appear only when intended, remain stable across frames, and avoid flicker or seams. For motion edits, compare the entire sequence, not only its last frame.
6. Keep the prior valid artifact until the edited version passes preservation and output-format checks. If the source cannot be located or decoded, stop and resolve that before making a replacement.
