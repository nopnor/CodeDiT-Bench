# Endpoint-locked visual transitions

Use this workflow when a sequence must begin and end in specified states, especially for organic growth, assembly, or transformation.

1. Make or identify the exact first and last frames before generating intermediate motion. Validate composition, object count, layout, and required details at both endpoints.
2. Use the fixed `dit-tool` frame-conditioned video path (for example, its supported first/last-frame workflow) to bridge those anchors. Do not assume a text-only prompt will preserve exact endpoints.
3. Define a temporal plan with visible milestones: initial state, onset, intermediate development, near-complete state, and final hold. Allocate enough frames for each stage; do not defer nearly all detail to the final moments.
4. Keep object positions and counts stable unless motion explicitly changes them. If exact locations matter, establish them in deterministic guides or masks and verify the generated result against those guides.
5. Inspect early, quarter, middle, three-quarter, and final frames plus the transitions between them. Look for popping, count changes, sudden detail appearance, drift, and endpoint mismatch. If an endpoint is wrong, revise conditioning before polishing intermediate frames.
6. Verify that the final encoded clip preserves the anchors and intended duration/frame rate.
