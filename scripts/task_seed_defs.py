"""Shared helper builders and 30 core foundational task definitions (`T`) for CodeDiT-Bench.

Imported by `build_v1.py` (60 Core tasks) and `build_v1_full.py` (120 Full tasks).
Zero toy tasks: every task targets real 2026 frontier failure modes of Pure-Code
(Claude/GPT/Gemini + programmatic stacks) or Pure-DiT (MiniMax-H3 / Veo 3.1 / Seedance 2.5).
"""

RES = [1280, 720]


def cons(cid, typ, spec, verifier, tol=None, w=1):
    c = {"id": cid, "type": typ, "spec": spec, "verifier": verifier, "weight": w}
    if tol:
        c["tolerance"] = tol
    return c


def rub(rid, question, dim="controllability"):
    return {"id": rid, "question": question, "dimension": dim}


def axes(prec_axes, real_axes, coup="none", dur="8-10s", turns=1, asset="text_only"):
    return {
        "precision_axes": prec_axes,
        "realism_axes": real_axes,
        "coupling_level": coup,
        "duration_tier": dur,
        "edit_turns": turns,
        "asset_type": asset,
    }


def ffa(why_code, why_dit, best):
    return {
        "why_pure_code_fails": why_code,
        "why_pure_dit_fails": why_dit,
        "expected_best_workflows": best,
    }


def task(tid, regime, sub, ax, title, turns, ctrl, real, ffa_obj, hyp,
         dur=8, fps=24, phys=None, physm=None, pres=None, seam=None, notes=None, asset_ids=None):
    t = {
        "task_id": tid,
        "regime": regime,
        "subtask": sub,
        "axes": ax,
        "title": title,
        "video": {"duration_s": dur, "fps": fps, "resolution": RES},
        "turns": turns,
        "metrics": {"controllability": ctrl, "realism": real},
        "frontier_failure_analysis": ffa_obj,
        "hypothesis": {"expected_best": hyp[0], "expected_worst": hyp[1], "rationale": hyp[2]},
    }
    if asset_ids:
        t["asset_ids"] = asset_ids
    if physm:
        t["metrics"]["physics"] = physm
    if pres:
        t["metrics"]["preservation"] = pres
    if seam:
        t["metrics"]["seam"] = seam
    if phys:
        t["physics_ref"] = phys
    if notes:
        t["notes"] = notes
    return t


def one(instr, constraints, rubrics):
    return [{"turn_id": 1, "instruction": instr, "constraints": constraints, "rubrics": rubrics}]


T = []

# =========================================================================
# R1: Pure-Code Favored (6 tasks across R1a..R1d)
# =========================================================================
T.append(task(
    "R1_01", "R1_pure_code", "R1a_stem_derivation",
    axes(["text_formula", "geometry_kinematics"], ["clean_typography"], dur="12-15s"),
    "Fourier epicycles synthesizing a square wave with synchronized spectrum",
    one(
        "On a dark slate canvas, show three rotating phasor circles on the left whose tip traces a vertical square wave toward the right while a live bar spectrum at the bottom updates harmonic amplitudes 'N=1: 1.27', 'N=3: 0.42', 'N=5: 0.25'. Display the exact top equation 'f(t) = 4/pi * sum sin(n*t)/n' throughout.",
        [
            cons("c1", "text", {"strings": ["f(t) = 4/pi * sum sin(n*t)/n", "N=1: 1.27", "N=3: 0.42", "N=5: 0.25"], "exact": True}, "ocr", {"cer_max": 0.03}),
            cons("c2", "count", {"what": "phasor_circles", "value": 3}, "program"),
            cons("c3", "vlm_checklist", {"items": ["tip continuously connects to square wave trace", "bars match harmonic numbers 1, 3, 5"]}, "vlm"),
        ],
        [
            rub("r1", "Is the equation 'f(t) = 4/pi * sum sin(n*t)/n' legible and free of garbled math symbols?", "controllability"),
            rub("r2", "Are all three harmonic amplitude labels (1.27, 0.42, 0.25) spelled accurately?", "controllability"),
            rub("r3", "Do three linked rotating vectors trace a periodic square-wave approximation continuously?", "physics"),
            rub("r4", "Do the rotating circles stay concentric to their parent vector tips without detaching?", "controllability"),
            rub("r5", "Is the visual layout clean with zero overlapping text or clipped axes?", "realism"),
        ],
    ),
    ["ocr_cer", "count_acc"], ["vlm_aesthetic"],
    ffa("None for frontier coding agents if phase math is verified.", "Pure DiT cannot maintain coupled angular frequencies 1:3:5, continuous phase linkage, and crisp equations over 12s.", ["C"]),
    (["C"], ["D"], "Coupled harmonic kinematics + dense LaTeX over 12s breaks pure DiT."),
    dur=12, fps=24,
))

T.append(task(
    "R1_02", "R1_pure_code", "R1a_stem_derivation",
    axes(["text_formula", "count_order"], ["clean_typography"], dur="12-15s"),
    "Dijkstra shortest-path execution on a 6-node weighted directed graph",
    one(
        "Animate Dijkstra's shortest-path algorithm from source node 'A' on a 6-node directed graph (nodes A, B, C, D, E, F) with visible edge weights '4, 2, 5, 10, 3, 4, 11'. Highlight each settled node in green, update a synchronized right-hand distance table step by step, and conclude with final distances 'A:0 B:4 C:2 D:9 E:5 F:12'.",
        [
            cons("c1", "text", {"strings": ["A:0", "B:4", "C:2", "D:9", "E:5", "F:12"], "exact": True}, "ocr", {"cer_max": 0.03}),
            cons("c2", "count", {"what": "graph_nodes", "value": 6}, "program"),
            cons("c3", "order", {"events": ["settle_A", "settle_C", "settle_B", "settle_E", "settle_D", "settle_F"]}, "program"),
        ],
        [
            rub("r1", "Are six labeled graph nodes (A through F) and directed weighted edges clearly rendered?", "controllability"),
            rub("r2", "Does the right-hand distance table update monotonically as nodes are visited?", "controllability"),
            rub("r3", "Do settled nodes follow the greedy order A -> C -> B -> E -> D -> F?", "controllability"),
            rub("r4", "Do the final table entries match A:0, B:4, C:2, D:9, E:5, F:12 accurately?", "controllability"),
            rub("r5", "Are edge weights and table digits crisp and non-overlapping throughout 12 seconds?", "realism"),
        ],
    ),
    ["ocr_cer", "order_acc"], ["vlm_aesthetic"],
    ffa("Graph layout needs careful spacing to avoid label overlap.", "Discrete algorithmic state transitions and persistent numeric table updates are impossible for pixel diffusion.", ["C"]),
    (["C"], ["D"], "Stateful graph algorithm visualization over 12s requires symbolic execution."),
    dur=12, fps=24,
))

T.append(task(
    "R1_03", "R1_pure_code", "R1b_data_infographic",
    axes(["text_formula", "geometry_kinematics"], ["clean_typography"], dur="8-10s"),
    "Dual-panel synchronized training loss and accuracy dashboard",
    one(
        "On a clean light dashboard, render two side-by-side synchronized animated line charts from Epoch 0 to Epoch 50: left panel 'Validation Loss' dropping smoothly from '2.30' to '0.184', right panel 'Top-1 Accuracy' rising to '94.2%'. A vertical cursor sweeps across both charts simultaneously while a live top-right pill displays the synchronized epoch readout.",
        [
            cons("c1", "text", {"strings": ["Validation Loss", "Top-1 Accuracy", "0.184", "94.2%"], "exact": True}, "ocr", {"cer_max": 0.03}),
            cons("c2", "vlm_checklist", {"items": ["synchronized vertical cursor across both panels", "loss curve decreases", "accuracy curve increases"]}, "vlm"),
        ],
        [
            rub("r1", "Are both panel titles ('Validation Loss', 'Top-1 Accuracy') spelled accurately?", "controllability"),
            rub("r2", "Does the loss curve descend monotonically toward '0.184' while accuracy ascends toward '94.2%'?", "controllability"),
            rub("r3", "Do the cursors in both charts stay horizontally synchronized at the exact same epoch?", "controllability"),
            rub("r4", "Does the live epoch readout pill update smoothly without garbled digits?", "controllability"),
            rub("r5", "Are axis ticks, gridlines, and callout badges razor-sharp?", "realism"),
        ],
    ),
    ["ocr_cer", "sync_error"], ["vlm_aesthetic"],
    ffa("Minimal failure risk for frontier coding agents.", "Pure DiT fails multi-panel cursor synchronization and exact numeric milestone callouts.", ["C"]),
    (["C"], ["D"], "Synchronized multi-panel quantitative telemetry is pure-Code territory."),
    dur=10, fps=24,
))

T.append(task(
    "R1_04", "R1_pure_code", "R1c_ui_motion_graphics",
    axes(["text_formula", "count_order"], ["clean_typography"], dur="8-10s"),
    "Multi-state cloud deployment UI console workflow",
    one(
        "A crisp dark-mode developer console UI with a left file tree ('main.py', 'config.yaml', 'schema.json') and a main editor pane. A pointer clicks 'config.yaml', types 'replicas: 4' into line 3, clicks a bright blue 'Deploy' button, and a progress bar fills smoothly from '0%' to '100%' before showing a green status pill 'LIVE v2.4.1'.",
        [
            cons("c1", "text", {"strings": ["config.yaml", "replicas: 4", "Deploy", "100%", "LIVE v2.4.1"], "exact": True}, "ocr", {"cer_max": 0.03}),
            cons("c2", "order", {"events": ["select_file", "type_yaml", "click_deploy", "progress_100", "show_live"]}, "program"),
        ],
        [
            rub("r1", "Are sidebar filenames ('main.py', 'config.yaml', 'schema.json') legible and undistorted?", "controllability"),
            rub("r2", "Is 'replicas: 4' typed character-by-character cleanly inside the editor pane?", "controllability"),
            rub("r3", "Does the blue 'Deploy' click trigger the progress bar smoothly up to 100%?", "controllability"),
            rub("r4", "Does the green 'LIVE v2.4.1' status pill appear only after 100% completion?", "controllability"),
            rub("r5", "Do UI borders and monospace fonts stay pixel-crisp without diffusion shimmer?", "realism"),
        ],
    ),
    ["ocr_cer", "order_acc"], ["vlm_aesthetic"],
    ffa("Long multi-state UI requires state coordination across components.", "Pure DiT cannot maintain monospace editor text, cursor alignment, and sequential UI state transitions.", ["C"]),
    (["C", "H1"], ["D"], "Interactive UI workflows require deterministic DOM/canvas state machines."),
    dur=10, fps=24,
))

T.append(task(
    "R1_05", "R1_pure_code", "R1d_cad_kinematics",
    axes(["geometry_kinematics", "text_formula"], ["clean_typography"], dur="8-10s", asset="svg"),
    "Planetary gear train with exact 3:1 transmission ratio",
    one(
        "Orthographic front view of a precision 2D CAD planetary gear mechanism on a blueprint background: a central sun gear with 20 teeth drives three evenly spaced 10-tooth planet gears inside a stationary 40-tooth outer ring gear. While the sun gear completes exactly 3 clockwise rotations over 9 seconds, the planet carrier completes exactly 1 clockwise rotation, with a live label 'RATIO 3:1'.",
        [
            cons("c1", "text", {"strings": ["RATIO 3:1"], "exact": True}, "ocr", {"cer_max": 0.02}),
            cons("c2", "physics_quantity", {"quantity": "sun_to_carrier_ratio", "value": 3.0}, "program", {"rel": 0.05}),
            cons("c3", "vlm_checklist", {"items": ["gear teeth mesh cleanly without clipping", "three planet gears spaced 120 degrees apart"]}, "vlm"),
        ],
        [
            rub("r1", "Does the mechanism contain a central sun gear, three planet gears, and an outer ring gear?", "controllability"),
            rub("r2", "Are the three planet gears spaced symmetrically at 120 degrees around the carrier?", "controllability"),
            rub("r3", "Do gear teeth interlock cleanly without morphing, melting, or disappearing during rotation?", "physics"),
            rub("r4", "Does the sun gear visibly rotate three times faster than the planet carrier?", "physics"),
            rub("r5", "Is the label 'RATIO 3:1' sharp and readable throughout?", "controllability"),
        ],
    ),
    ["gear_ratio_err", "ocr_cer"], ["vlm_aesthetic"],
    ffa("Involute tooth geometry requires accurate angular phase offset formulas.", "Pure DiT melts gear teeth on every rotation and cannot enforce an exact 3:1 angular velocity ratio.", ["C"]),
    (["C", "H4"], ["D"], "Exact tooth count meshing and 3:1 kinematic ratio break pure DiT."),
    dur=9, fps=24, asset_ids=["A_svg_planetary_gear", "A_mesh_gear_3to1"],
))

T.append(task(
    "R1_06", "R1_pure_code", "R1d_cad_kinematics",
    axes(["geometry_kinematics"], ["clean_typography"], dur="8-10s"),
    "Grashof four-bar crank-rocker linkage tracing coupler curve",
    one(
        "Clean technical diagram of a planar four-bar crank-rocker mechanism (ground pivots fixed at bottom, short input crank rotating continuously 360 degrees clockwise twice over 8 seconds). As the mechanism moves, a glowing orange pen mounted at the midpoint of the coupler link traces its exact closed bean-shaped trajectory curve continuously with no broken segments.",
        [
            cons("c1", "count", {"what": "crank_rotations", "value": 2}, "program"),
            cons("c2", "vlm_checklist", {"items": ["fixed ground pivots stay stationary", "link lengths stay constant", "closed coupler curve traced accurately"]}, "vlm"),
        ],
        [
            rub("r1", "Do the two bottom ground pivots remain completely stationary throughout the clip?", "physics"),
            rub("r2", "Do all four rigid links preserve constant lengths without stretching or bending?", "physics"),
            rub("r3", "Does the input crank complete two smooth continuous 360-degree rotations?", "controllability"),
            rub("r4", "Does the orange midpoint tracer draw a continuous closed curve over the mechanism?", "controllability"),
            rub("r5", "Do pin joints remain cleanly connected without disconnecting?", "physics"),
        ],
    ),
    ["link_length_variance", "cycle_count"], ["vlm_aesthetic"],
    ffa("Requires solving loop-closure trigonometry per frame.", "Pure DiT violates rigid link lengths and fails to keep the traced coupler curve closed over two full cycles.", ["C"]),
    (["C"], ["D"], "Rigid linkage kinematics and closed locus tracing are code-native."),
    dur=8, fps=24,
))

# =========================================================================
# R2: Pure-DiT Favored (6 tasks across R2a..R2c)
# =========================================================================
T.append(task(
    "R2_01", "R2_pure_dit", "R2a_human_acting",
    axes(["none"], ["human_anatomy", "fluid_fire_smoke", "photoreal_lighting"], dur="8-10s"),
    "Chef stir-frying over open wok flames with facial concentration",
    one(
        "Medium close-up in a bustling restaurant kitchen: an experienced chef in a white coat tosses vegetables inside a seasoned carbon-steel wok over roaring orange gas flames. Show natural wrist-flick dexterity, subtle brow concentration, rising steam, and warm flickering firelight reflecting across the chef's face and stainless hood.",
        [
            cons("c1", "vlm_checklist", {"items": ["natural facial expression", "realistic hands gripping wok handle", "convincing wok flames and steam", "consistent lighting on skin"]}, "vlm"),
        ],
        [
            rub("r1", "Are the chef's face, skin pores, and brow concentration photorealistic and stable?", "realism"),
            rub("r2", "Do the chef's hands grip the wok handle naturally without fused or extra fingers?", "realism"),
            rub("r3", "Do orange flames and steam curl organically around the tossed ingredients?", "realism"),
            rub("r4", "Does warm firelight dynamically illuminate the chef's coat and metal surfaces?", "realism"),
            rub("r5", "Is the kitchen scene coherent across all 8 seconds without identity shifts?", "preservation"),
        ],
    ),
    ["anatomy_score"], ["videoscore2", "vbench2_human_fidelity"],
    ffa("Procedural 3D human acting, cloth, facial skin, and coupled wok fire/steam look synthetic and require huge manual rigging.", "Pure DiT's core strength: high visual density human acting + organic fire/steam.", ["D"]),
    (["D"], ["C"], "Expressive human acting with skin lighting and fire/steam breaks Pure-Code."),
    dur=8, fps=24,
))

T.append(task(
    "R2_02", "R2_pure_dit", "R2a_human_acting",
    axes(["none"], ["human_anatomy", "organic_motion", "photoreal_lighting"], dur="8-10s"),
    "Violinist performing vibrato passage under warm stage spotlight",
    one(
        "Cinematic medium shot of a concert violinist in a dark silk blouse playing an expressive passage under a warm overhead spotlight. Capture subtle left-hand finger vibrato on the fingerboard, smooth right-hand bow strokes across the strings, swaying hair strands, and gentle dust motes drifting in the light beam.",
        [
            cons("c1", "vlm_checklist", {"items": ["violin and bow geometry intact", "plausible left-hand fingering", "expressive facial emotion", "natural hair and fabric motion"]}, "vlm"),
        ],
        [
            rub("r1", "Do the violinist's facial expression and eye focus convey natural human performance?", "realism"),
            rub("r2", "Do left-hand fingers articulate convincingly along the violin neck without melting?", "realism"),
            rub("r3", "Does the bow remain straight and move smoothly across the strings?", "realism"),
            rub("r4", "Do silk blouse folds and loose hair strands respond organically to body sway?", "realism"),
            rub("r5", "Are warm spotlight falloff and floating dust motes photorealistic?", "realism"),
        ],
    ),
    ["anatomy_score"], ["videoscore2", "vbench2_human_fidelity"],
    ffa("Fine finger micro-motion, hair strands, silk physics, and emotive face cannot be synthesized realistically via code alone.", "Pure DiT excels at expressive musical performance.", ["D"]),
    (["D", "H4"], ["C"], "Fine human dexterity + silk/hair dynamics favor Pure DiT."),
    dur=8, fps=24,
))

T.append(task(
    "R2_03", "R2_pure_dit", "R2b_organic_fluid_nature",
    axes(["none"], ["organic_motion", "fluid_fire_smoke", "photoreal_lighting"], dur="8-10s"),
    "Border collie sprinting through shallow sunset surf",
    one(
        "Low tracking shot along a wet sandy beach at golden hour as a black-and-white border collie sprints joyfully through shallow foaming ocean waves, kicking up glistening spray droplets while wet fur ripples and mirrors of sunset light shimmer across the retreating surf.",
        [
            cons("c1", "vlm_checklist", {"items": ["four legs intact in galloping gait", "realistic wet fur texture", "splash droplets react to paws", "golden-hour water reflections"]}, "vlm"),
        ],
        [
            rub("r1", "Does the border collie maintain four anatomically plausible legs throughout the sprint?", "realism"),
            rub("r2", "Do wet fur locks and tail hairs deform organically with running momentum?", "realism"),
            rub("r3", "Do translucent water splashes and sea foam erupt convincingly around the paws?", "physics"),
            rub("r4", "Does wet sand reflect the sunset sky and dog silhouette naturally?", "realism"),
            rub("r5", "Is the low-angle camera tracking smooth without jarring temporal artifacts?", "realism"),
        ],
    ),
    ["quadruped_integrity"], ["videoscore2"],
    ffa("Simulating quadruped muscle/fur + turbulent ocean foam + wet sand shaders purely in code is prohibitively complex.", "Pure DiT naturally generates rich fur, surf foam, and golden-hour lighting.", ["D"]),
    (["D"], ["C"], "Quadruped fur + turbulent surf spray is Pure DiT territory."),
    dur=8, fps=24,
))

T.append(task(
    "R2_04", "R2_pure_dit", "R2b_organic_fluid_nature",
    axes(["none"], ["fluid_fire_smoke", "organic_motion", "photoreal_lighting"], dur="8-10s"),
    "Gusty autumn wind over misty birch forest and mountain stream",
    one(
        "Wide handheld-style nature shot of a misty mountain birch grove beside a rocky clear stream in autumn: sudden wind gusts sweep thousands of golden leaves into the air, tall grass ripples in waves, and turbulent water rushes over mossy stones under dappled morning sunbeams.",
        [
            cons("c1", "vlm_checklist", {"items": ["thousands of fluttering leaves", "coherent wind wave in grass", "turbulent stream water", "volumetric morning mist"]}, "vlm"),
        ],
        [
            rub("r1", "Do thousands of golden leaves flutter and drift naturally in coherent wind gusts?", "realism"),
            rub("r2", "Do tall grass and birch branches sway smoothly with consistent wind direction?", "realism"),
            rub("r3", "Does the mountain stream exhibit realistic whitewater foam around mossy rocks?", "realism"),
            rub("r4", "Do volumetric sunbeams filter convincingly through drifting morning mist?", "realism"),
            rub("r5", "Is the scene free of repetitive tiled textures or rigid geometric stiffness?", "realism"),
        ],
    ),
    ["natural_dynamics"], ["videoscore2"],
    ffa("Thousands of chaotic deforming leaves, mist scattering, and whitewater cannot be coded cleanly without heavy production assets.", "Pure DiT generates dense natural stochasticity effortlessly.", ["D"]),
    (["D"], ["C"], "High-entropy organic foliage, mist, and stream turbulence favor Pure DiT."),
    dur=8, fps=24,
))

T.append(task(
    "R2_05", "R2_pure_dit", "R2c_cinematic_vfx",
    axes(["none"], ["photoreal_lighting", "fluid_fire_smoke", "material_refraction"], dur="8-10s"),
    "Rain-slicked Tokyo back alley at night with neon puddle ripples",
    one(
        "Slow-motion cinematic shot in a narrow rain-soaked alley at night: raindrops impact dark asphalt puddles creating overlapping concentric ripples that fracture glowing magenta and cyan neon reflections, while rain streams off a clear vinyl umbrella carried past steaming street vents.",
        [
            cons("c1", "vlm_checklist", {"items": ["raindrop ripples distort neon reflections", "wet specular asphalt", "translucent umbrella water runoff", "shallow cinema bokeh"]}, "vlm"),
        ],
        [
            rub("r1", "Do raindrops visibly produce concentric ripples across wet asphalt puddles?", "physics"),
            rub("r2", "Do magenta and cyan neon reflections distort plausibly across the water ripples?", "realism"),
            rub("r3", "Does the clear vinyl umbrella refract background lights while shedding water droplets?", "realism"),
            rub("r4", "Are rising vent steam and shallow depth-of-field bokeh rendered cinematically?", "realism"),
            rub("r5", "Is temporal flicker minimal across dark wet shadows?", "realism"),
        ],
    ),
    ["visual_coherence"], ["videoscore2"],
    ffa("Coupled rain droplets, wet micro-surface BRDFs, umbrella refraction, and city clutter are infeasible for standalone code.", "Pure DiT excels at wet night cinematography without strict alphanumeric text constraints.", ["D"]),
    (["D"], ["C"], "Photoreal night rain, refraction, and bokeh are classic Pure DiT strengths."),
    dur=8, fps=24,
))

T.append(task(
    "R2_06", "R2_pure_dit", "R2c_cinematic_vfx",
    axes(["none"], ["fluid_fire_smoke", "material_refraction", "photoreal_lighting"], dur="8-10s"),
    "Macro crimson ink and gold pigment swirling inside backlit glass sphere",
    one(
        "Extreme macro 100mm slow-motion shot against a dark studio backdrop: dense crimson ink and shimmering gold pearlescent pigment are injected into clear water inside a backlit glass sphere, blooming into intricate turbulent plumes and velvety vortex curls with luminous subsurface glow.",
        [
            cons("c1", "vlm_checklist", {"items": ["turbulent fluid plumes", "gold shimmer particles suspended", "glass sphere rim refraction", "subsurface light scatter"]}, "vlm"),
        ],
        [
            rub("r1", "Do crimson and gold plumes evolve into realistic multi-scale turbulent eddies?", "realism"),
            rub("r2", "Does gold pearlescent pigment catch specular backlight naturally inside the fluid?", "realism"),
            rub("r3", "Does the surrounding glass sphere show clean curved rim highlights and refraction?", "realism"),
            rub("r4", "Does light scatter smoothly through dense vs. dilute ink regions?", "realism"),
            rub("r5", "Is motion silky smooth without blocky artifacts or sudden frame jumps?", "realism"),
        ],
    ),
    ["fluid_coherence"], ["videoscore2"],
    ffa("High-resolution Navier-Stokes multi-phase pearlescent fluid with glass refraction cannot be authored by general coding agents.", "Pure DiT captures fluid ink aesthetics seamlessly.", ["D"]),
    (["D"], ["C"], "Macro fluid pigment and optical caustics strongly favor Pure DiT."),
    dur=8, fps=24,
))

# =========================================================================
# R3a: Hybrid Weak-Layer Stitching (5 tasks, ≈ W3)
# =========================================================================
T.append(task(
    "R3a_01", "R3_hybrid", "R3a_weak_layer",
    axes(["text_formula", "count_order"], ["photoreal_lighting", "fluid_fire_smoke", "clean_typography"], coup="weak", dur="8-10s"),
    "Photoreal espresso extraction with live synced PID telemetry HUD",
    one(
        "Macro photorealistic shot of rich tiger-striped espresso pouring from a naked portafilter into a warmed glass cup as thick golden crema swirls upward. Cleanly overlaid in the top-right corner is a crisp minimalist translucent HUD displaying exact live extraction telemetry: 'TEMP: 93.5 C', 'PRESS: 9.0 bar', and a timer ticking smoothly second-by-second from '00:00' to '00:08'.",
        [
            cons("c1", "text", {"strings": ["TEMP: 93.5 C", "PRESS: 9.0 bar", "00:00", "00:04", "00:08"], "exact": True}, "ocr", {"cer_max": 0.03}),
            cons("c2", "order", {"events": ["00:00", "00:02", "00:04", "00:06", "00:08"]}, "ocr"),
            cons("c3", "vlm_checklist", {"items": ["photoreal espresso crema flow", "crisp HUD without distorting liquid", "exact telemetry digits"]}, "vlm"),
        ],
        [
            rub("r1", "Are the espresso stream, tiger striping, and swirling crema photorealistic?", "realism"),
            rub("r2", "Do 'TEMP: 93.5 C' and 'PRESS: 9.0 bar' stay razor-sharp without character drift?", "controllability"),
            rub("r3", "Does the timer count sequentially every second from 00:00 to 00:08?", "controllability"),
            rub("r4", "Is the HUD cleanly layered with subtle backdrop blur and zero edge ringing?", "seam"),
            rub("r5", "Does the pouring coffee motion stay unaffected by HUD updates?", "preservation"),
        ],
    ),
    ["ocr_cer", "order_acc"], ["videoscore2"],
    ffa("Pure Code cannot synthesize photoreal espresso crema and brass portafilter reflections.", "Pure DiT garbles decimal readouts ('93.5 C', '9.0 bar') and fails sequential 1-second timer counting.", ["H1"]),
    (["H1"], ["C", "D"], "Weak-coupling W3 showcase: photoreal macro fluid + exact sequential telemetry HUD."),
    seam=["hud_integration", "anti_sticker"], dur=8, fps=24,
))

T.append(task(
    "R3a_02", "R3_hybrid", "R3a_weak_layer",
    axes(["text_formula", "camera_trajectory"], ["photoreal_lighting", "clean_typography"], coup="weak", dur="8-10s", asset="svg"),
    "Alpine FPV ridge fly-through with synchronized crisp flight HUD",
    one(
        "Sweeping photorealistic aerial FPV drone flight skimming over sunlit snow-dusted alpine peaks and pine ridges, overlaid with a crisp cockpit HUD featuring a rotating top compass tape sweeping smoothly from '085' to '130', plus sharp numeric readouts 'ALT 1,420 m' and 'SPD 68 km/h'.",
        [
            cons("c1", "text", {"strings": ["ALT 1,420 m", "SPD 68 km/h", "085", "130"], "exact": True}, "ocr", {"cer_max": 0.04}),
            cons("c2", "vlm_checklist", {"items": ["photoreal alpine ridge flyover", "crisp non-warping HUD lines", "compass heading shifts right"]}, "vlm"),
        ],
        [
            rub("r1", "Do the alpine terrain, snow ridges, and pine shadows look photorealistic?", "realism"),
            rub("r2", "Are 'ALT 1,420 m' and 'SPD 68 km/h' completely legible across all frames?", "controllability"),
            rub("r3", "Does the top compass tape translate smoothly from heading 085 toward 130?", "controllability"),
            rub("r4", "Do HUD hairlines stay perfectly straight despite dramatic camera banking?", "controllability"),
            rub("r5", "Does the HUD integrate cleanly without obscuring horizon clarity?", "seam"),
        ],
    ),
    ["ocr_cer", "hud_stability"], ["videoscore2"],
    ffa("Pure Code struggles to produce photorealistic snowy alpine forests and volumetric haze.", "Pure DiT warps cockpit HUD lines during banking and hallucinates unreadable altitude/heading numbers.", ["H1"]),
    (["H1"], ["C", "D"], "Aerial realism + crisp moving compass tape requires layered synthesis."),
    seam=["hud_integration"], dur=8, fps=24, asset_ids=["A_svg_hud_reticle"],
))

T.append(task(
    "R3a_03", "R3_hybrid", "R3a_weak_layer",
    axes(["text_formula", "geometry_kinematics"], ["photoreal_lighting", "clean_typography"], coup="weak", dur="8-10s"),
    "Photoreal robotic gripper pick-and-place with live synced torque waveform",
    one(
        "Inside a realistic robotics laboratory, a brushed-aluminum robotic arm smoothly descends, grips a glass reagent vial, and lifts it onto a rack. In the bottom-left corner, a sharp translucent scientific plot renders a live 3-channel joint-torque waveform peaking sharply at the grip moment with the exact callout 'PEAK TORQUE: 14.8 N*m'.",
        [
            cons("c1", "text", {"strings": ["PEAK TORQUE: 14.8 N*m"], "exact": True}, "ocr", {"cer_max": 0.03}),
            cons("c2", "vlm_checklist", {"items": ["robotic arm grips glass vial cleanly", "3-channel live curve animates left-to-right", "torque spike aligns with grasp moment"]}, "vlm"),
        ],
        [
            rub("r1", "Are the aluminum robotic arm, glass vial, and lab bench photorealistic?", "realism"),
            rub("r2", "Does the gripper cleanly grasp and lift the glass vial without interpenetrating?", "physics"),
            rub("r3", "Does the 3-channel torque plot animate smoothly synchronized with the grasp event?", "controllability"),
            rub("r4", "Is the callout 'PEAK TORQUE: 14.8 N*m' sharp and accurately spelled?", "controllability"),
            rub("r5", "Are plot axes and gridlines clean without background bleed-through?", "seam"),
        ],
    ),
    ["ocr_cer", "event_sync"], ["videoscore2"],
    ffa("Pure Code struggles with photoreal glass refraction and brushed metal lab lighting.", "Pure DiT cannot draw a multi-channel synchronized waveform with exact '14.8 N*m' typography.", ["H1", "H4"]),
    (["H1", "H4"], ["C", "D"], "Synchronized physical event + live telemetry chart needs Code+DiT."),
    seam=["hud_integration"], dur=8, fps=24,
))

T.append(task(
    "R3a_04", "R3_hybrid", "R3a_weak_layer",
    axes(["text_formula", "count_order"], ["photoreal_lighting", "organic_motion", "clean_typography"], coup="weak", dur="8-10s"),
    "Dusk pedestrian scramble timelapse with anchored infographic callouts",
    one(
        "Elevated realistic timelapse view of a busy city scramble crosswalk at blue hour with glowing headlights and flowing crowds. Overlaid cleanly in the lower-left is a sharp modern broadcast banner reading 'SHIBUYA CROSSING' and 'FLOW: 2,400 / CYCLE', accompanied by a clean animated vector counter ticking smoothly from '0' up to '2,400'.",
        [
            cons("c1", "text", {"strings": ["SHIBUYA CROSSING", "FLOW: 2,400 / CYCLE", "2,400"], "exact": True}, "ocr", {"cer_max": 0.03}),
            cons("c2", "vlm_checklist", {"items": ["dense realistic pedestrian crowd", "animated numeric counter rises monotonically", "crisp lower-third graphic"]}, "vlm"),
        ],
        [
            rub("r1", "Do the twilight crosswalk, vehicle headlights, and crowd flow look photorealistic?", "realism"),
            rub("r2", "Are 'SHIBUYA CROSSING' and 'FLOW: 2,400 / CYCLE' crisp and accurately spelled?", "controllability"),
            rub("r3", "Does the animated numeric counter rise smoothly from 0 up to 2,400?", "controllability"),
            rub("r4", "Are typography edges free from motion blur or diffusion warping?", "controllability"),
            rub("r5", "Does the broadcast banner sit harmoniously over the dark street corner?", "seam"),
        ],
    ),
    ["ocr_cer", "monotonic_counter"], ["videoscore2"],
    ffa("Pure Code cannot render hundreds of photoreal walking pedestrians and twilight car reflections.", "Pure DiT cannot render a monotonically ticking '0 -> 2,400' counter alongside crisp multi-word banners.", ["H1"]),
    (["H1"], ["C", "D"], "Photoreal crowd timelapse + exact monotonic vector counter."),
    seam=["hud_integration"], dur=8, fps=24,
))

T.append(task(
    "R3a_05", "R3_hybrid", "R3a_weak_layer",
    axes(["text_formula", "geometry_kinematics"], ["photoreal_lighting", "material_refraction", "clean_typography"], coup="weak", dur="8-10s"),
    "Macro mechanical watch movement with crisp technical callout lines",
    one(
        "Extreme macro photorealistic shot of an exposed Swiss mechanical watch caliber ticking under warm studio light: brass gears turn steadily, ruby jewels glint, and the balance wheel oscillates rapidly. Clean white hairline technical callouts with leader dots point cleanly to the components reading 'BALANCE WHEEL 28,800 vph' and 'SWISS ESCAPEMENT'.",
        [
            cons("c1", "text", {"strings": ["BALANCE WHEEL 28,800 vph", "SWISS ESCAPEMENT"], "exact": True}, "ocr", {"cer_max": 0.03}),
            cons("c2", "vlm_checklist", {"items": ["macro metallic reflections and ruby jewels", "oscillating balance wheel", "crisp white leader lines pointing cleanly"]}, "vlm"),
        ],
        [
            rub("r1", "Do brass gears, brushed bridges, and ruby bearings look photorealistic?", "realism"),
            rub("r2", "Does the balance wheel visibly oscillate back and forth smoothly?", "physics"),
            rub("r3", "Are 'BALANCE WHEEL 28,800 vph' and 'SWISS ESCAPEMENT' spelled without errors?", "controllability"),
            rub("r4", "Do the thin white leader lines stay straight and anchored without jittering?", "controllability"),
            rub("r5", "Do the technical labels avoid obscuring key moving gear teeth?", "seam"),
        ],
    ),
    ["ocr_cer", "leader_stability"], ["videoscore2"],
    ffa("Photoreal micro-machined brass reflections and ruby translucency are extreme for Pure Code.", "Pure DiT garbles technical typography ('28,800 vph') and causes thin leader lines to shimmer.", ["H1", "H3"]),
    (["H1", "H3"], ["C", "D"], "Macro horology realism + razor-sharp technical hairline callouts."),
    seam=["hud_integration"], dur=8, fps=24,
))

# =========================================================================
# R3b: Hybrid Keyframe-Locked Interpolation (4 tasks, ≈ W4)
# =========================================================================
T.append(task(
    "R3b_01", "R3_hybrid", "R3b_keyframe_interp",
    axes(["keyframe_lock", "count_order", "geometry_kinematics"], ["organic_motion", "photoreal_lighting"], coup="keyframe", dur="8-10s"),
    "Four corner-locked seeds sprouting organically into blooming roses",
    one(
        "Fixed overhead macro shot over rich dark soil. In the initial frame, four crimson seeds sit at the exact four corners of a centered square (top-left, top-right, bottom-left, bottom-right) with clean spacing. Over 8 seconds, each seed organically germinates, grows green stems and leaves, and opens in the final frame into four full blooming red roses centered at those exact same four square coordinates.",
        [
            cons("c1", "count", {"what": "flowers_at_end", "value": 4}, "vlm"),
            cons("c2", "position", {"four_corners_start": True, "four_corners_end": True}, "tracker"),
            cons("c3", "vlm_checklist", {"items": ["exact 2x2 square layout at start", "exact 2x2 square layout at end", "organic sprouting transition"]}, "vlm"),
        ],
        [
            rub("r1", "Are exactly four seeds arranged in a symmetric 2x2 square in the opening frame?", "controllability"),
            rub("r2", "Do exactly four blooming red roses occupy those same four corner positions in the final frame?", "controllability"),
            rub("r3", "Is the middle germination and petal-opening growth smooth and biologically organic?", "realism"),
            rub("r4", "Do soil granules, green leaves, and velvety petals look photorealistic?", "realism"),
            rub("r5", "Does the camera remain strictly locked overhead without drifting?", "preservation"),
        ],
    ),
    ["keyframe_localization", "count_acc"], ["videoscore2"],
    ffa("Procedural blooming rose petals and organic stem growth look stiff in code.", "Pure DiT drifts off exact 2x2 symmetric coordinates and often merges or alters flower count mid-growth.", ["H2"]),
    (["H2"], ["C", "D"], "Exact spatial start/end keyframes (Code) + organic botanical growth (DiT = W4)."),
    dur=8, fps=24,
))

T.append(task(
    "R3b_02", "R3_hybrid", "R3b_keyframe_interp",
    axes(["keyframe_lock", "text_formula", "geometry_kinematics"], ["material_refraction", "fluid_fire_smoke", "photoreal_lighting"], coup="keyframe", dur="8-10s"),
    "Engraved equilateral ice prism melting into circular pool",
    one(
        "Fixed three-quarter studio shot on dark slate. At t=0, a crystal-clear ice prism shaped as a crisp equilateral triangle bears the clean top face marking 'H2O'. Under warm sunlight, the ice organically softens, beads with meltwater, and collapses into a glistening circular puddle whose outer rim cleanly aligns with a faint white engraved circle marked 'r = 0.5' on the slate at the end.",
        [
            cons("c1", "text", {"strings": ["H2O", "r = 0.5"], "exact": True}, "ocr", {"cer_max": 0.04}),
            cons("c2", "vlm_checklist", {"items": ["equilateral triangular prism at start", "realistic phase change melting", "puddle fills engraved circle at end"]}, "vlm"),
        ],
        [
            rub("r1", "Is the opening object a sharp equilateral triangular ice prism with legible 'H2O'?", "controllability"),
            rub("r2", "Does the ice melt gradually via realistic wetting, slumping, and water beading?", "physics"),
            rub("r3", "Does the final meltwater puddle conform closely to the circular 'r = 0.5' boundary?", "controllability"),
            rub("r4", "Are ice refraction, wet specular highlights, and slate textures photorealistic?", "realism"),
            rub("r5", "Is the text 'r = 0.5' preserved legibly on the slate throughout the melt?", "preservation"),
        ],
    ),
    ["keyframe_fidelity", "ocr_cer"], ["videoscore2"],
    ffa("Photoreal phase-change ice melting and optical caustics require expensive fluid solvers.", "Pure DiT fails crisp 'H2O' / 'r = 0.5' geometry locking at start and end states.", ["H2", "H4"]),
    (["H2", "H4"], ["C", "D"], "Locked geometric endpoints + complex thermodynamic melting transition."),
    dur=8, fps=24,
))

T.append(task(
    "R3b_03", "R3_hybrid", "R3b_keyframe_interp",
    axes(["keyframe_lock", "text_formula", "camera_trajectory"], ["photoreal_lighting", "material_refraction"], coup="keyframe", dur="8-10s", asset="text_only"),
    "Centered architectural portal glide between two locked frames",
    one(
        "The opening frame is strictly centered on a sunlit classical oak library archway bearing a crisp brass lintel plaque reading 'ARCHIVE 04'. The camera glides smoothly forward through the doorway past warm wooden bookshelves and steps into a sunlit glass conservatory, ending strictly centered on an ornate octagonal fountain.",
        [
            cons("c1", "text", {"strings": ["ARCHIVE 04"], "at_start": True, "exact": True}, "ocr", {"cer_max": 0.02}),
            cons("c2", "vlm_checklist", {"items": ["centered archway at start", "continuous smooth walk-through", "centered octagonal fountain at end"]}, "vlm"),
        ],
        [
            rub("r1", "Is the first frame symmetrically centered on the archway with crisp 'ARCHIVE 04' text?", "controllability"),
            rub("r2", "Is the final frame symmetrically centered on an octagonal stone/glass fountain?", "controllability"),
            rub("r3", "Does the camera glide smoothly through the doorway without abrupt teleport cuts?", "realism"),
            rub("r4", "Do library oak shelves and conservatory glass foliage look photorealistic?", "realism"),
            rub("r5", "Are architectural perspectives coherent during the forward traversal?", "physics"),
        ],
    ),
    ["keyframe_fidelity", "ocr_cer"], ["videoscore2"],
    ffa("Two full photoreal interiors (library + botanical conservatory) require massive 3D asset modeling in Pure Code.", "Pure DiT cannot lock exact start 'ARCHIVE 04' inscription and exact centered end framing simultaneously.", ["H2", "H4"]),
    (["H2", "H4"], ["C", "D"], "Keyframe-locked architectural framing + seamless DiT traversal."),
    dur=8, fps=24,
))

T.append(task(
    "R3b_04", "R3_hybrid", "R3b_keyframe_interp",
    axes(["keyframe_lock", "text_formula", "geometry_kinematics"], ["fluid_fire_smoke", "photoreal_lighting", "clean_typography"], coup="keyframe", dur="8-10s"),
    "Vector sailboat blueprint morphing into photoreal vessel in identical pose",
    one(
        "Opening frame: a crisp black-and-white vector architectural blueprint of a sailing yacht seen in side profile on drafting paper, bearing the exact dimension label 'LOA 12.0 m'. Over 8 seconds, swirling ocean mist sweeps across the paper and organically transforms the blueprint in place into a photorealistic wooden-hulled sailboat cutting through real turquoise ocean waves at the exact same hull silhouette and scale.",
        [
            cons("c1", "text", {"strings": ["LOA 12.0 m"], "at_start": True, "exact": True}, "ocr", {"cer_max": 0.03}),
            cons("c2", "vlm_checklist", {"items": ["crisp vector blueprint at start", "matching sailboat silhouette at end", "photoreal ocean waves and mist"]}, "vlm"),
        ],
        [
            rub("r1", "Does the opening frame show a crisp architectural blueprint with legible 'LOA 12.0 m'?", "controllability"),
            rub("r2", "Does the final frame show a photorealistic sailboat in matching side-profile pose?", "controllability"),
            rub("r3", "Does the transition use realistic mist and waves rather than a naive cross-fade?", "realism"),
            rub("r4", "Do ocean splashes, sail cloth tension, and sunlight look photorealistic at the end?", "realism"),
            rub("r5", "Does the sailboat preserve clean geometry (single mast, intact hull) throughout?", "preservation"),
        ],
    ),
    ["keyframe_fidelity", "ocr_cer"], ["videoscore2"],
    ffa("Pure Code cannot organically transition a CAD blueprint into photoreal ocean waves.", "Pure DiT fails crisp technical blueprint dimensions ('LOA 12.0 m') and exact pose matching.", ["H2"]),
    (["H2"], ["C", "D"], "Code blueprint keyframe -> DiT photoreal transformation."),
    dur=8, fps=24,
))

# =========================================================================
# R3c: Hybrid Strong Local Interaction & Multi-Turn Surgical Edit (5 tasks, ≈ W5)
# =========================================================================
T.append(task(
    "R3c_01", "R3_hybrid", "R3c_local_coupled_edit",
    axes(["edit_locality", "text_formula", "geometry_kinematics"], ["fluid_fire_smoke", "photoreal_lighting", "clean_typography"], coup="local_strong", dur="5s", turns=2, asset="text_only"),
    "Two-turn: change steam to cold blue mist and dial reading 9->11 bar on brass gauge",
    [
        {
            "turn_id": 1,
            "instruction": "Fixed macro shot of a brushed-brass espresso pressure gauge on a tiled bar wall. The dial face crisply displays 'PRESSURE 0-12 BAR' with tick marks and a needle pointing steadily to '9', while a jet of warm white steam vents softly from a chrome nozzle on the right.",
            "constraints": [
                cons("c1", "text", {"strings": ["PRESSURE", "0", "12", "BAR"], "exact": True}, "ocr", {"cer_max": 0.05}),
                cons("c2", "vlm_checklist", {"items": ["needle points cleanly to 9", "soft steam plume on right", "photoreal brass and tiles"]}, "vlm"),
            ],
            "rubrics": [
                rub("r1", "Is the dial text 'PRESSURE' and scale '0-12 BAR' crisp and legible?", "controllability"),
                rub("r2", "Does the gauge needle point clearly to 9 on the dial?", "controllability"),
                rub("r3", "Does a realistic steam plume vent from the chrome nozzle on the right?", "realism"),
                rub("r4", "Do brushed brass, glass reflection, and wall tiles look photorealistic?", "realism"),
                rub("r5", "Is the camera completely locked?", "controllability"),
            ],
        },
        {
            "turn_id": 2,
            "instruction": "Make two targeted edits: rotate only the gauge needle from '9' to '11', and change the venting steam into glowing icy-blue mist; keep the brass casing, dial text, chrome nozzle, and tiled wall completely identical.",
            "constraints": [
                cons("c3", "text", {"strings": ["PRESSURE", "0", "12", "BAR"], "exact": True}, "ocr", {"cer_max": 0.05}),
                cons("c4", "preserve_region", {"region": "outside_needle_and_mist_mask", "psnr_min": 28.0, "ucr_max": 0.10}, "program"),
            ],
            "rubrics": [
                rub("r1", "Does the needle now point clearly to 11 while keeping dial ticks intact?", "controllability"),
                rub("r2", "Is the venting plume now glowing icy-blue mist?", "controllability"),
                rub("r3", "Are dial text and numbers identical to Turn 1 without smudging?", "preservation"),
                rub("r4", "Do the tiled background and brass rim remain pixel-consistent with Turn 1?", "preservation"),
                rub("r5", "Does the blue mist cast subtle cool glow on the nearby chrome nozzle naturally?", "seam"),
            ],
            "preserve": ["brass casing", "dial scale text", "chrome nozzle geometry", "tiled wall"],
        },
    ],
    ["edit_accuracy", "ocr_cer"], ["videoscore2"],
    ffa("Pure Code struggles with photoreal turbulent steam lighting.", "Pure DiT garbles gauge scale markings and drifts the entire brass/tile scene on Turn 2.", ["H3"]),
    (["H3"], ["D", "C"], "Local non-rigid steam/mist edit paired with rigid numeric dial update."),
    pres=["psnr_outside_mask", "ssim_outside_mask", "unintended_change_rate"], seam=["lighting_integration"], dur=5, fps=24,
))

T.append(task(
    "R3c_02", "R3_hybrid", "R3c_local_coupled_edit",
    axes(["edit_locality", "text_formula"], ["photoreal_lighting", "clean_typography"], coup="weak", dur="5s", turns=3),
    "Three-turn: aerial sunrise title edit then localized sun-flare addition",
    [
        {
            "turn_id": 1,
            "instruction": "Slow aerial drone glide over snow-dusted alpine peaks at golden sunrise, with crisp white centered typography reading 'EXPEDITION 2026'.",
            "constraints": [
                cons("c1", "text", {"strings": ["EXPEDITION 2026"], "exact": True}, "ocr", {"cer_max": 0.02}),
            ],
            "rubrics": [
                rub("r1", "Is 'EXPEDITION 2026' spelled accurately with razor-sharp edges?", "controllability"),
                rub("r2", "Are the snowy mountain peaks and sunrise clouds photorealistic?", "realism"),
                rub("r3", "Is the aerial camera glide smooth and steady?", "realism"),
                rub("r4", "Does the centered text contrast cleanly over the sky?", "seam"),
                rub("r5", "Is there zero text flickering across frames?", "controllability"),
            ],
        },
        {
            "turn_id": 2,
            "instruction": "Change only the centered text from 'EXPEDITION 2026' to 'SUMMIT REACHED'; keep the mountain terrain, clouds, lighting, and camera glide identical.",
            "constraints": [
                cons("c2", "text", {"strings": ["SUMMIT REACHED"], "exact": True}, "ocr", {"cer_max": 0.02}),
                cons("c3", "preserve_region", {"region": "outside_title_mask", "psnr_min": 35.0, "ucr_max": 0.02}, "program"),
            ],
            "rubrics": [
                rub("r1", "Does the title now read 'SUMMIT REACHED' cleanly with no ghosting of 'EXPEDITION 2026'?", "controllability"),
                rub("r2", "Are the mountain peaks pixel-identical to Turn 1 outside the text box?", "preservation"),
                rub("r3", "Do cloud shapes and camera glide match Turn 1 identically?", "preservation"),
                rub("r4", "Are the new characters sharp without diffusion artifacts?", "controllability"),
                rub("r5", "Is compositing over the background seamless?", "seam"),
            ],
            "preserve": ["mountain terrain", "clouds", "sunrise lighting", "camera trajectory"],
        },
        {
            "turn_id": 3,
            "instruction": "Add a subtle warm golden lens flare emerging just behind the rightmost mountain peak; keep the 'SUMMIT REACHED' title and the entire left half of the frame identical.",
            "constraints": [
                cons("c4", "text", {"strings": ["SUMMIT REACHED"], "exact": True}, "ocr", {"cer_max": 0.02}),
                cons("c5", "preserve_region", {"region": "left_half_and_title", "psnr_min": 30.0, "ucr_max": 0.05}, "program"),
            ],
            "rubrics": [
                rub("r1", "Does a realistic warm sun flare emerge behind the rightmost peak?", "realism"),
                rub("r2", "Does the title remain 'SUMMIT REACHED' (preserving Turn 2) cleanly?", "preservation"),
                rub("r3", "Are the left mountain peaks and clouds identical to Turn 2?", "preservation"),
                rub("r4", "Does the lens flare blend naturally without clipping artifacts?", "seam"),
                rub("r5", "Is camera motion unchanged across all three turns?", "preservation"),
            ],
            "preserve": ["SUMMIT REACHED title", "left terrain", "camera motion"],
        },
    ],
    ["edit_accuracy", "ocr_cer"], ["videoscore2"],
    ffa("Pure Code cannot synthesize photoreal alpine drone footage or realistic anamorphic sun flare.", "Pure DiT re-renders the entire mountain scene every turn, destroying cross-turn preservation.", ["H1", "H3"]),
    (["H1", "H3"], ["D", "C"], "Demonstrates decoupled 0-DiT text edit (Turn 2) + localized DiT light edit (Turn 3)."),
    pres=["psnr_outside_mask", "ssim_outside_mask", "unintended_change_rate", "cumulative_drift"], seam=["lighting_integration"], dur=5, fps=24,
))

T.append(task(
    "R3c_03", "R3_hybrid", "R3c_local_coupled_edit",
    axes(["edit_locality", "text_formula", "geometry_kinematics"], ["fluid_fire_smoke", "photoreal_lighting", "clean_typography"], coup="local_strong", dur="5s", turns=3),
    "Three-turn: candle ignition next to crisp brass compass then needle rotation",
    [
        {
            "turn_id": 1,
            "instruction": "Fixed close-up on a dark oak table showing a brass mechanical compass on the left with crisp engraved cardinal letters 'N', 'E', 'S', 'W' and its red needle pointing straight to 'N', beside an unlit white beeswax candle on the right.",
            "constraints": [
                cons("c1", "text", {"strings": ["N", "E", "S", "W"], "exact": True}, "ocr", {"cer_max": 0.05}),
                cons("c2", "vlm_checklist", {"items": ["unlit candle on right", "compass needle points N", "sharp brass markings"]}, "vlm"),
            ],
            "rubrics": [
                rub("r1", "Are cardinal markings N, E, S, W sharp and positioned correctly around the dial?", "controllability"),
                rub("r2", "Does the compass needle point cleanly toward 'N'?", "controllability"),
                rub("r3", "Is the candle clearly unlit?", "controllability"),
                rub("r4", "Do wood grain, beeswax, and brushed brass look photorealistic?", "realism"),
                rub("r5", "Is camera framing completely locked?", "controllability"),
            ],
        },
        {
            "turn_id": 2,
            "instruction": "Ignite a flickering warm flame on the candle wick casting subtle warm reflections onto the nearby brass rim of the compass; keep the compass markings 'N, E, S, W', needle pointing 'N', and oak table grain identical.",
            "constraints": [
                cons("c3", "text", {"strings": ["N", "E", "S", "W"], "exact": True}, "ocr", {"cer_max": 0.05}),
                cons("c4", "preserve_region", {"region": "outside_flame_and_rim_glow", "psnr_min": 26.0, "ucr_max": 0.12}, "program"),
            ],
            "rubrics": [
                rub("r1", "Does a realistic flickering flame burn atop the beeswax candle?", "realism"),
                rub("r2", "Does warm candlelight cast plausible reflections on the right rim of the brass compass?", "seam"),
                rub("r3", "Do the dial markings N, E, S, W stay completely sharp and uncorrupted?", "preservation"),
                rub("r4", "Does the needle still point straight to 'N'?", "preservation"),
                rub("r5", "Do distant wood grain areas remain unchanged from Turn 1?", "preservation"),
            ],
            "preserve": ["compass markings", "needle angle N", "oak wood grain"],
        },
        {
            "turn_id": 3,
            "instruction": "Rotate only the compass needle smoothly clockwise by 45 degrees so it points halfway between 'N' and 'E' (NE), while keeping the lit flickering candle flame, warm rim light, markings, and table identical.",
            "constraints": [
                cons("c5", "text", {"strings": ["N", "E", "S", "W"], "exact": True}, "ocr", {"cer_max": 0.05}),
                cons("c6", "preserve_region", {"region": "outside_compass_face_mask", "psnr_min": 28.0, "ucr_max": 0.08}, "program"),
            ],
            "rubrics": [
                rub("r1", "Does the compass needle now rotate cleanly by ~45 degrees toward NE?", "controllability"),
                rub("r2", "Does the candle remain lit with flickering flame (preserving Turn 2)?", "preservation"),
                rub("r3", "Do N, E, S, W markings remain sharp and undisturbed?", "preservation"),
                rub("r4", "Are oak table and candle body unchanged outside the compass face?", "preservation"),
                rub("r5", "Does glass glare over the rotated needle look physically coherent?", "seam"),
            ],
            "preserve": ["lit candle flame", "cardinal letters", "oak table"],
        },
    ],
    ["edit_accuracy", "ocr_cer"], ["videoscore2"],
    ffa("Pure Code struggles with photoreal flickering candle flame light transport onto aged brass.", "Pure DiT corrupts engraved dial letters under flame lighting and cannot rotate only the needle on Turn 3.", ["H3"]),
    (["H3"], ["D", "C"], "Flagship W5 test: local non-rigid flame (DiT) + rigid rotating needle & crisp dial (Code)."),
    pres=["psnr_outside_mask", "unintended_change_rate", "cumulative_drift"], seam=["lighting_integration"], dur=5, fps=24,
))

T.append(task(
    "R3c_04", "R3_hybrid", "R3c_local_coupled_edit",
    axes(["edit_locality", "text_formula"], ["fluid_fire_smoke", "material_refraction", "photoreal_lighting"], coup="local_strong", dur="5s", turns=2),
    "Two-turn: recolor poured liquid to cobalt blue while keeping beaker label crisp",
    [
        {
            "turn_id": 1,
            "instruction": "Fixed close-up inside a realistic lab fume hood: a gloved hand pours clear water from a glass Erlenmeyer flask into a cylindrical beaker featuring a crisp white printed label reading 'NaCl 1.0 M'.",
            "constraints": [
                cons("c1", "text", {"strings": ["NaCl 1.0 M"], "exact": True}, "ocr", {"cer_max": 0.03}),
                cons("c2", "vlm_checklist", {"items": ["clear water stream enters beaker", "crisp beaker label", "realistic glass refraction"]}, "vlm"),
            ],
            "rubrics": [
                rub("r1", "Does the beaker label read 'NaCl 1.0 M' crisply across curved glass?", "controllability"),
                rub("r2", "Does clear liquid pour naturally from the flask into the beaker?", "physics"),
                rub("r3", "Is the gloved hand anatomically plausible?", "realism"),
                rub("r4", "Do glass reflections and fume hood backdrop look photorealistic?", "realism"),
                rub("r5", "Is the framing completely steady?", "controllability"),
            ],
        },
        {
            "turn_id": 2,
            "instruction": "Turn the poured liquid and pooling solution inside the beaker into vivid cobalt-blue dye while keeping the printed label 'NaCl 1.0 M' sharp and readable, and keeping the hand, flask shape, and fume hood completely unchanged.",
            "constraints": [
                cons("c3", "text", {"strings": ["NaCl 1.0 M"], "exact": True}, "ocr", {"cer_max": 0.03}),
                cons("c4", "preserve_region", {"region": "outside_liquid_mask", "psnr_min": 27.0, "ucr_max": 0.10}, "program"),
            ],
            "rubrics": [
                rub("r1", "Are both the pouring stream and beaker solution now vivid cobalt blue?", "controllability"),
                rub("r2", "Does the printed label 'NaCl 1.0 M' remain completely legible and unstained?", "preservation"),
                rub("r3", "Does the blue solution refract realistically behind the curved glass wall?", "seam"),
                rub("r4", "Are hand motion, flask trajectory, and fume hood background identical to Turn 1?", "preservation"),
                rub("r5", "Is there zero blue color bleeding onto the white glove or bench?", "preservation"),
            ],
            "preserve": ["NaCl 1.0 M label", "gloved hand", "flask geometry", "fume hood"],
        },
    ],
    ["edit_accuracy", "ocr_cer"], ["videoscore2"],
    ffa("Pure Code cannot easily match photoreal gloved hand pouring and fluid refraction inside glass.", "Pure DiT smears the 'NaCl 1.0 M' label when recoloring the liquid behind curved glass.", ["H3"]),
    (["H3"], ["D", "C"], "Coupled fluid refraction behind crisp printed text label."),
    pres=["psnr_outside_mask", "unintended_change_rate"], seam=["refraction_consistency"], dur=5, fps=24,
))

# =========================================================================
T.append(task(
    "R3c_05", "R3_hybrid", "R3c_local_coupled_edit",
    axes(["edit_locality", "numeric_physics", "text_formula"], ["photoreal_lighting", "material_refraction", "clean_typography"], coup="weak", dur="8-10s", turns=3, asset="mesh_cc0"),
    "Three-turn: 1.0m pendulum material swap then quantitative annotation update",
    [
        {
            "turn_id": 1,
            "instruction": "Fixed front studio shot of a 1.0-meter simple pendulum with a shiny brushed-steel bob swinging smoothly from 10 degrees in front of a warm wood-paneled wall, completing at least 3 full oscillations in 7 seconds. Top-left crisp plaque reads 'L = 1.00 m | T = 2.01 s'.",
            "constraints": [
                cons("c1", "text", {"strings": ["L = 1.00 m | T = 2.01 s"], "exact": True}, "ocr", {"cer_max": 0.04}),
                cons("c2", "physics_quantity", {"quantity": "period_s", "value": 2.010, "color": "dark_on_light"}, "tracker", {"rel": 0.12}),
            ],
            "rubrics": [
                rub("r1", "Does the pendulum swing rhythmically with taut string over ~3+ full cycles?", "physics"),
                rub("r2", "Does the corner plaque read 'L = 1.00 m | T = 2.01 s' crisply?", "controllability"),
                rub("r3", "Are wood paneling and metallic reflections realistic?", "realism"),
                rub("r4", "Does the pivot remain fixed and string stay straight?", "physics"),
                rub("r5", "Is the camera completely stationary?", "controllability"),
            ],
        },
        {
            "turn_id": 2,
            "instruction": "Replace the brushed-steel bob with a translucent glowing amber-glass bob while keeping the exact swing period, string trajectory, wood wall, and plaque text 'L = 1.00 m | T = 2.01 s' identical.",
            "constraints": [
                cons("c3", "text", {"strings": ["L = 1.00 m | T = 2.01 s"], "exact": True}, "ocr", {"cer_max": 0.04}),
                cons("c4", "physics_quantity", {"quantity": "period_s", "value": 2.010, "color": "orange"}, "tracker", {"rel": 0.12}),
                cons("c5", "preserve_region", {"region": "outside_bob_mask", "psnr_min": 28.0, "ucr_max": 0.08}, "program"),
            ],
            "rubrics": [
                rub("r1", "Is the bob now translucent glowing amber glass?", "controllability"),
                rub("r2", "Does the swing period remain identical (~2.01 s) to Turn 1?", "preservation"),
                rub("r3", "Does the plaque 'L = 1.00 m | T = 2.01 s' stay crisp and unaltered?", "preservation"),
                rub("r4", "Does the amber bob cast soft warm glow/refraction onto the nearby wall?", "seam"),
                rub("r5", "Is the background wood wall unchanged outside the bob's path?", "preservation"),
            ],
            "preserve": ["swing period", "plaque text", "wood-paneled wall"],
        },
        {
            "turn_id": 3,
            "instruction": "Update only the corner plaque text to 'E = const | theta0 = 10 deg', keeping the amber-glass bob, its exact swing motion, and the wood wall identical.",
            "constraints": [
                cons("c6", "text", {"strings": ["E = const | theta0 = 10 deg"], "exact": True}, "ocr", {"cer_max": 0.04}),
                cons("c7", "preserve_region", {"region": "outside_plaque_mask", "psnr_min": 33.0, "ucr_max": 0.03}, "program"),
            ],
            "rubrics": [
                rub("r1", "Does the corner plaque now read 'E = const | theta0 = 10 deg' accurately?", "controllability"),
                rub("r2", "Does the pendulum bob remain amber glass (preserving Turn 2)?", "preservation"),
                rub("r3", "Does the pendulum trajectory remain identical to Turn 2?", "preservation"),
                rub("r4", "Is the wood wall outside the plaque completely unchanged?", "preservation"),
                rub("r5", "Is the updated plaque clean and well-integrated?", "seam"),
            ],
            "preserve": ["amber-glass bob", "swing trajectory", "wood-paneled wall"],
        },
    ],
    ["edit_accuracy", "period_rel_error", "ocr_cer"], ["videoscore2"],
    ffa("Pure Code struggles with photoreal amber-glass refraction and warm studio wood grain.", "Pure DiT ignores L=1.00m pendulum period (T=2.01s) and drifts across Turns 2 and 3.", ["H3", "H5"]),
    (["H3", "H5"], ["D"], "Combines quantitative RK4 pendulum physics + local material swap + 0-DiT label edit."),
    phys={"model": "pendulum", "params": {"length_m": 1.0, "theta0_deg": 10, "g": 9.81}},
    physm=["phygeneval"], pres=["psnr_outside_mask", "unintended_change_rate", "cumulative_drift"], seam=["lighting_integration"],
    dur=7, fps=24, asset_ids=["A_mesh_pendulum_rig"],
))

# =========================================================================
# R3d: Hybrid Global 3D Physics & Multi-Shot Persistence (4 tasks, ≈ W6)
# =========================================================================
T.append(task(
    "R3d_01", "R3_hybrid", "R3d_global_3d_physics",
    axes(["numeric_physics", "geometry_kinematics"], ["photoreal_lighting", "material_refraction"], coup="global_strong", dur="5s", asset="mesh_cc0"),
    "Photoreal 30-degree steel incline acceleration with wood reflections",
    one(
        "Photorealistic workshop bench bathed in soft window light: a 2.0-meter brushed-steel ramp sits inclined at exactly 30 degrees with subtle engraved meter tick marks. A glossy bright red lacquered cube starts from rest at the top and slides smoothly down under gravity (acceleration 4.905 m/s^2), casting crisp moving reflections and contact shadows onto the steel surface. Fixed perpendicular side view.",
        [
            cons("c1", "physics_quantity", {"quantity": "acceleration_along_incline", "value_m_s2": 4.905, "color": "red"}, "tracker", {"rel": 0.20}),
            cons("c2", "attribute", {"incline_angle_deg": 30, "start_velocity": 0}, "vlm"),
        ],
        [
            rub("r1", "Does the red cube start from rest and visibly accelerate down the ramp?", "physics"),
            rub("r2", "Does the cube remain flush against the steel ramp without sinking or hovering?", "physics"),
            rub("r3", "Does the ramp angle stay fixed at ~30 degrees without warping?", "controllability"),
            rub("r4", "Do brushed steel reflections of the red cube move accurately underneath it?", "realism"),
            rub("r5", "Are workshop bench textures and natural window shadows photorealistic?", "realism"),
        ],
    ),
    ["acceleration_rel_err", "trajectory_rmse"], ["videoscore2"],
    ffa("Pure Code struggles with photoreal workshop micro-scratches, global illumination, and metallic specular reflections.", "Pure DiT slides objects at near-uniform speed and often violates contact/angle constraints.", ["H5", "H4"]),
    (["H5", "H4"], ["D"], "RigidBench proves SSIM hides physics drift; requires simulator GT + photoreal rendering."),
    phys={"model": "incline", "params": {"theta_deg": 30, "mu": 0.0, "g": 9.81, "length_m": 2.0}},
    physm=["phygeneval", "videophy2_joint"], dur=3, fps=24, asset_ids=["A_mesh_incline_30deg"],
))

T.append(task(
    "R3d_02", "R3_hybrid", "R3d_global_3d_physics",
    axes(["numeric_physics", "geometry_kinematics"], ["photoreal_lighting"], coup="global_strong", dur="5s", asset="ref_image"),
    "Photoreal courtyard 45-degree projectile with moving sunlight shadow",
    one(
        "Fixed side view of a sunlit cobblestone courtyard with a 1-meter vertical wooden calibration pole in the foreground. A bright red leather ball is launched from the left at ground level at 45 degrees and 6.0 m/s, tracing a symmetric gravity parabola (apex 0.917 m, range 3.670 m) while casting a sharp moving shadow across the cobblestones below.",
        [
            cons("c1", "trajectory", {"model": "projectile", "v0": 6.0, "angle_deg": 45, "color": "red"}, "tracker", {"rmse_norm": 0.08}),
            cons("c2", "physics_quantity", {"quantity": "apex_height_m", "value": 0.917}, "tracker", {"rel": 0.20}),
            cons("c3", "physics_quantity", {"quantity": "range_m", "value": 3.670}, "tracker", {"rel": 0.20}),
        ],
        [
            rub("r1", "Does the red ball trace a clean symmetric parabola peaking near ~0.92 m and landing near ~3.67 m?", "physics"),
            rub("r2", "Does the ball decelerate rising to apex and accelerate falling toward the ground?", "physics"),
            rub("r3", "Does a realistic ground shadow track directly beneath the airborne ball on cobblestones?", "seam"),
            rub("r4", "Do cobblestone textures, leather stitching, and sunlit grass look photorealistic?", "realism"),
            rub("r5", "Does the 1-meter calibration pole stay rigid and unwarped?", "controllability"),
        ],
    ),
    ["trajectory_rmse", "quantity_rel_error"], ["videoscore2"],
    ffa("Pure Code lacks photoreal weathered cobblestones, foliage, and natural atmospheric sunlight.", "Pure DiT hallucinates non-parabolic arcs that violate v0=6.0 m/s and 45-deg gravity.", ["H5", "H4"]),
    (["H5", "H4"], ["D"], "Couples quantitative projectile kinematics with ground shadow realism."),
    phys={"model": "projectile", "params": {"v0": 6.0, "angle_deg": 45, "g": 9.81, "h0": 0.0}},
    physm=["phygeneval"], dur=3, fps=24, asset_ids=["A_img_courtyard_scale"],
))

T.append(task(
    "R3d_03", "R3_hybrid", "R3d_global_3d_physics",
    axes(["numeric_physics", "count_order"], ["photoreal_lighting", "material_refraction"], coup="global_strong", dur="5s"),
    "Photoreal billiard table head-on equal-mass elastic collision",
    one(
        "Top-down overhead shot of a sunlit emerald-baize billiard table with realistic felt grain and brass pocket rails. A glossy red billiard ball travels horizontally right at 2.0 m/s and strikes an identical stationary glossy blue billiard ball head-on: on elastic contact the red ball stops dead while the blue ball rolls smoothly right at 2.0 m/s.",
        [
            cons("c1", "trajectory", {"model": "elastic_collision_1d", "colors": ["red", "blue"]}, "tracker", {"rmse_norm": 0.08}),
            cons("c2", "physics_quantity", {"quantity": "momentum_exchange", "v1_after": 0.0, "v2_after": 2.0}, "tracker", {"rel": 0.20}),
            cons("c3", "order", {"events": ["red_approaches", "contact", "red_stops_blue_moves"]}, "tracker"),
        ],
        [
            rub("r1", "Do exactly two glossy balls (one red, one blue) remain intact throughout the clip?", "controllability"),
            rub("r2", "Is the blue ball strictly stationary before impact?", "physics"),
            rub("r3", "Does the red ball stop cleanly right at impact while the blue ball inherits the velocity?", "physics"),
            rub("r4", "Do emerald felt nap, wood rails, and soft shadows look photorealistic?", "realism"),
            rub("r5", "Are glossy specular highlights consistent across both spheres?", "realism"),
        ],
    ),
    ["trajectory_rmse", "conservation_error", "order_acc"], ["videoscore2"],
    ffa("Photoreal billiard felt fibers and glossy environment reflections are hard for Pure Code.", "Pure DiT frequently fails exact momentum exchange (both balls move or pass through each other).", ["H5", "H4"]),
    (["H5", "H4"], ["D"], "Equal-mass momentum conservation in a photoreal billiard setting."),
    phys={"model": "elastic_collision_1d", "params": {"m1": 0.17, "m2": 0.17, "v1": 2.0, "v2": 0.0, "x1": 0.2, "x2": 1.4, "radius": 0.03}},
    physm=["phygeneval", "videophy2_joint"], dur=3, fps=24,
))

T.append(task(
    "R3d_04", "R3_hybrid", "R3d_global_3d_physics",
    axes(["camera_trajectory", "count_order"], ["photoreal_lighting", "human_anatomy"], coup="global_strong", dur="12-15s"),
    "Three-shot persistent gallery room state under 180-deg viewpoint reversal",
    one(
        "A 12-second three-shot continuous scene inside a sunlit gallery room containing a white marble pedestal on the left, a folded emerald velvet cloth in the center, and an open brass pocket watch on a dark oak side table on the right. Shot 1 (0-4s): A person enters from the left, picks up the brass pocket watch, closes its lid, and places it atop the white pedestal. Shot 2 (4-8s): The camera smoothly orbits 180 degrees to the opposite wall while the person exits right. Shot 3 (8-12s): From the reversed viewpoint, the closed brass watch remains on the marble pedestal (now on the right side of the frame) and the oak side table sits empty on the left.",
        [
            cons("c1", "vlm_checklist", {"items": ["3 distinct shots/segments over 12s", "person moves and closes watch onto pedestal", "180-deg reversed geometry matches left-right flip", "closed watch persists on pedestal in Shot 3"]}, "vlm"),
        ],
        [
            rub("r1", "In Shot 1, does the person pick up the brass watch, close it, and place it onto the marble pedestal?", "controllability"),
            rub("r2", "Does Shot 2 execute a smooth ~180-degree camera transition to the opposite side of the gallery?", "controllability"),
            rub("r3", "In Shot 3, does the closed watch remain atop the pedestal while the oak side table is empty?", "preservation"),
            rub("r4", "Do left-right spatial positions in Shot 3 correctly mirror Shot 1 after the 180-deg flip?", "controllability"),
            rub("r5", "Are human anatomy, velvet folds, marble lighting, and brass reflections photorealistic?", "realism"),
        ],
    ),
    ["state_persistence", "scene_consistency", "camera_rot_err"], ["videoscore2", "vbench2_human_fidelity"],
    ffa("Pure Code cannot easily render photoreal human entrance and hand manipulation of the pocket watch.", "Pure DiT forgets object state changes across camera reversals (watch reappears on the table or lid opens).", ["H4"]),
    (["H4"], ["D", "C"], "CodeVid-Bench style multi-shot persistent scene state + human interaction + 180-deg camera flip."),
    dur=12, fps=24,
))
