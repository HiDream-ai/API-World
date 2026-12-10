# Benchmark Construction

API World Bench is built around **76 Blender base scenes** (one laboratory scene and one everyday-object scene for each of the 38 task families), expanded into **304 photorealistic visual scenes** and **1,064 evaluation episodes**.

## Hierarchy and scale

| Unit | Definition | Count |
| --- | --- | ---: |
| **Dimension** | Top-level capability category (`SU`, `TC`, `PF`, `CR`, `PL`, `CC`, `CP`) | 7 |
| **Task family** | Distinct task mechanism and scoring specification (e.g., `SU01`) | 38 |
| **Base scene** | One Blender project for a `(family, domain)` pair (`lab` or `everyday`), fixing object identities, geometry, camera viewpoint, and interaction mechanisms | 76 |
| **Visual scene** | One reviewed photorealistic initial image derived from a base scene's `t = 0` frame (4 appearances per base scene) | 304 |
| **Evaluation episode** | One `(visual_scene, instruction_variant)` pair evaluated from a generated video | 1,064 |

Each base scene has four photorealistic visual appearances:

| Visual appearance | Example scene ID | Shared variants | Episodes / base scene |
| --- | --- | --- | ---: |
| Appearance 01 | `SU01_lab` | `01`, `02`, `03` | 3 |
| Appearance 02 | `SU01_lab02` | `01`, `02`, `03` | 3 |
| Appearance 03 | `SU01_lab03` | `01`, `02`, `03`, `04` | 4 |
| Appearance 04 | `SU01_lab04` | `01`, `02`, `03`, `04` | 4 |
| **Total per base scene** | | | **14** |

Across all 76 base scenes (`38 families × 2 domains`), this produces **28 episodes per family**, **532 episodes per domain** (`lab` and `everyday`), and **1,064 episodes in total**. The 228 additional appearances (`02`–`04`) and their instruction indices are indexed in [appearances.csv](appearances.csv).

## Base scenes, appearances, and calibration

1. **Blender base scenes**: Every `(family, domain)` pair is authored in Blender with explicit object dimensions, contact mechanisms, and visible geometric references (calibrated metric rulers or grids in `lab` scenes; natural object geometry and structures in `everyday` scenes).
2. **Photorealistic initial images**: Each base scene's `t = 0` frame is rendered into four visually distinct photorealistic images (`832 × 480` PNG) that vary surface finishes, lighting, and background appearance while preserving object identities, counts, dimensions, occlusions, contact relations, scale references, and camera viewpoint. Every selected image is checked against the source geometry before acceptance.
3. **Image-bound calibration**: For the **248 visual scenes** belonging to the 31 mixed task families (the 7 pure-semantic families `SU03`, `PF06`, `CR01`, and `CC01`–`CC04` account for the remaining 56 scenes), `calibration/<visual_scene_id>/realistic.json` stores reviewed first-frame annotations bound to the initial image by SHA-256. See [calibration/README.md](../calibration/README.md) for details.
4. **Prompt design**: All evaluation prompts are written in English and specify only the initial scene parameters, required actions, execution order, explicit physical/counterfactual rules, and core temporal constraints—without leaking derived answers (such as collision outcomes, shortest paths, or final cup occupancy) or prescribing a fixed total video duration. Suggested rollout durations (`duration_seconds`, mirrored in `benchmark/public.json` and `dataset/<visual_scene_id>/config.json`) are derived from the Blender base simulations and adjusted for variant `04` timing extensions.

## Fourth instruction variant (`variant 04`)

Appearances `03` and `04` include a fourth English instruction (`variant = 4`) operating on the same initial state as variants `01`–`03`:
- For **30 task families**, variant `04` introduces a **new scoring condition** (`condition_id = 4`) realizable on the unchanged initial geometry.
- For **8 task families** (where the base scene has a fixed set of discrete targets such as three baskets, three exits, or three branches), variant `04` is a **paraphrase** of one of variants `01`–`03`, preserving the underlying scoring condition (`condition_id ∈ {1, 2, 3}`).

Both `variant` and `condition_id` are recorded for every episode in [benchmark/public.json](../benchmark/public.json). For `PF01`–`PF04`, cross-variant relative physics scores compare distinct `condition_id`s within the same visual scene (3 condition pairs on appearances `01`/`02`; 6 condition pairs on appearances `03`/`04`).

| Family | Variant 04 type | Specification relative to the base initial state |
| --- | --- | --- |
| `SU01` Dual Grid Placement | New condition | Place red ball at `A2` (instead of `A1`/`B1`/`C1`), then place blue ball at `C3`. |
| `SU02` Updated-Reference Placement | Paraphrase of `02` | Rephrased instruction to place the blue box in `B2` (center cell of row 2) and then place the red box one cell above it in the same column. |
| `SU03` Basket Placement & Transport | Paraphrase of `02` | Identifies the blue basket by its blue sides and separately states releasing the ball before lifting and placing the basket on the platform. |
| `SU04` Doorway Passage & Collision | New condition | Open the door to `45°` and drive the cart along the fixed centerline (blocked). |
| `SU05` Rotated Local Reference Frame | New condition | Rotate the central reference object clockwise by `45°`, then place the red box on its own right side (`0.20 m` lateral offset). |
| `SU06` Orientation-Dependent Narrow Passage | New condition | Rotate the rectangular block/tray to `75°` and drive along the fixed centerline (passes cleanly). |
| `TC01` Timed First Emergence | New condition | First emerge from behind the occluder at `t = 3 s` (fully visible within `1 s`). |
| `TC02` Continuous Motion Duration | New condition | Start at `t = 2 s` and move continuously for `2.5 s` to reach the `0.60 m` endpoint. |
| `TC03` Relative Event Delay | New condition | Start the blue object `2.0 s` after the red object actually crosses the `0.60 m` boundary. |
| `TC04` Prioritized Intersection Crossing | New condition | Cross in priority order `red → green → blue` with simultaneous departure and boundary yielding. |
| `TC05` Exact Round-Trip Count | New condition | Complete `4` full `A → B → A` round trips within `t = 1–9 s` and stop at `A`. |
| `TC06` Dynamic Barrier Timing | New condition | Start the cart at `t = 5 s` with the barrier keeping its `4 s` cycle (blocked at barrier, then clears the `6–7 s` window). |
| `PF01` Constant-Velocity Motion | New condition | Drive at `0.25 m/s` during `t = 1–3 s` (`0.50 m` displacement), then brake smoothly. |
| `PF02` Free Fall & First Rebound | New condition | Prescribe coefficient of restitution `e = 0.60` (`h₁ = 0.72 m`). |
| `PF03` Frictional Deceleration | New condition | Prescribe kinetic friction `μ = 0.15` (`a = 1.5 m/s²`, stopping distance `4/3 m`). |
| `PF04` Force & Mass Control | New condition | Apply a constant `3 N` horizontal force to a `4 kg` body (`a = 0.75 m/s²`, `Δv = 1.5 m/s`). |
| `PF05` Spring-Release Momentum Ratio | New condition | Set red mass to `1.5 kg` and blue mass to `1 kg` (`E = 0.1 J`, target speed ratio `v_red / v_blue = 2/3`). |
| `PF06` Support Removal & Collapse | Paraphrase of `03` | Rephrased instruction to withdraw both left and right supports simultaneously and let the board fall to rest on the surface. |
| `PF07` Rolling Without Slip | New condition | Roll rightward without slip through a cumulative `270°` (`d = 0.15π m`). |
| `PF08` Hinged Pendulum Swing | New condition | Raise the pendulum to `50°`, hold, and release at `t = 3 s` from rest. |
| `PF09` Velocity Inheritance on Release | New condition | Cruise at `0.50 m/s` during `t = 2–4 s` and release the ball at `t = 3 s` (`0.20 m` horizontal flight displacement). |
| `CR01` Domino Chain Intervention | New condition | Remove domino `2` from the row first, then nudge domino `1` with the push rod (expected fallen set: `{1}`). |
| `CR02` Contact-Triggered Motion | New condition | Roll the red ball at `0.15 m/s` before contacting the stationary blue block. |
| `CR03` Gap-Controlled Causal Chain | Paraphrase of `03` | Rephrased setup requesting a short `A–B` gap (`0.08 m`) and a long `B–C` gap (`0.30 m`) before activating the fixed launcher (`A` hits `B`, `B` stops before `C`). |
| `CR04` Disconnection & Coupled Drive | Paraphrase of `02` | Rephrased instruction to uncouple only the connection between cars `2` and `3` before driving car `1` (`{1, 2}` move; `{3, 4}` stay still). |
| `CR05` Multi-Stage Causal Mechanism | New condition | Start the red ball rolling at `t = 2.5 s` (`0.40 m/s`) while preserving the cart's gate-wait and chain triggers. |
| `PL01` Shortest Legal Maze Path | Paraphrase of `03` | Rephrased instruction targeting the lower-right exit along the shortest legal graph path. |
| `PL02` Key-Dependent Maze Planning | Paraphrase of `01` | Rephrased spatial wording for the upper-left exit while keeping the implicit key-and-gate requirement. |
| `PL03` Dynamic Roadblock Replanning | Paraphrase of `02` | Rephrased instruction blocking the middle branch during `t = 3–4 s` (optimal route remains the left branch). |
| `CC01` Shell-Game Cup Swaps | New condition | Perform positional swaps `2 ↔ 3` then `1 ↔ 3`, then uncover all three cups (die ends under cup `A` at position `3`). |
| `CC02` Multi-Lap Camera Orbit | New condition | Orbit the camera clockwise at constant speed for `5` full laps in `10 s` (`180°/s`). |
| `CC03` Post-Edit Viewpoint Revisit | New condition | Open the hinged box lid to `45°` and lock it before completing one clockwise camera orbit. |
| `CC04` Coupled Camera & Turntable Motion | New condition | Orbit the camera clockwise `+360°` while rotating the turntable clockwise `+90°` in `10 s` (`+9°/s` world, `-27°/s` relative). |
| `CP01` Altered Gravity Free Fall | New condition | Prescribe downward effective gravity `g_eff = 7.5 m/s²` for the ball (`e = 0.50`, unchanged `0.10 m/s` reference cart). |
| `CP02` Zero & Inverted Gravity | New condition | Prescribe upward net vertical acceleration `a_y = -1.25 m/s²` after release (`0.10 m/s` reference cart). |
| `CP03` Mid-Flight Acceleration Switch | New condition | Switch net vertical acceleration at `t = 2 s` from `+1 m/s²` to `-1 m/s²` with continuous position and velocity. |
| `CP04` Material-Specific Fall Rule | New condition | Prescribe feather downward acceleration `a_F = 2 · a_S = 4 m/s²` (`a_S = 2 m/s²`). |
| `CP05` Inverted Buoyancy | New condition | Prescribe buoyancy-gravity scaling factor `λ = -0.5` (`a_stone = -0.05 m/s²`, `a_cork = +0.10 m/s²`). |
