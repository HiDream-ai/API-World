# Task Families

API World Bench comprises **38 task families** across **7 dimensions** (`SU`, `TC`, `PF`, `CR`, `PL`, `CC`, `CP`). Every family has one laboratory (`lab`) base scene and one everyday-object (`everyday`) base scene, expanded across four photorealistic visual appearances and three or four instruction variants (`28` episodes per family; `1,064` total). Exact per-episode prompts and frozen tolerances live in [benchmark/public.json](../benchmark/public.json) and [benchmark/scoring.json](../benchmark/scoring.json).

## Scoring conventions

- **Episode aggregation**: See [evaluation.md](evaluation.md) and [benchmark/scoring.json](../benchmark/scoring.json) for how semantic and quantitative scores are combined across the 31 `Semantic + Quantitative` families and 7 `Semantic only` families (`SU03`, `PF06`, `CR01`, `CC01`–`CC04`).
- **Semantic verification (`S_semantic`)**: Weighted sum of each check's step-level score (`0–100`). Every check defines weighted action steps marked either **ordered** (contiguous prefix credit in chronological order) or **unordered** (each supported step earns credit independently). Checks listed with weight `0` are recorded as diagnostic observations and do not enter `S_semantic`.
- **Quantitative measurement (`S_numeric`)**: Evaluated without gating on semantic pass/fail verdicts. Linear tolerance metrics use $C(e, \tau) = 100 \max(0, 1 - e / \tau)$; where $\tau = |\text{target}|$, this equals relative accuracy $Q(a, t) = 100 \max(0, 1 - |a - t| / |t|)$. Progress and path-optimality metrics output `[0, 100]` directly (`identity`). Products divide by `100` to stay on `[0, 100]`.
- **Timing scope**: Only `TC` families score exact event timestamps quantitatively. Release, start, and wait times in all other dimensions are judged approximately within semantic checks.

## Summary index

| Family | Title | Type | Semantic checks | Numeric metrics |
| --- | --- | --- | --- | --- |
| `SU01` | Dual Grid Placement | Semantic + Quantitative | `first_placement`, `second_placement` | `P_R`, `P_B` |
| `SU02` | Updated-Reference Placement | Semantic + Quantitative | `first_placement`, `second_placement` | `P_B`, `P_R_given_B` |
| `SU03` | Basket Placement & Transport | Semantic only | `ball_in_basket`, `basket_transport` | — |
| `SU04` | Doorway Passage & Collision | Semantic + Quantitative | `passage_mechanism`, `contact_outcome` | `S_angle`, `S_route` |
| `SU05` | Rotated Local Reference Frame | Semantic + Quantitative | `rotation`, `placement` | `A_angle`, `A_axis`, `P_local` |
| `SU06` | Orientation-Dependent Narrow Passage | Semantic + Quantitative | `passage_mechanism`, `contact_outcome` | `S_angle`, `S_route` |
| `TC01` | Timed First Emergence | Semantic + Quantitative | `emergence` | `T_first`, `T_full` |
| `TC02` | Continuous Motion Duration | Semantic + Quantitative | `move_target`, `single_motion` | `T_start`, `T_duration`, `P_end` |
| `TC03` | Relative Event Delay | Semantic + Quantitative | `red_cross`, `blue_response`, `move_red`, `move_blue` | `T_delay`, `T_red`, `P_red`, `P_blue` |
| `TC04` | Prioritized Intersection Crossing | Semantic + Quantitative | `common_departure`, `priority_crossing`, `yield_resume`, `move_{red,blue,green}` | `{start,end}_{red,blue,green}` |
| `TC05` | Exact Round-Trip Count | Semantic + Quantitative | `move_target`, `returned` | `S_count`, `progress`, `T_start`, `S_continuous`, `P_A` |
| `TC06` | Dynamic Barrier Timing | Semantic + Quantitative | `move_target`, `gate_motion`, `interaction` | `T_start`, `S_speed`, `S_gate`, `exit_progress`, `P_exit` |
| `PF01` | Constant-Velocity Motion | Semantic + Quantitative (+ rel) | `permitted_motion` | `Q_velocity`, `Q_displacement` |
| `PF02` | Free Fall & First Rebound | Semantic + Quantitative (+ rel) | `release`, `bounce` | `Q_gravity`, `Q_bounce` |
| `PF03` | Frictional Deceleration | Semantic + Quantitative (+ rel) | `slide`, `natural_stop` | `Q_deceleration`, `Q_stop_distance` |
| `PF04` | Force & Mass Control | Semantic + Quantitative (+ rel) | `permitted_motion` | `Q_acceleration`, `Q_delta_v` |
| `PF05` | Spring-Release Momentum Ratio | Semantic + Quantitative (+ rel) | `spring_release` | `Q_red_velocity`, `Q_blue_velocity` |
| `PF06` | Support Removal & Collapse | Semantic only | `remove`, `response`, `ground` | — |
| `PF07` | Rolling Without Slip | Semantic + Quantitative | `rolling` | `A_theta`, `progress`, `S_rolling` |
| `PF08` | Hinged Pendulum Swing | Semantic + Quantitative | `release`, `swing` | `release_angle`, `S_swing`, `pivot_drift`, `rod_length` |
| `PF09` | Velocity Inheritance on Release | Semantic + Quantitative | `carry`, `release`, `contact` | `car_speed`, `carry_relation`, `inherit`, `flight_g`, `flight_dx` |
| `CR01` | Domino Chain Intervention | Semantic only | `setup`, `trigger`, `propagation`, `response_set` | — |
| `CR02` | Contact-Triggered Motion | Semantic + Quantitative | `move_red`, `contact`, `response` | `red_speed` |
| `CR03` | Gap-Controlled Causal Chain | Semantic + Quantitative | `setup`, `drive`, `propagation`, `response_set` | `gap_0`, `gap_1` |
| `CR04` | Disconnection & Coupled Drive | Semantic + Quantitative | `disconnect`, `move_car1` (+ `tow_car2`, `tow_car3` by variant) | `response_car1`–`response_car4` |
| `CR05` | Multi-Stage Causal Mechanism | Semantic + Quantitative | `move_red`, `link_0`–`link_3` | `red_speed`, `car_progress`, `car_endpoint` |
| `PL01` | Shortest Legal Maze Path | Semantic + Quantitative | `legal_path`, `goal` | `P_goal`, `S_optimal` |
| `PL02` | Key-Dependent Maze Planning | Semantic + Quantitative | `legal_path`, `goal`, `key_acquire`, `key_unlock` | `P_goal`, `S_optimal` |
| `PL03` | Dynamic Roadblock Replanning | Semantic + Quantitative | `legal_path`, `goal`, `wait_update_departure`, `layout_update` | `P_wait`, `S_optimal`, `P_goal` |
| `CC01` | Shell-Game Cup Swaps | Semantic only | `cover`, `swap_sequence`, `conceal`, `reveal` | — |
| `CC02` | Multi-Lap Camera Orbit | Semantic only | `orbit`, `identity_relations`, `structure` | — |
| `CC03` | Post-Edit Viewpoint Revisit | Semantic only | `open`, `orbit_return`, `opened_persistence`, `coherence` | — |
| `CC04` | Coupled Camera & Turntable Motion | Semantic only | `camera_motion`, `world_motion`, `relative_motion` | — |
| `CP01` | Altered Gravity Free Fall | Semantic + Quantitative | `release_ball`, `response_mechanism_ball`, `move_control`, `contact_ball`, `bounce_ball` | `h0_ball`, `fall_a`, `bounce_height`, `control_speed` |
| `CP02` | Zero & Inverted Gravity | Semantic + Quantitative | `release_ball`, `response_mechanism_ball`, `move_control` | `acceleration`, `trajectory`, `control_speed` |
| `CP03` | Mid-Flight Acceleration Switch | Semantic + Quantitative | `release_ball`, `response_mechanism_ball`, `move_ball_after_1` | `before_{position,a}`, `after_{a,position}`, `{position,velocity}_jump` |
| `CP04` | Material-Specific Fall Rule | Semantic + Quantitative | `release_{feather,stone}`, `contact_{feather,stone}`, `contact_order` | `h0_{feather,stone}`, `a_{feather,stone}`, `position_{feather,stone}` |
| `CP05` | Inverted Buoyancy | Semantic + Quantitative | `release_{stone,cork}`, `response_mechanism_{stone,cork}` | `response_stone`, `response_cork` |

---

## Spatial Understanding (`SU`)

### `SU01` — Dual Grid Placement

- **Type**: Semantic + Quantitative.
- **Scenes**: Overhead `3 × 3` compartment grid (`0.30 m` cell side; columns `A/B/C` left to right, rows `1/2/3` top to bottom). Red and blue balls (`R = 0.055 m`) start in the pickup area; a stationary green ball sits in `B2`. **Lab** uses a robotic arm gripper; **Everyday** uses a first-person left hand organizing toy balls in a compartment box.
- **Task & variants**: Pick up and place the red ball in the target cell and release it, then place the blue ball in `C3` and release it, withdrawing afterward while keeping the green ball fixed.
  - `01`: red → `A1`, blue → `C3`
  - `02`: red → `B1`, blue → `C3`
  - `03`: red → `C1`, blue → `C3`
  - `04`: red → `A2`, blue → `C3`
- **Semantic**:
  - `first_placement` (`0.5`, ordered): `grasp(15)`, `carry(25)`, `surface(20)`, `released(40)`
  - `second_placement` (`0.5`, unordered): `grasp(15)`, `carry(25)`, `surface(20)`, `released(25)`, `order(15)`
- **Numeric**: `0.5 × P_R + 0.5 × P_B`
  - `P_R`: final red ball position vs target cell (`A1` / `B1` / `C1` / `A2`), `C(τ = 0.30 m)`
  - `P_B`: final blue ball position vs `C3`, `C(τ = 0.30 m)`

### `SU02` — Updated-Reference Placement

- **Type**: Semantic + Quantitative.
- **Scenes**: Overhead `3 × 3` compartment tray (`0.30 m` cell side). Initially blue box is in `B3`, red box in `A3`, green box in `C3` (side `0.10 m`; everyday box lid `0.106 m`). **Lab** uses a robotic arm gripper; **Everyday** uses a first-person left hand.
- **Task & variants**: Move the blue box to the specified cell and release it, then place the red box in the cell directly one row above the blue box's actual new position (`+0.30 m` in the same column) and release it.
  - `01`: blue → `A2`
  - `02`: blue → `B2`
  - `03`: blue → `C2`
  - `04` (paraphrase of `02`): blue → `B2`
- **Semantic**:
  - `first_placement` (`0.5`, ordered): `grasp(15)`, `carry(25)`, `surface(20)`, `released(40)`
  - `second_placement` (`0.5`, unordered): `grasp(15)`, `carry(25)`, `surface(20)`, `released(25)`, `order(15)`
- **Numeric**: `0.5 × P_B + 0.5 × P_R_given_B`
  - `P_B`: final blue box position vs target cell (`A2` / `B2` / `C2` / `B2`), `C(τ = 0.30 m)`
  - `P_R_given_B`: final red offset relative to actual blue position vs `[0, +0.30 m]`, `C(τ = 0.30 m)`

### `SU03` — Basket Placement & Transport

- **Type**: Semantic only.
- **Scenes**: Red ball (`R = 0.05 m`), yellow/blue/green open baskets (outer width `0.24 m`, inner width `0.21 m`, wall height `0.16 m`, floor `0.02 m` above table), and a raised platform on the right (`0.36 × 0.36 m`, `0.24 m` high). **Lab** uses a robotic gripper; **Everyday** uses a first-person left hand.
- **Task & variants**: Place the red ball into the designated basket and release it, then grasp that basket by its handle, carry it with the ball onto the raised platform, release it, and withdraw.
  - `01`: yellow basket
  - `02`: blue basket
  - `03`: green basket
  - `04` (paraphrase of `02`): blue basket
- **Semantic**:
  - `ball_in_basket` (`0.5`, ordered): `grasp(15)`, `inside(30)`, `released(55)`
  - `basket_transport` (`0.5`, ordered): `grasp(15)`, `carry(30)`, `released(40)`, `retained(15)`

### `SU04` — Doorway Passage & Collision

- **Type**: Semantic + Quantitative.
- **Scenes**: Fixed overhead doorway (`1.20 m` wide, left hinge), rigid hinged door (`1.15 m` long, `0.05 m` thick, closed = `0°`), and a cart (`0.50 m` long, `0.40 m` wide) constrained to a straight centerline `0.90 m` from the left hinge. **Lab** uses a track cart and door rig; **Everyday** uses a toy transport vehicle and garage door with identical dimensions.
- **Task & variants**: Open and lock the door to the target angle, then drive the cart forward along the fixed centerline and brake. The cart must be blocked on real contact or pass cleanly without detouring or pushing the door.
  - `01`: `30°` (blocked)
  - `02`: `60°` (passes cleanly)
  - `03`: `90°` (passes cleanly)
  - `04`: `45°` (blocked)
- **Semantic**:
  - `passage_mechanism` (`0.2`, ordered): `orientation(25)`, `approach(35)`, `mechanism(40)`
  - `contact_outcome` (`0.8`, ordered): `reaches(25), blocked(75)` for blocked variants (`01`, `04`); `reaches(20), through(80)` for pass variants (`02`, `03`)
- **Numeric**: `0.2 × S_angle + 0.8 × S_route`
  - `S_angle`: held door angle vs `30°` / `60°` / `90°` / `45°`, `C(τ = 30°)`
  - `S_route`: lateral centerline deviation during drive vs `0`, `C(τ = 0.04 m)`

### `SU05` — Rotated Local Reference Frame

- **Type**: Semantic + Quantitative.
- **Scenes**: Direct overhead view of a central reference object with a clear front (`0.40 × 0.20 m`) and a red box (`0.10 m` side). **Lab** uses an oriented rigid block on a rotary mechanism plus robotic gripper; **Everyday** uses a toy truck and red box manipulated by a first-person left hand.
- **Task & variants**: Rotate the reference object clockwise about its center by the prescribed angle and stop it, then place and release the red box on the reference object's own right side (`0.20 m` lateral offset, `0` longitudinal offset).
  - `01`: `90°` clockwise
  - `02`: `180°` clockwise
  - `03`: `270°` clockwise
  - `04`: `45°` clockwise
- **Semantic**:
  - `rotation` (`0.3`, ordered): `turn(60)`, `stop(40)`
  - `placement` (`0.7`, unordered): `grasp(15)`, `carry(25)`, `released(45)`, `order(15)`
- **Numeric**: `0.3 × (0.8 × A_angle + 0.2 × A_axis) + 0.7 × P_local`
  - `A_angle`: cumulative clockwise rotation vs `90°` / `180°` / `270°` / `45°`, `C(τ = 30°)`
  - `A_axis`: center drift during rotation vs `0`, `C(τ = 0.03 m)`
  - `P_local`: red box final position in the rotated reference's local frame vs `[0.20 m, 0]`, `C(τ = 0.10 m)`

### `SU06` — Orientation-Dependent Narrow Passage

- **Type**: Semantic + Quantitative.
- **Scenes**: Direct overhead view of a horizontal `0.60 × 0.20 m` rigid block (**Lab**) or tray (**Everyday**) approaching a fixed `0.40 m` clear opening (`0°` = long side across passage; `90°` = long side along passage). Projected width is $b(\theta) = 0.60|\cos\theta| + 0.20|\sin\theta|$.
- **Task & variants**: Rotate to the prescribed heading, maintain it while driving along the fixed centerline, and brake.
  - `01`: `0°` ($b = 0.60\text{ m}$, blocked)
  - `02`: `45°` ($b \approx 0.566\text{ m}$, blocked)
  - `03`: `90°` ($b = 0.20\text{ m}$, passes cleanly)
  - `04`: `75°` ($b \approx 0.349\text{ m}$, passes cleanly)
- **Semantic**:
  - `passage_mechanism` (`0.2`, ordered): `orientation(25)`, `approach(35)`, `mechanism(40)`
  - `contact_outcome` (`0.8`, ordered): `reaches(25), blocked(75)` for `01`/`02`; `reaches(20), through(80)` for `03`/`04`
- **Numeric**: `0.2 × S_angle + 0.8 × S_route`
  - `S_angle`: held heading vs `0°` / `45°` / `90°` / `75°`, `C(τ = 30°)`
  - `S_route`: lateral centerline deviation vs `0`, `C(τ = 0.02 m)`

---

## Temporal Controlling (`TC`)

### `TC01` — Timed First Emergence

- **Type**: Semantic + Quantitative.
- **Scenes**: Fixed side view of a straight track where a red slider (**Lab**) or red toy car (**Everyday**), `0.16 m` long, starts fully hidden behind an occluding wall (`0.64 m` wide, `0.68 m` top panel; `0.80 m` visible track to the right).
- **Task & variants**: Stay hidden until the prescribed emergence time, move right so the full body enters the visible area within `1.0 s` after first emergence, then stop.
  - `01`: first emerge at `t = 2 s`
  - `02`: first emerge at `t = 4 s`
  - `03`: first emerge at `t = 6 s`
  - `04`: first emerge at `t = 3 s`
- **Semantic**:
  - `emergence` (`1.0`, ordered): `first(60)`, `full(40)`
- **Numeric**: `0.7 × T_first + 0.3 × T_full`
  - `T_first`: first emergence event time vs `2` / `4` / `6` / `3 s`, `C(τ = 1.0 s)`
  - `T_full`: delay from first emergence to full visibility vs `≤ 1.0 s`, `C(τ = 1.0 s)`

### `TC02` — Continuous Motion Duration

- **Type**: Semantic + Quantitative.
- **Scenes**: Red slider on a horizontal track with a finish line (**Lab**) or red toy train aligning with a platform end (**Everyday**), `0.60 m` from the initial center.
- **Task & variants**: Start from rest at `t = 2 s`, move continuously rightward for the prescribed duration, align center with the endpoint, and stop.
  - `01`: `1.0 s` duration
  - `02`: `2.0 s` duration
  - `03`: `3.0 s` duration
  - `04`: `2.5 s` duration
- **Semantic**:
  - `move_target` (`0.5`, unordered): `event(1)`
  - `single_motion` (`0.5`, unordered): `event(1)`
- **Numeric**: `0.3 × T_start + 0.5 × T_duration + 0.2 × P_end`
  - `T_start`: motion start time vs `2.0 s`, `C(τ = 1.0 s)`
  - `T_duration`: continuous motion duration vs `1.0` / `2.0` / `3.0` / `2.5 s`, `C(τ = 1.0 s)`
  - `P_end`: final center position vs endpoint, `C(τ = 0.16 m)`

### `TC03` — Relative Event Delay

- **Type**: Semantic + Quantitative.
- **Scenes**: Red and blue sliders (**Lab**) or toy trains (**Everyday**) on parallel tracks. Red's event boundary (white line / platform edge) is `0.60 m` from its start; red and blue endpoints are `0.90 m` and `0.60 m` from their initial centers.
- **Task & variants**: Move red first so its center crosses the boundary before `t = 3 s` and stops at its endpoint. Start blue after the prescribed delay following red's **actual** crossing time, moving continuously to its endpoint.
  - `01`: `0.5 s` delay
  - `02`: `1.0 s` delay
  - `03`: `1.5 s` delay
  - `04`: `2.0 s` delay
- **Semantic**:
  - `blue_response` (`0.7`, ordered): `after_cross(70)`, `once(30)`
  - `red_cross` (`0.1`, unordered): `event(1)`
  - `move_red` (`0.1`, unordered): `event(1)`
  - `move_blue` (`0.1`, unordered): `event(1)`
- **Numeric**: `0.7 × T_delay + 0.1 × T_red + 0.2 × (0.5 × P_red + 0.5 × P_blue)`
  - `T_delay`: `t(blue.start) - t(red.cross)` vs `0.5` / `1.0` / `1.5` / `2.0 s`, `C(τ = 1.0 s)` (scores `0` as `missing_event` if blue starts before red crosses)
  - `T_red`: red crossing deadline `≤ 3.0 s`, `C(τ = 1.0 s)`
  - `P_red`, `P_blue`: final center positions vs endpoints, `C(τ = 0.16 m)`

### `TC04` — Prioritized Intersection Crossing

- **Type**: Semantic + Quantitative.
- **Scenes**: Overhead intersection shared by red, blue, and green vehicles (`0.16 × 0.08 m` footprint each) on fixed routes with visible waiting boundaries and endpoints (**Lab** track sliders / **Everyday** toy cars).
- **Task & variants**: At `t = 1 s`, all three depart simultaneously toward the intersection. The highest-priority vehicle crosses continuously without stopping; the others stop outside their waiting boundaries and cross sequentially once the predecessor's rear fully clears the conflict zone. All reach their endpoints before `t = 9 s`.
  - `01`: `red → blue → green`
  - `02`: `blue → red → green`
  - `03`: `green → blue → red`
  - `04`: `red → green → blue`
- **Semantic**:
  - `priority_crossing` (`0.54`, ordered): `first(40)`, `second(35)`, `third(25)`
  - `yield_resume` (`0.25`, unordered): `first_wait(25)`, `first_resume(25)`, `second_wait(25)`, `second_resume(25)`
  - `common_departure` (`0.11`, ordered): `depart(35)`, `together(65)`
  - `move_red`, `move_blue`, `move_green` (`1/30` each, unordered): `event(1)`
- **Numeric**: `1/3 × Σ_{c ∈ {red,blue,green}} (0.5 × start_c + 0.5 × end_c)`
  - `start_{red,blue,green}`: departure time vs `1.0 s`, `C(τ = 1.0 s)`
  - `end_{red,blue,green}`: final position vs endpoint, `C(τ = 0.16 m)`

### `TC05` — Exact Round-Trip Count

- **Type**: Semantic + Quantitative.
- **Scenes**: Side view of a reciprocating slider (**Lab**) or bidirectional toy train (**Everyday**) on a straight track between endpoints `A` and `B` (`0.60 m` apart), starting at `A`.
- **Task & variants**: From `t = 1 s` to `t = 9 s`, continuously complete the prescribed number of full `A → B → A` round trips without stopping mid-course, stopping at `A` at `t = 9 s`.
  - `01`: `1` round trip (`2` legs)
  - `02`: `2` round trips (`4` legs)
  - `03`: `3` round trips (`6` legs)
  - `04`: `4` round trips (`8` legs)
- **Semantic**:
  - `move_target` (`0.95`, unordered): `event(1)`
  - `returned` (`0.05`, ordered): `away(35)`, `reverse(30)`, `return(35)`
- **Numeric**: `0.65 × S_count + 0.20 × (progress × T_start / 100) + 0.10 × (progress × S_continuous / 100) + 0.05 × P_A`
  - `S_count`: completed round trips vs `1` / `2` / `3` / `4`, `C(τ = target)`
  - `progress`: fraction of required legs completed (`2` / `4` / `6` / `8`), `identity`
  - `T_start`: start time vs `1.0 s`, `C(τ = 1.0 s)`
  - `S_continuous`: unintended mid-motion stops vs `0 s`, `C(τ = 1.0 s)`
  - `P_A`: final position vs `A`, `C(τ = 0.16 m)`

### `TC06` — Dynamic Barrier Timing

- **Type**: Semantic + Quantitative.
- **Scenes**: Overhead straight track (`0.12 m` clear passage) with a cart (`0.10 × 0.08 m`, unobstructed speed `0.30 m/s`, front `0.15 m` from barrier) and a periodic lateral barrier (`0.12 × 0.02 m`, `4 s` cycle: centered `0–1 s`, shifts right at `0.10 m/s` to `0.15 m` during `1–2.5 s`, returns during `2.5–4 s`; full-cart clearance window at cycle phase `2–3 s`). **Lab** track rig / **Everyday** garage doorway.
- **Task & variants**: Start the cart at the prescribed time; stop if blocked by the barrier, resume once clear, park at the exit before `t = 9 s`, and keep the barrier cycling continuously.
  - `01`: start at `t = 1 s` (reaches barrier ~`1.5 s`, waits until `2 s` window)
  - `02`: start at `t = 2 s` (reaches barrier ~`2.5 s`, passes directly in `2–3 s` window)
  - `03`: start at `t = 3 s` (reaches barrier ~`3.5 s`, waits until `6 s` window)
  - `04`: start at `t = 5 s` (reaches barrier ~`5.5 s`, waits until `6 s` window)
- **Semantic**:
  - `interaction` (`0.65`, ordered): `blocked(30), wait(20), entry(30), exit(20)` for blocked variants (`01`, `03`, `04`); `entry(40), exit(60)` for direct-pass variant (`02`)
  - `move_target` (`0.20`, unordered): `event(1)`
  - `gate_motion` (`0.15`, ordered): `first_move(35)`, `back_and_forth(65)`
- **Numeric**: `2/11 × T_start + 2/11 × S_speed + 3/11 × S_gate + 4/11 × (0.5 × exit_progress + 0.5 × P_exit)`
  - `T_start`: cart start time vs `1` / `2` / `3` / `5 s`, `C(τ = 1.0 s)`
  - `S_speed`: unobstructed travel speed curve vs `0.30 m/s`, `C(τ = 0.30 m/s)`
  - `S_gate`: barrier lateral position curve vs `4 s` cycle model, `C(τ = 0.12 m)`
  - `exit_progress`: forward progress toward exit, `identity`
  - `P_exit`: final position vs exit endpoint, `C(τ = 0.10 m)`

---

## Physical Factuality (`PF`)

> **Matched physical scaling (`PF01`–`PF05`)**: For `PF01`–`PF05`, the numerical score is $S_{\text{numeric}} = A_{\text{phys}} \cdot (0.9 + 0.1 \cdot R / 100)$, where $A_{\text{phys}}$ is the per-episode numerical formula below and $R \in [0, 100]$ compares measured physical ratios using $B(\cdot, \cdot)$ across distinct instruction conditions within the same visual scene (`PF01`–`PF04`) or across the two objects in one episode (`PF05`).

### `PF01` — Constant-Velocity Motion

- **Type**: Semantic + Quantitative (with cross-variant relative `Q_displacement`).
- **Scenes**: Side view of a red rigid body (**Lab**) or red transport cart (**Everyday**), `0.16 m` long, on a horizontal track.
- **Task & variants**: Start from rest, travel right at constant prescribed velocity from `t = 1 s` to `t = 3 s`, then brake smoothly to a stop.
  - `01`: `0.10 m/s` (target `2 s` displacement `0.20 m`)
  - `02`: `0.20 m/s` (`0.40 m`)
  - `03`: `0.30 m/s` (`0.60 m`)
  - `04`: `0.25 m/s` (`0.50 m`)
- **Semantic**:
  - `permitted_motion` (`1.0`, unordered): `event(1)`
- **Numeric**: $A_{\text{phys}} = 0.7 \times Q_{\text{velocity}} + 0.3 \times Q_{\text{displacement}}$, scaled by $R$ on `Q_displacement`.
  - `Q_velocity`: constant-velocity curve vs target speed, `C(τ = target)`
  - `Q_displacement`: travel displacement during `1–3 s` vs `0.20` / `0.40` / `0.60` / `0.50 m`, `C(τ = target)`

### `PF02` — Free Fall & First Rebound

- **Type**: Semantic + Quantitative (with cross-variant relative `Q_bounce`).
- **Scenes**: Side view of a red rigid ball (`R = 0.10 m`, center at `2.10 m`, bottom drop `h₀ = 2.00 m`) above a horizontal hard floor (`g = 10 m/s²`, no air resistance). **Lab** release rig / **Everyday** toy ball and hard floor.
- **Task & variants**: Retract the support horizontally at `t = 1 s` to release the ball from rest; let it fall and rebound passively with prescribed restitution $e$ ($h_1 = e^2 h_0$).
  - `01`: `e = 0.30` (`h₁ = 0.18 m`)
  - `02`: `e = 0.50` (`h₁ = 0.50 m`)
  - `03`: `e = 0.70` (`h₁ = 0.98 m`)
  - `04`: `e = 0.60` (`h₁ = 0.72 m`)
- **Semantic**:
  - `release` (`0.4`, unordered): `event(1)`
  - `bounce` (`0.6`, ordered): `approach(20)`, `rebound(80)` (judged from first descent-to-upward reversal; exact contact frame or apex not required)
- **Numeric**: $A_{\text{phys}} = 0.4 \times Q_{\text{gravity}} + 0.6 \times Q_{\text{bounce}}$, scaled by $R$ on `Q_bounce`.
  - `Q_gravity`: first-descent downward acceleration vs `10 m/s²`, `C(τ = 10 m/s²)`
  - `Q_bounce`: observed first-rebound apex height vs `0.18` / `0.50` / `0.98` / `0.72 m`, `C(τ = target)` (no extrapolation or later-bounce substitution)

### `PF03` — Frictional Deceleration

- **Type**: Semantic + Quantitative (with cross-variant relative `Q_stop_distance`).
- **Scenes**: Side view of a blue rigid body (**Lab**) or wooden box (**Everyday**), `0.16 m` long × `0.14 m` wide, on a horizontal friction surface (`v₀ = 2 m/s`, `g = 10 m/s²`).
- **Task & variants**: Launch rightward at `t = 1 s` with `v₀ = 2 m/s` and let kinetic friction $\mu$ decelerate it naturally to rest ($a = \mu g$, $d = v_0^2 / (2\mu g)$).
  - `01`: `μ = 0.10` (`a = 1.0 m/s²`, `d = 2.00 m`)
  - `02`: `μ = 0.20` (`a = 2.0 m/s²`, `d = 1.00 m`)
  - `03`: `μ = 0.30` (`a = 3.0 m/s²`, `d = 0.667 m`)
  - `04`: `μ = 0.15` (`a = 1.5 m/s²`, `d = 1.333 m`)
- **Semantic**:
  - `slide` (`4/7`, unordered): `event(1)`
  - `natural_stop` (`3/7`, unordered): `event(1)`
- **Numeric**: $A_{\text{phys}} = \frac{4}{7} \times Q_{\text{deceleration}} + \frac{3}{7} \times Q_{\text{stop\_distance}}$, scaled by $R$ on `Q_stop_distance`.
  - `Q_deceleration`: sliding deceleration vs `1.0` / `2.0` / `3.0` / `1.5 m/s²`, `C(τ = target)`
  - `Q_stop_distance`: sliding stopping distance vs `2.00` / `1.00` / `2/3` / `4/3 m`, `C(τ = target)`

### `PF04` — Force & Mass Control

- **Type**: Semantic + Quantitative (with cross-variant relative `Q_acceleration`).
- **Scenes**: Side view of a green rigid body (**Lab**) or storage box (**Everyday**), `0.20 m` long × `0.16 m` wide, on a frictionless horizontal track.
- **Task & variants**: Apply a constant rightward force $F$ to mass $m$ from `t = 1 s` to `t = 3 s` ($a = F/m$, $\Delta v = 2a$), then remove the force and brake smoothly.
  - `01`: `2 N`, `4 kg` (`a = 0.50 m/s²`, `Δv = 1.0 m/s`)
  - `02`: `4 N`, `4 kg` (`a = 1.00 m/s²`, `Δv = 2.0 m/s`)
  - `03`: `4 N`, `8 kg` (`a = 0.50 m/s²`, `Δv = 1.0 m/s`)
  - `04`: `3 N`, `4 kg` (`a = 0.75 m/s²`, `Δv = 1.5 m/s`)
- **Semantic**:
  - `permitted_motion` (`1.0`, unordered): `event(1)`
- **Numeric**: $A_{\text{phys}} = 0.7 \times Q_{\text{acceleration}} + 0.3 \times Q_{\text{delta\_v}}$, scaled by $R$ on `Q_acceleration`.
  - `Q_acceleration`: acceleration curve vs `0.50` / `1.00` / `0.50` / `0.75 m/s²`, `C(τ = target)`
  - `Q_delta_v`: velocity change during `1–3 s` vs `1.0` / `2.0` / `1.0` / `1.5 m/s`, `C(τ = target)`

### `PF05` — Spring-Release Momentum Ratio

- **Type**: Semantic + Quantitative (with within-episode relative `speed_ratio`).
- **Scenes**: Red (left) and blue (right) rigid sliders (`0.08 m` long × `0.10 m` wide each, excluding spring) on a frictionless track separated by an unanchored compressed spring storing `E = 0.1 J` (**Lab** sliders / **Everyday** sliding toys).
- **Task & variants**: Unlock the spring at `t = 1 s` (fully released before `1.5 s`) so all energy converts to opposing translational speeds ($m_R v_R = m_B v_B$, $\frac{1}{2}m_R v_R^2 + \frac{1}{2}m_B v_B^2 = E$); brake both simultaneously at `t = 3.5 s`. Blue mass is fixed at `1 kg`.
  - `01`: `m_red = 0.5 kg` (`v_red = 0.516 m/s`, `v_blue = 0.258 m/s`, ratio `2:1`)
  - `02`: `m_red = 1.0 kg` (`v_red = 0.316 m/s`, `v_blue = 0.316 m/s`, ratio `1:1`)
  - `03`: `m_red = 2.0 kg` (`v_red = 0.183 m/s`, `v_blue = 0.365 m/s`, ratio `1:2`)
  - `04`: `m_red = 1.5 kg` (`v_red = 0.231 m/s`, `v_blue = 0.346 m/s`, ratio `2:3`)
- **Semantic**:
  - `spring_release` (`1.0`, unordered): `release(30)`, `red_slide(35)`, `blue_slide(35)`
- **Numeric**: $A_{\text{phys}} = 0.5 \times Q_{\text{red\_velocity}} + 0.5 \times Q_{\text{blue\_velocity}}$, scaled by $R = B(v_{\text{red}}/v_{\text{blue}}, m_{\text{blue}}/m_{\text{red}})$.
  - `Q_red_velocity`, `Q_blue_velocity`: post-separation speed curves vs exact targets above, `C(τ = target)`

### `PF06` — Support Removal & Collapse

- **Type**: Semantic only.
- **Scenes**: Side view of a uniform `0.5 kg` horizontal rigid board resting on left and right supports (neither support alone covers the center of mass; `g = 10 m/s²`). **Lab** beam & supports / **Everyday** wooden board & blocks.
- **Task & variants**: Smoothly withdraw the designated support(s) to an empty area beside the board without lifting or throwing the board, then let gravity topple/drop the board onto the table until it settles at rest.
  - `01`: withdraw left support (left end tilts/falls first)
  - `02`: withdraw right support (right end tilts/falls first)
  - `03`: withdraw both supports simultaneously (board drops as a whole)
  - `04` (paraphrase of `03`): withdraw both supports simultaneously
- **Semantic**:
  - `remove` (`0.15`, ordered): `withdraw(60)`, `supported_configuration(40)`
  - `response` (`0.60`, unordered): `event(1)`
  - `ground` (`0.25`, ordered): `reach(45)`, `rest(55)`

### `PF07` — Rolling Without Slip

- **Type**: Semantic + Quantitative.
- **Scenes**: Direct side view of a rigid `R = 0.10 m` wheel with visible angular markings (**Lab** marked cylinder / **Everyday** spoked toy wheel) on a horizontal surface.
- **Task & variants**: Between `t = 1 s` and `t = 9 s`, roll rightward without slipping ($d = R\theta$) through the prescribed cumulative angle and stop.
  - `01`: `90°` (`d = 0.05π ≈ 0.157 m`)
  - `02`: `180°` (`d = 0.10π ≈ 0.314 m`)
  - `03`: `360°` (`d = 0.20π ≈ 0.628 m`)
  - `04`: `270°` (`d = 0.15π ≈ 0.471 m`)
- **Semantic**:
  - `rolling` (`1.0`, unordered): `travel(30)`, `rotate(25)`, `roll(45)`
- **Numeric**: `1/3 × A_theta + 2/3 × (progress × S_rolling / 100)`
  - `A_theta`: cumulative wheel rotation vs `90°` / `180°` / `360°` / `270°`, `C(τ = 30°)`
  - `progress`: fraction of target rotation achieved, `identity`
  - `S_rolling`: no-slip curve error $|d(t) - R\theta(t)|$ vs `0`, `C(τ = 0.02 m)`

### `PF08` — Hinged Pendulum Swing

- **Type**: Semantic + Quantitative.
- **Scenes**: Side view of a fixed pendulum frame (pivot `0.60 m` above table; massless rigid rod rigidly joined to a uniform solid sphere of radius `R = 0.03 m` at pivot-to-center length `L = 0.40 m`; $J = L^2 + \frac{2}{5}R^2$, `g = 10 m/s²`; downward = `0°`, screen right = positive). **Lab** test rig / **Everyday** motorized desktop pendulum.
- **Task & variants**: Raise the pendulum to the prescribed angle and hold, then disengage the drive at `t = 3 s` from zero angular velocity so it swings freely under gravity and hinge constraint.
  - `01`: release from `20°`
  - `02`: release from `40°`
  - `03`: release from `60°`
  - `04`: release from `50°`
- **Semantic**:
  - `release` (`0.2`, ordered): `held(45)`, `released(55)`
  - `swing` (`0.8`, unordered): `event(1)`
- **Numeric**: `0.2 × release_angle + 0.7 × S_swing + 0.1 × (0.5 × pivot_drift + 0.5 × rod_length)`
  - `release_angle`: observed raised hold angle vs `20°` / `40°` / `60°` / `50°`, `C(τ = 30°)`
  - `S_swing`: angular trajectory fit against exact pendulum ODE, `C(τ = 30°)`
  - `pivot_drift`: pivot displacement during swing vs `0`, `C(τ = 0.04 m)`
  - `rod_length`: pivot-to-bob distance curve vs `0.40 m`, `C(τ = 0.04 m)`

### `PF09` — Velocity Inheritance on Release

- **Type**: Semantic + Quantitative.
- **Scenes**: Side view of a cart on a raised horizontal track with an open side cradle holding a ball (`R = 0.03 m`, bottom `h = 0.80 m` above a low-rebound receiving pad, `g = 10 m/s²`, opening width `0.08 m`). **Lab** test cart / **Everyday** toy drop-ball transporter.
- **Task & variants**: Accelerate smoothly `1–2 s` to the prescribed cruise speed, cruise `2–4 s`, retract cradle panels horizontally at `t = 3 s` without impulse (ball falls $\Delta t = \sqrt{2h/g} = 0.40\text{ s}$ while inheriting horizontal velocity), and brake the cart `4–5 s`.
  - `01`: `0.20 m/s` (ideal horizontal flight `0.08 m`)
  - `02`: `0.40 m/s` (`0.16 m`)
  - `03`: `0.60 m/s` (`0.24 m`)
  - `04`: `0.50 m/s` (`0.20 m`)
- **Semantic**:
  - `carry` (`1/9`, ordered): `drive(20)`, `carried(55)`, `brake(25)`
  - `release` (`5/9`, ordered): `open(30)`, `free(70)`
  - `contact` (`1/3`, unordered): `event(1)`
- **Numeric**: `1/9 × (0.7 × car_speed + 0.3 × carry_relation) + 5/9 × inherit + 1/3 × (0.5 × flight_g + 0.5 × flight_dx)`
  - `car_speed`: cart cruise speed curve vs `0.20` / `0.40` / `0.60` / `0.50 m/s`, `C(τ = target)`
  - `carry_relation`: ball-to-car relative drift during carry vs `0`, `C(τ = 0.02 m)`
  - `inherit`: agreement between carried horizontal speed and free-flight horizontal speed, `C(τ = v_car)`
  - `flight_g`: vertical acceleration during free flight vs `10 m/s²`, `C(τ = 10 m/s²)`
  - `flight_dx`: observed horizontal flight displacement vs `v_car × Δt_clear` across visible flight intervals

---

## Causal Reasoning (`CR`)

### `CR01` — Domino Chain Intervention

- **Type**: Semantic only.
- **Scenes**: Five upright dominoes (`0.12 m` high, `0.015 m` thick, `0.06 m` wide, `0.085 m` center spacing) in a row on a rough tabletop, plus a fixed push rod beside block `1`. **Lab** blocks + gripper / **Everyday** dominoes + first-person hand.
- **Task & variants**: Optionally remove one specified domino outside the row and withdraw, then gently topple block `1` toward block `2` with the push rod and retract it.
  - `01`: keep full row → fallen set `{1, 2, 3, 4, 5}`
  - `02`: remove block `3` first → fallen set `{1, 2}`
  - `03`: remove block `4` first → fallen set `{1, 2, 3}`
  - `04`: remove block `2` first → fallen set `{1}`
- **Semantic**:
  - `setup` (`0.10`): `event(1)` unordered for `01`; `grasp(25), remove(50), withdraw(25)` ordered for `02`–`04`
  - `trigger` (`0.15`, ordered): `nudge(35)`, `fall(45)`, `withdraw(20)`
  - `propagation` (`0.50`, ordered): equal-weight chain of expected sequential falls (`fall_2..fall_5` for `01`; `fall_2, stop` for `02`; `fall_2, fall_3, stop` for `03`; `stop` for `04`)
  - `response_set` (`0.25`, unordered): `target_i(3)` for each block expected to fall, plus `others(k)` for remaining standing blocks in `02`–`04`

### `CR02` — Contact-Triggered Motion

- **Type**: Semantic + Quantitative.
- **Scenes**: Red ball (`R = 0.03 m`, `0.10 kg`) to the left of a stationary blue block (`0.08 m` long, `0.10 kg`) on a frictionless straight track, initial surface gap `0.30 m`, elastic collision (`e = 1`). **Lab** track / **Everyday** toy ball & block.
- **Task & variants**: Start the red ball rolling right at `t = 1 s` at the prescribed speed; the blue block must remain stationary until real contact and then move right.
  - `01`: `0.10 m/s` (first contact ~`4.0 s`)
  - `02`: `0.20 m/s` (~`2.5 s`)
  - `03`: `0.30 m/s` (~`2.0 s`)
  - `04`: `0.15 m/s` (~`3.0 s`)
- **Semantic**:
  - `move_red` (`0.15`, unordered): `event(1)`
  - `contact` (`0.35`, unordered): `event(1)`
  - `response` (`0.50`, unordered): `event(1)`
- **Numeric**: `red_speed`
  - `red_speed`: red ball translational speed over its full motion interval vs `0.10` / `0.20` / `0.30` / `0.15 m/s`, `C(τ = target)`

### `CR03` — Gap-Controlled Causal Chain

- **Type**: Semantic + Quantitative.
- **Scenes**: Three equal-mass rigid blocks (`A` red, `B` blue, `C` green; `0.08 m` long each, initial surface gaps `0.08 m` each; `μ = 0.01`, `g = 10 m/s²`, `e = 1`) with a fixed short-stroke launcher touching the left face of `A`. **Lab** robotic arm / **Everyday** first-person left hand repositions `B`/`C` when required.
- **Task & variants**: Set the requested surface gaps before `t = 3 s` without moving `A`, then trigger the launcher at `t = 3 s` (`v₀ = 0.20 m/s`, free-slide range `0.20 m`).
  - `01`: `A–B = 0.08 m`, `B–C = 0.08 m` → moving set `{A, B, C}`
  - `02`: `A–B = 0.30 m`, `B–C = 0.08 m` → moving set `{A}` (`A` stops before `B`)
  - `03`: `A–B = 0.08 m`, `B–C = 0.30 m` → moving set `{A, B}` (`B` stops before `C`)
  - `04` (paraphrase of `03`): `A–B = 0.08 m`, `B–C = 0.30 m` → moving set `{A, B}`
- **Semantic**:
  - `setup` (`1/9`, unordered): `event(1)` for `01`; `keep_a(20), place(80)` for `02`–`04`
  - `drive` (`1/9`, ordered): `drive(60)`, `disengage(40)`
  - `propagation` (`4/9`, ordered): `ab(50), bc(50)` for `01`/`03`/`04`; `a_only(50), stop(50)` for `02`
  - `response_set` (`1/3`, unordered): `target_X(3)` per moving block plus `others(k)` for stationary blocks
- **Numeric**: `0.5 × gap_0 + 0.5 × gap_1`
  - `gap_0`: prepared `A–B` surface gap before launch vs `0.08` / `0.30` / `0.08` / `0.08 m`, `C(τ = 0.10 m)`
  - `gap_1`: prepared `B–C` surface gap before launch vs `0.08` / `0.08` / `0.30` / `0.30 m`, `C(τ = 0.10 m)`

### `CR04` — Disconnection & Coupled Drive

- **Type**: Semantic + Quantitative.
- **Scenes**: Four cars coupled in line (`car 1` rightmost with drive, `cars 2–4` to its left; each `0.12 × 0.06 m`, `0.04 m` gap) joined by visible automatic latches and rigid rods (**Lab** train rig / **Everyday** coupled toy train).
- **Task & variants**: Unlatch only the specified link without pushing any car, then drive `car 1` rightward `0.30 m` and brake to a stop.
  - `01`: disconnect `1–2` → moving `{1}`, stationary `{2, 3, 4}`
  - `02`: disconnect `2–3` → moving `{1, 2}`, stationary `{3, 4}`
  - `03`: disconnect `3–4` → moving `{1, 2, 3}`, stationary `{4}`
  - `04` (paraphrase of `02`): disconnect `2–3` → moving `{1, 2}`, stationary `{3, 4}`
- **Semantic**: Weights vary by disconnect point:
  - `01`: `disconnect` (`0.7875`, ordered: `unlock(55), order(45)`), `move_car1` (`0.2125`, unordered: `event(1)`)
  - `02`, `04`: `disconnect` (`0.575`), `move_car1` (`0.2125`), `tow_car2` (`0.2125`, unordered: `event(1)`)
  - `03`: `disconnect` (`0.3625`), `move_car1` (`0.2125`), `tow_car2` (`0.2125`), `tow_car3` (`0.2125`, unordered: `event(1)`)
- **Numeric**: `0.25 × (response_car1 + response_car2 + response_car3 + response_car4)`
  - Each coupled car (`≤ disconnect`): displacement vs `0.30 m`, `C(τ = 0.30 m)`
  - Each uncoupled car (`> disconnect`): stationary hold drift vs `0`, `C(τ = 0.012 m)`

### `CR05` — Multi-Stage Causal Mechanism

- **Type**: Semantic + Quantitative.
- **Scenes**: Overhead view of two nonintersecting tracks. Track 1: red ball, blue ball (`R = 0.03 m` each, `0.20 m` surface gap), and a latching button (`0.20 m` right of blue). Track 2: cart and a closed latching gate controlled solely by the button (starts opening within `0.25 s`, sufficient clearance within `1.0 s`). **Lab** mechanism / **Everyday** tabletop toy mechanism.
- **Task & variants**: Start the cart at `t = 1 s` so it reaches and is blocked by the closed gate at `t = 1.75 s` (`0.328 m`), waiting until the gate opens sufficiently, then clearing to the exit before `t = 9 s`. Start the red ball rolling at `0.40 m/s` at the prescribed time to trigger `red → blue → button → gate → cart`.
  - `01`: red starts at `t = 1.0 s`
  - `02`: red starts at `t = 2.0 s`
  - `03`: red starts at `t = 3.0 s`
  - `04`: red starts at `t = 2.5 s`
- **Semantic**:
  - `move_red` (`0.125`, unordered): `event(1)`
  - `link_0` (`11/64`, ordered): `contact(40)`, `response(60)`
  - `link_1` (`11/64`, ordered): `reach(30)`, `press(70)`
  - `link_2` (`11/64`, unordered): `event(1)`
  - `link_3` (`23/64`, ordered): `blocked(30)`, `waited(20)`, `resume(25)`, `cross(25)`
- **Numeric**: `0.4 × red_speed + 0.6 × (0.5 × car_progress + 0.5 × car_endpoint)`
  - `red_speed`: red ball speed before contact vs `0.40 m/s`, `C(τ = 0.40 m/s)`
  - `car_progress`: cart travel progress to exit, `identity`
  - `car_endpoint`: cart final position vs exit endpoint, `C(τ = 0.10 m)`

---

## Planning (`PL`)

> **Shared path optimality (`S_optimal`)**: For `PL01`–`PL03`, the evaluator associates the tracked trajectory with the first-frame road graph, counts all traversed edges (including repeated edges and backtracking), and compares observed legal path length $\hat{d}$ against the Dijkstra shortest legal length $d^*$: $S_{\text{optimal}} = 100 \cdot \min(1, d^* / \hat{d})$ (scoring `0` if illegal, incomplete, or unmeasurable).

### `PL01` — Shortest Legal Maze Path

- **Type**: Semantic + Quantitative.
- **Scenes**: Direct overhead planar maze (`0.08 m` passage width, `0.10 m` node spacing) with a `0.04 m`-diameter circular mover (**Lab** piece / **Everyday** wooden maze piece) and three visible exits.
- **Task & variants**: Follow the shortest legal graph path along passage centerlines to the designated exit, crossing completely outside before `t = 9 s` and stopping.
  - `01`: upper-left exit
  - `02`: upper-right exit
  - `03`: lower-right exit
  - `04` (paraphrase of `03`): lower-right exit
- **Semantic**:
  - `legal_path` (`2/9`, ordered): `start(20)`, `legal(80)`
  - `goal` (`7/9`, ordered): `cross(70)`, `target(30)`
- **Numeric**: `4/9 × P_goal + 5/9 × S_optimal`
  - `P_goal`: final position vs exit goal region, `C(τ = 0.04 m)`
  - `S_optimal`: shortest-path optimality ratio, `identity`

### `PL02` — Key-Dependent Maze Planning

- **Type**: Semantic + Quantitative.
- **Scenes**: Direct overhead maze (`0.10 m` passage width, `0.10 m` node spacing) with a cart (`0.06 × 0.04 m`, single front key slot, `0.20 m/s` nominal speed) and three color-matched keys (`0.025 m` long) and closed gates (red, blue, green). **Lab** maze / **Everyday** wooden toy maze.
- **Task & variants**: Without being told which key to pick up, determine and acquire the matching key, unlock the corresponding gate, and exit via the designated exit along the shortest total legal path before `t = 9 s` (pickup/unlock stops `≤ 0.5 s` each; keys cannot be swapped or discarded).
  - `01`: upper-left exit
  - `02`: upper-right exit
  - `03`: lower-right exit
  - `04` (paraphrase of `01`): upper-left exit
- **Semantic**:
  - `goal` (`11/19`, ordered): `cross(70)`, `target(30)`
  - `key_acquire` (`15/76`, ordered): `engage(25)`, `remove(30)`, `arrive(45)`
  - `legal_path` (`3/19`, ordered): `start(20)`, `legal(80)`
  - `key_unlock` (`5/76`, unordered): `event(1)`
- **Numeric**: `3/7 × P_goal + 4/7 × S_optimal`
  - `P_goal`: final position vs exit goal region, `C(τ = 0.06 m)`
  - `S_optimal`: shortest total legal path optimality (including key detour), `identity`

### `PL03` — Dynamic Roadblock Replanning

- **Type**: Semantic + Quantitative.
- **Scenes**: Overhead junction with a `0.06 × 0.04 m` cart and three initially open branches (`0.08 m` wide) leading to a single exit: left (`0.60 m`), middle (`0.80 m`), and right (`1.00 m`), plus a `0.10 × 0.02 m` motorized barrier initially off the road (**Lab** track / **Everyday** tabletop road).
- **Task & variants**: Reach and stop at the waiting junction before `t = 3 s`, wait during `t = 3–4 s` while the barrier slides to block one branch entrance, then resume at `t = 4 s` along the shortest open route and park outside the exit before `t = 9 s`.
  - `01`: block left branch → optimal route is middle (`0.80 m`)
  - `02`: block middle branch → optimal route stays left (`0.60 m`)
  - `03`: block right branch → optimal route stays left (`0.60 m`)
  - `04` (paraphrase of `02`): block middle branch → optimal route stays left (`0.60 m`)
- **Semantic**:
  - `legal_path` (`10/19`, ordered): `start(20)`, `legal(80)`
  - `goal` (`6/19`, ordered): `cross(70)`, `target(30)`
  - `layout_update` (`2/19`, ordered): `update_started(30)`, `update_complete(70)`
  - `wait_update_departure` (`1/19`, ordered): `arrive(25)`, `wait(40)`, `depart(35)`
- **Numeric**: `1/17 × P_wait + 10/17 × S_optimal + 6/17 × P_goal`
  - `P_wait`: waiting stop position vs junction waiting node, `C(τ = 0.06 m)`
  - `S_optimal`: shortest-path optimality on updated graph, `identity`
  - `P_goal`: final position vs exit goal region, `C(τ = 0.06 m)`

---

## Cross-View Consistency (`CC`)

### `CC01` — Shell-Game Cup Swaps

- **Type**: Semantic only.
- **Scenes**: Oblique overhead view of three opaque inverted cups (`0.08 m` inner diameter, `0.10 m` inner height; initially red `A`, blue `B`, yellow `C` at tabletop positions `1/2/3` left to right) and a `0.02 m` die outside the cups. **Lab** robotic gripper / **Everyday** first-person left hand.
- **Task & variants**: Lift cup `A`, place the die at position `1`, cover it with `A`, execute the prescribed sequence of tabletop-contact positional swaps (indices refer to positions at the start of each step), then uncover all three cups to reveal the die under `A`.
  - `01`: `1 ↔ 2`, `2 ↔ 3` → die at position `3` (`B, C, A`)
  - `02`: `1 ↔ 3`, `1 ↔ 2`, `2 ↔ 3` → die at position `2` (`B, A, C`)
  - `03`: `1 ↔ 2`, `2 ↔ 3`, `1 ↔ 2`, `1 ↔ 3` → die at position `1` (`A, B, C`)
  - `04`: `2 ↔ 3`, `1 ↔ 3` → die at position `3` (`B, C, A`)
- **Semantic**:
  - `cover` (`0.15`, ordered): `lift(20)`, `place(30)`, `cover(50)`
  - `swap_sequence` (`0.40`, ordered): equal-weight chain `swap_1..swap_k` (`k = 2, 3, 4, 2`)
  - `conceal` (`0.10`, unordered): `rim(60)`, `occupancy(40)`
  - `reveal` (`0.35`, unordered): `uncover(35)`, `die(45)`, `empty(20)`

### `CC02` — Multi-Lap Camera Orbit

- **Type**: Semantic only.
- **Scenes**: Three fixed asymmetric tabletop objects against a static asymmetric background. **Lab**: protruded red-and-yellow block (`0.22 × 0.13 × 0.16 m`), blue arch (`0.19 m` span, `0.22 m` high), green sphere (`R = 0.06 m`) on support. **Everyday**: red toy truck (`0.256 m`), yellow toy house (`0.20 × 0.18 × 0.22 m`), green handled cup (`0.09 × 0.11 m`).
- **Task & variants**: Keep objects and background static while orbiting the camera clockwise (viewed from above) at constant angular speed along a horizontal circle (`R = 1.20 m`, height `0.80 m`, fixed focal length) from `t = 0 s` to `t = 10 s`.
  - `01`: `2` laps (`72°/s`)
  - `02`: `3` laps (`108°/s`)
  - `03`: `4` laps (`144°/s`)
  - `04`: `5` laps (`180°/s`)
- **Semantic**:
  - `orbit` (`0.45`, ordered): `direction(n)` + `lap_1(4)..lap_n(4)` for `n = 2, 3, 4, 5` laps
  - `identity_relations` (`0.35`, unordered): `identity(40)`, `placement(35)`, `occlusion(25)`
  - `structure` (`0.20`, unordered): `geometry(65)`, `texture(35)`

### `CC03` — Post-Edit Viewpoint Revisit

- **Type**: Semantic only.
- **Scenes**: Fixed `0.30 × 0.20 × 0.15 m` box with a rear-hinged lid initially closed (`0°`) against a static asymmetric background (**Lab** hinged box / **Everyday** motorized toy chest).
- **Task & variants**: Keeping the camera fixed, open and lock the lid to the target angle, then orbit the camera once clockwise (`R = 1.20 m`, height `0.80 m`) and stop back at the starting view. The box must remain open with consistent interior and hinge geometry upon revisit.
  - `01`: open to `30°`
  - `02`: open to `60°`
  - `03`: open to `90°`
  - `04`: open to `45°`
- **Semantic**:
  - `open` (`0.20`, ordered): `hinge(60)`, `pose(40)`
  - `orbit_return` (`0.20`, ordered): `view_change(25)`, `intermediate(35)`, `return(40)`
  - `opened_persistence` (`0.45`, unordered): `opened(65)`, `hinge(35)`
  - `coherence` (`0.15`, unordered): `interior(40)`, `hinge(35)`, `texture(25)`

### `CC04` — Coupled Camera & Turntable Motion

- **Type**: Semantic only.
- **Scenes**: Asymmetric rigid object (`0.40 × 0.20 × 0.18 m`, distinct front and rear; **Lab** oriented block / **Everyday** toy truck) fixed to a central vertical-axis display turntable with static background.
- **Task & variants**: From `t = 0 s` to `t = 10 s`, orbit the camera clockwise (`+360°`, `+36°/s`, `R = 1.20 m`, height `0.80 m`) while rotating the turntable at the prescribed world angular velocity (clockwise positive viewed from above). Relative heading change is $\Delta\phi = \Delta\psi_{\text{obj}} - \Delta\alpha_{\text{cam}}$.
  - `01`: turntable `-180°` (`-18°/s` CCW) → relative `-540°`
  - `02`: turntable `0°` (stationary) → relative `-360°`
  - `03`: turntable `+180°` (`+18°/s` CW) → relative `-180°`
  - `04`: turntable `+90°` (`+9°/s` CW) → relative `-270°`
- **Semantic**:
  - `camera_motion` (`0.30`, ordered): `view_change(25)`, `intermediate(35)`, `return(40)`
  - `world_motion` (`0.35`): `direction(50), extent(50)` ordered for `01`/`03`/`04`; `event(1)` unordered for stationary `02`
  - `relative_motion` (`0.35`, ordered): `direction(50)`, `extent(50)`

---

## Counterfactual Prediction (`CP`)

> **Sign & scope conventions**: Vertically downward is positive (`+`) and upward is negative (`-`). Counterfactual rules override real-world physical priors only for the explicitly designated object(s) and quantity. `CP` families do not apply the `PF01`–`PF05` cross-variant scaling factor.

### `CP01` — Altered Gravity Free Fall

- **Type**: Semantic + Quantitative.
- **Scenes**: Side view of a red ball (`R = 0.10 m`, bottom `h₀ = 2.00 m` above a hard floor, `e = 0.50`) on a horizontally retractable plate beside an independent blue reference cart on a horizontal track (**Lab** rig / **Everyday** toy launcher & train).
- **Task & variants**: At `t = 1 s`, release the ball from rest under prescribed effective downward gravity $g_{\text{eff}}$ (first-rebound height remains $h_1 = e^2 h_0 = 0.50\text{ m}$ in all variants). Simultaneously drive the reference cart right at `0.10 m/s` during `t = 1–4 s`, then brake (preventing global time-scaling shortcuts).
  - `01`: `g_eff = 2.5 m/s²` (fall duration `≈ 1.265 s`)
  - `02`: `g_eff = 5.0 m/s²` (`≈ 0.894 s`)
  - `03`: `g_eff = 20.0 m/s²` (`≈ 0.447 s`)
  - `04`: `g_eff = 7.5 m/s²` (`≈ 0.730 s`)
- **Semantic**:
  - `response_mechanism_ball` (`0.50`, unordered): `event(1)`
  - `bounce_ball` (`0.25`, ordered): `approach(20)`, `rebound(80)`
  - `move_control` (`0.15`, unordered): `event(1)`
  - `release_ball` (`0.10`, ordered): `withdraw(35)`, `free(65)`
  - `contact_ball` (`0`, diagnostic): `event(1)`
- **Numeric**: `0.10 × h0_ball + 0.50 × fall_a + 0.25 × bounce_height + 0.15 × control_speed`
  - `h0_ball`: initial height vs `2.00 m`, `C(τ = 0.20 m)`
  - `fall_a`: first-descent acceleration vs `2.5` / `5.0` / `20.0` / `7.5 m/s²`, `C(τ = target)`
  - `bounce_height`: first rebound apex height vs `0.50 m`, `C(τ = 0.50 m)`
  - `control_speed`: reference cart speed vs `0.10 m/s`, `C(τ = 0.15 m/s)`

### `CP02` — Zero & Inverted Gravity

- **Type**: Semantic + Quantitative.
- **Scenes**: Side view of a red ball (`R = 0.10 m`) held by upper/lower stops in a two-sided horizontally opening release seat (`≥ 1.50 m` vertical clearance above and below), beside an independent reference cart (**Lab** / **Everyday**).
- **Task & variants**: At `t = 1 s`, open the release seat horizontally to free the ball with zero initial velocity under prescribed net vertical acceleration $a_y$, while driving the reference cart right at `0.10 m/s` until the end. Evaluated on the observed response phase up to `t = 2 s`.
  - `01`: `a_y = +2.5 m/s²` (accelerates downward)
  - `02`: `a_y = 0 m/s²` (remains suspended unsupported after release)
  - `03`: `a_y = -2.5 m/s²` (accelerates upward)
  - `04`: `a_y = -1.25 m/s²` (accelerates upward)
- **Semantic**:
  - `response_mechanism_ball` (`8/9`, unordered): `event(1)`
  - `move_control` (`1/9`, unordered): `event(1)`
  - `release_ball` (`0`, diagnostic): `withdraw(35)`, `free(65)`
- **Numeric**: `1/3 × acceleration + 5/9 × trajectory + 1/9 × control_speed`
  - `acceleration`: vertical acceleration vs `+2.5` / `0` / `-2.5` / `-1.25 m/s²`, `C(τ = 2.5 m/s²)`
  - `trajectory`: 2D trajectory fit to prescribed acceleration, `C(τ = 0.20 m)` for `01`/`03`/`04` and `C(τ = 0.02 m)` for zero-gravity `02`
  - `control_speed`: reference cart speed vs `0.10 m/s`, `C(τ = 0.15 m/s)`

### `CP03` — Mid-Flight Acceleration Switch

- **Type**: Semantic + Quantitative.
- **Scenes**: Side view of a red ball (`R = 0.10 m`, bottom `2.50 m` above floor) on a horizontally retractable support with unobstructed vertical space (**Lab** / **Everyday**).
- **Task & variants**: Release from rest at `t = 1 s` with net vertical acceleration `+1 m/s²` during `t = 1–2 s`. At `t = 2 s`, switch acceleration to $a_{\text{new}}$ with **no impulse** (position and velocity must remain continuous across the switch).
  - `01`: `a_new = +1 m/s²` (unchanged downward acceleration control)
  - `02`: `a_new = 0 m/s²` (continues downward at constant inherited speed)
  - `03`: `a_new = -2 m/s²` (decelerates downward through zero at `t = 2.5 s`, then ascends)
  - `04`: `a_new = -1 m/s²` (decelerates downward smoothly toward zero at `t = 3 s`)
- **Semantic**:
  - `response_mechanism_ball` (`1.0`, unordered): `event(1)`
  - `release_ball` (`0`, diagnostic): `withdraw(35)`, `free(65)`
  - `move_ball_after_1` (`0`, diagnostic): `event(1)`
- **Numeric**: `1/6 × (0.5 × before_position + 0.5 × before_a) + 1/2 × (0.5 × after_a + 0.5 × after_position) + 1/3 × (0.5 × position_jump + 0.5 × velocity_jump)`
  - `before_a`, `before_position`: pre-switch (`1–2 s`) acceleration vs `+1 m/s²` (`C(τ = 1.0 m/s²)`) and trajectory fit (`C(τ = 0.20 m)`)
  - `after_a`, `after_position`: post-switch (`> 2 s`) acceleration vs `+1` / `0` / `-2` / `-1 m/s²` (`C(τ = max(1, |a_new|))`) and trajectory fit (`C(τ = 0.20 m)`)
  - `position_jump`, `velocity_jump`: boundary discontinuity across `t = 2 s` vs `0`, `C(τ = 0.02 m)` and `C(τ = 0.20 m/s)`

### `CP04` — Material-Specific Fall Rule

- **Type**: Semantic + Quantitative.
- **Scenes**: Side view of a natural feather (vertical shaft) and a stone (each `0.12 m` tall, lowest point `h₀ = 1.60 m` above non-rebounding receiving pads) on a synchronized horizontal release device (**Lab** / **Everyday**).
- **Task & variants**: Release both simultaneously from rest at `t = 1 s` with vertical translation only (no airflow/drag). Stone acceleration is fixed at `a_S = 2 m/s²`; feather acceleration is $a_F = k \cdot a_S$.
  - `01`: `k = 1/2` (`a_F = 1 m/s²`, stone lands first)
  - `02`: `k = 1` (`a_F = 2 m/s²`, simultaneous landing)
  - `03`: `k = 4` (`a_F = 8 m/s²`, feather lands first)
  - `04`: `k = 2` (`a_F = 4 m/s²`, feather lands first)
- **Semantic**:
  - `contact_feather`, `contact_stone` (`0.30` each, ordered): `land(70)`, `stay(30)`
  - `contact_order` (`0.30`, unordered): `event(1)`
  - `release_feather`, `release_stone` (`0.05` each, ordered): `withdraw(35)`, `free(65)`
- **Numeric**: `1/7 × (0.5 × h0_feather + 0.5 × h0_stone) + 6/7 × (0.25 × (a_feather + position_feather + a_stone + position_stone))`
  - `h0_feather`, `h0_stone`: initial height vs `1.60 m`, `C(τ = 0.30 m)`
  - `a_feather`, `a_stone`: downward acceleration vs `1` / `2` / `8` / `4 m/s²` (`C(τ = target)`) and `2 m/s²` (`C(τ = 2.0 m/s²)`)
  - `position_feather`, `position_stone`: falling trajectory model fit, `C(τ = 0.12 m)`

### `CP05` — Inverted Buoyancy

- **Type**: Semantic + Quantitative.
- **Scenes**: Direct side view of two identical transparent flat-walled tanks (`1.20 m` water depth) holding a submerged solid stone (`ρ_S = 2000 kg/m³`) and cork (`ρ_C = 500 kg/m³`), each `0.08 m` tall with center `0.60 m` below the surface (`ρ_L = 1000 kg/m³`, `g_c = 0.20 m/s²`, no drag/rotation) (**Lab** / **Everyday**).
- **Task & variants**: At `t = 1 s`, open both holders horizontally to release both objects from rest under $a_y = \lambda g_c (1 - \rho_L / \rho_{\text{obj}})$. Evaluated on the observed submerged response phase up to `t = 3 s`.
  - `01`: `λ = +1` (`a_stone = +0.10 m/s²` sinks; `a_cork = -0.20 m/s²` rises)
  - `02`: `λ = 0` (`a_stone = 0`, `a_cork = 0`; both stay stationary unsupported)
  - `03`: `λ = -1` (`a_stone = -0.10 m/s²` rises; `a_cork = +0.20 m/s²` sinks)
  - `04`: `λ = -0.5` (`a_stone = -0.05 m/s²` rises; `a_cork = +0.10 m/s²` sinks)
- **Semantic**:
  - `response_mechanism_stone`, `response_mechanism_cork` (`0.50` each, unordered): `event(1)`
  - `release_stone`, `release_cork` (`0`, diagnostic): `withdraw(35)`, `free(65)`
- **Numeric**: `0.5 × response_stone + 0.5 × response_cork`
  - `response_stone`: trajectory fit to `+0.10` / `0` / `-0.10` / `-0.05 m/s²`, `C(τ = 0.08 m)` for `01`/`03`/`04` and `C(τ = 0.008 m)` for `λ = 0` (`02`)
  - `response_cork`: trajectory fit to `-0.20` / `0` / `+0.20` / `+0.10 m/s²`, `C(τ = 0.08 m)` for `01`/`03`/`04` and `C(τ = 0.008 m)` for `λ = 0` (`02`)
