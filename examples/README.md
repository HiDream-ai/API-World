# Examples

Each subdirectory contains one complete example: its input **prompt** (`prompt.txt`), **semantic rollout** (`semantic.mp4`), and **photorealistic rendered video** (`real.mp4`). All videos are encoded in universally playable H.264 (`High` profile, `yuv420p`, `832×480 @ 24 fps`).

| Example | Duration | Prompt | Semantic Rollout | Rendered Video | Summary |
|---|---:|---|---|---|---|
| `SU03_lab_01` | 8.00 s | [prompt.txt](SU03_lab_01/prompt.txt) | [semantic.mp4](SU03_lab_01/semantic.mp4) | [real.mp4](SU03_lab_01/real.mp4) | Spatial understanding: robotic gripper places the red ball into the yellow basket and transports the basket onto the raised platform. |
| `PF06_everyday_02` | 1.62 s | [prompt.txt](PF06_everyday_02/prompt.txt) | [semantic.mp4](PF06_everyday_02/semantic.mp4) | [real.mp4](PF06_everyday_02/real.mp4) | Physical factuality: withdrawing the right support causes the uniform board to tilt and fall onto the tabletop under gravity. |
| `CR01_everyday_03` | 4.46 s | [prompt.txt](CR01_everyday_03/prompt.txt) | [semantic.mp4](CR01_everyday_03/semantic.mp4) | [real.mp4](CR01_everyday_03/real.mp4) | Causal reasoning: removing domino 4 before nudging domino 1 stops propagation after the first three dominoes. |
| `PL02_everyday04_03` | 5.17 s | [prompt.txt](PL02_everyday04_03/prompt.txt) | [semantic.mp4](PL02_everyday04_03/semantic.mp4) | [real.mp4](PL02_everyday04_03/real.mp4) | Planning: cart acquires the matching green key, unlocks the green gate, and follows the shortest legal maze path to the lower-right exit. |
| `CP05_everyday_03` | 3.04 s | [prompt.txt](CP05_everyday_03/prompt.txt) | [semantic.mp4](CP05_everyday_03/semantic.mp4) | [real.mp4](CP05_everyday_03/real.mp4) | Counterfactual prediction: inverted buoyancy ($\lambda = -1$) causes the submerged stone to rise and the cork to sink upon release. |
| `chair_living_room` | 15.00 s | [prompt.txt](chair_living_room/prompt.txt) / [first_frame.png](chair_living_room/first_frame.png) | [semantic.mp4](chair_living_room/semantic.mp4) | [real.mp4](chair_living_room/real.mp4) | Multi-turn interactive evolution & World Memory (3 chunks): camera turns left while the person carries the chair off-camera to the right wall, returns to the initial view without resetting moved objects, and turns right to reveal the relocated chair and person. |
