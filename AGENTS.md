# API World Model

For world construction and interaction, follow the [modeling harness skill](skills/api-world/SKILL.md). Delegate visual/VLM acceptance of rendered initial scenes and rollouts to a fresh, read-only vision-capable subagent with reasoning effort set to `high` per [verification.md](skills/api-world/references/verification.md). For persistent entity records, historical retrieval, and reference pack assembly, follow [world-memory.md](skills/api-world/references/world-memory.md).

Write generated projects and rollouts under `runs/<world>/`, and always render into a fresh output directory outside the input project so earlier world states remain intact.

## Setup

Install the package in an active Python 3.10+ environment (`python -m pip install -e .`), then use `wa` from the installed environment or `./wa` directly from the checkout.
