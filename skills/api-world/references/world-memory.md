# World Memory and Reference Retrieval

World Memory maintains an immutable directory of persistent entity records, observed RGBA object cutouts, and indexed real media so any downstream video renderer can preserve object identity and scene appearance across turns.

## Data model and invariants

- **Entity registry:** Every Godot instance is registered by `instance_id` with `label`, `kind` (`"static"` or `"dynamic"`), `appearance`, `appearance_version`, and up to four optional RGBA view slots (`front`, `back`, `side`, `top`).
- **Persistent dynamic promotion:** Any object or child-surface motion in `trajectory.json` / `godot_depth/` permanently marks the entity `"dynamic"` across future chunks (stopping does not revert it to `"static"`).
- **Retired IDs:** Removed instance IDs are recorded in `retired_ids` and can never be reused.
- **History indexing:** Real opening images or observed videos are indexed at 4 fps plus the final frame, motion and discrete-state event boundaries, and any explicit `extra_frames`.
- **3D surface-overlap retrieval:** `wa memory retrieve` matches 16-pixel static surface samples in instance-local coordinates using depth, surface IDs, geometry/appearance versions, and world normals. It greedily selects up to **4** historical background frames, keeping the best-covering frame first and requiring each additional frame to add at least **30%** new coverage of coverable target samples.
- **SAM 3 cutouts & CPU operations:** SAM 3 is enabled automatically whenever `view_updates` requests cutouts for unfilled slots (CUDA required; checkpoint resolved via `API_WORLD_SAM3_CHECKPOINT`, then `SAM3_CHECKPOINT`, then `checkpoints/sam3.pt`; optionally set `API_WORLD_SAM3_SOURCE` to a local SAM 3 checkout). Entity registration, history indexing, appearance invalidation, 3D surface retrieval, and reference pack assembly run on CPU without loading SAM 3.
- **Source provenance:** Validating a memory snapshot or reference pack verifies file containment and SHA-256 hashes of all referenced source media (`source_evidence`), so keep referenced inputs accessible.

## Lifecycle stages

| Stage | When to run | Media input | Behavior |
|---|---|---|---|
| `init` | After initial scene acceptance (`chunk = 0`) | `--first-frame IMG` (with 1-frame rollout) or `--video VID` | Registers initial entities, indexes the real opening source, and optionally extracts initial cutouts. |
| `prepare` | After multi-frame rollout, before downstream rendering | `--previous MEMORY_DIR` | Registers newly modeled entities, preserves accepted starting appearance, adds no history source, and fills any missing dynamic-object cutouts. |
| `update` | After obtaining an aligned observed/generated video | `--previous MEMORY_DIR --video VID --chunk N` | Indexes the observed video, retires removed IDs, applies `appearance_updates`, and captures newly visible views via `view_updates`. |

Stage defaults automatically when `--stage` is omitted: `init` without `--previous`, `update` with `--previous` and `--video`, and `prepare` with `--previous` alone. Chunk defaults to `0` for `init` and `previous.chunk + 1` for `prepare` / `update` (pass `--chunk N` explicitly when finalizing a prepared chunk `N`).

## CLI commands and option schemas

### 1. Inspect candidate observations

```bash
wa memory inspect --rollout ROLLOUT_DIR --out INSPECT_DIR \
  [--stage {init,prepare,update}] [--previous MEMORY_DIR] \
  [--first-frame IMAGE] [--video VIDEO] [--chunk INT] \
  [--extra-frames INT ...] [--final-depth DIR]
```

Extracts sampled real frames and contact sheets into `INSPECT_DIR` and prints the object inventory and existing view paths without writing a memory snapshot. To inspect an arbitrary video frame missed by sampling, run:

```bash
wa frame VIDEO INDEX OUTPUT_PNG   # 0-based index; -1 selects the last frame
```

### 2. Update World Memory

```bash
wa memory update --rollout ROLLOUT_DIR --out MEMORY_OUT \
  [--stage {init,prepare,update}] [--previous MEMORY_DIR] \
  [--first-frame IMAGE] [--video VIDEO] [--chunk INT] \
  [--options JSON_OR_FILE] [--final-depth DIR]
```

`--options` accepts inline JSON or a path to a JSON file:

```json
{
  "extra_frames": [48],
  "view_updates": {
    "chair_01": [
      {
        "view": "front",
        "chunk": 1,
        "frame": 48,
        "note": "Front three-quarter view after repaint",
        "box": [110, 80, 390, 430]
      }
    ]
  },
  "appearance_updates": {
    "chair_01": {
      "description": "Front and side are now painted blue",
      "invalidate_views": ["front", "side"]
    }
  }
}
```

- `view_updates`: map of `instance_id -> list` of `{view, chunk, frame, note, box?}`. `view` must be one of `front`, `back`, `side`, `top`; `box` is optional integer `[x0, y0, x1, y1]` pixels on the `832 × 480` source. Fill each slot once (already-occupied slots skip SAM 3 and report `"occupied"`). Describe oblique or left/right viewpoints in `note`; for first-person viewpoint limbs, distinct visible body parts (e.g., hands/arms vs. knees) may occupy separate available slots.
- `appearance_updates` (`update` stage only): specify `description` and `invalidate_views` (list of affected slots; retained views inherit the new effective appearance version). Replacements must come from the current observed video.
- Always inspect the returned `update_report` (`added`, `occupied`, `unmatched`) and resulting RGBA cutouts; adjust `box` or `frame` in a fresh output directory if an association is `unmatched` or inaccurate.

### 3. Validate a memory snapshot

```bash
wa memory validate MEMORY_DIR
```

Verifies RGBA cutouts, appearance versions, unique chunks, and source SHA-256 hashes, printing summary counts.

### 4. Retrieve history and assemble a reference pack

Inspect visible dynamic entities, their visibility intervals, proxy bounding boxes, and stored views (writes nothing):

```bash
wa memory retrieve --rollout ROLLOUT_DIR --memory MEMORY_DIR --inspect
```

Build a frozen, model-agnostic reference bundle (requires `semantic.mp4` in `ROLLOUT_DIR` and a fresh `--out` directory):

```bash
wa memory retrieve --rollout ROLLOUT_DIR --memory MEMORY_DIR --out REF_DIR \
  [--first-frame IMAGE | --last-second VIDEO] [--chunk INT] \
  [--options JSON_OR_FILE]
```

Optional `--options` JSON:

```json
{
  "object_views": {
    "NPC01": ["front"]
  },
  "exclude_history": [
    {"chunk": 0, "frame": 0}
  ]
}
```

- `object_views` selects stored views for visible dynamic objects (prefer **one** key view per object, at most four; static objects rely on retrieved historical background frames).
- The output bundle contains `manifest.json`, optional opening/continuation anchor (`first_frame` or `last_second`), up to 4 decoded historical frames (`history_1..4`), dynamic cutouts centered on neutral-gray square RGB canvases (`object_*`), the rollout's `semantic.mp4` (`proxy`), keyframe `semantic_states`, and `source_evidence` hashes.

## Agent selection and cutout rules

- **At `init`:** Inspect the real opening image via `wa memory inspect` and submit `view_updates` for all identifiable visible instances so SAM 3 captures their initial RGBA cutouts alongside history indexing.
- **Before `retrieve` (`prepare`):** Check every object visible in the target rollout that moves in this turn or moved in an earlier turn. If a visible dynamic object has usable real observations in the opening image or indexed history but lacks a stored cutout, fill at least one verified cutout via `view_updates` before building the reference pack. (Objects appearing for the first time with no prior real observation may proceed without a cutout and be captured at `update` after the video is generated.)
- **Verify every cutout:** After `wa memory update`, inspect `update_report` (`added`, `occupied`, `unmatched`) and the saved RGBA PNGs. If an association is `unmatched` or inaccurate, pick a clearer frame or refine `box` in a fresh output directory rather than skipping the object.
- **After external video generation (`update`):** When the user returns an aligned `832 × 480 @ 24 fps` generated/observed video for chunk `N`, run `wa memory inspect --previous PREPARED --chunk N --video VIDEO`, select newly revealed views (`view_updates`) and any lasting appearance changes (`appearance_updates`), run `wa memory update`, and confirm with `wa memory validate`.

## End-to-end command sequence

```bash
# 1. Opening 1-frame rollout and initial memory (SAM 3 extracts selected view_updates)
wa project-new runs/demo/world
wa rollout runs/demo/world runs/demo/opening --frames 1 --software
wa memory inspect --rollout runs/demo/opening --out runs/demo/inspect0 --first-frame first.png
wa memory update --rollout runs/demo/opening --out runs/demo/memory0 \
  --first-frame first.png \
  --options '{"view_updates":{"NPC01":[{"view":"front","chunk":0,"frame":0,"note":"Initial front view"}]}}'

# 2. Multi-frame rollout, memory preparation, and reference pack assembly
wa rollout runs/demo/opening/project runs/demo/chunk1 \
  --state runs/demo/opening/world_state.json --frames 72 --software
wa memory update --rollout runs/demo/chunk1 --out runs/demo/prepared1 \
  --stage prepare --previous runs/demo/memory0
wa memory retrieve --rollout runs/demo/chunk1 --memory runs/demo/prepared1 --inspect
wa memory retrieve --rollout runs/demo/chunk1 --memory runs/demo/prepared1 \
  --out runs/demo/references1 --first-frame first.png \
  --options '{"object_views":{"NPC01":["front"]}}'

# 3. Feed runs/demo/references1/ to your external video renderer to generate observed.mp4
#    (832x480 @ 24 fps), then inspect and save newly revealed views back into World Memory:
wa memory inspect --rollout runs/demo/chunk1 --out runs/demo/inspect1 \
  --previous runs/demo/prepared1 --chunk 1 --video observed.mp4
wa memory update --rollout runs/demo/chunk1 --out runs/demo/memory1 \
  --previous runs/demo/prepared1 --chunk 1 --video observed.mp4 \
  --options '{"view_updates":{"NPC01":[{"view":"side","chunk":1,"frame":48,"note":"Side view while walking"}]}}'
wa memory validate runs/demo/memory1
```
