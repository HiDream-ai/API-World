"""Build episodes for each additional appearance of a Blender scene."""
from __future__ import annotations

import csv
from dataclasses import replace

from .geometry_spec import geometry_spec
from .specs import build_task, initial_image_path


INVENTORY = 'docs/appearances.csv'

# Fourth instructions that reuse the scoring condition of a source instruction.
PARAPHRASED_CONDITIONS = {
    'SU02': 2, 'SU03': 2, 'PF06': 3, 'CR03': 3,
    'CR04': 2, 'PL01': 3, 'PL02': 1, 'PL03': 2,
}


def fourth_variant(originals):
    original = originals[0]
    condition = PARAPHRASED_CONDITIONS.get(original.family)
    if condition is not None:
        return replace(originals[condition - 1], condition=condition)
    task = build_task(original.family, original.scene, 3)
    task.condition = 4
    return task


def expand(root, source_tasks):
    originals = {}
    for task in source_tasks:
        originals.setdefault(task.scene_id, []).append(task)
    fourth = {scene: fourth_variant(rows) for scene, rows in originals.items()}
    planned = {}
    with (root / INVENTORY).open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            base, visual = row['base_scene_id'], row['visual_scene_id']
            if (base not in originals or visual not in {base + suffix for suffix in ('02', '03', '04')}
                    or visual in planned):
                raise ValueError(f'Invalid or duplicate visual scene: {base}/{visual}')
            indices = [int(value) for value in row['instruction_indices'].split('/')]
            image = row['initial_image']
            count = 3 if visual.endswith('02') else 4
            if indices != list(range(1, count + 1)) or image != initial_image_path(visual):
                raise ValueError(f'Invalid visual scene inputs: {visual}')
            planned[visual] = (base, count, image)
    if len(planned) != 3 * len(originals):
        raise ValueError('The inventory must contain all three additional appearances per base scene')

    result = list(source_tasks)
    for visual, (base, count, image) in planned.items():
        conditions = [*originals[base], fourth[base]]
        for index, task in enumerate(conditions[:count], 1):
            episode_id = f'{visual}_{index:02}'
            prompt = (root / image).with_name(episode_id + '.prompt.txt').read_text().strip()
            episode = replace(task, episode_id=episode_id, prompt=prompt, variant=index,
                              visual_scene_id=visual, initial_image=image)
            episode.geometry = geometry_spec(episode)
            result.append(episode)
    return result
