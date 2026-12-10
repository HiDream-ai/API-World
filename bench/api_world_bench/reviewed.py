"""Trusted initial-scene annotations projected into actual frame coordinates."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .core import sha256
from .geometry import validate_observation
from .geometry_spec import interaction_objects


def reviewed_observation(frame, task, root=None, source_kind='realistic'):
    root = Path(root) if root is not None else Path(__file__).resolve().parents[1]
    directory = root / 'calibration' / task.scene_id
    if source_kind != 'realistic':
        raise ValueError('Unknown calibration source: ' + source_kind)
    for path in [directory / (source_kind + '.json')]:
        if not path.exists():
            continue
        record = json.loads(path.read_text())
        if record.get('review_status') != 'verified':
            continue
        if record.get('scene_id') != task.scene_id:
            raise ValueError('Reviewed calibration scene differs: ' + str(path))
        source = root / record['image']
        if not source.is_file() or sha256(source) != record['image_sha256']:
            raise ValueError('Reviewed calibration image changed: ' + str(source))
        with Image.open(source) as reference:
            reference_size = reference.size
        observation = copy.deepcopy(record['observation'])
        overrides = record.get('variants', {})
        observation.update(copy.deepcopy(overrides.get(str(task.variant), overrides.get(str(task.condition), {}))))
        # Keep the image-bound record reusable for callers requesting fewer objects.
        allowed_objects = set(task.objects) | set(interaction_objects(task))
        observation['objects'] = [row for row in observation.get('objects', [])
                                  if row['id'] in allowed_objects]
        # The submission contract assumes the supplied initial scene is preserved.
        # Content similarity is deliberately not an acceptance condition.
        scale = np.array([frame.shape[1] / reference_size[0], frame.shape[0] / reference_size[1]])
        if not np.array_equal(scale, [1., 1.]):
            scale_observation(observation, scale)
        validate_observation(observation, task, frame.shape)
        observation['reviewed_reference'] = {
            'path': str(path.relative_to(root)), 'sha256': sha256(path),
            'image_sha256': record['image_sha256'],
            'actual_frame_sha256': hashlib.sha256(frame.tobytes()).hexdigest(),
            'policy': 'assume_same_initial_scene', 'coordinate_scale': scale.tolist(),
        }
        observation['backend'] = 'reviewed_first_frame'
        for anchor in observation.get('anchors', []):
            anchor['reviewed'] = True
        return observation
    return None


def scale_observation(data, scale):
    """Scale every pixel-valued annotation, including graph and prompt details."""
    point_keys = {'seed_px', 'point_px', 'rotation_marker_px'}
    points_keys = {'points_px', 'heading_px'}
    box_keys = {'bbox_px', 'support_box', 'mask_bbox_px'}
    def visit(value):
        if isinstance(value, dict):
            for key, item in list(value.items()):
                if item is None or isinstance(item, list) and not item:
                    continue
                if key in point_keys or key in points_keys:
                    value[key] = (np.asarray(item, float) * scale).tolist()
                elif key in box_keys:
                    value[key] = (np.asarray(item, float) * np.tile(scale, 2)).tolist()
                elif key == 'contours_px' or key == 'walls':
                    value[key] = [(np.asarray(p, float) * scale).tolist() for p in item]
                elif key == 'mask_area_px':
                    value[key] = float(item * np.prod(scale))
                else:
                    visit(item)
        elif isinstance(value, list):
            for item in value:
                visit(item)
    visit(data)
