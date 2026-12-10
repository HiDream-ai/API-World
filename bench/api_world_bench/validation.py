"""First-frame calibration audit helpers."""
from __future__ import annotations

from contextlib import closing

import numpy as np
from PIL import Image

from .core import sha256, write_json
from .geometry import build_geometry, empty_observation, geometry_summary, save_geometry
from .localize import SamGeometryLocator
from .pipeline import evaluator_hash, read_submission
from .sam import default_checkpoint
from .specs import tasks


def numeric_issues(measurement):
    """An output file alone is not evidence that the rules were measurable."""
    issues = {}
    if measurement.status == 'evaluator_error':
        issues['evaluator'] = measurement.errors
    for key, metric in measurement.metrics.items():
        if metric.status == 'fail':
            issues[key] = metric.reason
        elif isinstance(metric.value, dict) and metric.value.get('coverage_fraction', 1) <= 0:
            issues[key] = 'No observed samples in the required metric window'
    return issues


def audit_initials(root, out, checkpoint=default_checkpoint(), submission=None, only=None):
    import av
    import copy
    from .pipeline import numeric_objects
    from .geometry_spec import interaction_objects
    if out.exists() and any(out.iterdir()):
        raise ValueError('Use a new initial-frame audit directory')
    out.mkdir(parents=True, exist_ok=True)
    rows = {}
    code_hash = evaluator_hash()
    source = read_submission(submission) if submission else None
    specs = {t.episode_id if submission else t.scene_id: t for t in tasks(root)
             if submission or t.variant == 1}
    if only:
        if set(only) - specs.keys():
            raise ValueError('Unknown initial-frame audit selection')
        specs = {label: t for label, t in specs.items() if label in only}
    expected_count = len(specs)
    with closing(SamGeometryLocator(checkpoint, root / '.cache/sam3-first-frame', root)) as locator:
        for label, original in specs.items():
            task = copy.deepcopy(original)
            required = numeric_objects(task) if task.metrics else set()
            task.objects = {k: v for k, v in task.objects.items() if k in required}
            visible = ((set(task.objects) | set(interaction_objects(task)))
                       - set(task.geometry.get('initially_hidden_objects', []))
                       if task.metrics else set())
            try:
                if submission:
                    path = (submission.parent / source['videos'][task.episode_id]).resolve()
                    with av.open(str(path)) as container:
                        frame = next(container.decode(video=0)).to_ndarray(format='rgb24')
                else:
                    path = root / task.initial_image
                    frame = np.asarray(Image.open(path).convert('RGB'))
                data = empty_observation('No numeric metrics') if not task.metrics else locator.locate(frame, task)
                geometry = build_geometry(frame, task, data)
                save_geometry(geometry, frame, out / label)
                detected = [name for name, row in geometry['objects'].items()
                            if row.get('segmentation', {}).get('status') == 'measured']
                rows[label] = {
                    'calibration': geometry['calibration'], 'objects_localized': detected,
                    'objects_required': sorted(visible), 'anchor_failures': geometry.get('anchor_failures', []),
                    'objects_expected_visible': sorted(visible), 'missing_objects': sorted(visible - set(detected)),
                    'graph_status': geometry['layout'].get('graph_status'),
                    'diagnostics': geometry.get('diagnostics', []), 'overlay': label + '.png',
                    'input_sha256': sha256(path),
                }
                print('[initial-image]', label, geometry_summary(geometry), 'missing', rows[label]['missing_objects'], flush=True)
            except Exception as exc:
                rows[label] = {
                    'error': str(exc), 'calibration': {'status': 'fail'}, 'objects_required': sorted(visible),
                    'objects_expected_visible': sorted(visible), 'objects_localized': [],
                    'missing_objects': sorted(visible),
                }
                print('[initial-image]', label, 'ERROR', str(exc), flush=True)
            coverage = {
                'scenes': len(rows),
                'measured': sum(r['calibration']['status'] == 'measured' for r in rows.values()),
                'fail': sum(r['calibration']['status'] == 'fail' for r in rows.values()),
                'objects_localized': sum(len(set(r['objects_required']) & set(r['objects_localized'])) for r in rows.values() if r['calibration']['status'] != 'not_applicable'),
                'objects_required': sum(len(r['objects_required']) for r in rows.values() if r['calibration']['status'] != 'not_applicable'),
            }
            coverage['visible_objects_required'] = sum(len(r['objects_expected_visible']) for r in rows.values() if r['calibration']['status'] != 'not_applicable')
            coverage['visible_objects_localized'] = sum(len(set(r['objects_expected_visible']) & set(r['objects_localized'])) for r in rows.values() if r['calibration']['status'] != 'not_applicable')
            write_json(out / 'audit.json', {
                'evaluator_hash': code_hash,
                'selected_ids': list(specs) if only else None,
                'episodes' if submission else 'scenes': rows,
                'coverage': coverage,
                'complete': len(rows) == expected_count,
                'fully_segmented': len(rows) == expected_count and not any(r['missing_objects'] or r.get('error') for r in rows.values()),
                'fully_calibrated': len(rows) == expected_count and not coverage['fail'],
                'backend': locator.identity,
            })
    if evaluator_hash() != code_hash:
        raise RuntimeError('Evaluator changed during initial-frame audit; rerun against frozen code')
    return rows
