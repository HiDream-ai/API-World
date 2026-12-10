"""Explicit, verified replay of semantic evidence across numeric evaluator changes."""
from __future__ import annotations

import copy
import json
from pathlib import Path

from .core import Measurement, digest, sha256


def semantic_signature(private):
    fields = ('episode_id', 'prompt', 'temporal_constraints', 'objects',
              'checklist', 'numeric_windows', 'metrics', 'parameters', 'initial_image')
    return digest({'system': private['semantic_system'],
                   'scoring_policy': private.get('scoring_policy'),
                   'initial_inputs': private['initial_inputs'],
                   'tasks': [{k: t[k] for k in fields} for t in private['tasks']]})


def load_replay(provenance_path, private, inputs):
    path = Path(provenance_path).resolve()
    provenance = json.loads(path.read_text())
    expected_signature = semantic_signature(private)
    directories = {k: (path.parent / provenance[k]).resolve() for k in ('base_run', 'retry_run')}
    replaced = set(provenance['replaced_episode_ids'])
    snapshots = {}
    for name, directory in directories.items():
        run_path = directory / 'run.json'
        contract_path = directory / 'benchmark/scoring.json'
        run = json.loads(run_path.read_text())
        contract = json.loads(contract_path.read_text())
        if semantic_signature(contract) != expected_signature:
            raise ValueError('Semantic replay definition differs: ' + str(directory))
        if run['contract_hash'] != contract['contract_hash'] or run['contract_hash'] != provenance['contract_hash']:
            raise ValueError('Semantic replay source contract differs: ' + str(directory))
        snapshots[name] = (run, directory)
    results = {}; sources = {}
    for eid, current in inputs.items():
        name = 'retry_run' if eid in replaced else 'base_run'
        run, directory = snapshots[name]
        previous = run['inputs'].get(eid)
        if previous is None or any(previous[k] != current[k] for k in ('video_sha256', 'initial_image_sha256')):
            raise ValueError('Semantic replay input differs: ' + eid)
        episode_path = directory / 'episodes' / (eid + '.json')
        raw = json.loads(episode_path.read_text())
        old = Measurement.from_dict(raw)
        if old.episode_id != eid or old.contract_hash != run['contract_hash']:
            raise ValueError('Semantic replay episode differs: ' + eid)
        if old.errors or any(c.error for c in old.checks.values()):
            raise ValueError('Semantic replay source has evaluation errors: ' + eid)
        task = next(t for t in private['tasks'] if t['episode_id'] == eid)
        if set(old.checks) != {r['check_id'] for r in task['checklist']}:
            raise ValueError('Semantic replay checks are incomplete: ' + eid)
        details = copy.deepcopy(old.diagnostics.get('semantic_evidence'))
        if not isinstance(details, dict) or 'measurement_windows' not in details:
            raise ValueError('Semantic replay evidence is missing: ' + eid)
        results[eid] = (old.checks, details)
        sources[eid] = {'path': str(episode_path), 'sha256': sha256(episode_path)}
    identity = {'mode': 'fixed_semantic_replay', 'provenance': str(path),
                'provenance_sha256': sha256(path), 'semantic_signature': expected_signature,
                'sources': sources, 'new_api_requests': 0}
    return results, identity
