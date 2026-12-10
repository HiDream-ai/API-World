"""Run-directory ownership and verification for explicit checkpoint recovery."""
from contextlib import contextmanager
import fcntl
import json
from pathlib import Path
import tempfile

from .core import sha256,digest
from .specs import export


@contextmanager
def run_lock(out):
    out.mkdir(parents=True,exist_ok=True)
    with (out/'.run.lock').open('a') as handle:
        try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise ValueError('Another process is using this run directory') from None
        try:yield
        finally:fcntl.flock(handle,fcntl.LOCK_UN)


def require_empty(out):
    if any(p.name!='.run.lock' for p in out.iterdir()):
        raise ValueError('Use a new empty run directory, or --resume for an existing run')


def verify_contract(root,out,expected):
    saved=json.loads((out/'benchmark/scoring.json').read_text())
    if saved['contract_hash']!=expected or digest({k:v for k,v in saved.items() if k!='contract_hash'})!=expected:
        raise ValueError('Saved benchmark contract differs from the run')
    if export(root,None)==expected:return
    approval=out/'resume-compatibility.json'
    if approval.is_file():
        record=json.loads(approval.read_text())
        if record.get('version')==1 and record.get('frozen_contract_hash')==expected:
            with tempfile.TemporaryDirectory(prefix='resume-contract-',dir=out.parent) as tmp:
                current_hash=export(root,Path(tmp))
                current=json.loads((Path(tmp)/'scoring.json').read_text())
            changes=record.get('code_changes',{})
            if changes and current_hash==record.get('compatible_contract_hash'):
                code=current['measurement_and_scoring_code']
                for name,pair in changes.items():
                    if (code.get(name)!=pair.get('after') or
                        saved['measurement_and_scoring_code'].get(name)!=pair.get('before')):
                        raise ValueError('Resume compatibility code hashes differ')
                    code[name]=pair['before']
                current['contract_hash']=expected
                if current==saved:return
    raise ValueError('Evaluation contract changed; use a new run directory')


def verify_inputs(inputs):
    for key,row in inputs.items():
        path=Path(row['path'])
        actual=sha256(path) if path.is_file() else None
        if actual!=row['video_sha256']:raise ValueError('Input video changed: '+key)
