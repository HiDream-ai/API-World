from __future__ import annotations
import argparse
import json
from pathlib import Path
from .pipeline import evaluate
from .specs import SETTINGS,export,tasks
from .core import Measurement
from .scoring import score_all
from .report import render_report
from .sam import default_checkpoint
from .semantic import DEFAULT_VLM_ENV


def vlm_arguments(parser):
    parser.add_argument('--vlm-url',help='Override OPENAI_BASE_URL for semantic verification')
    parser.add_argument('--vlm-revision',help='Optional service revision label for the run record')
    parser.add_argument('--vlm-model',default=SETTINGS['vlm_model'],help='API model name')
    parser.add_argument('--vlm-env-file',type=Path,default=DEFAULT_VLM_ENV,help='Read VLM settings from this file (default: process environment)')


def main():
    parser=argparse.ArgumentParser(description='API World Bench: 38 task families')
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1]);commands=parser.add_subparsers(dest='command',required=True)
    prep=commands.add_parser('prepare',help='Freeze task rules and public inputs')
    prep.add_argument('--out',type=Path)
    audit=commands.add_parser('audit-initials',help='Audit initial images with SAM/OpenCV')
    audit.add_argument('--out',type=Path,required=True)
    audit.add_argument('--sam-checkpoint',type=Path,default=default_checkpoint())
    audit.add_argument('--submission',type=Path,help='Audit every submitted video first frame with the production locator')
    audit.add_argument('--only',nargs='+',help='Select scene IDs, or episode IDs with --submission')
    score=commands.add_parser('score',help='Compose scores from evaluator-produced measurement JSON')
    score.add_argument('--measurements',type=Path,required=True);score.add_argument('--out',type=Path,required=True);score.add_argument('--only',nargs='+')
    run=commands.add_parser('evaluate',help='Evaluate videos against rules using video first-frame geometry')
    run.add_argument('--submission',required=True,type=Path);run.add_argument('--out',required=True,type=Path)
    run.add_argument('--tracking',choices=['color','sam3'],default='sam3')
    run.add_argument('--numeric-only',action='store_true',help='SAM/OpenCV rules only; no VLM calls, semantic evaluation remains pending')
    run.add_argument('--resume',action='store_true',help='Continue an interrupted run in the same output directory')
    run.add_argument('--semantic-workers',type=int,default=1,help='Maximum concurrent video semantic evaluations (default: 1; may change on resume)')
    run.add_argument('--numeric-workers',type=int,default=1,help='Maximum concurrent video tracking and numeric evaluations in separate processes (default: 1; may change on resume)')
    run.add_argument('--semantic-retry-delay',type=float,help='Seconds between semantic retry rounds; 0 disables waiting (persisted on resume)')
    run.add_argument('--semantic-unlimited-retries',action='store_true',help='Retry transient semantic errors without a round limit; require semantic completion before numeric evaluation (persisted on resume)')
    run.add_argument('--semantic-replay',type=Path,help='Replay verified checks and windows from a merged-run provenance JSON')
    vlm_arguments(run)
    run.add_argument('--sam-checkpoint',type=Path,default=default_checkpoint())
    run.add_argument('--only',nargs='+',help='Diagnostic subset; no complete Overall is reported')
    args=parser.parse_args();root=args.root.resolve()
    if args.command=='audit-initials':
        from .validation import audit_initials
        rows=audit_initials(root,args.out.resolve(),checkpoint=args.sam_checkpoint,submission=args.submission.resolve() if args.submission else None,
                            only=args.only)
        return 2 if any(r.get('error') or r.get('missing_objects') or r.get('calibration',{}).get('status')=='fail' for r in rows.values()) else 0
    if args.command=='prepare':
        out=args.out or root/'benchmark'
        print(export(root,out.resolve(),release=True));return 0
    if args.command=='score':
        p=args.measurements
        if p.is_dir():data={x.stem:json.loads(x.read_text()) for x in p.glob('*.json')}
        else:data=json.loads(p.read_text())
        if args.out.exists() and any(args.out.iterdir()):raise ValueError('Use a new empty output directory')
        current_hash=export(root,args.out/'benchmark')
        if any(m.get('contract_hash')!=current_hash for m in data.values()):raise ValueError('Measurement contract differs from current rules; rerun evaluation, including fresh semantic inference')
        ms={k:Measurement.from_dict(v) for k,v in data.items()}
        result=score_all(ms,tasks(root),args.only);result['run']={'contract_hash':current_hash,'source':'evaluator_measurements'}
        args.out.mkdir(parents=True,exist_ok=True);render_report(result,{},args.out);return 0
    return evaluate(args.submission.resolve(),args.out.resolve(),root,args.tracking,args.numeric_only,args.vlm_url,args.sam_checkpoint,args.vlm_model,args.only,args.vlm_revision,args.vlm_env_file,resume=args.resume,semantic_replay=args.semantic_replay,semantic_workers=args.semantic_workers,semantic_unlimited_retries=args.semantic_unlimited_retries,numeric_workers=args.numeric_workers,semantic_retry_delay=args.semantic_retry_delay)
