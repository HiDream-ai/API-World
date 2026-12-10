"""Recompute selected numerical families and compose a provenance-preserving report."""
from __future__ import annotations
import argparse
import copy
import json
import os
from pathlib import Path

from .checkpoint import run_lock,verify_inputs
from .core import Measurement,digest,sha256,write_json
from .measure import evaluate_measurements
from .pipeline import numeric_objects,run_numeric_jobs
from .replay import semantic_signature
from .report import render_report
from .scoring import score_all
from .specs import export,tasks
from .video import decode


def read(path):return json.loads(Path(path).read_text())


def replay_job(job):
    root,base,task,record,prior,annotation=job
    if sha256(record['path'])!=record['video_sha256']:raise ValueError('Replay video changed: '+task.episode_id)
    video=decode(Path(record['path']))
    observations=read(base/'episode-observations'/(task.episode_id+'.json'))
    if task.family=='SU05':
        from .sam import SamTracker
        from .vision import track
        tracker=SamTracker(Path(read(base/'run.json')['options']['sam_checkpoint']),root/'.cache/sam3')
        try:
            import fcntl
            locks=tracker.cache/'.locks';locks.mkdir(exist_ok=True,parents=True)
            with (locks/(record['video_sha256']+'.lock')).open('a') as handle:
                fcntl.flock(handle,fcntl.LOCK_EX)
                masks=tracker.predict(video,task,annotation)
            tracks,anomalies=track(video,task,masks,annotation)
            observations.update(tracks=tracks,anomalies=anomalies)
        finally:tracker.close()
    else:tracks=observations['tracks']
    windows=prior.diagnostics['semantic_evidence']['measurement_windows']
    measured=evaluate_measurements(video,task,tracks,annotation,checks=prior.checks,windows=windows)
    measured.metrics={**prior.metrics,**measured.metrics}
    measured.checks=prior.checks
    measured.diagnostics={**prior.diagnostics,**measured.diagnostics,'numeric_complete':True}
    measured.status='evaluated'
    if measured.errors or any(m.status=='evaluator_error' for m in measured.metrics.values()):
        measured.status='evaluator_error';measured.diagnostics['numeric_complete']=False
    return measured,observations


def replay(base,out,families,workers=8):
    root=Path(__file__).resolve().parents[1];base=base.resolve();out=out.resolve()
    if base==out:raise ValueError('Replay output must differ from source')
    with run_lock(out):
        old_run=read(base/'run.json');old_contract=read(base/'benchmark/scoring.json')
        if old_run['status']!='completed':raise ValueError('Source evaluation is not complete')
        if digest({k:v for k,v in old_contract.items() if k!='contract_hash'})!=old_contract['contract_hash']:
            raise ValueError('Source contract hash differs')
        state_path=out/'replay-state.json'
        if not state_path.exists() and any(p.name!='.run.lock' for p in out.iterdir()):raise ValueError('Output must be empty')
        previous=read(state_path) if state_path.exists() else None
        h=export(root,None)
        if previous and previous['contract_hash']!=h:raise ValueError('Replay evaluator changed; use a new output directory')
        export(root,out/'benchmark');current=read(out/'benchmark/scoring.json')
        if semantic_signature(old_contract)!=semantic_signature(current) or old_contract['tasks']!=current['tasks']:
            raise ValueError('Replay requires identical task, score and semantic definitions')
        if old_contract['reviewed_calibrations']!=current['reviewed_calibrations']:
            raise ValueError('Saved geometry calibrations changed')
        specs=tasks(root);known={t.family for t in specs}
        if not set(families)<=known:raise ValueError('Unknown replay family')
        sources={p.stem:sha256(p) for p in sorted((base/'episodes').glob('*.json'))}
        identity={'base_run':str(base),'source_run_sha256':sha256(base/'run.json'),
                  'source_episodes':sources,'families':sorted(families),'contract_hash':h}
        if previous and any(previous[k]!=v for k,v in identity.items()):raise ValueError('Replay source or selection changed')
        state=previous or {**identity,'completed':[],'active':[]}
        write_json(state_path,state)
        print('[numeric-replay] verifying source videos',flush=True);verify_inputs(old_run['inputs'])
        measurements={};observations={};jobs={};provenance={}
        for t in specs:
            eid=t.episode_id;path=base/'episodes'/(eid+'.json');prior=Measurement.from_dict(read(path))
            observations[eid]=read(base/'episode-observations'/(eid+'.json'))
            provenance[eid]={'source_episode':str(path),'source_sha256':sources[eid],
                'source_contract_hash':prior.contract_hash,'recomputed_metrics':[]}
            if t.family in families:
                provenance[eid]['recomputed_metrics']=list(t.metrics) if prior.status!='invalid_submission' else []
                if eid in state['completed']:
                    prior=Measurement.from_dict(read(out/'episodes'/(eid+'.json')))
                    observations[eid]=read(out/'episode-observations'/(eid+'.json'))
                elif provenance[eid]['recomputed_metrics']:
                    numeric=copy.deepcopy(t)
                    roles=numeric_objects(numeric);numeric.objects={k:v for k,v in t.objects.items() if k in roles}
                    geometry=read(base/'geometry'/(eid+'.json'))
                    if geometry['video_sha256']!=old_run['inputs'][eid]['video_sha256']:raise ValueError('Geometry video differs')
                    jobs[eid]=(root,base,numeric,old_run['inputs'][eid],prior,geometry)
            measurements[eid]=prior
            if eid not in state['completed']:
                # Retained episodes keep their original contract and evidence.
                write_json(out/'episodes'/(eid+'.json'),read(path))
            if eid not in state['completed']:
                for field in ('media','geometry_overlay'):
                    if observations[eid].get(field):observations[eid][field]=os.path.relpath(base/observations[eid][field],out)
        run={**old_run,'status':'partial_numeric_replay_running','contract_hash':h,'resume_version':None,
             'mode':'partial_numeric_replay','base_run':str(base),'base_contract_hash':old_run['contract_hash'],
             'new_api_requests':0,'recomputed_families':sorted(families),
             'execution':{'numeric_workers':workers},'provenance':'numeric-replay-provenance.json'}
        write_json(out/'run.json',run)
        def accept(eid,result):
            m,obs=result
            if m.checks!=measurements[eid].checks:raise ValueError('Numerical replay changed semantic verdicts')
            m.contract_hash=h
            m.diagnostics['numeric_replay']=provenance[eid]
            measurements[eid]=m
            for field in ('media','geometry_overlay'):
                if obs.get(field):obs[field]=os.path.relpath(base/obs[field],out)
            observations[eid]=obs
            write_json(out/'episode-observations'/(eid+'.json'),obs)
            write_json(out/'episodes'/(eid+'.json'),m.to_dict())
            state['completed'].append(eid);write_json(state_path,state)
            print(f'[numeric-replay] {eid}: {m.status}',flush=True)
        def active(ids):state['active']=ids;write_json(state_path,state)
        print(f'[numeric-replay] {len(jobs)} videos; {workers} workers; zero semantic API requests',flush=True)
        run_numeric_jobs(jobs,replay_job,accept,workers=workers,on_active=active)
        for eid,obs in observations.items():write_json(out/'episode-observations'/(eid+'.json'),obs)
        result=score_all(measurements,specs)
        run['status']='completed' if result['evaluation_status']=='completed' else result['evaluation_status']
        result['run']=run
        write_json(out/'numeric-replay-provenance.json',{'mode':'partial_numeric_replay','new_api_requests':0,
            'base_run':str(base),'base_contract_hash':old_run['contract_hash'],'numeric_contract_hash':h,
            'note':'Unselected episodes retain their source contract; task definitions and score weights are identical.',
            'episodes':provenance})
        render_report(result,observations,out);write_json(out/'run.json',run)
        previous_report=read(base/'report.json')
        comparison={'before':previous_report['overall'],'after':result['overall'],'families':{
            f:{'before':previous_report['families'][f],'after':result['families'][f]} for f in families}}
        write_json(out/'numeric-replay-comparison.json',comparison)
        print(json.dumps(comparison,ensure_ascii=False),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-run',type=Path,required=True);parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--families',nargs='+',required=True);parser.add_argument('--numeric-workers',type=int,default=8)
    args=parser.parse_args();replay(args.base_run,args.out,args.families,args.numeric_workers)


if __name__=='__main__':main()
