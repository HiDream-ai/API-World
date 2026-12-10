from __future__ import annotations
from contextlib import contextmanager, nullcontext
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import traceback
import copy
import fcntl
import multiprocessing
import signal
import math
from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED
from functools import partial
import numpy as np
import cv2
from PIL import Image
from .core import Check,Metric,Measurement,digest,sha256,write_json
from .geometry import build_geometry,empty_observation,save_geometry,geometry_summary
from .localize import SamGeometryLocator
from .measure import evaluate_measurements
from .report import render_report
from .scoring import score_all
from .sam import default_checkpoint
from .semantic import DEFAULT_VLM_ENV,SemanticClient,load_vlm_config
from .semantic_queue import run_semantic_queue,queue_has_work
from .checkpoint import run_lock,require_empty,verify_contract,verify_inputs
from .specs import SETTINGS,export,semantic_rules,tasks
from .video import InvalidVideo,decode,frame_record
from .vision import track


def evaluator_hash():return digest({p.name:sha256(p) for p in sorted(Path(__file__).parent.glob('*.py'))})


@contextmanager
def model_client(kind,out,model,url,revision,env_file=DEFAULT_VLM_ENV):
    client=None
    try:
        url,key=load_vlm_config(env_file,url)
        client=SemanticClient(url,out/(kind+'-requests.jsonl'),model,api_key=key)
        client.identity['revision_label']=revision
        yield client
    finally:
        if client:client.close()


def numeric_objects(task):
    roles=set()
    for d in task.metrics.values():
        roles.update(d[k] for k in ('object','reference','window_object') if k in d)
        for k in ('event','first','second','start','end'):
            if isinstance(d.get(k),str):roles.add(d[k].split('.')[0])
        if d.get('quantity') in {'pendulum','rod_length'} or task.family=='PF08' and d['measure']=='angle':roles.add('pivot')
        if d['measure']=='local_position':roles.add(d['reference'])
        if isinstance(d.get('window'),dict) and d['window'].get('exclude_blocked'):roles.add('gate')
        if d['measure']=='path_optimality' and task.family=='PL03':roles.update(k for k in task.objects if k.startswith('barrier'))
    return roles


_numeric_tracker=None


def _close_numeric_worker():
    global _numeric_tracker
    if _numeric_tracker is not None:
        _numeric_tracker.close();_numeric_tracker=None


def _init_numeric_worker():
    # The coordinator drains in-flight work and saves results on interruption.
    signal.signal(signal.SIGINT,signal.SIG_IGN)
    cv2.setNumThreads(1)
    from multiprocessing.util import Finalize
    Finalize(None,_close_numeric_worker,exitpriority=10)


def _measure_numeric(job,tracker=None):
    t,path,expected,numeric_task,prior,annotation,geometry_error=job
    eid=t.episode_id
    if sha256(path)!=expected:raise RuntimeError('Input video changed')
    video=decode(path);error_trace=None
    try:
        windows=prior.diagnostics.get('semantic_evidence',{}).get('measurement_windows',{})
        if t.family=='CR05' and 'red_speed' in numeric_task.metrics:
            phase=numeric_task.metrics['red_speed']['window']['id']
            if windows.get(phase,{}).get('range_s') is None:
                # Contact localization needs both tracks, but only red needs calibration.
                numeric_task.objects['blue']=t.objects['blue']
        if tracker:
            # Identical submitted videos can share a SAM cache key. Protect its
            # frame directory and atomic cache publication across workers.
            locks=tracker.cache/'.locks';locks.mkdir(parents=True,exist_ok=True)
            with (locks/(expected+'.lock')).open('a') as handle:
                fcntl.flock(handle,fcntl.LOCK_EX)
                masks=tracker.predict(video,numeric_task,annotation)
        else:masks=None
        tracks,anomalies=track(video,numeric_task,masks,annotation);del masks
        m=evaluate_measurements(video,numeric_task,tracks,annotation,checks=prior.checks,windows=windows)
        if tracker:m.diagnostics['tracking_instances']=tracker.last_diagnostics
        geometry_error=annotation.get('observation',{}).get('error') or geometry_error
        if geometry_error:m.errors.append('First-frame calibration service failed: '+str(geometry_error))
    except Exception as exc:
        m=Measurement(eid,status='evaluator_error',errors=[f'{type(exc).__name__}: {exc}']);tracks={};anomalies=[]
        error_trace=traceback.format_exc()
    m.checks=prior.checks
    m.metrics={**prior.metrics,**m.metrics}
    for key in numeric_task.metrics:
        if key not in m.metrics:m.metrics[key]=Metric(key,status='evaluator_error',reason='Numeric evaluator failed')
    m.diagnostics={**prior.diagnostics,**m.diagnostics}
    m.diagnostics['numeric_complete']=not m.errors and not any(v.status=='evaluator_error' for v in m.metrics.values())
    return m,tracks,anomalies,error_trace


def _numeric_worker(job,*,tracking,sam_checkpoint,cache):
    global _numeric_tracker
    if tracking=='sam3' and _numeric_tracker is None:
        import torch
        torch.set_num_threads(1)
        from .sam import SamTracker
        _numeric_tracker=SamTracker(sam_checkpoint,cache)
    return _measure_numeric(job,_numeric_tracker)


def run_numeric_jobs(jobs,worker,accept,*,workers,on_active):
    """Bound outstanding videos; only the coordinator publishes run results."""
    if type(workers) is not int or workers<1:raise ValueError('Numeric workers must be a positive integer')
    pool=ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('spawn'),initializer=_init_numeric_worker)
    pending={};remaining=iter(jobs.items())
    try:
        while True:
            while len(pending)<workers:
                item=next(remaining,None)
                if item is None:break
                key,job=item
                pending[pool.submit(worker,job)]=key
                on_active(list(pending.values()))
            if not pending:break
            done,_=wait(pending,return_when=FIRST_COMPLETED)
            for future in done:
                key=pending[future]
                accept(key,future.result())
                del pending[future];on_active(list(pending.values()))
    except BaseException:
        print('[numeric] stopping; saving in-flight evaluations before exit',flush=True)
        pool.shutdown(wait=True,cancel_futures=True)
        for future,key in pending.items():
            if future.cancelled():continue
            try:accept(key,future.result())
            except Exception:continue
        raise
    finally:
        pool.shutdown(wait=True,cancel_futures=True)
        on_active([])


def read_submission(path):
    source = json.loads(path.read_text())
    if not isinstance(source, dict) or not isinstance(source.get('videos'), dict):
        raise ValueError('Expected a submission with a videos mapping')
    if 'benchmark_version' in source:
        raise ValueError('Remove benchmark_version from the submission; the evaluator uses the current contract')
    return source


def _evaluate(submission:Path,out:Path,root:Path,tracking='sam3',numeric_only=False,vlm_url=None,
             sam_checkpoint=default_checkpoint(),vlm_model=SETTINGS['vlm_model'],only=None,vlm_revision=None,
             vlm_env_file=DEFAULT_VLM_ENV,resume=False,semantic_replay=None,semantic_workers=1,semantic_unlimited_retries=False,numeric_workers=1,semantic_retry_delay=None):
    if type(semantic_workers) is not int or semantic_workers<1:raise ValueError('Semantic workers must be a positive integer')
    if type(numeric_workers) is not int or numeric_workers<1:raise ValueError('Numeric workers must be a positive integer')
    if semantic_retry_delay is not None and (type(semantic_retry_delay) not in (int,float) or not math.isfinite(semantic_retry_delay) or semantic_retry_delay<0):
        raise ValueError('Semantic retry delay must be a finite nonnegative number')
    cv2.setNumThreads(1)
    if not resume:require_empty(out)
    source=read_submission(submission)
    specs=tasks(root)
    by_id={t.episode_id:t for t in specs}
    if set(source['videos'])-set(by_id):raise ValueError('Invalid submission video mapping')
    if only and not set(only)<=set(by_id):raise ValueError('Unknown diagnostic episode')
    options={'tracking':tracking,'numeric_only':numeric_only,
             'vlm_model':vlm_model,'vlm_url':vlm_url,'vlm_revision':vlm_revision,
             'vlm_env_file':str(Path(vlm_env_file).resolve()) if vlm_env_file is not None else None,'sam_checkpoint':str(sam_checkpoint.resolve()),
             'selected_episodes':sorted(only) if only else None}
    if semantic_replay is not None:
        if numeric_only:raise ValueError('Semantic replay and numeric-only are mutually exclusive')
        options['semantic_replay']=str(Path(semantic_replay).resolve())
    if resume:
        if not (out/'run.json').is_file():raise ValueError('No run checkpoint found for --resume')
        run=json.loads((out/'run.json').read_text())
        semantic_unlimited_retries=semantic_unlimited_retries or run.get('execution',{}).get('semantic_unlimited_retries',False)
        if semantic_retry_delay is None:semantic_retry_delay=run.get('execution',{}).get('semantic_retry_delay')
        if run.get('resume_version')!=1:raise ValueError('Run does not support checkpoint recovery; use a new directory')
        if run['options']!=options:raise ValueError('Run options changed; resume with the original options')
        if run['submission_sha256']!=sha256(submission):raise ValueError('Submission changed')
        if run['evaluator_hash']!=evaluator_hash():raise ValueError('Evaluator changed; use a new run directory')
        h=run['contract_hash'];verify_contract(root,out,h);verify_inputs(run['inputs'])
        if not numeric_only and run.get('vlm',{}).get('url') and queue_has_work(out/'semantic-queue.json',unlimited_retries=semantic_unlimited_retries):
            if load_vlm_config(vlm_env_file,vlm_url)[0]!=run['vlm']['url']:raise ValueError('VLM endpoint changed')
        for expected in (run.get('sam3_checkpoint_sha256'),run.get('geometry_model',{}).get('checkpoint_sha256')):
            if expected and sha256(sam_checkpoint)!=expected:raise ValueError('SAM checkpoint changed')
        run['resume_count']=run.get('resume_count',0)+1
    else:
        h=export(root,out/'benchmark')
        run={'resume_version':1,'options':options,'resume_count':0,
             'method_id':source.get('method_id','unnamed'),'contract_hash':h,
             'evaluator_hash':evaluator_hash(),'geometry_source':'video_first_frame','tracking':tracking,'numeric_only':numeric_only,
             'semantic_reference':'dataset_initial_image',
             'selected_episodes':only,'python':platform.python_version(),'submission_sha256':sha256(submission),'inputs':{},
             'status':'decoding','packages':{}}
        for package in ('av','numpy','scipy','opencv-python','Pillow','httpx','torch','sam3'):
            try:run['packages'][package]=importlib.metadata.version(package)
            except importlib.metadata.PackageNotFoundError:pass
    # Scheduling can change on resume without changing the frozen scoring options.
    run['execution']={'semantic_workers':semantic_workers,'semantic_unlimited_retries':semantic_unlimited_retries,'numeric_workers':numeric_workers,'semantic_retry_delay':semantic_retry_delay}
    private=json.loads((out/'benchmark/scoring.json').read_text())
    measurements={};observations={};valid=[];geometries={};errors=False
    def persist():write_json(out/'run.json',run)
    def save_episode(eid):
        if eid in observations:write_json(out/'episode-observations'/(eid+'.json'),observations[eid])
        write_json(out/'episodes'/(eid+'.json'),measurements[eid].to_dict())
    def save():
        result=score_all(measurements,specs,only);result['run']=run;render_report(result,observations,out);persist();return result
    def initial_for(t):
        path=root/t.initial_image
        if sha256(path)!=private['initial_inputs'][t.scene_id]['image_sha256']:raise RuntimeError('Public initial image changed: '+t.scene_id)
        return np.asarray(Image.open(path).convert('RGB'))
    persist()
    for t in specs:
        eid=t.episode_id
        if only and eid not in only:measurements[eid]=Measurement(eid,status='not_evaluated');continue
        location=source['videos'].get(eid);path=(submission.parent/str(location)).resolve() if location else root/'__missing_video__'
        if resume and (out/'episodes'/(eid+'.json')).exists():
            m=Measurement.from_dict(json.loads((out/'episodes'/(eid+'.json')).read_text()))
            if m.contract_hash!=h:raise ValueError('Episode contract differs: '+eid)
            measurements[eid]=m
            if m.status=='invalid_submission':continue
            record=run['inputs'][eid];valid.append((t,path,record['video_sha256']))
            observations[eid]=json.loads((out/'episode-observations'/(eid+'.json')).read_text())
            geometry_path=out/'geometry'/(eid+'.json')
            if geometry_path.exists():
                geometry=json.loads(geometry_path.read_text())
                if geometry.get('contract_hash')!=h or geometry.get('video_sha256')!=record['video_sha256']:
                    raise ValueError('Saved geometry differs from input or contract: '+eid)
                if not geometry.get('observation',{}).get('error'):geometries[eid]=geometry
            continue
        video_hash=sha256(path) if path.is_file() else None
        run['inputs'][eid]={'video_sha256':video_hash,'path':str(path),'initial_image_sha256':private['initial_inputs'][t.scene_id]['image_sha256']}
        persist()
        try:video=decode(path)
        except InvalidVideo as exc:
            measurements[eid]=Measurement(eid,status='invalid_submission',errors=[str(exc)],contract_hash=h)
            save_episode(eid);continue
        valid.append((t,path,video_hash))
        media=out/'media';media.mkdir(exist_ok=True);link=media/(eid+path.suffix)
        if not link.is_symlink():link.symlink_to(os.path.relpath(path,media))
        observations[eid]={'frames':frame_record(video),'tracks':{},'anomalies':[],'original_size':list(video.original_size),'media':str(link.relative_to(out))}
        measurements[eid]=Measurement(eid,status='pending',contract_hash=h)
        save_episode(eid)
        del video
    save()
    revision=vlm_revision or vlm_model
    if semantic_replay is not None and valid:
        from .replay import load_replay
        evidence,identity=load_replay(semantic_replay,private,{t.episode_id:run['inputs'][t.episode_id] for t,_,_ in valid})
        if resume and run.get('semantic_replay')!=identity:raise ValueError('Semantic replay source changed')
        run['semantic_replay']=identity
        for eid,(checks,details) in evidence.items():
            m=measurements[eid]
            m.checks=checks;m.diagnostics['semantic_evidence']=details
            if not m.diagnostics.get('numeric_complete'):m.status='pending_numeric'
            save_episode(eid)
        persist()
    elif not numeric_only and valid:
        run['status']='verifying_actions';persist()
        try:
            queue_path=out/'semantic-queue.json'
            context=model_client('semantic',out,vlm_model,vlm_url,revision,vlm_env_file) if queue_has_work(queue_path,unlimited_retries=semantic_unlimited_retries) else nullcontext(None)
            with context as client:
                if client is not None:
                    if resume and run.get('vlm',{}).get('url') not in (None,client.identity.get('url')):
                        raise ValueError('VLM endpoint changed')
                    run['vlm']=client.identity;run['vlm_revision']=revision;persist()
                jobs={t.episode_id:(t,path,expected) for t,path,expected in valid}
                run['semantic_queue']='semantic-queue.json';persist()
                def attempt(eid,resume):
                    t,path,expected=jobs[eid]
                    if sha256(path)!=expected:raise RuntimeError('Input video changed')
                    video=decode(path);initial=initial_for(t);m=measurements[t.episode_id]
                    kwargs={'checkpoint_path':out/'semantic-checkpoints'/(eid+'.json')}
                    if resume is not None:kwargs['resume']=resume
                    return client.evaluate(video,t,copy.deepcopy(m),initial,observations[eid]['anomalies'],expected,revision,h,**kwargs)
                def accept(eid,checks,details):
                    m=measurements[eid]
                    if m.diagnostics.get('numeric_complete') and m.checks==checks:return
                    if m.checks!=checks:
                        m=Measurement(eid,contract_hash=h);measurements[eid]=m
                    m.checks=checks;m.diagnostics['semantic_evidence']=details
                    m.status='pending_numeric'
                    save_episode(eid);save()
                print(f'[semantic-queue] concurrency: {semantic_workers}',flush=True)
                queue=run_semantic_queue(jobs,attempt,accept,queue_path,resume=resume,workers=semantic_workers,unlimited_retries=semantic_unlimited_retries,retry_delay_s=semantic_retry_delay)
                errors|=queue['status']!='completed'
        except Exception as exc:
            errors=True;(out/'semantic-service.error.log').write_text(traceback.format_exc())
            for t,_,_ in valid:
                m=measurements[t.episode_id]
                for r in semantic_rules(t):
                    if r.check_id not in m.checks:m.checks[r.check_id]=Check(r.check_id,reason='Semantic service failed',error=str(exc))
    if semantic_unlimited_retries and not numeric_only and (errors or any(
            r.check_id not in measurements[t.episode_id].checks or measurements[t.episode_id].checks[r.check_id].error
            for t,_,_ in valid for r in semantic_rules(t))):
        run['status']='semantic_failed';save()
        print('[semantic-queue] unresolved semantic errors; numeric evaluation has not started',flush=True)
        return 2
    numeric_tasks={}
    for t,_,_ in valid:
        m=measurements[t.episode_id]
        if m.diagnostics.get('numeric_complete'):continue
        m.diagnostics['numeric_schedule']={'scheduled':list(t.metrics),'skipped':[],'semantic_bypass':True}
        if t.metrics:
            numeric_task=copy.deepcopy(t)
            roles=numeric_objects(t)
            numeric_task.objects={k:v for k,v in t.objects.items() if k in roles}
            numeric_tasks[t.episode_id]=numeric_task
        else:
            m.status='pending_semantic' if numeric_only else 'evaluated'
            m.diagnostics['numeric_complete']=True
            save_episode(t.episode_id)
    need_geometry=bool(numeric_tasks)
    run['status']='calibrating_first_frames';persist()
    if set(numeric_tasks)-set(geometries):
        try:
            run.pop('geometry_error',None)
            from contextlib import closing
            with closing(SamGeometryLocator(sam_checkpoint,root/'.cache/sam3-first-frame',root,'realistic')) as client:
                run['geometry_model']=client.identity;persist()
                for t,path,expected in valid:
                    if t.episode_id not in numeric_tasks or t.episode_id in geometries:continue
                    if sha256(path)!=expected:raise RuntimeError('Input video changed')
                    video=decode(path);frame=video.frames[0]
                    try:
                        # First-frame references include roles used to locate measurement phases.
                        geometry_task=copy.deepcopy(t)
                        roles=numeric_objects(t)
                        geometry_task.objects={k:v for k,v in t.objects.items() if k in roles}
                        data=client.locate(frame,geometry_task)
                        geometry=build_geometry(frame,t,data)
                    except (ValueError,KeyError,TypeError,cv2.error) as exc:
                        data=empty_observation('Invalid first-frame geometry: '+str(exc));data['error']=str(exc)
                        geometry=build_geometry(frame,t,data)
                    errors|=bool(data.get('error'))
                    geometry.update(contract_hash=h,video_sha256=expected)
                    geometries[t.episode_id]=geometry
                    save_geometry(geometry,frame,out/'geometry'/t.episode_id)
                    observations[t.episode_id]['geometry_overlay']='geometry/'+t.episode_id+'.png'
                    save_episode(t.episode_id)
                    print(f'[video-first-frame] {t.episode_id}: {geometry_summary(geometry)}',flush=True)
                    del video,frame
        except Exception as exc:
            errors=True;(out/'geometry-service.error.log').write_text(traceback.format_exc())
            run['geometry_error']=str(exc)
    tracker=None;run['status']='tracking_and_measuring';run['numeric_active_cases']=[];persist()
    print(f'[numeric] concurrency: {numeric_workers}',flush=True)
    numeric_jobs={}
    for t,path,expected in valid:
        eid=t.episode_id
        if eid not in numeric_tasks:continue
        annotation=geometries.get(eid)
        geometry_error=run.get('geometry_error') if annotation is None else None
        if annotation is None:
            if sha256(path)!=expected:raise RuntimeError('Input video changed')
            video=decode(path)
            annotation=build_geometry(video.frames[0],t,empty_observation(run.get('geometry_error','No metric geometry needed')))
            if geometry_error:annotation['observation']['error']=geometry_error
            annotation.update(contract_hash=h,video_sha256=expected);geometries[eid]=annotation
            save_geometry(annotation,video.frames[0],out/'geometry'/eid)
            observations[eid]['geometry_overlay']='geometry/'+eid+'.png'
            del video
        numeric_jobs[eid]=(t,path,expected,numeric_tasks[eid],measurements[eid],annotation,geometry_error)
    def active_numeric(keys):
        run['numeric_active_cases']=keys;persist()
    def accept_numeric(eid,result):
        nonlocal errors
        m,tracks,anomalies,error_trace=result
        if error_trace:(out/(eid+'.error.log')).write_text(error_trace)
        if numeric_only:m.status='pending_semantic'
        errors |= bool(m.errors) or any(x.status=='evaluator_error' for x in m.metrics.values())
        m.contract_hash=h;measurements[eid]=m
        observations[eid].update(tracks=tracks,anomalies=anomalies)
        save_episode(eid)
        print(f'{eid}: numeric {sum(x.status=="measured" for x in m.metrics.values())}/{len(by_id[eid].metrics)}; calibration {m.calibration.get("status")}',flush=True)
    if tracking=='sam3' and need_geometry:
        run['sam3_checkpoint_sha256']=sha256(sam_checkpoint);persist()
    if numeric_workers>1 and numeric_jobs:
        worker=partial(_numeric_worker,tracking=tracking,sam_checkpoint=sam_checkpoint,cache=root/'.cache/sam3')
        run_numeric_jobs(numeric_jobs,worker,accept_numeric,workers=numeric_workers,on_active=active_numeric)
    else:
        try:
            if tracking=='sam3' and need_geometry:
                from .sam import SamTracker
                tracker=SamTracker(sam_checkpoint,root/'.cache/sam3')
            for eid,job in numeric_jobs.items():
                active_numeric([eid]);accept_numeric(eid,_measure_numeric(job,tracker))
        finally:
            if tracker:tracker.close()
            active_numeric([])
    save()
    for t,path,expected in valid:
        if sha256(path)!=expected:raise RuntimeError('Video changed during evaluation')
        initial_for(t)
    for eid,m in measurements.items():m.contract_hash=h;save_episode(eid)
    errors=any(m.errors or any(c.error for c in m.checks.values()) or any(v.status=='evaluator_error' for v in m.metrics.values())
               for eid,m in measurements.items() if m.status not in {'invalid_submission','not_evaluated'})
    run['status']='completed_with_errors' if errors else 'completed';result=save()
    print(json.dumps({'report':str(out/'index.html'),'overall':result['overall'],'subset_score':result['subset_score'],'coverage':result['coverage'],'errors':errors},ensure_ascii=False),flush=True)
    return 2 if errors else 0


def evaluate(submission:Path,out:Path,root:Path,*args,**kwargs):
    with run_lock(out):
        try:return _evaluate(submission,out,root,*args,**kwargs)
        except (KeyboardInterrupt,SystemExit):
            path=out/'run.json'
            if path.exists():
                run=json.loads(path.read_text());run['status']='interrupted';write_json(path,run)
            raise
