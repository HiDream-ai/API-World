"""Deferred retries for transient semantic request failures."""
from __future__ import annotations

import json
import math
import time
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED

from .core import Check,write_json
from .semantic import total_usage
from .specs import SETTINGS


def queue_has_work(path, *, unlimited_retries=False):
    if not path.exists():return True
    state=json.loads(path.read_text())
    unlimited_retries=unlimited_retries or state.get('unlimited_retries',False)
    return any(row['status'] in {'pending','running','queued'} or
               (unlimited_retries and row['status']=='exhausted') for row in state['jobs'].values())


def run_semantic_queue(keys, evaluate, accept, path, *, resume=False, workers=1, unlimited_retries=False,retry_delay_s=None):
    """Persist results before delivery; resume the same rounds and retry budget."""
    if type(workers) is not int or workers<1:raise ValueError('Semantic workers must be a positive integer')
    if retry_delay_s is not None and (type(retry_delay_s) not in (int,float) or not math.isfinite(retry_delay_s) or retry_delay_s<0):
        raise ValueError('Semantic retry delay must be a finite nonnegative number')
    keys=list(keys)
    if len(set(keys))!=len(keys):raise ValueError('Semantic queue keys must be unique')
    maximum=SETTINGS['vlm_queue_retries'];delay=SETTINGS['vlm_queue_retry_delay_s']
    if resume and path.exists():
        state=json.loads(path.read_text())
        if (state.get('version')!=2 or list(state['jobs'])!=keys or
            state['max_retry_rounds']!=maximum or state['retry_delay_s']!=delay):
            raise ValueError('Semantic queue does not match this run')
    else:
        if path.exists():raise ValueError('Semantic queue exists; use --resume')
        state={'version':2,'status':'running','round':0,'waited_round':0,
               'max_retry_rounds':maximum,'retry_delay_s':delay,'started_at':time.time(),
               'active_case':None,'pending':keys,
               'jobs':{key:{'status':'pending','next_round':0,'attempts':[]} for key in keys}}
    previous_delay=state.get('execution_retry_delay_s',delay)
    delay=previous_delay if retry_delay_s is None else retry_delay_s
    if delay!=previous_delay:state.pop('next_retry_at',None)
    state['execution_retry_delay_s']=delay
    unlimited_retries=unlimited_retries or state.get('unlimited_retries',False)
    state['unlimited_retries']=unlimited_retries
    if unlimited_retries:
        for row in state['jobs'].values():
            if row['status']=='exhausted':
                row.update(status='queued',next_round=row['attempts'][-1]['round']+1,
                           checkpoint=row['result']['details'].get('retry_checkpoint'))
    def save():write_json(path,state)
    def refresh():
        state['pending']=[key for key,row in state['jobs'].items() if row['status'] in {'pending','running','queued'}]
        state['usage']=total_usage([a['usage'] for row in state['jobs'].values() for a in row['attempts']
                                    if isinstance(a.get('usage'),dict)])
    state.update(workers=workers,active_cases=[],active_case=None)
    refresh();save()
    def start(key):
        state['jobs'][key]['status']='running'
        state['active_cases'].append(key)
        state['active_case']=key if workers==1 else None
        save()
        return time.time()
    def finish(key,started,result,round_id,*,deliver=True):
        checks,details=result;row=state['jobs'][key]
        errors={k:c.error for k,c in checks.items() if c.error}
        retryable=bool(errors) and details.get('retryable',False)
        retry=retryable and (unlimited_retries or round_id<maximum)
        row['status']='queued' if retry else 'exhausted' if retryable else 'failed' if errors else 'completed'
        usage=details.get('request_usage',details.get('usage'))
        attempt={'round':round_id,'started_at':started,'elapsed_s':time.time()-started,
                 'errors':errors,'retryable':retryable,'usage':usage,
                 'inference_calls':details.get('inference_calls',0),
                 'transport_attempts':details.get('transport_attempts',0),
                 'passes':[{k:p[k] for k in ('stage','request_key','response_id','reused','error') if k in p}
                           for p in details.get('passes',[])]}
        row['attempts'].append(attempt)
        row['usage']=total_usage([a['usage'] for a in row['attempts'] if isinstance(a['usage'],dict)])
        row['result']={'checks':{k:vars(c) for k,c in checks.items()},'details':details}
        row['next_round']=round_id+1 if retry else None
        if retry:row['checkpoint']=details.get('retry_checkpoint')
        else:row.pop('checkpoint',None)
        state['active_cases'].remove(key)
        state['active_case']=None;refresh();save()
        if deliver:accept(key,checks,details)
        print(f'[semantic-queue] {key}: {row["status"]} (round {round_id})',flush=True)
    def concurrent_round(batch,round_id):
        # Only this coordinator writes queue state and invokes the result consumer.
        pool=ThreadPoolExecutor(max_workers=workers,thread_name_prefix='semantic')
        pending={};remaining=iter(batch)
        try:
            while True:
                while len(pending)<workers:
                    key=next(remaining,None)
                    if key is None:break
                    started=start(key)
                    future=pool.submit(evaluate,key,state['jobs'][key].get('checkpoint'))
                    pending[future]=(key,started)
                if not pending:break
                done,_=wait(pending,return_when=FIRST_COMPLETED)
                for future in done:
                    key,started=pending.pop(future)
                    finish(key,started,future.result(),round_id)
        except BaseException:
            # Stop dispatching; let in-flight requests checkpoint and preserve their
            # results before the client closes or the directory lock is released.
            print('[semantic-queue] stopping; saving in-flight evaluations before exit',flush=True)
            pool.shutdown(wait=True,cancel_futures=True)
            for future,(key,started) in pending.items():
                if future.cancelled():continue
                try:result=future.result()
                except BaseException:continue
                finish(key,started,result,round_id,deliver=False)
            raise
        finally:pool.shutdown(wait=True,cancel_futures=True)
    try:
        # Replay a durable result if interruption happened before its consumer saved it.
        if resume:
            for key,row in state['jobs'].items():
                if 'result' in row:
                    result=row['result']
                    accept(key,{k:Check(**c) for k,c in result['checks'].items()},result['details'])
        while state['pending']:
            round_id=min(state['jobs'][key]['next_round'] for key in state['pending'])
            state['round']=round_id
            if round_id>state['waited_round']:
                remaining_wait=max(0.,state['next_retry_at']-time.time()) if 'next_retry_at' in state else delay
                state.update(status='waiting_retry',active_case=None,next_retry_at=time.time()+remaining_wait);save()
                limit='unlimited' if unlimited_retries else maximum
                print(f'[semantic-queue] round {round_id}/{limit}: waiting {remaining_wait:g} s',flush=True)
                if remaining_wait>0:time.sleep(remaining_wait)
                state['waited_round']=round_id
            state.pop('next_retry_at',None);state['status']='running';save()
            batch=[key for key in state['pending'] if state['jobs'][key]['next_round']==round_id]
            if workers>1:
                concurrent_round(batch,round_id)
                continue
            for key in batch:
                started=start(key)
                finish(key,started,evaluate(key,state['jobs'][key].get('checkpoint')),round_id)
        state['status']='completed_with_errors' if any(j['status'] in {'failed','exhausted'} for j in state['jobs'].values()) else 'completed'
        state.pop('error',None)
        state['finished_at']=time.time();state['elapsed_s']=state['finished_at']-state['started_at'];save()
        return state
    except BaseException as exc:
        state.update(status='interrupted' if isinstance(exc,(KeyboardInterrupt,SystemExit)) else 'failed',
                     error=f'{type(exc).__name__}: {exc}')
        save();raise
