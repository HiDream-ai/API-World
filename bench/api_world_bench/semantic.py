from __future__ import annotations

import base64
import copy
from fractions import Fraction
import io
import json
import math
import os
from pathlib import Path
import shlex
import time
from threading import Lock
from urllib.parse import urlsplit

import httpx
import numpy as np
from PIL import Image

from .core import Check, digest, write_json
from .milestones import task_rubric
from .specs import SETTINGS, semantic_rules
from .semantic_evidence import (INITIAL_POLICY, validate_initial_evidence, validate_final_checks,
    refinement_frames)
from .video import Video, normalize


BASE_SYSTEM = """Verify only the essential task capabilities explicitly listed in the checklist using the complete video. The generation Prompt supplies objects, targets, parameters, and requested timing; it does not add unlisted appearance or visibility checks. Return pass/fail independently for every item, or null in the initial answer to request mandatory supplemental-frame review, with video-time evidence and one short sentence describing the observed action or unmet core requirement.
The numeric_scoring_scope supplied for this task assigns accuracy to specific program-computed metrics. For these aspects, judge whether the necessary action or mechanism actually occurs, not how accurately it meets the requested target. A supported action must pass even with a large numerical error that may later score zero. Neither fail nor a review request may be based solely on an assigned numerical deviation, a missed numerical target, or unavailable numerical measurement evidence. This boundary takes precedence over target-accuracy wording in the generation Prompt or checklist, but does not waive required objects, actions, mechanisms, directions, discrete interactions, or causal order. Requirements without a corresponding numeric metric retain their listed semantic meaning; in particular preserve approximate non-TC timing and CC orbit counts.
For example, a completed pickup, transfer, and release on the task surface still passes if the object is in the wrong grid cell or on the wrong local side; position metrics score that error. A rotation in the required direction followed by a stop still passes despite an under-turn, over-turn, or center drift. In TC tasks, an actual emergence, departure, or ordered response still passes despite incorrect event time or delay. A wrong object, no rotation, reversed required direction, continued restraint, bypassed obstacle, or clearly reversed causal order remains a semantic failure. Distinguish geometric accuracy errors from evidence that the required mechanism did not occur. Explain failures by the observed unmet semantic requirement, not by a numerical target mismatch.
Both laboratory robotic arms and everyday hands may perform picking and placing. The initial image is an identity and scene reference, not an adjacent video frame or evidence of completed action.
Judge task actions, results, relevant identities, mechanisms, and causal order. Preserve independently completed stages. Do not run a general visual-anomaly inspection. Geometry, identity persistence, and intervention are checked only where the listed capability specifically requires them. Image overlap alone does not establish a three-dimensional geometric violation; minor appearance changes are not task failures.
Explicit CP alternative rules take precedence over real-world intuition. Numerical trajectory errors do not prove hidden external forces. PF01-PF05 do not require visible drivers or brakes unless the checklist explicitly requires the interaction. A real release can pass even if subsequent ascent, descent, or rest is wrong. Do not estimate distances, angles, velocities or accelerations; objective quantities are measured independently by the program from the observable video. Only TC tasks have numerical timing scores. For every other task, judge explicitly requested release/start/wait timing approximately within the relevant capability, including approximate simultaneity where requested; do not enforce frame-level timing.
The whole video is sampled at 8 fps. Assess the full action from before/after states, operator motion, and the resulting state. For picking and placing, an operator approaching the correct object, that object leaving its source during transfer, its reappearance near the operator at the destination, and its remaining there after withdrawal can establish the action even when the object is completely hidden by the hand or gripper during transport. The grip closure, carried object in every frame, exact contact instant, and finger opening need not be directly visible. Confirm release through withdrawal of the operator or support and the object's independent supported state or free response, without requiring a visible pixel gap. For zero-acceleration CP tasks, verify actual removal of the constraint; a stationary object alone is insufficient.
Pass when this contextual evidence supports completion. Ordinary occlusion alone warrants neither failure nor a review request. In the initial answer, fail when observable evidence establishes an unmet listed core requirement, such as the wrong object, an unfinished action, continued restraint, or a clearly wrong order. If essential process or outcome evidence remains insufficient after considering the whole video, request supplemental-frame review with verdict=null and a mandatory refine_range_s. After that one review, insufficient evidence must result in fail. A correct final position or the Prompt alone does not establish the required operation. Do not diagnose disappearance or teleportation from missing intermediate views, sampling gaps, or gripper overlap.
For contact and causal tasks, approach geometry, the interaction location, and the immediately following response can establish contact even if its exact instant falls between samples. For non-TC tasks, a contact and response too close to separate at 8 fps are compatible with the required causal order; clearly observed response before the approach reaches the interaction is a failure. Preserve TC numerical timing measurement. Reject a task-specific geometric or mechanism violation only from evidence of that relation, not silhouette overlap or guessed hidden forces.
For CC tasks, compare identity, structure, and relations at comparable revisited viewpoints. Lighting, normal occlusion, and minor texture variations do not themselves contradict identity or structure. Plausible completion of initially hidden faces is allowed; use each face's first appearance as its reference for revisits.
Video length is not itself a scoring condition. Enforce only explicitly listed windows, waits, and persistence requirements; do not invent opening waits, movement speeds, or final holds. If window_s is supplied, other times are context only.
Evidence must cite seconds from the supplied video, not frame indices. Do not create numeric measurements or precise event boundaries. Decide each semantic capability from its own action evidence independently of whether its numerical measurement phase is available. Measurement prerequisites apply in one direction: an unavailable measurement window or unobserved measurement-only feature (such as a rebound apex) must not downgrade an otherwise supported semantic pass. When measurement_windows are requested, also return a windows array with exactly one {"window_id":"provided ID","range_s":[start,end] or null,"reason":"visible phase evidence"} per requested window. Locate the entire actual phase, including visible errors and occluded portions, not a favorable subset; never copy nominal Prompt times in place of observed phases. Locate these windows independently of the verdicts, including when a task action is incomplete or incorrect. Return null when the actual phase cannot be located from the video. Bounds only select coarse sampling intervals and never become event measurements. Return only the requested JSON schema.
"""
SYSTEM = BASE_SYSTEM+'\n'+INITIAL_POLICY


DEFAULT_VLM_ENV = None


def load_vlm_config(env_file=DEFAULT_VLM_ENV, url=None):
    """Read the selected credential file as data, without executing shell code."""
    values = dict(os.environ) if env_file is None else {}
    try:
        lines = Path(env_file).read_text().splitlines() if env_file is not None else ()
        for line in lines:
            line=line.strip()
            if not line or line.startswith('#'):continue
            if line.startswith('export '):line=line[7:].lstrip()
            key,sep,value=line.partition('=')
            if not sep or key.strip() not in {'OPENAI_BASE_URL','OPENAI_API_KEY'}:continue
            parts=shlex.split(value,comments=True)
            if len(parts)!=1:raise ValueError('Invalid credential assignment')
            values[key.strip()]=parts[0]
    except (OSError,ValueError):
        raise ValueError('Cannot read VLM credentials; check --vlm-env-file') from None
    endpoint=url or values.get('OPENAI_BASE_URL','https://api.openai.com/v1')
    parsed=urlsplit(endpoint)
    if parsed.scheme not in {'http','https'} or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError('VLM base URL must be an HTTP(S) API URL without embedded credentials or query parameters')
    key=values.get('OPENAI_API_KEY','')
    if not key.strip():raise ValueError('Set OPENAI_API_KEY in the environment or the selected credential file')
    return endpoint.rstrip('/'),key


def image_url(rgb):
    out=io.BytesIO();Image.fromarray(normalize(rgb)).save(out,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(out.getvalue()).decode()


def sample_video(video: Video):
    """Nearest original PTS at 0.125 s intervals, plus both endpoints; never truncate."""
    times=video.times
    if len(times)<2 or not np.all(np.isfinite(times)) or np.any(np.diff(times)<=0):
        raise ValueError('Video requires finite increasing PTS')
    targets=np.arange(float(times[0]),float(times[-1]),1/SETTINGS['vlm_fps'])
    right=np.clip(np.searchsorted(times,targets),1,len(times)-1)
    nearest=np.where(targets-times[right-1]<=times[right]-targets,right-1,right)
    return sorted({0,len(times)-1,*map(int,nearest)})


def video_images(video,frame_ids):
    """Encode the complete sampled sequence with original PTS labels."""
    origin=Fraction(video.pts[0])*Fraction(video.time_bases[0])
    pts=[Fraction(video.pts[i])*Fraction(video.time_bases[i])-origin for i in frame_ids]
    if not np.allclose([float(t) for t in pts],video.times[frame_ids],atol=1e-8,rtol=0):
        raise ValueError('Original PTS and normalized video timestamps disagree')
    content=[]
    for i in frame_ids:
        out=io.BytesIO();Image.fromarray(normalize(video.frames[i])).save(out,format='JPEG',quality=95,subsampling=0)
        content.extend([{'type':'input_text','text':f'Original video {video.times[i]:.9f} s, frame {i}: full frame.'},
                        {'type':'input_image','image_url':'data:image/jpeg;base64,'+base64.b64encode(out.getvalue()).decode(),
                         'detail':SETTINGS['vlm_image_detail']}])
    mapping=[{'frame_id':i,'pts':video.pts[i],'time_base':video.time_bases[i],
              'time_s':float(video.times[i])} for i in frame_ids]
    return content,{
        'input_mode':'timestamped_images','image_detail':SETTINGS['vlm_image_detail'],
        'sampling_fps':SETTINGS['vlm_fps'],'resolution':[832,480],'samples':mapping,
        'sampled_frames':len(frame_ids),'secondary_sampling':False,
        'encoding':{'format':'JPEG','quality':95,'subsampling':0}}


def validate_response(content, samples, expected, duration_s, *, allow_refinement=True, milestone_ids=None):
    if not isinstance(content,str) or not content.strip():raise ValueError('VLM returned an empty answer')
    data=json.loads(content)
    if not isinstance(data,dict) or not isinstance(data.get('checks'),list):raise ValueError('Response must contain a checks array')
    result={};times=np.array([s['time_s'] for s in samples])
    for row in data['checks']:
        if not isinstance(row,dict):raise ValueError('Each check must be a JSON object')
        key=row.get('check_id');verdict=row.get('verdict');evidence=row.get('evidence_s')
        if key not in expected or key in result:raise ValueError('Unknown or duplicate check ID')
        if verdict not in ({'pass','fail',None} if allow_refinement else {'pass','fail'}):raise ValueError('Invalid verdict')
        if not isinstance(evidence,list) or any(type(t) not in (int,float) or not math.isfinite(t) or not 0<=t<=duration_s for t in evidence):
            raise ValueError('Evidence must contain finite video seconds within the clip')
        if (verdict=='pass' or (allow_refinement and verdict=='fail')) and not evidence:raise ValueError('Determinate initial verdict and final pass require evidence')
        reason=row.get('reason')
        if not isinstance(reason,str) or not reason.strip():raise ValueError('Missing evidence reason')
        ids=sorted({samples[int(np.argmin(abs(times-t)))]['frame_id'] for t in evidence})
        steps=None
        if milestone_ids is not None:
            steps=validate_step_evidence(row.get('completed_steps'), milestone_ids[key], samples, times, duration_s)
        result[key]=Check(key,verdict,ids,reason,completed_steps=steps)
    if set(result)!=set(expected):raise ValueError('Incomplete checklist')
    return result


def validate_step_evidence(rows, expected, samples, times, duration_s):
    if not isinstance(rows, list):
        raise ValueError('Missing completed_steps array')
    result = {}
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError('Each completed step must be a JSON object')
        key, evidence = row.get('step_id'), row.get('evidence_s')
        if not isinstance(key,str) or key not in expected or key in result:
            raise ValueError('Unknown or duplicate semantic step ID')
        if (not isinstance(evidence, list) or not 1 <= len(evidence) <= 3
                or any(type(t) not in (int, float) or not math.isfinite(t) or not 0 <= t <= duration_s for t in evidence)
                or any(a > b for a, b in zip(evidence, evidence[1:]))):
            raise ValueError('Completed steps require one to three chronological video times')
        result[key] = sorted({samples[int(np.argmin(abs(times-t)))]['frame_id'] for t in evidence})
    return result


def checklist_format(duration_s,check_ids,window_ids=(),allow_refinement=True,*,milestone_ids=None):
    row={'type':'object','properties':{
        'check_id':{'type':'string','enum':list(check_ids)},
        'verdict':{'type':['string','null'] if allow_refinement else 'string','enum':['pass','fail',None] if allow_refinement else ['pass','fail']},
        'evidence_s':{'type':'array','items':{'type':'number','minimum':0,'maximum':duration_s}},
        'reason':{'type':'string'}},
        'required':['check_id','verdict','evidence_s','reason'],'additionalProperties':False}
    row['properties']['evidence_s']['maxItems']=3
    row['properties']['reason'].update(minLength=1,maxLength=320)
    row['properties']['refine_range_s']=({'anyOf':[{'type':'null'},{'type':'array',
        'items':{'type':'number','minimum':0,'maximum':duration_s},'minItems':2,'maxItems':2}]}
        if allow_refinement else {'type':'null'})
    row['required'].append('refine_range_s')
    if milestone_ids is not None:
        step_ids = sorted({step for key in check_ids for step in milestone_ids[key]})
        row['properties']['completed_steps'] = {'type':'array',
            'maxItems':max(len(milestone_ids[key]) for key in check_ids), 'items':{
                'type':'object','properties':{
                    'step_id':{'type':'string','enum':step_ids},
                    'evidence_s':{'type':'array','items':{'type':'number','minimum':0,'maximum':duration_s},
                                  'minItems':1,'maxItems':3}},
                'required':['step_id','evidence_s'],'additionalProperties':False}}
        row['required'].append('completed_steps')
    schema={'type':'object','properties':{'checks':{'type':'array','items':row,'minItems':len(check_ids),'maxItems':len(check_ids)}},
            'required':['checks'],'additionalProperties':False}
    if window_ids:
        schema['properties']['windows']={'type':'array','minItems':len(window_ids),'maxItems':len(window_ids),'items':{
            'type':'object','properties':{'window_id':{'type':'string','enum':list(window_ids)},
            'range_s':{'anyOf':[{'type':'null'},{'type':'array','items':{'type':'number','minimum':0,'maximum':duration_s},'minItems':2,'maxItems':2}]},
            'reason':{'type':'string'}},'required':['window_id','range_s','reason'],'additionalProperties':False}}
        schema['required'].append('windows')
    return {'type':'json_schema','name':'semantic_checks','strict':True,'schema':schema}


def validate_windows(content,expected,last_pts):
    if not expected:return {}
    data=json.loads(content);rows=data.get('windows');result={}
    if not isinstance(rows,list):raise ValueError('Missing measurement windows')
    for row in rows:
        if not isinstance(row,dict):raise ValueError('Invalid measurement window')
        key=row.get('window_id');bounds=row.get('range_s');reason=row.get('reason')
        if key not in expected or key in result:raise ValueError('Unknown or duplicate measurement window')
        if not isinstance(reason,str) or not reason.strip():raise ValueError('Window evidence reason required')
        if bounds is not None:
            if (not isinstance(bounds,list) or len(bounds)!=2 or any(type(x) not in (int,float) or not math.isfinite(x) for x in bounds)
                or not 0<=bounds[0]<bounds[1]<=last_pts+1e-8):raise ValueError('Measurement window must be increasing and within observed PTS')
        result[key]={'range_s':bounds,'reason':reason,'source':'vlm_coarse_phase'}
    if set(result)!=set(expected):raise ValueError('Incomplete measurement windows')
    return result


class RetryableResponseError(ValueError):
    """A transient service failure returned inside a successful HTTP response."""


RETRYABLE_ERROR_CODES={
    'server_error','internal_server_error','internal_error','stream_read_error','stream_error',
    'rate_limit_exceeded','rate_limit_error','slow_down','server_is_overloaded','overloaded_error',
    'service_unavailable','service_unavailable_error','gateway_timeout','timeout','timeout_error',
    'request_timeout','upstream_timeout','upstream_connection_error','upstream_connect_error',
    'connection_error','connection_reset',
}
RETRYABLE_ERROR_TYPES={'server_error','api_error','upstream_error','rate_limit_error',
                       'service_unavailable_error','overloaded_error','timeout_error'}
PERMANENT_ERROR_CODES={
    'insufficient_quota','credit_balance_exhausted','billing_hard_limit_reached','billing_not_active',
    'organization_spend_limit_exceeded','project_spend_limit_exceeded','organization_usage_limit_exceeded',
    'invalid_api_key','authentication_error','permission_denied','permission_error','access_denied',
    'invalid_request_error','invalid_prompt','context_length_exceeded','content_policy_violation','model_not_found',
}


def response_error(raw):
    """Extract the error from response objects, JSON envelopes and nested SSE events."""
    if not isinstance(raw,dict) or raw.get('status') not in (None,'failed'):return {}
    error=raw.get('error')
    for _ in range(8):
        if not isinstance(error,dict):return {}
        if not isinstance(error.get('error'),dict):return error
        error=error['error']
    return {}


def permanent_error(error):
    return (error.get('code') in PERMANENT_ERROR_CODES if isinstance(error.get('code'),str) else False) or (
        isinstance(error.get('type'),str) and
        error['type'] in {'insufficient_quota','authentication_error','permission_error'})


def retryable_response(raw):
    error=response_error(raw)
    if permanent_error(error):return False
    code=error.get('code')
    if code is not None:return isinstance(code,str) and code in RETRYABLE_ERROR_CODES
    return isinstance(error.get('type'),str) and error['type'] in RETRYABLE_ERROR_TYPES


def response_text(raw):
    if retryable_response(raw):
        error=response_error(raw)
        raise RetryableResponseError('VLM response failed: '+str(error.get('code') or error.get('type')))
    if not isinstance(raw,dict) or raw.get('status')!='completed' or raw.get('error'):
        raise ValueError('VLM response did not complete successfully')
    texts=[]
    for item in raw['output']:
        if item.get('type')!='message':continue
        if item.get('status','completed')!='completed':raise ValueError('VLM message is incomplete')
        for part in item['content']:
            if part.get('type')=='refusal':raise ValueError('VLM refused the evaluation request')
            if part.get('type')=='output_text':texts.append(part['text'])
    content=''.join(texts)
    if not content.strip():raise ValueError('VLM returned an empty answer')
    return content


def read_response(response):
    """Consume SSE through its terminal response, never score partial text."""
    if 'text/event-stream' not in response.headers.get('content-type',''):
        response.read()
        try:return response.json()
        except (ValueError,UnicodeError) as exc:
            raise httpx.RemoteProtocolError('Malformed VLM response envelope') from exc
    def terminal(body):
        try:event=json.loads(body)
        except ValueError as exc:
            raise httpx.RemoteProtocolError('Malformed VLM stream envelope') from exc
        if not isinstance(event,dict):raise ValueError('Invalid VLM stream event')
        if event.get('type') in {'response.completed','response.incomplete','response.failed'}:
            return event['response']
        if event.get('type')=='error':return {'status':'failed','error':event,'output':[]}
    data=[]
    for line in response.iter_lines():
        if line.startswith('data:'):
            data.append(line[5:].lstrip(' '))
        elif not line and data:
            body='\n'.join(data);data=[]
            if body=='[DONE]':break
            raw=terminal(body)
            if raw is not None:return raw
    if data and '\n'.join(data)!='[DONE]':
        raw=terminal('\n'.join(data))
        if raw is not None:return raw
    raise httpx.RemoteProtocolError('VLM stream ended without a terminal response')


def total_usage(usages):
    if not usages:return None
    def add(key):return sum(u.get(key,0) for u in usages if type(u.get(key)) is int)
    result={k:add(k) for k in ('input_tokens','output_tokens','total_tokens')}
    result.update(prompt_tokens=result['input_tokens'],completion_tokens=result['output_tokens'])
    for group,key in [('input_tokens_details','cached_tokens'),('output_tokens_details','reasoning_tokens')]:
        values=[u[group].get(key) if isinstance(u.get(group),dict) else u.get(key) for u in usages]
        result[key]=sum(value for value in values if type(value) is int)
    return result


def retryable_request_error(exc):
    if isinstance(exc,(httpx.TransportError,RetryableResponseError)):return True
    if not isinstance(exc,httpx.HTTPStatusError):return False
    try:
        if permanent_error(response_error(exc.response.json())):return False
    except (ValueError,UnicodeError,httpx.ResponseNotRead):pass
    status=exc.response.status_code
    return status in {408,409,429} or 500<=status<600


class SemanticClient:
    def __init__(self,url,log:Path | None=None,model=None,*,api_key):
        self.url=url.rstrip('/');self.log=log;self.log_lock=Lock()
        if not api_key:raise ValueError('A VLM API key is required')
        self.client=httpx.Client(timeout=httpx.Timeout(SETTINGS['vlm_request_timeout_s'],connect=10),trust_env=True,
                                 headers={'Authorization':'Bearer '+api_key},follow_redirects=False)
        self.model=model or SETTINGS['vlm_model']
        self.identity={'model':self.model,'url':self.url,'api':'responses','system_hash':digest(SYSTEM),
                       'settings':dict(SETTINGS)}

    def post(self,url,payload,attempt_log=None):
        for attempt in range(SETTINGS['vlm_transport_retries']+1):
            if attempt_log is not None:attempt_log['transport_attempts']=attempt+1
            try:
                with self.client.stream('POST',url,json=payload) as response:
                    if response.is_error:response.read()
                    response.raise_for_status()
                    raw=read_response(response)
                    if retryable_response(raw) and attempt<SETTINGS['vlm_transport_retries']:
                        time.sleep(1.)
                        continue
                    return raw,response.headers.get('x-request-id'),attempt+1
            except httpx.HTTPError as exc:
                retryable=retryable_request_error(exc)
                if not retryable or attempt==SETTINGS['vlm_transport_retries']:raise
                delay=1.
                if isinstance(exc,httpx.HTTPStatusError):
                    try:delay=float(exc.response.headers.get('retry-after','1'))
                    except ValueError:pass
                time.sleep(min(30.,max(0.,delay)) if math.isfinite(delay) else 1.)

    def preflight(self,payload,details):
        # This gateway does not provide input-token counting. Exclude encoded
        # pixels from the text estimate, and keep estimates separate from usage.
        image_count=sum(c['type']=='input_image' for m in payload['input'] for c in m.get('content',[]))
        text_payload={**payload,'input':[{**m,'content':[
            {k:v for k,v in c.items() if k!='image_url'} if c['type']=='input_image' else c
            for c in m['content']]} if 'content' in m else m for m in payload['input']]}
        text_tokens=len(json.dumps(text_payload,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode())
        image_tokens=image_count*SETTINGS['vlm_estimated_tokens_per_image']
        payload_bytes=len(json.dumps(payload,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode())
        limit=SETTINGS['vlm_context_tokens'];reserve=SETTINGS['vlm_context_reserve']
        fits=(text_tokens+image_tokens+payload['max_output_tokens']+reserve<=limit
              and image_count<=SETTINGS['vlm_max_images'] and payload_bytes<=SETTINGS['vlm_max_payload_bytes'])
        details.update(budget_kind='conservative_estimate',estimated_input_tokens=text_tokens+image_tokens,
                       estimated_text_tokens=text_tokens,estimated_image_tokens=image_tokens,
                       image_count=image_count,payload_bytes=payload_bytes,
                       generation_budget=payload['max_output_tokens'],context_limit=limit,context_reserve=reserve)
        if not fits:
            raise ValueError('Whole video exceeds estimated context, image count, or request size budget; no truncation permitted')
        return fits

    def prepare_refinement(self,base,raw,video,requests,window_ids,stats,*,milestone_ids=None):
        frame_ids,regions=refinement_frames(video,requests)
        stats.update(regions=regions,same_context=True,supplemental_count=len(frame_ids))
        # Check image/token limits before allocating the additional image payload.
        prior_count=sum(c['type']=='input_image' for m in base['input'] for c in m.get('content',[]))
        count=prior_count+len(frame_ids)
        if (count>SETTINGS['vlm_max_images'] or count*SETTINGS['vlm_estimated_tokens_per_image']
            +base['max_output_tokens']+SETTINGS['vlm_context_reserve']>SETTINGS['vlm_context_tokens']):
            raise ValueError('Requested consecutive frames exceed context or image budget; no subsampling permitted')
        content,mapping=video_images(video,frame_ids)
        intro={'type':'input_text','text':
            'Requested supplemental evidence: all consecutive ORIGINAL full frames covering '+json.dumps(regions)+
            '. Continue the same evaluation using the existing conversation and these frames. '
            'This is the only supplemental round. Return final judgments only for the requested check IDs; '
            'Apply the same numeric_scoring_scope and report evidence for every supported step of each requested check. '
            'other checks keep their existing judgments. Return all requested measurement windows consistently '
            'with the complete evidence. Use refine_range_s=null; if evidence is still insufficient return fail with the missing evidence explained.'}
        # Replay complete Responses output, including opaque reasoning, in the same conversation.
        payload={**base,'input':[*base['input'],*copy.deepcopy(raw['output']),
                                {'role':'user','content':[intro,*content]}],
                 'text':{'format':checklist_format(float(video.times[-1]),list(requests),window_ids,
                                                  allow_refinement=False,milestone_ids=milestone_ids)}}
        self.preflight(payload,stats)
        stats['supplemental_frames']=mapping['samples']
        return payload,mapping['samples']

    def evaluate(self,video,task,measurement,initial,anomalies,video_hash,model_revision='unversioned-service',contract_hash=None,*,resume=None,checkpoint_path=None):
        checklist=semantic_rules(task);ids=[r.check_id for r in checklist]
        details={'client':self.identity,'model_revision':model_revision,'contract_hash':contract_hash,
                 'inference_calls':0,'passes':[],
                 'retryable':False}
        if not checklist:return {},details
        rubric = task_rubric(task)
        milestone_ids = {key: {step['id'] for step in spec['steps']} for key, spec in rubric.items()}
        raw=None;payload=None;key=None;error=None;started=time.monotonic();responses=[];completed={}
        cached_stages=copy.deepcopy((resume or {}).get('completed',{}));unaccounted=set()
        def invoke(payload,stats,samples):
            nonlocal raw,key
            key=digest({'payload':payload,'video_hash':video_hash,'model_revision':model_revision,
                        'contract_hash':contract_hash})
            stats['request_key']=key;details['request_key']=key
            began=time.monotonic()
            try:
                cached=cached_stages.get(stats['stage'])
                if cached is not None:
                    if cached['request_key']!=key:raise ValueError('Queued request differs from completed semantic stage')
                    stats.update(copy.deepcopy(cached['stats']),reused=True,usage_recovered=stats['stage'] in unaccounted)
                    raw=cached['response'];request_id=stats.get('request_id')
                else:
                    details['inference_calls']+=1
                    raw,request_id,attempts=self.post(self.url+'/responses',payload,stats)
                    stats['transport_attempts']=attempts
                responses.append({'stage':stats['stage'],'response':raw,'reused':stats.get('reused',False)})
                stats['usage']=raw.get('usage')
                stats.update(response_id=raw.get('id'),response_model=raw.get('model'),
                             response_reasoning=raw.get('reasoning'),request_id=request_id)
                content=response_text(raw)
                expected=payload['text']['format']['schema']['properties']['checks']['items']['properties']['check_id']['enum']
                checks=validate_response(content,samples,expected,video.duration_s,
                                         allow_refinement=stats['stage']=='initial',milestone_ids=milestone_ids)
                records=validate_initial_evidence(json.loads(content)['checks'],video.duration_s,float(video.times[-1]),
                                                   allow_refinement=stats['stage']=='initial')
                windows=validate_windows(content,task.numeric_windows,float(video.times[-1]))
                stats.update(checks={k:vars(c).copy() for k,c in checks.items()},observations=records,
                             measurement_windows=copy.deepcopy(windows),usage=raw.get('usage'))
                for rule in checklist:
                    if rule.check_id not in checks:continue
                    c=checks[rule.check_id]
                    if rule.window_s and c.verdict=='pass' and (video.times[0]>rule.window_s[0] or video.duration_s<rule.window_s[1]-1e-8):
                        incomplete = dict(c.completed_steps)
                        incomplete.pop(rubric[rule.check_id]['steps'][-1]['id'], None)
                        checks[rule.check_id]=Check(rule.check_id,'fail',evidence=c.evidence,
                            reason='Explicit scoring window is not fully observed',completed_steps=incomplete)
                        records[rule.check_id].update(verdict='fail',refine_range_s=None)
                completed[stats['stage']]={'request_key':key,'response':raw,'stats':stats}
                return checks,records,windows
            finally:
                if not stats.get('reused'):stats['elapsed_s']=time.monotonic()-began
                if checkpoint_path is not None and stats['stage'] in completed:
                    write_json(checkpoint_path,{'completed':completed})
        try:
            if checkpoint_path is not None and checkpoint_path.exists():
                saved=json.loads(checkpoint_path.read_text())['completed']
                unaccounted=set(saved)-set(cached_stages)
                cached_stages.update(saved)
            frame_ids=sample_video(video)
            # Reject impossible clips before allocating an encoded payload.
            image_count=len(frame_ids)+int(initial is not None)
            visual=image_count*SETTINGS['vlm_estimated_tokens_per_image']
            if (visual+SETTINGS['vlm_max_tokens']+SETTINGS['vlm_context_reserve']>SETTINGS['vlm_context_tokens']
                or image_count>SETTINGS['vlm_max_images']):
                raise ValueError('Whole video exceeds estimated visual budget; no truncation permitted')
            frames,inputs=video_images(video,frame_ids);details.update(inputs)
            prompt=task.prompt+'\nCore capabilities (judge all using the whole video):\n'+json.dumps([
                {'check_id':r.check_id,'question':r.question,'scope':r.scope,'window_s':r.window_s,
                 'sequence':rubric[r.check_id]['sequence'],
                 'steps':[{k:step[k] for k in ('id','criterion')} for step in rubric[r.check_id]['steps']]}
                for r in checklist],ensure_ascii=False)
            prompt+='\nnumeric_scoring_scope (accuracy scored only by the program, not semantic pass/fail):\n'+json.dumps(task.numeric_scoring_scope,ensure_ascii=False)
            prompt+=f'\nVideo duration is {video.duration_s:.9f} seconds. The following chronological images cover the complete video at 8 fps, including both endpoints. Each label gives the original video PTS in seconds and frame ID. Cite seconds, not frame IDs, in evidence_s.'
            if task.numeric_windows:
                phase_requests={key:{k:v for k,v in spec.items() if k!='prerequisite_paths'}
                                for key,spec in task.numeric_windows.items()}
                prompt+='\nmeasurement_windows (use observed phases only; last original frame PTS '+str(float(video.times[-1]))+' s):\n'+json.dumps(phase_requests,ensure_ascii=False)
            content=[{'type':'input_text','text':prompt}]
            if initial is not None:content += [{'type':'input_text','text':'Initial identity reference only:'},
                                               {'type':'input_image','image_url':image_url(initial),'detail':SETTINGS['vlm_image_detail']}]
            content.extend(frames)
            payload={'model':self.model,'instructions':SYSTEM,'input':[{'role':'user','content':content}],
                     'reasoning':{'effort':SETTINGS['vlm_reasoning_effort']},'max_output_tokens':SETTINGS['vlm_max_tokens'],
                     'text':{'format':checklist_format(float(video.times[-1]),ids,task.numeric_windows,
                                                       milestone_ids=milestone_ids)},
                     'store':False,'stream':SETTINGS['vlm_stream'],'truncation':'disabled',
                     'include':['reasoning.encrypted_content']}
            first={'stage':'initial'};details['passes'].append(first)
            self.preflight(payload,first);details.update({k:v for k,v in first.items() if k!='stage'})
            checks,records,windows=invoke(payload,first,inputs['samples'])
            requests={k:r['refine_range_s'] for k,r in records.items() if r['refine_range_s'] is not None}
            details['refinement_requests']=requests
            if requests:
                refinement={'stage':'refinement'};details['passes'].append(refinement)
                payload,frames=self.prepare_refinement(payload,raw,video,requests,task.numeric_windows,refinement,
                                                       milestone_ids=milestone_ids)
                samples={s['frame_id']:s for s in inputs['samples']}
                samples.update({s['frame_id']:s for s in frames})
                updated,updated_records,windows=invoke(payload,refinement,[samples[i] for i in sorted(samples)])
                checks.update(updated);records.update(updated_records)
            validate_final_checks(checks)
            details.update(measurement_windows=windows,final_observations=records,
                           final_checks={k:vars(c).copy() for k,c in checks.items()})
        except (httpx.HTTPError,ValueError,KeyError,TypeError,IndexError,AttributeError) as exc:
            error=f'{type(exc).__name__}: {str(exc)[:500]}'
            details['retryable']=retryable_request_error(exc)
            if details['retryable']:details['retry_checkpoint']={'completed':copy.deepcopy(completed)}
            checks={r.check_id:Check(r.check_id,reason='Semantic evaluator input, request, or response validation failed',error=error) for r in checklist}
            details['measurement_windows']={}
            details['final_checks']={k:vars(c).copy() for k,c in checks.items()}
            if details['passes']:details['passes'][-1]['error']=error
        usages=[p['usage'] for p in details['passes'] if isinstance(p.get('usage'),dict)]
        details['usage']=total_usage(usages)
        details['request_usage']=total_usage([p['usage'] for p in details['passes']
                                              if (not p.get('reused') or p.get('usage_recovered')) and isinstance(p.get('usage'),dict)])
        details['transport_attempts']=sum(p.get('transport_attempts',0) for p in details['passes'] if not p.get('reused'))
        details['elapsed_s']=time.monotonic()-started
        details['error']=error
        if self.log is not None:
            self.log.parent.mkdir(parents=True,exist_ok=True)
            with self.log_lock,self.log.open('a') as handle:
                generation={k:payload[k] for k in ('model','max_output_tokens','reasoning','store','stream','truncation') if payload and k in payload}
                handle.write(json.dumps({'request_key':key,'generation':generation,'input':details,'response':raw,
                                         'responses':responses,'error':error},ensure_ascii=False)+'\n')
        return checks,details

    def close(self):self.client.close()
