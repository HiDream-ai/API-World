"""PTS-aware measurements. Missing observations never become ideal trajectories."""
from __future__ import annotations
import math
import cv2
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import least_squares
from .core import C, Check, Event, Measurement, Metric
from .specs import SETTINGS
from .vision import scene_calibration,to_world,object_calibration,calibration_validity


class Unobservable(ValueError): pass


def value_score(name,value,definition,evidence=(),reason=''):
    a=np.asarray(value,float).reshape(-1)
    if not len(a) or not np.isfinite(a).all():raise Unobservable('Quantity unavailable')
    lo,hi=float(a.min()),float(a.max());target=definition.get('target',0.);tau=definition.get('tau',1.)
    if definition.get('mode')=='identity':bounds=[max(0,min(100,lo)),max(0,min(100,hi))]
    else:
        if definition.get('late'):elo=max(0,lo-target);ehi=max(0,hi-target)
        else:elo=0 if lo<=target<=hi else min(abs(lo-target),abs(hi-target));ehi=max(abs(lo-target),abs(hi-target))
        bounds=[C(ehi,tau),C(elo,tau)]
    if not reason:
        reason='Observed '+definition.get('measure',name)+' from original video evidence'
        if hi-lo>1e-10:reason+=f'; observed value range [{lo:.8g}, {hi:.8g}] scored using the midpoint of the possible scores'
    return Metric(name,float(lo) if lo==hi else [lo,hi],definition.get('unit',''),sum(bounds)/2,
                  'measured',reason,[int(i) for i in evidence if i is not None])


def observed_intervals(t,valid,start,end,excluded=None):
    """Use adjacent measurable original frames inside the requested phase."""
    t=np.asarray(t,float);valid=np.asarray(valid,bool)&(t>=start)&(t<=end)
    if end<=start:raise Unobservable('Empty observed time window')
    adjacent=valid[:-1]&valid[1:]
    if excluded is not None:adjacent&=~np.asarray(excluded,bool)
    ii=np.flatnonzero(adjacent);weights=t[ii+1]-t[ii]
    included=[]
    for i in ii:
        left,right=float(t[i]),float(t[i+1])
        if included and abs(included[-1][1]-left)<1e-9:included[-1][1]=right
        else:included.append([left,right])
    omitted=[];cursor=float(start)
    for left,right in included:
        if left>cursor+1e-9:omitted.append([cursor,left])
        cursor=right
    if cursor<end-1e-9:omitted.append([cursor,float(end)])
    covered=float(weights.sum())
    return ii,weights,{'coverage_s':covered,'window_s':[float(start),float(end)],
        'coverage_fraction':min(1.,covered/(end-start)),'observed_intervals_s':included,
        'excluded_intervals_s':omitted,'excluded_duration_s':max(0.,end-start-covered),
        'sampling_policy':'measurable_intervals_only'}


def pts_curve(name,t,values,start,end,target,tau,valid=None,excluded=None):
    """PTS-weighted score over measurable intervals; omit unsupported time."""
    values=np.asarray(values,float)
    ok=np.isfinite(values) if valid is None else np.asarray(valid)&np.isfinite(values)
    ii,weights,coverage=observed_intervals(t,ok,start,end,excluded)
    reason=f'Adjacent original-frame PTS integral over measurable intervals; effective coverage {coverage["coverage_s"]:.6g}/{end-start:.6g} s'
    if not len(ii):return Metric(name,coverage,reason=reason+'; no adjacent measurable samples')
    scores=np.maximum(0,100*(1-np.abs(values-target)/tau))
    score=float(np.average((scores[ii]+scores[ii+1])/2,weights=weights))
    coverage['observed_mean']=float(np.average((values[ii]+values[ii+1])/2,weights=weights))
    if coverage['excluded_intervals_s']:reason+='; unsupported intervals excluded from score denominator'
    return Metric(name,coverage,'',score,'measured',reason,
        sorted(set(ii.tolist()+(ii+1).tolist())))


def model_sample_weights(t,valid,start,end):
    ii,durations,_=observed_intervals(t,valid,start,end)
    weights=np.zeros(len(t))
    np.add.at(weights,ii,durations/2);np.add.at(weights,ii+1,durations/2)
    ids=np.flatnonzero(weights>0)
    if len(ids)<SETTINGS['minimum_fit_samples'] or np.ptp(t[ids])<.1-1e-9:
        raise Unobservable('Insufficient measured duration for a whole-stage model')
    return ids,weights


def pendulum_model(t,theta,ids,weights,factor):
    """Fit only initial angle/velocity to all observations; gravity stays fixed."""
    times=t[ids];observed=theta[ids];root_weights=np.sqrt(weights[ids]/weights[ids].sum())
    def equation(_,s):
        stiffness=-factor*np.cos(s[0])
        return [s[1],-factor*np.sin(s[0]),s[3],stiffness*s[2],s[5],stiffness*s[4]]
    cached_parameters=None;cached_solution=None
    def integrate(parameters):
        nonlocal cached_parameters,cached_solution
        if cached_parameters is None or not np.array_equal(parameters,cached_parameters):
            solution=solve_ivp(equation,[times[0],times[-1]],[*parameters,1.,0.,0.,1.],
                               t_eval=times,rtol=1e-8,atol=1e-9)
            if not solution.success or solution.y.shape[1]!=len(ids):
                raise Unobservable('Pendulum model integration failed')
            cached_parameters=np.array(parameters);cached_solution=solution.y
        return cached_solution
    def residual(parameters):return (integrate(parameters)[0]-observed)*root_weights
    def jacobian(parameters):return integrate(parameters)[[2,4]].T*root_weights[:,None]
    # These only initialize optimization. Every solution is fitted and checked
    # against the complete observed stage, never just the seed segment.
    first=ids[:min(8,len(ids))]
    contiguous=np.flatnonzero(np.diff(first)>1)
    if len(contiguous):first=first[:contiguous[0]+1]
    velocity=float(np.polyfit(t[first]-t[first[0]],theta[first],1)[0]) if len(first)>1 else 0.
    limit=4*np.sqrt(factor);initial_angle=float(np.clip(observed[0],-np.pi+1e-6,np.pi-1e-6))
    seeds=[(initial_angle,float(np.clip(v,-limit+.001,limit-.001))) for v in (velocity,0.,-1.,1.)]
    results=[]
    for seed in dict.fromkeys(seeds):
        fit=least_squares(residual,seed,jac=jacobian,bounds=([-np.pi,-limit],[np.pi,limit]),
                          max_nfev=SETTINGS['pendulum_fit_max_nfev'],ftol=1e-8,xtol=1e-8,gtol=1e-8)
        if fit.success and np.isfinite(fit.cost):results.append(fit)
    if not results:raise Unobservable('Whole-stage pendulum state fit did not converge')
    best=min(results,key=lambda result:result.cost);expected=np.full(len(t),np.nan)
    expected[ids]=integrate(best.x)[0]
    return expected,{'model':'theta_second_derivative = -prescribed_factor * sin(theta)',
        'model_reference_time_s':float(times[0]),'model_initial_angle_rad':float(best.x[0]),
        'model_initial_angular_velocity_rad_s':float(best.x[1]),'prescribed_pendulum_factor_s2':float(factor),
        'model_fit_frames':ids.tolist(),'model_fit_interval_s':[float(times[0]),float(times[-1])],
        'model_fit_policy':'one_pts_weighted_model_all_measurable_intervals_fixed_pendulum_dynamics',
        'model_fit_weighted_rms_rad':float(np.sqrt(2*best.cost)),'model_fit_nfev':best.nfev}


def sampled_value_score(name,t,values,start,end,definition,aggregation='mean'):
    values=np.asarray(values,float)
    ii,weights,coverage=observed_intervals(t,np.isfinite(values),start,end)
    if not len(ii):raise Unobservable('No adjacent measurable samples; zero observed coverage')
    ids=sorted(set(ii.tolist()+(ii+1).tolist()))
    value=float(np.max(values[ids])) if aggregation=='max' else float(np.average((values[ii]+values[ii+1])/2,weights=weights))
    metric=value_score(name,value,definition,ids,'Observed '+aggregation+' over measurable intervals; unsupported intervals excluded')
    metric.window=coverage
    return metric


def local_fit(t,p,window=.4,degree=2,boundaries=(),boundary_sides=None):
    t=np.asarray(t);p=np.asarray(p,float);out=np.full((len(t),degree+1,p.shape[1]),np.nan)
    good=np.isfinite(p).all(axis=1);cuts=sorted(set(boundaries));boundary_sides=boundary_sides or {}
    for i,ti in enumerate(t):
        if not good[i]:continue
        before=max((b for b in cuts if b<ti-1e-9),default=-np.inf)
        after=min((b for b in cuts if b>ti+1e-9),default=np.inf)
        equal=next((b for b in cuts if abs(b-ti)<=1e-9),None)
        domains=[(before,after)] if equal is None else [(ti,after),(before,ti)]
        if equal in boundary_sides:domains=[(before,ti)] if boundary_sides[equal]=='left' else [(ti,after)]
        candidates=[]
        for lower,upper in domains:
            lo=hi=i
            # Shift a full local window toward the observed side at an edge.
            # Never cross an event cut, a missing frame, or the window budget.
            while True:
                left=lo>0 and good[lo-1] and t[lo-1]>=lower-1e-9 and t[hi]-t[lo-1]<=window+1e-9
                right=hi+1<len(t) and good[hi+1] and t[hi+1]<=upper+1e-9 and t[hi+1]-t[lo]<=window+1e-9
                if not left and not right:break
                if left and (not right or ti-t[lo-1]<t[hi+1]-ti):lo-=1
                else:hi+=1
            if hi-lo+1>=SETTINGS['minimum_fit_samples'] and t[hi]-t[lo]>=.1-1e-9:candidates.append((lo,hi))
        if not candidates:continue
        lo,hi=max(candidates,key=lambda pair:pair[1]-pair[0])
        x=t[lo:hi+1]-ti
        if np.ptp(x)<.1:continue
        coeff=np.polynomial.polynomial.polyfit(x,p[lo:hi+1],degree)
        for j in range(degree+1):out[i,j]=coeff[j]*math.factorial(j)
    return out


def bracket_event(name,t,index,reason='',status='measured'):
    if index is None:return Event(name,reason=reason)
    i=int(index);lo=max(0,i-1)
    return Event(name,float(t[i]),i,status,reason,[float(t[lo]),float(t[i])])


def refine_motion_boundary(event,t,positions,noise_floor):
    """Profile a local state change; report original-frame bounds, not subframe time."""
    t=np.asarray(t,float);p=np.asarray(positions,float)
    lower,upper=event.bracket_s
    ids=np.flatnonzero((t>=lower-.3)&(t<=upper+.3))
    if len(ids)<9 or not np.isfinite(p[ids]).all():
        event.reason='Motion boundary retains its observed range: insufficient continuous positions'
        return event
    x=t[ids];y=p[ids];candidates=[]
    reference=y[x<=lower] if event.name!='stop' else y[x>=upper]
    if event.name=='brake' and len(reference)>=4:
        before=x[x<=lower];reference=reference-np.polynomial.polynomial.polyval(before,np.polynomial.polynomial.polyfit(before,reference,2)).T
    observed_noise=float(np.max(1.4826*np.median(abs(reference-np.median(reference,axis=0)),axis=0))) if len(reference) else 0.
    if observed_noise<1e-9*max(1.,float(np.max(abs(y)))):observed_noise=0.
    noise=max(noise_floor,observed_noise)
    if event.name=='start' and len(reference):
        # Quantized centers can repeat in most stationary frames, making MAD
        # zero despite real jitter. A bounded RMS retains that jitter without
        # letting one tracking outlier inflate the acceptance threshold.
        deviations=reference-np.median(reference,axis=0)
        rms=float(np.max(np.sqrt(np.mean(np.clip(deviations,-3*noise,3*noise)**2,axis=0))))
        observed_noise=max(observed_noise,rms)
        noise=max(noise_floor,observed_noise)
    # Both endpoints and midpoints are fitted; the reported interval is always
    # rounded outward to actual PTS. No target time or target trajectory is used.
    grid=np.sort(np.r_[x,(x[:-1]+x[1:])/2])
    for boundary in grid[(grid>=lower)&(grid<=upper)]:
        if min(np.sum(x<=boundary),np.sum(x>=boundary))<4:continue
        dt=x-boundary
        for power in ((1,2) if event.name=='brake' else (2,)):
            if event.name=='brake':design=np.column_stack((np.ones(len(x)),dt,dt**2,np.maximum(dt,0)**power))
            else:
                motion=np.maximum(dt,0) if event.name=='start' else np.minimum(dt,0)
                design=np.column_stack((np.ones(len(x)),motion,motion**2))
            coefficient=np.linalg.lstsq(design,y,rcond=None)[0];residual=y-design@coefficient
            direction=y[-1]-y[0];length=np.linalg.norm(direction)
            if event.name!='brake' and length and coefficient[1]@direction/length<-noise/max(np.ptp(x),1e-8):continue
            candidates.append((float(np.sum(residual**2)),float(boundary),residual))
    if not candidates:
        event.reason='Motion boundary retains its observed range: no visible states on both sides'
        return event
    best=min(candidates,key=lambda row:row[0])
    step=float(np.median(np.diff(x)))
    if best[1]<=lower+step/2 or best[1]>=upper-step/2:
        event.reason='Motion boundary retains its observed range: best local fit reaches the search boundary'
        return event
    # If a local stationary/moving model does not describe the observed path,
    # retain the coarse bracket instead of claiming a precise transition.
    fit_rms=float(np.sqrt(best[0]/len(x)));fit_limit=4*noise
    detail=f'; position noise sigma={noise:.6g}, fit RMS={fit_rms:.6g}, allowed RMS={fit_limit:.6g}' if event.name=='start' else ''
    if fit_rms>fit_limit:
        event.reason='Motion boundary retains its observed range: local trajectory is not a resolved state change'+detail
        return event
    plausible=[boundary for error,boundary,_ in candidates if error<=best[0]+9*noise**2+1e-12]
    speed=np.linalg.norm(y[-1]-y[0])/np.ptp(x)
    margin=2*observed_noise/speed if speed>1e-12 else upper-lower
    left=max(0,int(np.searchsorted(t,max(lower,min(plausible)-margin),side='right'))-1)
    right=min(len(t)-1,int(np.searchsorted(t,min(upper,max(plausible)+margin),side='right')))
    if t[right]-t[left]<upper-lower-1e-9:
        event.bracket_s=[float(t[left]),float(t[right])]
        event.frame_id=right;event.time_s=float(t[right])
        event.reason='Original-frame state-change bounds from observed local position fits; noise retained'+detail
    else:event.reason='Motion boundary retains its observed range: multiple frame boundaries fit the observed noise'+detail
    return event


def motion_events(t,p,width,px=None):
    """Local displacement state machine with unknown intervals kept explicit."""
    good=np.isfinite(p).all(1);states=np.full(len(t),-2,int);threshold=max(width*.025,1e-4)
    fit=local_fit(t,p,.25,1)
    for i in range(len(t)):
        if np.isfinite(fit[i,1]).all():
            moving=np.linalg.norm(fit[i,1])>threshold
            if px is not None:
                local=np.asarray(px)[abs(t-t[i])<=.125]
                local=local[np.isfinite(local).all(1)]
                # Segmentation boundary jitter must not create a departure event.
                # This is a pixel observation threshold, never a target-velocity fit.
                moving=bool(moving and len(local)>=2 and np.linalg.norm(np.ptp(local,axis=0))>SETTINGS['motion_noise_px'])
            states[i]=int(moving)
    moving=np.flatnonzero(states==1)
    if not len(moving):return {},states,fit
    observed=p if px is None else np.asarray(px,float)
    visible=np.flatnonzero(np.isfinite(observed).all(1))
    if len(visible)>=5 and np.all(np.diff(visible[:5])==1):
        baseline=np.median(observed[visible[:5]],axis=0)
        jitter=float(np.max(1.4826*np.median(abs(observed[visible[:5]]-baseline),axis=0)))
        noise=SETTINGS['motion_noise_px'] if px is not None else max(width*.01,1e-6)
        departed=np.linalg.norm(observed-baseline,axis=1)>max(noise,4*jitter)
        confirmed=[]
        for index in np.flatnonzero(departed):
            end=int(np.searchsorted(t,t[index]+SETTINGS['motion_confirm_s']))
            if end<len(t) and departed[index:end+1].all():confirmed.append(index);break
        if confirmed:
            states[(t<t[confirmed[0]]-.25)&(states==1)]=0
            moving=np.flatnonzero(states==1)
        elif np.linalg.norm(np.ptp(observed[visible],axis=0))<=max(2*noise,8*jitter):
            states[states==1]=0
            return {},states,fit
    if not len(moving):return {},states,fit
    first=int(moving[0]);last=int(moving[-1]);events={'start':bracket_event('start',t,first)}
    # The local fit spans multiple frames; retain the corresponding event bracket.
    events['start'].bracket_s=[float(max(t[0],t[first]-.125)),float(t[first]+.125)]
    if last<len(t)-3 and np.any(states[last+1:]==0):
        events['stop']=bracket_event('stop',t,last+1);events['stop'].bracket_s=[float(max(t[0],t[last]-.125)),float(min(t[-1],t[last+1]+.125))]
    speeds=np.linalg.norm(fit[:,1],axis=1)
    for i in range(first+5,last):
        prior=speeds[(t>=t[i]-.5)&(t<=t[i]-.15)]
        future=speeds[(t>=t[i]+.1)&(t<=t[i]+.35)]
        if len(prior)<5 or len(future)<5 or not np.isfinite(prior).all() or not np.isfinite(future).all():continue
        baseline=float(np.median(prior))
        # Pixel quantisation can make a constant-speed plateau have a spurious
        # global peak. Require a persistent drop from a locally stable baseline.
        if baseline>threshold*3 and np.std(prior)<baseline*.15 and np.quantile(future,.8)<baseline*.8:
            events['brake']=bracket_event('brake',t,i)
            events['brake'].bracket_s=[float(max(t[0],t[i]-.15)),float(min(t[-1],t[i]+.35))]
            break
    noise_floor=max(width*.001,1e-6) if px is None else .05
    for event in events.values():
        # A half-pixel center quantization step has sigma step/sqrt(12).
        floor=SETTINGS['motion_start_position_step_px']/math.sqrt(12) if px is not None and event.name=='start' else noise_floor
        coarse=Event(**vars(event))
        refine_motion_boundary(event,t,observed,floor)
        # When braking visibly precedes rest, fit that first transition without
        # the later stationary phase. Abrupt stops have overlapping brackets
        # and must retain observations on both sides of their single change.
        if event.name=='brake' and 'stop' in events and event.bracket_s[1]<events['stop'].bracket_s[0]-1e-9:
            end=int(np.searchsorted(t,events['stop'].bracket_s[0],side='right'))
            refine_motion_boundary(coarse,t[:end],observed[:end],floor)
            event.__dict__.update(vars(coarse))
    return events,states,fit


class Measurements:
    def __init__(self,video,task,tracks,annotation,events=None,checks=None,windows=None):
        self.video=video;self.task=task;self.tracks=tracks;self.t=video.times;self.ann=annotation or {}
        self.m=Measurement(task.episode_id);self.m.checks=dict(checks or {})
        self.windows=dict(windows or {})
        self.m.diagnostics['measurement_windows']=self.windows
        self.m.calibration=scene_calibration(video,self.ann) if tracks else {'status':'not_applicable'}
        self.world={k:to_world(np.array(v['pixel'],float),self.calibration(k)) for k,v in tracks.items()}
        for k in self.world:
            cal=self.calibration(k)
            if ['x','y'][self.axis(k)] not in cal.get('axes',['x','y']):self.world[k][:]=np.nan
            if cal.get('view')!='frontoparallel' and not self.ann.get('objects',{}).get(k,{}).get('coplanar',False) and cal.get('view')!='axis_only':self.world[k][:]=np.nan
        failures=calibration_validity(video,tracks,self.ann)
        self.m.diagnostics['calibration_invalidations']=failures
        for obj,row in failures.items():self.world[obj][row['from_frame']:]=np.nan
        self.pixel={k:np.array(v['pixel'],float) for k,v in tracks.items()};self.motion={}
        # Only temporal objectives require program event localization.
        needs_events=task.family.startswith('TC') and any(
            d['measure'] in {'event','delay','duration','round_trips','legs_progress','extra_still'}
            or d.get('window',{}).get('kind') in {'relative','after_completion'} for d in task.metrics.values())
        if needs_events:
            for obj in self.world:
                signal=self.pixel[obj].copy()
                if task.family in {'TC01','TC02','TC03','TC05'} or obj=='target':signal[:,1-self.axis(obj)]=0
                ev,states,_=motion_events(self.t,signal,self.object_width(obj),px=signal)
                self.motion[obj]=states
                for key,event in ev.items():event.name=obj+'.'+key;self.m.events[event.name]=event
            self.detect_events()
            if task.family=='TC01':
                from .events import detect_interactions
                self.m.events.update(detect_interactions(video,task,tracks,self.ann))
            self.m.events.update(events or {})
            for event in self.m.events.values():
                if len(event.bracket_s)==2:event.time_s=sum(event.bracket_s)/2
            self.m.diagnostics['event_time_selection']='bracket_midpoint'

    def calibration(self,obj):
        return object_calibration(self.m.calibration,obj)

    def axis(self,obj):
        if self.task.family.startswith('CP') and obj!='control':return 1
        if self.task.family in {'PF02','PF08'}:return 1
        if self.task.family=='PF09' and obj=='ball':return 1
        if self.task.family in {'SU04','SU06','TC06'} and obj in {'target'}:return 1
        return 0

    def boundaries(self,obj):
        if self.task.family.startswith('TC'):
            return [sum(e.bracket_s)/2 for e in self.m.events.values() if e.name.startswith(obj+'.') and len(e.bracket_s)==2]
        boundaries=[]
        for key,spec in self.task.numeric_windows.items():
            row=getattr(self,'windows',{}).get(key,{})
            if spec['object']==obj and row.get('range_s'):boundaries.extend(row['range_s'])
        if self.task.family=='CP03' and self.task.variant==1:boundaries.append(2.)
        return sorted(set(boundaries))

    def object_width(self,obj):
        widths=[b[2]-b[0] for b in self.tracks.get(obj,{}).get('bbox',[])[:6] if b[0] is not None]
        return float(np.median(widths)) if widths else 20.

    def event(self,name):
        e=self.m.events.get(name)
        if e is None or e.status!='measured' or len(e.bracket_s)!=2:raise Unobservable(f'Unconfirmed event {name}')
        e.time_s=sum(e.bracket_s)/2
        return e

    def detect_events(self):
        if self.task.family=='TC03' and 'red' in self.world:
            p=self.world['red'];boundary=self.ann.get('layout',{}).get('cross_red')
            ids=np.flatnonzero(p[:,0]>=boundary[0]) if boundary is not None else []
            if len(ids):self.m.events['red.cross']=bracket_event('red.cross',self.t,ids[0])

    def window(self,obj,window):
        end=float(self.t[-1]);window=window or 'all'
        if isinstance(window,dict):
            kind=window['kind']
            if kind=='absolute':return tuple(map(float,window['range_s']))
            if kind=='semantic':
                row=getattr(self,'windows',{}).get(window['id'],{})
                bounds=row.get('range_s')
                if bounds is None:raise Unobservable('Semantic sampling phase unavailable: '+window['id'])
                if len(bounds)!=2 or not np.isfinite(bounds).all() or not 0<=bounds[0]<bounds[1]<=end+1e-8:raise Unobservable('Invalid semantic sampling phase')
                return tuple(map(float,bounds))
            if kind in {'relative','after_completion'}:
                start=self.event(window['start_event']).time_s if window.get('start_event') else 0.
                finish=float(window['end_s']) if 'end_s' in window else end
                if window.get('end_event'):
                    event=self.m.events.get(window['end_event'])
                    if not window.get('end_optional') or (event is not None and event.status=='measured'):
                        finish=self.event(window['end_event']).time_s
                return start,finish
            if kind=='observed':return self.window(obj,window['selector'])
            raise ValueError('Unknown window kind: '+kind)
        if isinstance(window,list):return float(window[0]),float(window[1])
        if window=='all':return 0.,end
        if window=='terminal':return end,end
        if window=='before_start':return 0.,self.event(obj+'.start').time_s
        if window=='before_contact':return self.event(obj+'.start').time_s,self.event(obj+'.contact').time_s
        if window=='after_contact':return self.event(obj+'.contact').time_s,end
        if window=='after_full':return self.event(obj+'.full').time_s,end
        if window in {'motion','movement'}:
            return self.event(obj+'.start').time_s,self.event(obj+'.stop').time_s
        if window=='unblocked':return self.event(obj+'.start').time_s,self.event(obj+'.stop').time_s
        raise ValueError(f'Unknown window: {window}')

    def points(self,obj):
        if obj not in self.world:raise Unobservable(f'Instance {obj} not tracked')
        p=self.world[obj]
        if not np.isfinite(p).any():
            cal=self.calibration(obj)
            if cal.get('status')!='measured':raise Unobservable(f'{obj}: metric calibration unavailable: '+cal.get('reason','no scale'))
            if ['x','y'][self.axis(obj)] not in cal.get('axes',['x','y']):raise Unobservable(f'{obj}: required measurement axis is not calibrated')
            failure=self.m.diagnostics.get('calibration_invalidations',{}).get(obj)
            if failure:raise Unobservable(f"{obj}: calibration invalid from frame {failure['from_frame']}: {failure['reason']}")
            visible=sum(x[0] is not None for x in self.tracks[obj]['pixel'])
            raise Unobservable(f'{obj}: no complete measurable instance; usable pixel positions {visible}/{len(p)}')
        return p

    def sample_points(self,obj):
        p=self.points(obj).copy()
        status=getattr(self,'tracks',{}).get(obj,{}).get('status')
        if status is not None:p[np.asarray(status)!='observed']=np.nan
        return p

    def sample(self,obj,time,max_gap=.09):
        if time<self.t[0] or time>self.t[-1]:raise Unobservable('Requested boundary lies outside actual video PTS')
        p=self.points(obj);i=int(np.argmin(abs(self.t-time)))
        if abs(self.t[i]-time)>max_gap or not np.isfinite(p[i]).all():raise Unobservable('Boundary state not observed')
        return p[i],i

    def sample_state(self,obj,time,max_gap=.09):
        """Evaluate a chosen time between adjacent observed positions only."""
        p=self.points(obj);exact=np.flatnonzero(abs(self.t-time)<1e-9)
        if len(exact) and np.isfinite(p[exact[0]]).all():return p[exact[0]],exact.tolist()
        right=int(np.searchsorted(self.t,time));left=right-1
        if left<0 or right>=len(self.t) or self.t[right]-self.t[left]>max(max_gap,1.5*float(np.median(np.diff(self.t)))) or not np.isfinite(p[left:right+1]).all():
            raise Unobservable('Selected event midpoint lacks adjacent observed positions')
        fraction=(time-self.t[left])/(self.t[right]-self.t[left])
        return p[left]+fraction*(p[right]-p[left]),[left,right]

    def sample_axis_state(self,obj,time,axis):
        """Bound a partial contour on one calibrated axis without inventing a centre."""
        try:
            point,ids=self.sample_state(obj,time)
            return [float(point[axis])]*2,ids,False
        except Unobservable:pass
        exact=np.flatnonzero(abs(self.t-time)<1e-9)
        right=int(np.searchsorted(self.t,time));indices=exact.tolist() if len(exact) else [right-1,right]
        if min(indices)<0 or max(indices)>=len(self.t):raise Unobservable('Selected midpoint lies outside observed PTS')
        if len(indices)==2 and self.t[right]-self.t[right-1]>max(.09,1.5*float(np.median(np.diff(self.t)))):raise Unobservable('No adjacent boundary observations')
        cal=self.calibration(obj);matrix=np.asarray(cal.get('matrix',[]),float)
        if cal.get('status')!='measured' or matrix.shape!=(3,3) or ['x','y'][axis] not in cal.get('axes',[]):raise Unobservable('Partial contour axis is not calibrated')
        if cal.get('view') not in {'frontoparallel','axis_only'} or abs(matrix[axis,1-axis])>1e-9 or np.max(abs(matrix[2,:2]))>1e-9:raise Unobservable('Partial contour axis requires a decoupled affine calibration')
        track=self.tracks[obj];initial=[box[axis+2]-box[axis] for box in track['bbox'][:6] if box[0] is not None]
        if not initial:raise Unobservable('Partial contour has no observed initial extent')
        width=float(np.median(initial))+2*self.video.original_size[0]/832
        invalid=self.m.diagnostics.get('calibration_invalidations',{}).get(obj,{}).get('from_frame',len(self.t))
        bounds=[];p=self.points(obj)
        for i in indices:
            if i>=invalid:raise Unobservable('Boundary scale was invalidated')
            if np.isfinite(p[i,axis]):bounds.append([float(p[i,axis])]*2);continue
            box=np.asarray(track['bbox'][i],float)
            if not np.isfinite(box).all() or box[axis+2]-box[axis]>width:raise Unobservable('Partial boundary contour does not constrain the object extent')
            pixels=np.zeros((2,2));pixels[:,axis]=[box[axis+2]-width/2,box[axis]+width/2]
            values=to_world(pixels,cal)[:,axis];bounds.append([float(values.min()),float(values.max())])
        if len(bounds)==1:return bounds[0],indices,True
        fraction=(time-self.t[indices[0]])/(self.t[indices[1]]-self.t[indices[0]])
        return ((1-fraction)*np.asarray(bounds[0])+fraction*np.asarray(bounds[1])).tolist(),indices,True

    def boundary_fit(self,obj,time,side,axis=1,absolute=False,window=None):
        p=self.sample_points(obj);ids=np.flatnonzero((self.t>=time-.4)&(self.t<=time+.4)&((self.t<time) if side=='left' else (self.t>time)))
        if window is not None:
            a,b=self.window(obj,window)
            ids=ids[(self.t[ids]>=a)&(self.t[ids]<=b)]
        cuts=[] if window is not None else self.boundaries(obj)
        if absolute:
            # An explicit task-time boundary is already one-sided. An imprecise
            # motion detector bracket around that same boundary must not reduce
            # the actual visible samples to an arbitrary one or two frames.
            spanning=[e.bracket_s for e in self.m.events.values() if e.name.startswith(obj+'.')
                      and len(e.bracket_s)==2 and e.bracket_s[0]<=time<=e.bracket_s[1]]
            cuts=[cut for cut in cuts if not any(a<=cut<=b for a,b in spanning)]
        if side=='right':
            ahead=[x for x in cuts if x>time+1e-7]
            if ahead:ids=ids[self.t[ids]<=min(ahead)]
        else:
            behind=[x for x in cuts if x<time-1e-7]
            if behind:ids=ids[self.t[ids]>=max(behind)]
        contact=self.m.events.get(obj+'.contact')
        if contact and len(contact.bracket_s)==2:
            lower,upper=contact.bracket_s
            if time<lower:ids=ids[self.t[ids]<=lower]
            elif time>upper:ids=ids[self.t[ids]>=upper]
        ids=ids[np.isfinite(p[ids]).all(1)]
        segments=[part for part in np.split(ids,np.flatnonzero(np.diff(ids)>1)+1) if len(part)>=5]
        if not segments:raise Unobservable('Insufficient continuous one-sided samples')
        ids=min(segments,key=lambda part:float(np.min(abs(self.t[part]-time))))
        if side=='left':ids=ids[-10:]
        else:ids=ids[:10]
        if min(abs(self.t[ids]-time))>SETTINGS['boundary_fit_max_distance_s']:raise Unobservable('No continuous fit segment near selected event boundary')
        # Fit does not impose velocity zero or continuity.
        c=np.polynomial.polynomial.polyfit(self.t[ids]-time,p[ids,axis],2)
        return c,ids

    def phase_velocity(self,obj,window,axis):
        a,b=self.window(obj,window);p=self.sample_points(obj).copy()
        p[(self.t<a)|(self.t>b)]=np.nan
        fit=local_fit(self.t,p,boundaries=[a,b],boundary_sides={a:'right',b:'left'})
        values=fit[:,1,axis]
        ii,weights,_=observed_intervals(self.t,np.isfinite(values),a,b)
        if not len(ii):raise Unobservable('No continuous velocity samples in semantic phase')
        return float(np.average((values[ii]+values[ii+1])/2,weights=weights)),sorted(set(ii.tolist()+(ii+1).tolist()))

    def target_position(self,obj,target):
        if isinstance(target,(list,tuple)):return np.array(target,float)
        layout=self.ann.get('layout',{});f=self.task.family
        if isinstance(target,str) and len(target)==2 and target[0] in 'ABC' and target[1] in '123':
            canonical=np.array([-.3+.3*'ABC'.index(target[0]),.3-.3*(int(target[1])-1)])
            calibration=self.calibration(obj)
            if calibration.get('anchor',{}).get('id')=='grid':return canonical
            grid=next((a for a in self.ann.get('observation',{}).get('anchors',[])
                       if a['id']=='grid' and a.get('visible') and a.get('coplanar')),None)
            if grid is None:raise Unobservable('Visible grid corners unavailable in the selected coordinate system')
            corners=np.asarray(grid['points_px'],np.float32)
            if corners.shape!=(4,2) or not cv2.isContourConvex(corners):raise Unobservable('Invalid visible grid corners')
            transform=cv2.getPerspectiveTransform(np.array([[-.45,.45],[.45,.45],[.45,-.45],[-.45,-.45]],np.float32),corners)
            pixel=cv2.perspectiveTransform(canonical.reshape(1,1,2),transform)[0]
            return to_world(pixel,calibration)[0]
        if target=='initial':return self.sample(obj,0)[0]
        if target=='endpoint':
            point=layout.get('endpoints',{}).get(obj)
            if point is not None:return np.asarray(point,float)
        if target in {'goal','wait'}:
            point=layout.get('points',{}).get(target)
            if point is not None:return np.asarray(point,float)
        raise Unobservable(f'Visible target {target} was not localized in frame zero')

    @staticmethod
    def node_position(layout,node):
        point=layout.get('nodes',{}).get(node)
        if point is None:raise Unobservable('Visible graph node unavailable')
        return np.asarray(point,float)

    def angle(self,obj,rotation=False):
        f=self.task.family
        if self.calibration(obj).get('status')!='measured' or len(self.calibration(obj).get('axes',['x','y']))<2:
            raise Unobservable('Angle requires a calibrated two-dimensional measurement plane')
        if f=='PF08':
            p=self.sample_points(obj);pivot=self.sample_points('pivot');d=p-pivot
            return np.degrees(np.arctan2(d[:,0],d[:,1]))
        key='rotation_deg' if rotation else 'angle_deg'
        values=np.array(self.tracks.get(obj,{}).get(key,[None]*len(self.t)),float)
        if not np.isfinite(values).any():raise Unobservable('Independent visible orientation not measurable')
        if rotation:
            return values
        if self.calibration(obj).get('plane')=='XY':
            # Contour orientation must be transformed in the measurement plane.
            matrix=np.asarray(self.calibration(obj)['matrix']);a=np.array(self.tracks[obj]['pixel'],float)
            b=a+np.column_stack((np.cos(np.radians(values)),np.sin(np.radians(values))))*10
            d=to_world(b,self.calibration(obj))-to_world(a,self.calibration(obj))
            values=np.degrees(np.arctan2(d[:,1],d[:,0]))
        return values

    def measure(self,name,d):
        op=d['measure'];obj=d.get('object','target');axis=d.get('axis');t=self.t
        supported=self.calibration(obj).get('axes',['x','y'])
        geometric={'position','relative_position','local_position','axis_drift','path_optimality','relative_drift'}
        directional={'initial_height','displacement','flight_displacement','boundary_jump','delta_velocity','inherit_velocity','gap','progress','route_error'}
        if op in geometric and self.m.calibration.get('plane')!='X_only' and len(supported)<2:raise Unobservable('This quantity requires two calibrated axes')
        if op in directional:
            needed=axis if axis is not None else (1 if op=='initial_height' else 0 if op in {'gap','inherit_velocity','delta_velocity'} else self.axis(obj))
            if ['x','y'][needed] not in supported:raise Unobservable('Required measurement axis is not calibrated')
        if op=='hold' and not d.get('pixel_width_fraction') and axis is not None and ['x','y'][axis] not in supported:raise Unobservable('Hold axis is not calibrated')
        if op=='hold' and not d.get('pixel_width_fraction') and self.m.calibration.get('plane')!='X_only' and axis is None and len(supported)<2:raise Unobservable('Two-dimensional hold requires two calibrated axes')
        if axis is None:axis=self.axis(obj)
        if op=='event':
            event=self.event(d['event'])
            return value_score(name,event.time_s,d,[event.frame_id],event.name+': selected midpoint of observed event bracket')
        if op in {'delay','duration'}:
            a=self.event(d.get('first',d.get('start')));b=self.event(d.get('second',d.get('end')))
            value=b.time_s-a.time_s
            if d.get('nonnegative') and value<-1e-9:return Metric(name,value,'s',0,'missing_event','Response midpoint precedes its cause midpoint')
            if abs(value)<1e-9:value=0.
            return value_score(name,value,d,[a.frame_id,b.frame_id],'Difference of selected event midpoints: '+a.name+' -> '+b.name)
        if op=='visible_fraction':
            a,b=self.window(obj,d.get('window'));v=np.array([100. if s=='observed' else np.nan for s in self.tracks[obj]['status']]);return pts_curve(name,t,v,a,b,100,100)
        if op=='initial_height':
            p,idx=self.sample(obj,0);ground=self.ann.get('layout',{}).get('ground_y')
            if ground is None:raise Unobservable('Ground plane not annotated')
            return value_score(name,ground-p[1]-self.task.widths_m[obj]/2,d,[idx])
        if op=='boundary_jump':
            lo,hi=self.window(obj,d['boundary_window']) if d.get('boundary_window') else (d['boundary'],d['boundary'])
            origin=(lo+hi)/2
            left,left_ids=self.boundary_fit(obj,lo,'left',axis,absolute=True,window=d.get('before_window'))
            right,right_ids=self.boundary_fit(obj,hi,'right',axis,absolute=True,window=d.get('after_window'))
            # Translate each independent polynomial to one clock, then propagate
            # the coarse transition range through the measured discontinuity.
            left=np.polynomial.Polynomial(left)(np.polynomial.Polynomial([origin-lo,1]))
            right=np.polynomial.Polynomial(right)(np.polynomial.Polynomial([origin-hi,1]))
            difference=right-left
            if d['quantity']=='velocity':difference=difference.deriv()
            candidates=[lo-origin,hi-origin]
            candidates += [float(x.real) for x in difference.deriv().roots() if abs(x.imag)<1e-9 and lo-origin<=x.real<=hi-origin]
            metric=value_score(name,difference(candidates),d,list(left_ids)+list(right_ids),'Independent one-sided fits; coarse transition uncertainty propagated')
            if hi>lo:metric.measurement_notes=['semantic_phase_boundary']
            return metric
        if op=='inherit_velocity':
            ball,ib=self.phase_velocity(obj,d['window'],0)
            car,ic=self.phase_velocity(d['reference'],d['reference_window'],0)
            return value_score(name,ball-car,d,ib+ic,'Measured horizontal velocity in free flight versus adjacent steady carrying phase')
        if op in {'round_trips','legs_progress','extra_still'}:
            legs,extra=self.trips(obj)
            value=legs//2 if op=='round_trips' else min(100,100*legs/d['target']) if op=='legs_progress' else extra
            return value_score(name,value,d)
        if op in {'rotation','rotation_progress'}:
            angles=self.angle(obj,True)
            if not np.isfinite(angles).all():raise Unobservable('Rotation count ambiguous across missing evidence')
            total=angles[-1]-angles[0]
            value=min(100,max(0,100*total/d['target'])) if op=='rotation_progress' else total
            return value_score(name,value,d,[0,len(t)-1])
        if op=='path_optimality':return self.path_score(name,d)
        if op=='curve':return self.curve(name,d)
        if op=='hold' and d.get('pixel_width_fraction'):
            p=self.pixel.get(obj)
            if p is None:raise Unobservable('Basket image-plane track unavailable')
            a,b=self.window(obj,d.get('window'));ids=np.flatnonzero((t>=a)&(t<=b)&np.isfinite(p).all(1))
            if len(ids)<2:raise Unobservable('At least two reliable basket frames required')
            refobj=self.ann.get('objects',{}).get(obj,{})
            ref=refobj.get('width_px')
            if ref is None:raise Unobservable('Basket width unavailable in the actual first frame')
            values=np.linalg.norm(p-p[ids[0]],axis=1)
            return sampled_value_score(name,t,values,a,b,{**d,'tau':.1*ref},'max')
        p=self.points(obj)
        if self.m.calibration.get('plane')=='X_only' and (axis!=0 or op in {'relative_position','local_position','angle','route_error'}):raise Unobservable('One-dimensional scale does not calibrate this measurement plane')
        if op=='bounce_height':
            a,b=self.window(obj,d['window']);ids=np.flatnonzero((t>=a)&(t<=b)&np.isfinite(p).all(1))
            if len(ids)<5:raise Unobservable('First rebound apex not observed')
            if np.any(np.diff(ids)>1):raise Unobservable('Rebound occluded; no apex extrapolation')
            y=p[ids,1];peaks=np.flatnonzero((np.diff(y)[:-1]<0)&(np.diff(y)[1:]>=0))+1
            if not len(peaks):raise Unobservable('First rebound maximum not observed')
            idx=int(ids[peaks[0]]);ground=self.ann.get('layout',{}).get('ground_y')
            if ground is None:raise Unobservable('Ground reference unavailable')
            return value_score(name,ground-p[idx,1]-self.task.parameters.get('radius_m',.1),d,[idx])
        if op in {'progress','route_error'}:return self.passage(name,d,p)
        if op in {'hold','axis_drift','flight_displacement','relative_position','local_position','relative_drift','gap','angle'}:p=self.sample_points(obj)
        a,b=self.window(d.get('window_object',obj),d.get('window'));ids=np.flatnonzero((t>=a)&(t<=b)&np.isfinite(p).all(1))
        if op=='position' and len(ids)==1 and abs(a-b)<1e-8:
            target=self.target_position(obj,d.get('target'));diff=p[ids[0]]-target
            reference=d.get('reference_point','center')
            if reference in {'front','footprint'}:
                length=self.task.widths_m[obj]
                previous=np.flatnonzero(np.isfinite(p).all(1)&(t<b)&(np.linalg.norm(p-p[ids[0]],axis=1)>=length/2))
                if not len(previous):raise Unobservable('Endpoint footprint heading lacks observed approach')
                direction=p[ids[0]]-p[previous[-1]]
                if self.m.calibration.get('plane')=='X_only':direction[1]=0
                direction=direction/np.linalg.norm(direction)
                if reference=='front':diff=diff+direction*length/2
                else:
                    if self.task.family=='PL01':
                        return value_score(name,max(0.,float(np.linalg.norm(diff))-length/2),{**d,'target':0.},ids.tolist(),'Distance from actual terminal circular footprint to visible goal region')
                    along=float(diff@direction);side=diff-direction*along
                    width=length if self.task.family=='PL01' else .04
                    side_error=max(0.,float(np.linalg.norm(side))-width/2)
                    error=math.hypot(max(0.,abs(along)-length/2),side_error)
                    return value_score(name,error,{**d,'target':0.},ids.tolist(),'Distance from actual terminal footprint to visible goal region; complete exit verified separately')
            error=abs(diff[0]) if self.m.calibration.get('plane')=='X_only' else np.linalg.norm(diff)
            return value_score(name,error,{**d,'target':0.},ids.tolist(),'Actual terminal '+reference+' position relative to visible endpoint; no stop or hold is required')
        terminal=op in {'relative_position','local_position'} and len(ids)==1 and abs(a-b)<1e-8
        if len(ids)<2 and not terminal:raise Unobservable('At least two reliable positions required')
        if op=='hold':
            delta=p-p[ids[0]]
            hold_axis=d.get('axis')
            if hold_axis is None and self.m.calibration.get('plane')=='X_only':hold_axis=0
            errors=abs(delta[:,hold_axis]) if hold_axis is not None else np.linalg.norm(delta,axis=1)
            return sampled_value_score(name,t,errors,a,b,d,'max')
        if op=='axis_drift':
            return sampled_value_score(name,t,np.linalg.norm(p-p[ids[0]],axis=1),a,b,d,'max')
        if op=='flight_displacement':
            valid=np.isfinite(p).all(1)&(t>a)&(t<b)
            ii,weights,coverage=observed_intervals(t,valid,a,b)
            if not len(ii):raise Unobservable('No adjacent measurable flight positions between release and first contact')
            duration=coverage['coverage_s'];target=d['target_speed']*duration
            value=float(np.sum(p[ii+1,axis]-p[ii,axis]))
            metric=value_score(name,value,{**d,'target':target,'tau':abs(target)},
                sorted(set(ii.tolist()+(ii+1).tolist())),
                'Displacement summed within clear flight intervals; target is prescribed horizontal speed times measured PTS duration')
            metric.window={**coverage,'measurement_range_s':[float(t[ii[0]]),float(t[ii[-1]+1])],
                'measurement_duration_s':duration,'target_displacement_m':target,
                'measurement_coverage_fraction':coverage['coverage_fraction']}
            return metric
        if op in {'displacement','delta_velocity'}:
            if op=='displacement':
                start,si,partial_start=self.sample_axis_state(obj,a,axis);end,ei,partial_end=self.sample_axis_state(obj,b,axis)
                value=[end[0]-start[1],end[1]-start[0]]
            else:
                explicit=isinstance(d.get('window'),dict) and d['window'].get('kind')=='absolute'
                start,si=self.boundary_fit(obj,a,'right',axis,absolute=explicit);end,ei=self.boundary_fit(obj,b,'left',axis,absolute=explicit);value=end[1]-start[1]
            metric=value_score(name,value,d,sorted(set(list(si)+list(ei))),'Observed '+op+' between selected boundary times; event times use bracket midpoints')
            if op=='displacement' and (partial_start or partial_end):
                metric.reason+='; visible partial contour and initial extent bound the axis position'
                metric.measurement_notes=['partial_contour']
            return metric
        if op in {'position','relative_position','local_position','relative_drift'}:
            if op=='position':
                p=self.sample_points(obj)
                diff=p-self.target_position(obj,d.get('target'))
                errors=abs(diff[:,0]) if self.m.calibration.get('plane')=='X_only' else np.linalg.norm(diff,axis=1)
            else:
                q=self.sample_points(d['reference']);diff=p-q
                if op=='relative_position':errors=np.linalg.norm(diff-np.asarray(d['target']),axis=1)
                elif op=='relative_drift':
                    common=ids[np.isfinite(diff[ids]).all(1)]
                    if not len(common):raise Unobservable('No common visible reference positions')
                    errors=np.linalg.norm(diff-diff[common[0]],axis=1)
                else:
                    initial_heading=self.ann.get('objects',{}).get(d['reference'],{}).get('heading_rad')
                    if initial_heading is None:raise Unobservable('Actual initial forward direction unavailable')
                    rotation=np.asarray(self.tracks.get(d['reference'],{}).get('rotation_deg',[None]*len(t)),float)
                    # A visible terminal heading does not require an uninterrupted
                    # count of every previous turn through operator occlusion.
                    directed=np.asarray(self.tracks.get(d['reference'],{}).get('orientation_deg',[None]*len(t)),float)
                    rotation=np.where(np.isfinite(directed),directed,rotation)
                    angles=initial_heading-np.radians(rotation)
                    forward=np.column_stack((np.cos(angles),np.sin(angles)));right=np.column_stack((forward[:,1],-forward[:,0]));errors=np.linalg.norm(diff-.2*right,axis=1)
            if terminal:return value_score(name,float(errors[ids[0]]),{**d,'target':0.},ids,'Actual terminal relative position')
            # Position compares the time-averaged observed error with C.
            return sampled_value_score(name,t,errors,a,b,{**d,'target':0.})
        if op=='gap':
            q=self.sample_points(d['reference']);gap=q[:,0]-p[:,0]-(self.task.widths_m[obj]+self.task.widths_m[d['reference']])/2
            return sampled_value_score(name,t,gap,a,b,d)
        if op=='angle':
            angle=self.angle(obj);errors=abs((angle-d['target']+90)%180-90)
            return pts_curve(name,t,errors,a,b,0,d['tau'],np.isfinite(p).all(1))
        raise ValueError(f'Unimplemented measurement operator {op}')

    def curve(self,name,d):
        obj=d['object'];p=self.sample_points(obj);q=d['quantity'];axis=d.get('axis',self.axis(obj));a,b=self.window(obj,d.get('window'));target=d['target'];tau=d['tau'];t=self.t
        original_bounds=[a,b]
        if self.task.family in {'CP02','CP05'}:
            b=min(b,2. if self.task.family=='CP02' else 3.)
        if self.task.family=='CP01' and name=='fall_a':
            # A coarse VLM endpoint can include the first rebound. Use only an
            # observed near-floor reversal, never a predicted impact time.
            ground=self.ann.get('layout',{}).get('ground_y') if hasattr(self,'ann') else None
            if ground is not None:
                radius=self.task.widths_m[obj]/2
                ids=np.flatnonzero((t>=a)&(t<=min(float(t[-1]),b+.25))&np.isfinite(p[:,1]))
                for left,k,right in zip(ids[:-2],ids[1:-1],ids[2:]):
                    if k!=left+1 or right!=k+1:continue
                    near=abs(ground-p[k,1]-radius)<=max(.05,radius)
                    if near and p[k,1]>p[left,1] and p[k,1]>p[right,1]:
                        b=min(b,float(t[left]));break
        if b<=a:raise Unobservable('No response phase before the prescribed deadline or observed contact')
        if self.calibration(obj).get('plane')=='X_only' and axis!=0:raise Unobservable('Vertical quantity requires a vertical-plane calibration')
        if ['x','y'][axis] not in self.calibration(obj).get('axes',['x','y']):raise Unobservable('Curve axis is not calibrated')
        if q in {'rod_length','pendulum'} and len(self.calibration(obj).get('axes',['x','y']))<2:raise Unobservable('Two-dimensional geometry unavailable')
        valid=np.isfinite(p).all(1);excluded=np.zeros(len(t)-1,bool);model_details=None
        if q in {'velocity','acceleration','deceleration'}:
            cuts=self.boundaries(obj)+[a,b]
            fit_points=p.copy();fit_points[(t<a)|(t>b)]=np.nan
            contact=self.m.events.get(obj+'.contact')
            if contact and len(contact.bracket_s)==2:
                lower,upper=contact.bracket_s
                fit_points[(t>lower+1e-9)&(t<upper-1e-9)]=np.nan
                cuts+=[lower,upper]
            fit=local_fit(t,fit_points,boundaries=cuts,boundary_sides={a:'right',b:'left'})
            values=fit[:,1 if q=='velocity' else 2,axis]*d.get('direction',1)*(-1 if q=='deceleration' else 1)
            for cut in cuts:excluded|=(t[:-1]<cut)&(t[1:]>cut)
            if isinstance(d.get('window'),dict) and d['window'].get('exclude_blocked'):
                gate=self.sample_points('gate');opening=np.full(len(t),False);in_front=np.full(len(t),False)
                geometry_valid=np.full(len(t),False)
                near=self.ann.get('layout',{}).get('gate_near_far_y')
                if near is None:raise Unobservable('Actual obstacle near boundary unavailable')
                for j in range(len(t)):
                    if not np.isfinite(gate[j]).all() or not valid[j]:continue
                    try:
                        opening[j]=abs(gate[j,0]-p[j,0])>=(self.observed_extent(obj,j,0)+self.observed_extent('gate',j,0))/2
                        in_front[j]=p[j,1]+self.observed_extent(obj,j,1)/2<=near[0]
                        geometry_valid[j]=True
                    except Unobservable:continue
                blocked=(~opening)&in_front&geometry_valid
                excluded|=blocked[:-1]&blocked[1:]
                valid&=geometry_valid
        elif q=='rolling_error':
            theta=self.angle(obj,True);values=(p[:,0]-p[0,0])-.1*np.radians(theta-theta[0]);target=0
        elif q=='rod_length':values=np.linalg.norm(p-self.sample_points('pivot'),axis=1)
        elif q=='gate_position':
            phase=t%4;expected=np.where(phase<1,0,np.where(phase<2.5,(phase-1)*.1,(4-phase)*.1))
            values=(p[:,0]-p[0,0])-expected;target=0
        elif q=='acceleration_model':
            valid&=(t>=a)&(t<=b)
            if d.get('after_rule_switch'):valid&=t>a
            contact=self.m.events.get(obj+'.contact')
            if contact and len(contact.bracket_s)==2 and b<=sum(contact.bracket_s)/2+1e-9:
                valid&=t<=contact.bracket_s[0]
            ids,weights=model_sample_weights(t,valid,a,b)
            reference=float(np.average(t[ids],weights=weights[ids]));dt=t-reference
            design=np.column_stack((np.ones(len(ids)),dt[ids]));root_weights=np.sqrt(weights[ids])
            axes=[axis] if d.get('vertical_only',True) else [0,1]
            if any(['x','y'][j] not in self.calibration(obj).get('axes',['x','y']) for j in axes):
                raise Unobservable('Trajectory model axes are not calibrated')
            acceleration=np.array([target if j==axis else 0. for j in axes])
            adjusted=p[ids][:,axes]-.5*dt[ids,None]**2*acceleration
            coefficients=np.linalg.lstsq(design*root_weights[:,None],adjusted*root_weights[:,None],rcond=None)[0]
            expected=coefficients[0]+dt[:,None]*coefficients[1]+.5*dt[:,None]**2*acceleration
            values=np.linalg.norm(p[:,axes]-expected,axis=1)
            scalar=len(axes)==1
            model_details={'model':'position_offset + velocity * dt + 0.5 * prescribed_acceleration * dt^2',
                'model_reference_time_s':reference,
                'model_position_offset_m':float(coefficients[0,0]) if scalar else coefficients[0].tolist(),
                'model_velocity_m_s':float(coefficients[1,0]) if scalar else coefficients[1].tolist(),
                'prescribed_acceleration_m_s2':float(target) if scalar else acceleration.tolist(),
                'model_axes':[['x','y'][j] for j in axes],
                'model_fit_frames':ids.tolist(),'model_fit_interval_s':[float(t[ids[0]]),float(t[ids[-1]])],
                'model_fit_policy':'one_pts_weighted_model_all_measurable_intervals_fixed_acceleration'}
            target=0
        elif q=='pendulum':
            theta=np.radians(self.angle(obj));valid&=np.isfinite(theta)&(t>=a)&(t<=b)
            ids,weights=model_sample_weights(t,valid,a,b)
            parameters=self.task.parameters;length=parameters['length_m'];radius=parameters['radius_m']
            factor=parameters['g']*length/(length**2+2*radius**2/5)
            expected,model_details=pendulum_model(t,theta,ids,weights,factor)
            values=np.degrees(abs(theta-expected));target=0
        else:raise ValueError(f'Unimplemented curve {q}')
        metric=pts_curve(name,t,values,a,b,target,tau,valid,excluded)
        if original_bounds!=[a,b]:
            metric.window['numeric_phase_clip']={'semantic_range_s':original_bounds,'measured_range_s':[a,b],
                'reason':'prescribed response deadline' if self.task.family in {'CP02','CP05'} else 'first observed near-floor reversal; contact frame excluded'}
        if isinstance(d.get('window'),dict) and d['window'].get('exclude_blocked'):
            metric.reason+='; blocked intervals excluded using observed geometry'
        if model_details is not None:
            metric.value.update(model_details)
            metric.reason+='; one PTS-weighted model across all measurable observations with prescribed dynamics and free state parameters; phase bounds select samples without release localization'
        if q in {'velocity','acceleration','deceleration'}:
            active=(t>=a)&(t<=b);visible=np.isfinite(p).all(1)
            missing=int(np.sum(active&~visible));unsupported=int(np.sum(active&visible&~np.isfinite(values)))
            metric.value.update(unobserved_position_frames=missing,insufficient_fit_frames=unsupported)
            if missing or unsupported:metric.reason+=f'; {missing} frames lack positions, {unsupported} visible frames lack a within-state fit'
        return metric

    def trips(self,obj):
        p=self.points(obj);a=self.target_position(obj,'initial')[0];b=a+.6;tol=SETTINGS['endpoint_tolerance_m']
        if not np.isfinite(p).all():raise Unobservable('Missing segment could conceal additional round trips')
        expecting_b=True;legs=0;arrivals=[]
        for j,x in enumerate(p[:,0]):
            if abs(x-(b if expecting_b else a))<=tol:
                legs+=1;expecting_b=not expecting_b;arrivals.append(j)
        extra=0.;states=self.motion[obj]
        move=np.flatnonzero(states==1)
        if len(move):
            for j in range(move[0],move[-1]):
                if states[j]<0:raise Unobservable('Continuous motion state unresolved')
                if states[j]==0 and not any(abs(self.t[j]-self.t[k])<=.125 for k in arrivals):extra+=self.t[j+1]-self.t[j]
        return legs,extra

    def observed_extent(self,obj,index,axis):
        boxes=self.tracks.get(obj,{}).get('bbox',[])
        if index>=len(boxes) or boxes[index][0] is None:raise Unobservable('Actual object extent unavailable')
        x0,y0,x1,y1=boxes[index]
        calibration=self.calibration(obj)
        if calibration.get('view') not in {'frontoparallel','axis_only'} or ['x','y'][axis] not in calibration.get('axes',['x','y']):raise Unobservable('Image bounding box is not a metric footprint on this axis')
        corners=to_world([[x0,y0],[x1,y0],[x1,y1],[x0,y1]],calibration)
        return float(np.ptp(corners[:,axis]))

    def passage(self,name,d,p):
        obj=d.get('object','target');f=self.task.family;axis=self.axis(obj);t=self.t
        valid=np.flatnonzero(np.isfinite(p).all(1))
        if len(valid)<2:raise Unobservable('Passage trajectory unavailable')
        start=p[valid[0]];end=p[valid[-1]];layout=self.ann.get('layout',{})
        if d['measure']=='route_error':
            return value_score(name,float(np.max(abs(p[valid,1-axis]-start[1-axis]))),d,valid.tolist())
        boundary=layout.get('clear_boundary')
        if boundary is None:raise Unobservable('Full-body exit boundary not annotated')
        half=self.observed_extent(obj,valid[-1],axis)/2
        initial_half=self.observed_extent(obj,valid[0],axis)/2
        denominator=boundary-(start[axis]-initial_half)
        if denominator<=0:raise Unobservable('Invalid initial passage geometry')
        return value_score(name,100*np.clip(((end[axis]-half)-(start[axis]-initial_half))/denominator,0,1),d,valid.tolist())

    def path_score(self,name,d):
        from .planning import shortest_path,observed_distance
        layout=self.ann.get('layout',{});f=self.task.family
        if layout.get('graph_status')!='measured':raise Unobservable(layout.get('graph_reason','Visible first-frame graph unavailable'))
        nodes=layout['nodes'];edges=[(e['from'],e['to'],e['length_m']) for e in layout['edges']]
        start=layout['start'];goal=layout['goal'];window=self.window('target',d.get('window'))
        keys=layout.get('keys',{});gates={frozenset(edge):int(role[-1]) for role,edge in layout.get('gate_edges',{}).items()}
        if f=='PL03':
            start='wait';polygons=[]
            roles=[k for k in self.ann.get('objects',{}) if k.startswith('barrier')]
            if not roles:raise Unobservable('No actual barrier identity localized')
            for role in roles:
                ids=np.flatnonzero((self.t>=window[0])&(self.t<=min(window[0]+.25,window[1])))
                boxes=np.array(self.tracks.get(role,{}).get('bbox',[]),float)
                if len(boxes)!=len(self.t) or len(ids)<2 or not np.isfinite(boxes[ids]).all():raise Unobservable('Updated barrier geometry unobserved')
                box=np.median(boxes[ids],axis=0);x0,y0,x1,y1=box
                polygons.append(to_world([[x0,y0],[x1,y0],[x1,y1],[x0,y1]],self.m.calibration).astype(np.float32))
            available=[]
            for a,b,length in edges:
                samples=np.linspace(nodes[a],nodes[b],max(3,int(length/.005)))
                if not any(cv2.pointPolygonTest(poly,tuple(map(float,p)),False)>=0 for poly in polygons for p in samples):available.append((a,b,length))
            edges=available
        minimum=shortest_path(nodes,edges,start,goal,keys,gates)
        p=self.points('target');ids=np.flatnonzero((self.t>=window[0])&(self.t<=window[1]))
        # A legal route occupies a passage, not an infinitesimal centreline.
        # Subtract the published transverse body width from the clear width.
        from .geometry_spec import geometry_spec
        anchors={a['id']:a for a in geometry_spec(self.task)['anchors']}
        passage=float(anchors['corridor']['size_m'][0])
        body=float(anchors['cart']['size_m'][0]) if 'cart' in anchors else self.task.widths_m['target']
        distance,error=observed_distance(p[ids],nodes,edges,max(0.,(passage-body)/2))
        if error:raise Unobservable(error)
        if distance<=0 or not math.isfinite(minimum):raise Unobservable('No measured completed route')
        if distance<minimum-.03:raise Unobservable('Observed travel shorter than visible graph shortest path; unresolved shortcut')
        return value_score(name,100*min(1,minimum/distance),d,ids.tolist(),f'Observed distance {distance:.6f} m, visible graph minimum {minimum:.6f} m')

    def run(self):
        for name,definition in self.task.metrics.items():
            try:self.m.metrics[name]=self.measure(name,definition)
            except Unobservable as exc:self.m.metrics[name]=Metric(name,reason=str(exc))
            except Exception as exc:self.m.metrics[name]=Metric(name,status='evaluator_error',reason=f'{type(exc).__name__}: {exc}')
            metric=self.m.metrics[name]
            obj=definition.get('object','target');op=definition['measure']
            names={definition[key] for key in ('event','start','end','first','second') if isinstance(definition.get(key),str)}
            window=definition.get('window',{})
            if isinstance(window,dict):names.update(window[key] for key in ('start_event','end_event') if window.get(key))
            event_bounds={key:self.m.events[key].bracket_s for key in sorted(names) if key in self.m.events and len(self.m.events[key].bracket_s)==2}
            metric.measurement_notes=sorted(set(metric.measurement_notes))
            if not metric.reason:metric.reason='Observed '+op+' from original video evidence'
            spec=definition.get('window')
            if spec:
                metric.window={**metric.window,'source':spec,'event_bounds_s':event_bounds,'selected_event_times_s':{key:sum(bounds)/2 for key,bounds in event_bounds.items()},'event_time_selection':'bracket_midpoint' if self.task.family.startswith('TC') else None}
                try:
                    a,b=self.window(definition.get('window_object',definition.get('object','target')),spec)
                    ids=metric.evidence
                    metric.window.update(requested_range_s=[a,b],observed_video_range_s=[float(self.t[0]),float(self.t[-1])],
                        evidence_range_s=[float(self.t[min(ids)]),float(self.t[max(ids)])] if ids else None,
                        observed_video_coverage_s=max(0.,min(b,float(self.t[-1]))-max(a,float(self.t[0]))))
                    if isinstance(metric.value,dict) and 'coverage_fraction' in metric.value:
                        metric.window['measurement_coverage_fraction']=metric.value['coverage_fraction']
                    elif 'coverage_fraction' in metric.window:
                        metric.window['measurement_coverage_fraction']=metric.window['coverage_fraction']
                except Unobservable as exc:metric.window['unresolved']=str(exc)
        if self.task.relative_target is not None:
            key=self.task.parameters['relative_metric']
            if key=='speed_ratio':
                a=self.m.metrics.get('Q_red_velocity');b=self.m.metrics.get('Q_blue_velocity')
                av=a.value.get('observed_mean') if a and isinstance(a.value,dict) else None
                bv=b.value.get('observed_mean') if b and isinstance(b.value,dict) else None
                if av is not None and bv is not None:
                    self.m.relative_value=av/bv if av>0 and bv>0 else 0.;self.m.relative_status='measured' if a.status==b.status=='measured' else 'fail'
            else:
                metric=self.m.metrics.get(key)
                if metric:
                    value=metric.value.get('observed_mean') if isinstance(metric.value,dict) else metric.value
                    if isinstance(value,(int,float)):
                        self.m.relative_value=value;self.m.relative_status='measured' if metric.status=='measured' else 'fail'
        self.m.diagnostics['measurement_policy']='SAM/OpenCV and original PTS measure all objectives independently; only TC localizes exact events; observed phase bounds select non-TC samples'
        return self.m


def evaluate_measurements(video,task,tracks,annotation=None,events=None,checks=None,windows=None):
    engine = Measurements(video,task,tracks,annotation,events,checks,windows)
    if task.numeric_windows:
        from .numeric_windows import resolve_windows
        engine.windows.update(resolve_windows(engine, engine.windows))
    return engine.run()
