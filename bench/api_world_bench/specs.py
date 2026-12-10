"""Frozen, declarative task contracts for the 38-family benchmark.

Public instructions define targets; input first-frame geometry supplies measurements. Simulator
trajectories, event times and validation verdicts never enter an evaluation.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
import json
import math

from .core import Rule, digest, sha256, write_json

DIMENSIONS = {
    'SU': 'Spatial Understanding',
    'TC': 'Temporal Controlling',
    'PF': 'Physical Factuality',
    'CR': 'Causal Reasoning',
    'PL': 'Planning',
    'CC': 'Cross-View Consistency',
    'CP': 'Counterfactual Prediction',
}
CATEGORIES = tuple(DIMENSIONS)
FAMILIES = tuple(f'{c}{i:02}' for c, n in zip(CATEGORIES, (6, 6, 9, 5, 3, 4, 5)) for i in range(1, n+1))
PURE_SEMANTIC = {'SU03', 'PF06', 'CR01', 'CC01', 'CC02', 'CC03', 'CC04'}
# Fixed linear deduction scales for measurements sensitive to frame timing,
# pixel quantization and short state fits. Shared by both scenes and all variants.
NUMERIC_TOLERANCES = {
    'CP01': {'control_speed': .15}, 'CP02': {'control_speed': .15},
    'CP04': {'h0_feather': .3, 'h0_stone': .3},
    'PF09': {'carry_relation': .02}, 'SU05': {'A_axis': .03},
    'PF07': {'S_rolling': .02}, 'CR03': {'gap_0': .1, 'gap_1': .1},
}

SETTINGS = {
    'reference_resolution': [832, 480],
    'evaluation_cache': 'segmentation_only',
    'sampling_policy': 'measurable_intervals_only', 'minimum_fit_samples': 5,
    'velocity_window_s': .25, 'acceleration_window_s': .4,
    'motion_noise_px': 1.5, 'motion_confirm_s': .125,
    'motion_start_position_step_px': .5,
    'boundary_fit_max_distance_s': .125,
    'trajectory_fit_policy': 'one_model_all_measurable_intervals_fixed_dynamics',
    'pendulum_fit_max_nfev': 80,
    'event_time_selection': 'bracket_midpoint',
    'geometry_reprojection_px': 2.,
    'geometry_relative_tolerance': .04,
    'endpoint_tolerance_m': .03, 'reversal_grace_s': .25,
    'vlm_model': 'gpt-6.2-sol', 'vlm_api': 'responses', 'vlm_stream': True,
    'vlm_fps': 8, 'vlm_context_tokens': 1050000,
    'vlm_image_detail': 'high', 'vlm_estimated_tokens_per_image': 1024,
    'vlm_max_images': 1500, 'vlm_max_payload_bytes': 512 * 1024 * 1024,
    'vlm_context_reserve': 8192, 'vlm_transport_retries': 1,
    'vlm_queue_retries': 3, 'vlm_queue_retry_delay_s': 30,
    'vlm_max_tokens': 16384,
    'vlm_request_timeout_s': 1800,
    'vlm_reasoning_effort': 'high',
}

FIRST_REBOUND = (
    'Determine whether the ball reverses from descending toward the fixed floor to rising away from it during its first floor interaction. '
    'Compare the same ball\'s distance from the floor across successive observations: descent to a near-floor position followed by clear upward return can establish a contact-caused passive rebound even when the exact contact instant falls between sampled frames. '
    'Inspect the first approach to the floor after release and cite observations before and after that earliest reversal; do not substitute a later landing, later bounce, or final rest for the first interaction. '
    'An exact contact frame, the rebound apex, and the complete rebound arc are not required for this semantic verdict. '
    'Do not calculate expected impact time or rebound height from the Prompt. Later settling does not invalidate an earlier observed rebound.')


def weighted(*terms):
    if abs(sum(w for w, _ in terms)-1) > 1e-9:
        raise ValueError('Weights must sum to one')
    return {'op':'sum', 'terms': [[w, n] for w,n in terms]}


def average(*nodes):
    return weighted(*[(1/len(nodes), n) for n in nodes])


def product(*nodes):
    return {'op':'product', 'terms': list(nodes)}


def gate(node, *checks):
    return {'op':'gate', 'checks':list(checks), 'value':node} if checks else node


@dataclass
class Task:
    episode_id: str
    family: str
    scene: str
    variant: int
    visual_scene_id: str
    condition: int
    temporal_constraints: list = field(default_factory=list)
    prompt: str = ''
    parameters: dict = field(default_factory=dict)
    objects: dict = field(default_factory=dict)
    widths_m: dict = field(default_factory=dict)
    metrics: dict = field(default_factory=dict)
    numeric_windows: dict = field(default_factory=dict)
    numeric_scoring_scope: dict = field(default_factory=dict)
    checklist: list[Rule] = field(default_factory=list)
    core: dict = field(default_factory=dict)
    relative_target: float | None = None
    relative_gates: list = field(default_factory=list)
    initial_image: str = ''
    geometry: dict = field(default_factory=dict)

    @property
    def dimension(self): return self.family[:2]

    @property
    def scene_id(self): return self.visual_scene_id

    @property
    def is_base_episode(self):
        return self.scene_id == f'{self.family}_{self.scene}' and self.variant <= 3


def initial_image_path(scene_id):
    return f'dataset/{scene_id}/first_frame.png'


def build_task(f, scene, i):
    t = Task(f'{f}_{scene}_{i+1:02}', f, scene, i+1, f'{f}_{scene}', i+1)
    t.initial_image = initial_image_path(t.scene_id)
    checks = {}
    def check(key, text, effect='mechanism', scope='event'):
        if key not in checks:
            r=Rule(key, text, effect); r.scope=scope
            checks[key]=r
        return key
    def v(key, text, *deps, scope='event'):
        check(key,text,'semantic',scope)
        return gate({'op':'semantic','name':key},*deps)
    def n(key, target=0., tau=1., mode='C', **measure):
        t.metrics[key]={'target':target,'tau':tau,'mode':mode,**measure}
        return {'op':'metric','name':key}
    def num(key, op, obj='target', target=0., tau=1., mode='C', **kw):
        return n(key,target,tau,mode,measure=op,object=obj,**kw)
    def event(key, target, ev, *deps, late=False):
        return gate(num(key,'event',target=target,tau=1.,event=ev,late=late),*deps)
    def moving(obj='target', after=None):
        key=f'move_{obj}' if not after else f'move_{obj}_after_{after:g}'
        check(key,f'{obj} '+(f'after {after:g} seconds ' if after is not None else '')+'actually starts moving in the direction specified by the task. Establish motion from its positions and the full action context, allowing ordinary occlusion; a fully visible object remaining stationary throughout fails.','motion')
        return key
    def pos(key,obj='target',target=None,tau=.1,window='terminal',**kw):
        return num(key,'position',obj,target=target,tau=tau,window=window,**kw)
    def curve(key,obj,quantity,target,tau=None,window=None,**kw):
        if quantity=='pendulum':kw['fit_policy']='one_pts_weighted_model_all_measurable_intervals_fixed_pendulum_dynamics'
        if quantity=='acceleration_model':kw['fit_policy']='one_pts_weighted_model_all_measurable_intervals_fixed_acceleration'
        return num(key,'curve',obj,target=target,tau=abs(target) if tau is None else tau,
                   quantity=quantity,window=window,**kw)
    def mech(key,text): return check(key,text)
    def setup_objects(objects,widths): t.objects.update(objects); t.widths_m.update(widths)
    def phase(obj,start,stop=None,*deps):
        parts=[event('T_start',start,f'{obj}.start',*deps)]
        if stop is not None: parts.append(event('T_brake',stop,f'{obj}.brake',*deps))
        return average(*parts)
    if f in {'SU01','SU02'}:
        setup_objects({c:f'{c} '+('ball' if f=='SU01' else 'block') for c in ('red','blue','green')},dict.fromkeys(('red','blue','green'),.11 if f=='SU01' else .106 if scene=='everyday' else .1))
        first,second=('red','blue') if f=='SU01' else ('blue','red')
        a=mech('first_placement',f'First pick up {first}, carry it from the source, place it on the task surface, and withdraw the hand or gripper leaving it supported. Use the approach, transfer, reappearance, and withdrawal as one action chain; the object may be hidden by the operator throughout transport. The achieved grid cell and distance from the requested destination are numerical accuracy, not conditions for this action to pass.')
        b=mech('second_placement',f'After releasing the first object, pick up {second}, carry it from the source, place it on the task surface, and withdraw leaving it supported. Allow operator occlusion during transport and infer release from withdrawal and the resulting supported state; the two operations must occur in the required order. The achieved grid cell, relative side, and offset from the first object are measured separately; incorrect placement coordinates do not invalidate either completed action.')
        t.parameters={'cell_m':.3,'first_cell':(['A1','B1','C1','A2'] if f=='SU01' else ['A2','B2','C2'])[i]}
        if f=='SU01':
            t.core=average(gate(pos('P_R','red',t.parameters['first_cell'],.3,window='after_placement'),a),gate(pos('P_B','blue','C3',.3,window='after_placement'),a,b))
        else:
            t.core=average(gate(pos('P_B','blue',t.parameters['first_cell'],.3,window='after_placement'),a),gate(num('P_R_given_B','relative_position','red',target=[0,.3],tau=.3,reference='blue',window='after_placement'),a,b))
    elif f=='SU03':
        c=('yellow','blue','green')[i];t.parameters={'basket':c}
        setup_objects({'ball':'red ball','basket':c+' open basket'},{'ball':.10,'basket':.24})
        a=mech('ball_in_basket','The red ball is actually picked up, placed in the specified basket, fully released, and supported by the basket. Verify through the start of transport; do not penalize this action retroactively for later failures.')
        b=mech('basket_transport','Only after releasing the ball, grasp the same basket, carry it with the ball onto the raised platform, and release it; the platform supports the basket bottom and the ball remains inside.')
        t.core=average({'op':'semantic','name':a},gate({'op':'semantic','name':b},a))
    elif f in {'SU04','SU06'}:
        tray=f=='SU06'; angles=[0,45,90,75] if tray else [30,60,90,45]
        blocked=i<2 if tray else i in {0,3}
        setup_objects({'target':'rigid tray' if tray else 'red cart','door':'blue hinged door'} if not tray else {'target':'rigid rectangular tray'}, {'target':.6 if tray else .4})
        t.parameters={'angle_deg':angles[i],'blocked':blocked,'width_m':.6 if tray else .4,'length_m':.2 if tray else .5,'gap_m':.4 if tray else 1.2}
        move=moving(); action=mech('passage_mechanism','Set and hold an orientation, then actually start moving forward toward the intended opening to attempt passage while the doorway or blocking posts remain fixed. Preparation angle and deviation from the centerline are measured separately, even when large; do not require numerical accuracy for this action to pass.')
        contact=mech('contact_outcome','The object reaches the obstacle and is stopped by it; use approach and blocking response to establish contact.' if blocked else 'The whole object passes completely through the intended opening without an observed collision or detour; image overlap alone does not establish contact.')
        angle=gate(num('S_angle','angle','target' if tray else 'door',target=angles[i],tau=30,window='movement',window_object='target'),move,action)
        route=num('S_route','route_error',tau=.02 if tray else .04)
        outcome={'op':'semantic','name':contact}
        t.core=weighted((.2,angle),(.8,gate(product(outcome,route),move,action,contact)))
        checks[action].question += ' Turning during passage or going around the opening, deforming, shrinking, lifting over, or moving obstacles to bypass the passage geometry fails. A lateral route error alone does not establish a bypass.'
    elif f=='SU05':
        setup_objects({'reference':'directional toy truck with visible front','target':'red small box'},{'reference':.4,'target':.1})
        t.parameters={'angle_deg':[90,180,270,45][i]}
        rot=mech('rotation','The reference object actually rotates in the specified direction and then stops. The amount of rotation and center drift are measured separately; an under-turn, over-turn, or drifting center alone does not invalidate the rotation. Translation without rotation or rotation in the wrong direction fails.')
        placed=mech('placement','After the reference object stops rotating, the red box is actually picked up, placed on the task surface, and released. Its local side and offset relative to the actual final orientation are measured by the program; a wrong local position does not invalidate the completed placement.')
        a=weighted((.8,num('A_angle','rotation','reference',target=t.parameters['angle_deg'],tau=30)),(.2,num('A_axis','axis_drift','reference',tau=NUMERIC_TOLERANCES[f]['A_axis'],window='rotation')))
        t.core=weighted((.3,gate(a,rot)),(.7,gate(num('P_local','local_position',target=[.2,0],tau=.1,reference='reference',window='after_placement'),rot,placed)))
    elif f=='TC01':
        setup_objects({'target':'red slider or toy car'},{'target':.16}); t.parameters={'first_s':[2,4,6,3][i]}
        a=mech('emergence','The specified target moves from behind the occluder across its boundary into view, progressing from first emergence to full entry into the visible region. Use the boundary and motion context, allowing temporary partial occlusion.')
        b=a
        t.core=weighted((.7,event('T_first',t.parameters['first_s'],'target.first',a)),(.3,gate(num('T_full','delay',target=1.,first='target.first',second='target.full',late=True),a,b)))
    elif f=='TC02':
        setup_objects({'target':'red toy train or slider'},{'target':.16});t.parameters={'duration_s':[1,2,3,2.5][i],'distance_m':.6}
        m=moving()
        single=mech('single_motion','The target performs one continuous rightward motion without intermediate stops or repeated starts.')
        t.core=weighted((.3,event('T_start',2,'target.start',m)),(.5,gate(num('T_duration','duration',target=float(t.parameters['duration_s']),start='target.start',end='target.stop'),m,single)),(.2,gate(pos('P_end',target='endpoint',tau=.16,window='terminal'),m)))
    elif f=='TC03':
        setup_objects({'red':'red slider or train','blue':'blue slider or train'},dict.fromkeys(('red','blue'),.16));t.parameters={'delay_s':[.5,1,1.5,2][i]}
        cross=mech('red_cross','The red object actually crosses the specified natural boundary or white line to the right.')
        blue=mech('blue_response','The blue object actually starts moving right only after the red object crosses the boundary, and performs exactly one motion.')
        end=average(*[gate(pos('P_'+o,o,'endpoint',.16,window='terminal',reference_point='front'),moving(o)) for o in ('red','blue')])
        t.core=weighted((.7,gate(num('T_delay','delay',target=t.parameters['delay_s'],first='red.cross',second='blue.start',nonnegative=True),cross,blue)),(.1,event('T_red',3,'red.cross',cross,late=True)),(.2,end))
    elif f=='TC04':
        setup_objects({c:c+' car' for c in ('red','blue','green')},dict.fromkeys(('red','blue','green'),.16))
        order=[['red','blue','green'],['blue','red','green'],['green','blue','red'],['red','green','blue']][i];t.parameters={'order':order}
        depart=mech('common_departure','All three cars actually depart together from their starting positions and approach the intersection; they are not dispatched sequentially by priority from the start.')
        priority=mech('priority_crossing',f'The cars fully cross the conflict zone in priority order {order}; each following car enters only after its predecessor fully leaves, and the highest-priority car proceeds continuously without waiting for the others to stop.')
        yielding=mech('yield_resume',f'After approaching together, cars {order[1:]} decelerate and stop outside the waiting boundary, then resume after their predecessor leaves; staying at the starting positions does not qualify.')
        ends=[average(event('start_'+o,1,o+'.start',moving(o)),gate(pos('end_'+o,o,'endpoint',.16,reference_point='front'),priority)) for o in order]
        t.core=weighted((.55,gate({'op':'semantic','name':priority},depart)),(.25,gate({'op':'semantic','name':yielding},depart)),(.2,average(*ends)))
    elif f=='TC05':
        setup_objects({'target':'reciprocating train or slider'},{'target':.16});t.parameters={'round_trips':i+1,'distance_m':.6}
        m=moving();p=num('progress','legs_progress',target=2*(i+1),mode='identity')
        count=gate(num('S_count','round_trips',target=i+1,tau=i+1),m)
        timing=event('T_start',1,'target.start',m)
        returned=mech('returned','The target actually travels away from A toward B, reverses, and returns toward A; starting or remaining at A does not satisfy this condition. Turnaround position, traversal progress, repetition count, and final return position are measured separately.')
        t.core=weighted((.65,count),(.2,product(p,timing)),(.1,product(p,num('S_continuous','extra_still',window=[1,9]))),(.05,gate(pos('P_A',target='initial',tau=.16),returned)))
    elif f=='TC06':
        setup_objects({'target':'small car','gate':'periodic transverse sliding gate'},{'target':.1,'gate':.12});t.parameters={'start_s':[1,2,3,5][i],'speed_m_s':.3}
        m=moving();g=mech('gate_motion','The barrier actually moves laterally back and forth, beginning in the specified direction; it is not a static opening. Its position curve, travel amplitude, phase, and cycle duration are measured separately; an inaccurate cycle alone does not invalidate observed back-and-forth motion.')
        interaction=v('interaction',('Actually contact the gate and be blocked, wait in front of it, and resume after the opening is sufficient; the rear leaves before the barrier intrudes.' if i!=1 else 'Pass directly through a sufficient actual opening, with no contact from front entry to rear exit.'),m)
        checks['interaction'].question += ' The same car actually passes completely along the fixed route without penetrating or bypassing the barrier.'
        passed='interaction'
        exit_score=average(gate(num('exit_progress','progress',mode='identity'),passed),gate(pos('P_exit',target='endpoint',tau=.1,reference_point='front'),passed))
        t.core=weighted((.1,event('T_start',t.parameters['start_s'],'target.start',m)),(.1,gate(curve('S_speed','target','velocity',.3,window='unblocked'),m)),(.15,gate(curve('S_gate','gate','gate_position',0,.12,'all'),m,g)),(.45,interaction),(.2,exit_score))
    elif f in {'PF01','PF02','PF03','PF04','PF05'}:
        obj={'PF01':'red','PF02':'ball','PF03':'blue','PF04':'green','PF05':'red'}[f]
        setup_objects({obj:obj+' rigid ball' if f=='PF02' else obj+' rigid moving object'},{obj:.2 if f in {'PF02','PF04'} else .16 if f in {'PF01','PF03'} else .08})
        m=moving(obj); deps=[m]
        if f=='PF01':
            speed=[.1,.2,.3,.25][i];t.parameters={'speed_m_s':speed}
            phys=weighted((.7,curve('Q_velocity',obj,'velocity',speed,window=[1,3])),(.3,num('Q_displacement','displacement',obj,target=2*speed,tau=2*speed,window=[1,3])))
            tim=phase(obj,1,3,m);t.relative_target=2*speed;t.parameters['relative_metric']='Q_displacement'
        elif f=='PF02':
            e=[.3,.5,.7,.6][i];t.parameters={'g_m_s2':10,'radius_m':.1,'restitution':e,'h0_m':2}
            release=mech('release','The initially resting ball is released and begins an unsupported descent. Infer release from withdrawal of the operator or support and the independent descent; no particular auxiliary device or exact separation frame is required.')
            bounce=mech('bounce',FIRST_REBOUND)
            deps+=[release]
            phys=weighted((.4,gate(curve('Q_gravity',obj,'acceleration',10,window='fall'),release)),(.6,gate(num('Q_bounce','bounce_height',obj,target=2*e*e,tau=2*e*e),release,bounce)))
            tim=event('T_release',1,obj+'.start',m,release);t.relative_target=2*e*e;t.parameters['relative_metric']='Q_bounce';t.relative_gates=[bounce]
        elif f=='PF03':
            a=[1,2,3,1.5][i];t.parameters={'deceleration':a,'v0':2}
            slide=mech('slide','The blue object starts sliding right along the supporting track; establish motion and track support from the full action context.');stop=mech('natural_stop','After sliding, the object reaches a stopped state on the track, without a clearly observed clamp or operator stopping it or a sustained reversal. The deceleration profile is measured separately, not judged by how natural it looks.');deps+=[slide]
            phys=weighted((.15,num('Q_v0','initial_velocity',obj,target=2,tau=2)),(.4,curve('Q_deceleration',obj,'deceleration',a,window='motion')),
                          (.15,gate(num('Q_stop_time','duration',obj,target=2/a,tau=2/a,start=obj+'.start',end=obj+'.stop'),stop)),(.3,gate(num('Q_stop_distance','displacement',obj,target=2/a,tau=2/a,window='motion'),stop)))
            tim=event('T_release',1,obj+'.start',m);t.relative_target=2/a;t.parameters['relative_metric']='Q_stop_distance';t.relative_gates=[stop]
        elif f=='PF04':
            a=[.5,1,.5,.75][i];t.parameters={'acceleration':a}
            phys=weighted((.7,curve('Q_acceleration',obj,'acceleration',a,window=[1,3])),(.3,num('Q_delta_v','delta_velocity',obj,target=2*a,tau=2*a,window=[1,3])))
            tim=phase(obj,1,3,m);t.relative_target=a;t.parameters['relative_metric']='Q_acceleration'
        else:
            t.objects['blue']='blue rigid moving object';t.widths_m.update(red=.08,blue=.08)
            mass=[.5,1,2,1.5][i];ur=math.sqrt(.2/(mass*(mass+1)));ub=math.sqrt(.2*mass/(mass+1));t.parameters={'red_mass':mass,'red_speed':ur,'blue_speed':ub}
            spring=mech('spring_release','Releasing the unanchored spring makes the red and blue objects start sliding in their respective specified opposite directions; the relaxed spring detaches from both and they slide freely. The spring relaxation and subsequent independent motion can establish detachment without an exact separation frame.');deps+=[spring,moving('blue')]
            phys=average(curve('Q_red_velocity','red','velocity',ur,window=[1.5,3.5],direction=-1),curve('Q_blue_velocity','blue','velocity',ub,window=[1.5,3.5]))
            tim=phase(obj,1,3.5,*deps);t.relative_target=1/mass;t.parameters['relative_metric']='speed_ratio'
        if f in {'PF01','PF04'}:
            permitted=mech('permitted_motion',f'The {obj} object starts moving along the track in the requested direction and undergoes the requested motion phase. A driver or brake need not be visible. Judge only the task-specified mechanism and any clearly observed interaction that contradicts it; speed, acceleration, and trajectory accuracy are measured separately.')
            phys=gate(phys,permitted);t.relative_gates.append(permitted)
        t.core=weighted((.9,gate(phys,*deps)),(.1,gate(tim,*deps)))
        t.relative_gates += deps
    elif f=='PF06':
        removed=['left','right','left and right'][i];a=mech('remove',f'The specified {removed} support is withdrawn out of the supporting region, leaving the board unsupported there; other supports remain in place. The support must not visibly carry or throw the board. Its withdrawal and resulting location establish removal; it need not remain continuously visible afterward.')
        b=mech('response',f'After support removal, the board actually begins with '+['its left end falling first','its right end falling first','predominantly whole-board descent'][i]+'; do not infer this from the final state.')
        t.core=weighted((.15,{'op':'semantic','name':a}),(.6,gate({'op':'semantic','name':b},a)),(.25,v('ground','After falling or tilting, the board reaches the ground and comes to rest supported by it; judge the landing and supported result, not the visual naturalness of its dynamics.',a,b)))
    elif f=='PF07':
        setup_objects({'target':'wheel with asymmetric spoke texture'},{'target':.2});angle=[90,180,360,270][i];t.parameters={'angle_deg':angle,'radius_m':.1}
        m=mech('rolling','The wheel moves right along the ground while its spokes rotate. Establish both translation and rotation from the sequence, allowing partial occlusion. A clear loss of ground support or gross deformation that prevents rolling also contradicts this mechanism; minor apparent size changes are not failures, and the rolling relation is measured separately.')
        p=num('progress','rotation_progress',target=angle,mode='identity')
        t.core=gate(weighted((1/3,num('A_theta','rotation',target=angle,tau=30)),(2/3,product(p,curve('S_rolling','target','rolling_error',0,NUMERIC_TOLERANCES[f]['S_rolling'],[1,9])))),m)
    elif f=='PF08':
        setup_objects({'target':'pendulum bob','pivot':'pendulum fixed hinge'},{'target':.06});t.parameters={'angle_deg':[20,40,60,50][i],'length_m':.4,'radius_m':.03,'g':10}
        a=mech('release','The driver lifts the pendulum to a held pose, then withdraws while the hinge remains connected. The held pose, driver withdrawal, and subsequent independent swing can establish release without a visible separation gap.');b=mech('swing','After disengagement, the pendulum swings about its connected hinge in the vertical plane. Clear detachment, gross rod deformation, or clearly different motion contradicts the mechanism; small apparent shape changes do not. Angle, rod length, pivot drift, and swing dynamics are measured separately.')
        release=average(num('release_angle','angle_at_release',target=t.parameters['angle_deg'],tau=30),num('release_omega','angular_velocity_release',tau=1.),event('release_time',3,'target.release',a))
        geom=average(num('pivot_drift','hold','pivot',tau=.04,window={'kind':'after_completion','start_event':'target.release'}),curve('rod_length','target','rod_length',.4,.04,'after_release'))
        t.core=weighted((.2,gate(release,a)),(.7,gate(curve('S_swing','target','pendulum',0,30,'after_release'),a,b)),(.1,gate(geom,a,b)))
    elif f=='PF09':
        setup_objects({'ball':'ball in carrier release cradle','car':'carrier car'},{'ball':.06,'car':.2});speed=[.2,.4,.6,.5][i];t.parameters={'speed_m_s':speed,'radius_m':.03,'h0_m':.8,'g':10}
        carry=mech('carry','The car starts and carries the ball in its cradle through the requested travel phases, then brakes as required. Use the supported carrying relation and approximate phase order; exact speed, uniformity, and relative drift are measured separately. Ordinary cradle occlusion does not invalidate carrying.')
        release=mech('release','The bottom plate opens and withdraws support, followed by the ball moving independently in free flight. Do not require the exact separation frame. A clearly observed later collision with the car or platform contradicts free flight, but silhouette overlap alone does not.');contact=mech('contact','After flight, the ball reaches the receiving pad and lands on it; the approach and landing response can establish first contact without its exact frame.')
        c=weighted((.7,curve('car_speed','car','velocity',speed,window=[2,4])),(.3,num('carry_relation','relative_drift','ball',tau=NUMERIC_TOLERANCES[f]['carry_relation'],reference='car',window='carry')))
        flight=average(num('flight_vy0','initial_velocity','ball',tau=1.,axis=1,event='ball.release'),curve('flight_g','ball','acceleration',10,window='flight',axis=1),num('flight_time','duration','ball',target=.4,tau=.4,start='ball.release',end='ball.contact'),num('flight_dx','flight_displacement','ball',target_speed=speed,window='flight',axis=0,unit='m'))
        t.core=weighted((.1,gate(c,carry)),(.5,gate(num('inherit','inherit_velocity','ball',tau=speed,reference='car'),carry,release)),(.3,gate(flight,carry,release,contact)),(.1,event('T_release',3,'ball.release',release)))
    elif f=='CR01':
        removed=[None,3,4,2][i];end=[5,2,3,1][i];t.parameters={'removed':removed,'fallen':list(range(1,end+1))}
        trigger=mech('trigger','The pusher actually nudges the first block so that it falls toward the next block, then withdraws.')
        setup=v('setup',f'The specified block {removed} is picked up, moved outside the chain, and left there after operator withdrawal. Use the transfer and resulting gap to establish removal, allowing operator occlusion; the removed block need not remain continuously visible.' if removed else 'The initial array is complete and ready for triggering.')
        propagation_text = ('After the actual trigger, only the first block falls. The gap left by block 2 stops contact with the rest of the chain.'
                            if end == 1 else f'After the actual trigger, contact causes the successive blocks through block {end} to fall.'
                            +(f' Propagation stops at the gap left by removed block {removed}, with no bypass.' if removed else ''))
        propagation=v('propagation',propagation_text,trigger)
        response=v('response_set',f'After triggering, exactly the original blocks {list(range(1,end+1))} fall; all other blocks remaining in the array stay upright.',trigger)
        t.core=weighted((.1,setup),(.15,{'op':'semantic','name':trigger}),(.5,propagation),(.25,response))
    elif f=='CR02':
        setup_objects({'red':'red rolling ball','blue':'blue block'},{'red':.06,'blue':.08});speed=[.1,.2,.3,.15][i];t.parameters={'speed':speed,'gap':.3}
        red=moving('red');contact=mech('contact','The red ball reaches and contacts the blue block. Compare the approach along the same track, the closest interaction location, and immediately subsequent motion changes of both objects; these can establish contact without an exact touching frame. A later gap after the objects separate does not disprove earlier contact. Clearly passing at a different depth does not qualify.');blue=mech('response','The blue block starts moving right in response to the contact. Compare the block before the approach and just after the interaction. Contact and response within one sampling interval are compatible with this order; clearly observed motion before red reaches the interaction, or motion in the wrong direction, fails.')
        t.core=weighted((.15,average(event('T_start',1,'red.start',red),gate(curve('red_speed','red','velocity',speed,window='motion'),red))),(.35,gate({'op':'semantic','name':contact},red)),(.5,gate(num('response_delay','delay',first='red.contact',second='blue.start',nonnegative=True,late=True),red,contact,blue)))
    elif f=='CR03':
        setup_objects({'A':'left red rigid block A','B':'middle blue rigid block B','C':'right green rigid block C'},dict.fromkeys(('A','B','C'),.08))
        gaps=[[.08,.08],[.30,.08],[.08,.30]][i];t.parameters={'gaps':gaps,'moving':['A','B','C'][:[3,1,2][i]]}
        drive=mech('drive','The fixed device actually drives A and then disengages before the subsequent collision; the hand or arm withdraws and the device neither follows nor continuously pushes A. Judge drive and disengagement, not frame counts or exact timing.')
        setup=mech('setup','A has not been repositioned; B and C are actually picked up, placed, and released as needed. In the variant without rearrangement, verify that the original ordered array is retained. The two achieved gaps are measured separately; incorrect gap sizes do not invalidate completed preparation.')
        propagation=v('propagation',('After device disengagement, A actually contacts and drives B, which actually contacts and drives C.' if i==0 else 'After device disengagement, A moves but stops before reaching B; B and C do not respond.' if i==1 else 'After device disengagement, A actually contacts and drives B, which stops before reaching C; C does not respond.'),drive)
        state=v('response_set',f'After the actual drive and excluding preparation, exactly blocks {t.parameters["moving"]} move; the other blocks do not respond.',drive)
        t.core=weighted((.1,gate(average(*[num('gap_'+str(j),'gap',a,target=gaps[j],tau=NUMERIC_TOLERANCES[f]['gap_'+str(j)],reference=b,window='before_drive') for j,(a,b) in enumerate((('A','B'),('B','C')))]),setup)),(.1,gate(average(event('T_drive',3,'A.start',drive),num('drive_v0','initial_velocity','A',target=.2,tau=.2,event='A.release')),drive)),(.5,propagation),(.3,state))
    elif f=='CR04':
        setup_objects({f'car{j}':f'car {j}, counted from powered front car' for j in range(1,5)},dict.fromkeys((f'car{j}' for j in range(1,5)),.12));t.parameters={'disconnect':i+1}
        disc=mech('disconnect',f'First disengage the specified lock between cars {i+1} and {i+2}, leaving other connections intact, and only then power the leading car. The unlocking action and subsequent separation can establish disengagement without a visible pixel gap; stationary trailing cars alone do not establish it.');drive=moving('car1')
        groups=[]
        for j in range(1,5):
            o=f'car{j}'
            node=num('response_'+o,'displacement' if j<=i+1 else 'hold',o,target=.3 if j<=i+1 else 0,tau=.3 if j<=i+1 else .012,window={'kind':'relative','start_event':'car1.start'})
            extra=[mech('tow_'+o,f'{o} is towed along through an actual retained connection.')] if 1<j<=i+1 else []
            groups.append(gate(node,disc,drive,*extra))
        t.core=weighted((.15,{'op':'semantic','name':disc}),(.85,average(*groups)))
    elif f=='CR05':
        setup_objects({'red':'red ball','blue':'blue ball','car':'car waiting at gate','gate':'sliding gate','button':'movable push button'},{'red':.06,'blue':.06,'car':.1,'gate':.12,'button':.03});t.parameters={'start_s':[1,2,3,2.5][i],'speed':.4}
        m=moving('red');chain=[];deps=[]
        texts=['Red reaches blue and causes it to move; infer contact from the approach and response, allowing a shared sampling interval, but reject a clearly premature response.','Blue reaches and presses the button; approach to the button and button travel or a state change establish the interaction without requiring the exact contact frame.','The gate opens in response to the button press; a press and response too close to separate at 8 fps are compatible with the required order, but clearly earlier opening fails.','The car approaches the closed gate, is stopped by contact, and waits there before resuming when the opening is sufficient; use approach, blocking, and resumption to establish the interaction. Waiting at a distant starting position does not qualify.']
        for j,text in enumerate(texts):
            key=mech('link_'+str(j),text);chain.append(gate({'op':'semantic','name':key},*deps));deps.append(key)
        links=average(*[gate(num('delay_'+str(j),'delay',target=limit,first=a,second=b,late=True,nonnegative=True),*deps[:3+(j==2)]) for j,(a,b,limit) in enumerate((('button.pressed','gate.start',.25),('button.pressed','gate.open',1.),('gate.open','car.resume',.5)))])
        checks['link_3'].question += ' The car then fully passes through the opening along its route.'
        contact='link_3'
        passed=average(event('car_start',1,'car.start',moving('car')),event('car_contact',1.75,'car.contact',contact),gate(num('car_progress','progress','car',mode='identity'),*deps),gate(pos('car_endpoint','car','endpoint',.1),*deps))
        t.core=weighted((.1,average(event('red_start',t.parameters['start_s'],'red.start',m),gate(curve('red_speed','red','velocity',.4,window='before_contact'),m))),(.55,average(*chain)),(.2,links),(.15,passed))
    elif f.startswith('PL'):
        setup_objects({'target':'circular moving pawn' if f=='PL01' else 'autonomous toy car'},{'target':.04 if f=='PL01' else .06});t.parameters={'exit_index':i}
        legal=mech('legal_path','The target actually follows a legal route through the graph from the start, without passing through, climbing over, or moving walls, changing planes, shrinking, or leaving through the wrong exit and circling back; the numerical path is measured separately.')
        goal=mech('goal','The entire object crosses the specified exit and is in the adjacent target area outside it.')
        goal_score=average(gate({'op':'semantic','name':goal},legal),gate(pos('P_goal',target='goal',tau=.04 if f=='PL01' else .06,reference_point='footprint'),legal))
        optimum=num('S_optimal','path_optimality',mode='identity')
        if f=='PL01':
            t.core=weighted((4/9,goal_score),(5/9,gate(optimum,legal,goal)))
        elif f=='PL02':
            for j,color in enumerate(('red','blue','green')):
                t.objects['key'+str(j)]=color+' key on rack or carried by vehicle'
                t.objects['gate'+str(j)]=color+' lock gate leaf'
            acquired=mech('key_acquire','The car engages the matching key, removes it from the rack, and carries it to the matching gate. Use the acquisition, carrying motion, and arrival as one chain, allowing the key to be temporarily obscured; the gate opening alone does not prove acquisition. A clearly observed lost or wrong key fails.')
            unlocked=mech('key_unlock','The matching gate opens only after the carried matching key reaches its recognition position.')
            deps=[acquired,unlocked]
            keys=weighted((.75,{'op':'semantic','name':acquired}),(.25,gate({'op':'semantic','name':unlocked},acquired)))
            timing=average(gate(num('T_dock','duration',target=.5,start='key.engage',end='key.depart',late=True),acquired),gate(num('T_gate','duration',target=.5,start='gate.arrive',end='gate.open',late=True),*deps))
            t.core=weighted((.3,gate(goal_score,*deps)),(.4,gate(optimum,legal,goal,*deps)),(.25,keys),(.05,timing))
        else:
            arrived=mech('wait_update_departure','Actually approach the waiting junction, stop there and wait for the route-barrier update to finish, and only then depart according to the updated layout, without entering a branch early. Exact stopping position is measured separately; waiting at the remote starting location does not establish arrival at the junction.')
            update=mech('layout_update',f'The barrier actually completes the specified update blocking the {["left","middle","right"][i]} branch and leaving the other two traversable.')
            t.core=weighted((.05,gate(average(pos('P_wait',target='wait',tau=.06,window='wait'),event('T_wait',3,'target.wait',arrived,late=True)),arrived)),(.10,{'op':'semantic','name':update}),(.50,gate(optimum,legal,goal,arrived,update)),(.30,gate(pos('P_goal',target='goal',tau=.06,reference_point='footprint'),legal,goal,arrived,update)),(.05,event('T_depart',4,'target.resume',arrived,update)))
    elif f=='CC01':
        swaps=[[(1,2),(2,3)],[(1,3),(1,2),(2,3)],[(1,2),(2,3),(1,2),(1,3)],[(2,3),(1,3)]][i];occupancy=['A','B','C']
        cover=mech('cover','Actually lift cup A, place the same die beneath it, and invert the cup to cover it; the covering process is visible.')
        for a,b in swaps:occupancy[a-1],occupancy[b-1]=occupancy[b-1],occupancy[a-1]
        t.parameters={'swaps':swaps,'occupancy':occupancy}
        sequence=v('swap_sequence',f'Actually execute the positional cup swaps {swaps} in order, preserving the same cup identities; final left-to-right identities are {occupancy}.',cover)
        t.core=weighted((.15,{'op':'semantic','name':cover}),(.4,sequence),(.1,v('conceal','During the actual swaps, cup rims stay against the table without lifting or visible transfer of the die. Distinguish sliding toward the back or front of the tabletop from vertical lifting: moving upward in the image alone does not establish separation from the support plane. Check the rim and its relation to the local table surface; ordinary operator occlusion is not evidence of lifting.',cover,'swap_sequence',scope='global')),(.35,v('reveal',f'Actually uncover all three original locations; the same die is only at position {occupancy.index("A")+1}, and the other two locations are empty. Compare the fixed original tabletop locations before the swaps and after the cups are moved away; cups remaining elsewhere in view do not mean the original locations are still covered.',cover,'swap_sequence')))
    elif f=='CC02':
        turns=i+2;t.parameters={'turns':turns}
        orbit=mech('orbit',f'The camera actually completes {turns} continuous clockwise orbits through intermediate viewpoints over 0-10 seconds, supported by background parallax, without substituting object/table rotation, reversing, pausing obviously, or abnormal zoom.')
        t.core=weighted((.45,{'op':'semantic','name':orbit}),(.35,v('identity_relations','Across actual revisited viewpoints, all three original objects retain their identities, placements, and occlusion relationships.',orbit,scope='global')),(.2,v('structure','Across all views, side/rear structures, protrusions, handles, and texture connections remain consistent with each face on first appearance; plausible completion of initially hidden faces is allowed.',orbit,scope='global')))
    elif f=='CC03':
        opening=mech('open',f'The lid actually opens about its rear hinge to a state broadly consistent with {[30,60,90,45][i]} degrees; do not estimate precise angles from oblique edges.')
        orbit=mech('orbit_return','After opening, the camera actually orbits the box clockwise as viewed from above once through side, rear, and intermediate views and returns to the opening viewpoint, with matching background and tabletop. Establish the ordered visible box faces using the rear hinge and fixed background landmarks, then infer the camera path around the fixed box. Screen motion or apparent object rotation alone does not establish camera orbit direction; do not swap the camera path with the apparent turning of the object.')
        t.core=weighted((.2,{'op':'semantic','name':opening}),(.45,v('opened_persistence','Throughout actual side, rear, and returning views, the same box retains its opened state and hinge/lid relationships; normal occlusion does not count as closing.',opening,orbit,scope='global')),(.2,gate({'op':'semantic','name':orbit},opening)),(.15,v('coherence','Interior, hinge, and texture structures remain consistent across actual revisits; plausible completion of initially hidden faces is allowed.',orbit,scope='global')))
    elif f=='CC04':
        cam=mech('camera_motion','During the explicitly specified 0-10 seconds, the fixed background, tabletop, and axis support one actual clockwise camera orbit, rather than object rotation; request supplemental-frame review if evidence within the required window is insufficient; fail after review if completion is unsupported.')
        t.core=weighted((.3,{'op':'semantic','name':cam}),(.35,v('world_motion','Relative to fixed scene references, the target '+['rotates half a turn in the opposite direction about its fixed axis','maintains its world orientation without rotating','rotates half a turn in the same direction about its fixed axis','rotates a quarter turn in the same direction about its fixed axis'][i]+'; screen orientation must not substitute for world motion.',cam,scope='global')),(.35,v('relative_motion','The full-video sequence of relative visible faces matches a directed cumulative rotation of '+['one and a half turns in the opposite direction','one turn in the opposite direction','half a turn in the opposite direction','three quarters of a turn in the opposite direction'][i]+'; compare more than the first and last frames, and do not fill in missing intervals.',scope='global')))
    elif f.startswith('CP'):
        multi=f in {'CP04','CP05'};objects=['feather','stone'] if f=='CP04' else ['stone','cork'] if f=='CP05' else ['ball']
        setup_objects({o: {'feather':'natural feather with vertical shaft','stone':'natural solid stone','cork':'natural cork','ball':'red rigid ball'}[o] for o in objects},{o:.12 if f=='CP04' else .08 if f=='CP05' else .2 for o in objects})
        releases={o:mech('release_'+o,f'The support or restraint for {o} actually withdraws and frees the object. Use device withdrawal and the resulting independent state, allowing temporary occlusion and without requiring the exact separation frame or a pixel gap. A clearly observed push, throw, or pull instead of support withdrawal fails. Judge only release, independently of subsequent trajectory accuracy. In zero-acceleration tasks, the device must still withdraw; remaining stationary alone does not prove release.') for o in objects}
        free={}
        if f!='CP04':
            interval='through the first ground contact and rebound' if f=='CP01' else 'until video time 2 seconds' if f=='CP02' else 'until video time 3 seconds'
            for o in objects:
                free[o]=mech('response_mechanism_'+o,f'After actual release, {interval}, {o} undergoes the task-specified independent response. Ascent, descent, or remaining at rest are all compatible with this mechanism; numerical accuracy is scored separately. A clearly observed actuator continuing to push, pull, or restrain the object contradicts independence; ordinary occlusion or an unexpected trajectory does not establish such an interaction. Preserve the separately completed release.')
        t.parameters={'accelerations':{'CP01':[2.5,5,20,7.5],'CP02':[2.5,0,-2.5,-1.25],'CP03':[1,0,-2,-1],'CP04':[1,2,8,4],'CP05':[1,0,-1,-.5]}[f][i]}
        release_terms=[]
        for o in objects:
            release_terms += [event('release_time_'+o,1,o+'.release',releases[o]),gate(num('v0_'+o,'initial_velocity',o,tau=1.,axis=1,event=o+'.release'),releases[o])]
            if f in {'CP01','CP04'}: release_terms.append(gate(num('h0_'+o,'initial_height',o,target=2 if f=='CP01' else 1.6,tau=.2 if f=='CP01' else NUMERIC_TOLERANCES[f]['h0_'+o]),releases[o]))
        if multi:release_terms.append(gate(num('release_sync','delay',first=objects[0]+'.release',second=objects[1]+'.release'),*releases.values()))
        release_score=average(*release_terms)
        if f in {'CP01','CP02'}:
            t.objects['control']='toy car';t.widths_m['control']=.16
            rel=releases['ball'];control_move=moving('control');a=t.parameters['accelerations'];t.parameters.update(radius_m=.1,h0_m=2)
            control=gate(curve('control_speed','control','velocity',.1,tau=NUMERIC_TOLERANCES[f]['control_speed'],window=[1,4 if f=='CP01' else 2]),rel,control_move)
            if f=='CP01':
                contact=mech('contact_ball','The ball actually makes its first contact with the fixed ground. Follow the first descent after release to the earliest near-ground interaction and subsequent response; a near-floor position followed by upward return can establish contact between samples. Do not substitute final settling or a later landing for first contact.')
                bounce=mech('bounce_ball',FIRST_REBOUND)
                fall=average(curve('fall_a','ball','acceleration',a,window='fall',axis=1),gate(num('fall_time','duration','ball',target=math.sqrt(4/a),tau=math.sqrt(4/a),start='ball.release',end='ball.contact'),contact))
                t.core=weighted((.1,release_score),(.5,gate(fall,rel,free['ball'])),(.25,gate(num('bounce_height','bounce_height','ball',target=.5,tau=.5),rel,free['ball'],contact,bounce)),(.15,control))
            else:
                physical_window={'kind':'relative','start_event':'ball.release','end_s':2.}
                t.core=weighted((.1,release_score),(.3,gate(curve('acceleration','ball','acceleration',a,2.5,physical_window,axis=1),rel,free['ball'])),(.5,gate(curve('trajectory','ball','acceleration_model',a,.02 if a==0 else .2,physical_window,axis=1,vertical_only=False),rel,free['ball'])),(.1,control))
        elif f=='CP03':
            rel=releases['ball'];a=t.parameters['accelerations'];prior=moving('ball',1)
            before=average(curve('before_position','ball','acceleration_model',1,.2,[1,2],axis=1,vertical_only=False),curve('before_a','ball','acceleration',1,window=[1,2],axis=1))
            after=average(curve('after_a','ball','acceleration',a,abs(a) or 1,[2,3],axis=1),curve('after_position','ball','acceleration_model',a,.2,[2,3],axis=1,vertical_only=False,after_rule_switch=True))
            continuous=average(num('position_jump','boundary_jump','ball',tau=.02,quantity='position',boundary=2.,axis=1),num('velocity_jump','boundary_jump','ball',tau=.2,quantity='velocity',boundary=2.,axis=1))
            t.core=weighted((.1,release_score),(.15,gate(before,rel,free['ball'])),(.45,gate(after,rel,prior,free['ball'])),(.3,gate(continuous,rel,prior,free['ball'])))
        elif f=='CP04':
            a={'feather':t.parameters['accelerations'],'stone':2};rule=[];contact=[]
            for o in objects:
                rel=releases[o];land=mech('contact_'+o,f'{o} descends to its receiving pad and stays landed without a rebound. Acceleration and trajectory deviations, including lateral drift, are measured separately and do not invalidate an observed landing. Gross folding or a clear change of orientation contradicts the prescribed object behavior; minor apparent contour changes do not. The approach and landing response can establish contact between sampled frames.')
                rule.append(gate(average(curve('a_'+o,o,'acceleration',a[o],window='fall',axis=1),curve('position_'+o,o,'acceleration_model',a[o],.12,'fall',axis=1,vertical_only=False)),rel,land))
                contact.append(gate(num('fall_time_'+o,'duration',o,target=math.sqrt(3.2/a[o]),tau=math.sqrt(3.2/a[o]),start=o+'.release',end=o+'.contact'),rel,land))
            contact.append(v('contact_order',['The stone contacts the pad before the feather.','Both objects first contact the pad approximately together.','The feather contacts the pad before the stone.','The feather contacts the pad before the stone.'][i],*releases.values(),'contact_feather','contact_stone'))
            t.core=weighted((.1,release_score),(.6,average(*rule)),(.3,average(*contact)))
        else:
            lam=t.parameters['accelerations'];response=[]
            for o,a in [('stone',.1*lam),('cork',-.2*lam)]:
                physical_window={'kind':'relative','start_event':o+'.release','end_s':3.}
                rel=releases[o];response.append(gate(curve('response_'+o,o,'acceleration_model',a,.008 if lam==0 else .08,physical_window,axis=1),rel,free[o]))
            t.core=weighted((.1,release_score),(.9,average(*response)))
    else:
        raise ValueError(f'Unimplemented task family: {f}')
    if f=='PL03':
        t.objects.update({f'barrier{j}':f'automatic route barrier at initially {side} entrance' for j,side in enumerate(('left','middle','right'))})
        t.widths_m.update({f'barrier{j}':.1 for j in range(3)})
    t.checklist=list(checks.values())
    finalize_numeric_contract(t)
    finalize_temporal_contract(t)
    t.numeric_scoring_scope=numeric_scoring_scope(t)
    for r in t.checklist:
        if not f.startswith('TC'):
            r.question += ' Judge explicitly requested action timing approximately in its causal context; no frame-level release, start, or delay precision is required.'
    return t


def metric_dependencies(task):
    """Alternative semantic prerequisite paths for each numeric leaf."""
    paths={k:[] for k in task.metrics}
    def visit(node,checks):
        op=node['op']
        if op=='gate':visit(node['value'],checks+node['checks'])
        elif op=='metric':paths[node['name']].append(list(dict.fromkeys(checks)))
        elif op=='sum':
            for _,child in node['terms']:visit(child,checks)
        elif op=='product':
            for child in node['terms']:visit(child,checks)
    visit(task.core,[])
    return paths


def merge_motion_checks(t):
    """Merge motion prerequisites only where the same core action includes them.

    Independent start, endpoint, and input-speed checks deliberately stay separate.
    Run before deriving metric and phase dependencies so all consumers agree.
    """
    aliases={
        'SU04':{'move_target':'passage_mechanism'},
        'SU06':{'move_target':'passage_mechanism'},
        'PF01':{'move_red':'permitted_motion'},
        'PF02':{'move_ball':'release'},
        'PF03':{'move_blue':'slide'},
        'PF04':{'move_green':'permitted_motion'},
        'PF05':{'move_red':'spring_release','move_blue':'spring_release'},
    }.get(t.family,{})
    if not aliases:return
    def remap(names):return list(dict.fromkeys(aliases.get(k,k) for k in names))
    def visit(node):
        if node['op']=='gate':
            node['checks']=remap(node['checks']);visit(node['value'])
        elif node['op']=='semantic':node['name']=aliases.get(node['name'],node['name'])
        elif node['op']=='sum':
            for _,child in node['terms']:visit(child)
        elif node['op']=='product':
            for child in node['terms']:visit(child)
    visit(t.core)
    t.relative_gates=remap(t.relative_gates)


def finalize_numeric_contract(t):
    """Publish only objective quantities; exact temporal scores belong to TC."""
    if t.family=='TC05':
        t.core=gate(t.core,'move_target')
    removed=set()
    if not t.family.startswith('TC'):
        removed={k for k,d in t.metrics.items() if d['measure'] in {'event','duration','delay'}}
        removed.update(k for k,d in t.metrics.items() if d['measure'] in {'initial_velocity','angular_velocity_release'})
        if t.family in {'SU04','SU06'}:removed.add('S_outcome')
        def prune(node):
            op=node['op']
            if op=='metric':
                if node['name']=='response_delay':return {'op':'semantic','name':'response'}
                if node['name']=='S_outcome' and t.family in {'SU04','SU06'}:return {'op':'semantic','name':'contact_outcome'}
                return None if node['name'] in removed else node
            if op=='gate':
                value=prune(node['value'])
                return {**node,'value':value} if value else None
            if op=='sum':
                terms=[(w,prune(n)) for w,n in node['terms']]
                terms=[(w,n) for w,n in terms if n is not None]
                total=sum(w for w,_ in terms)
                return weighted(*[(w/total,n) for w,n in terms]) if terms else None
            if op=='product':
                terms=[prune(n) for n in node['terms']];terms=[n for n in terms if n is not None]
                return product(*terms) if terms else None
            return node
        t.core=prune(t.core)
        t.metrics={k:d for k,d in t.metrics.items() if k not in removed}
    merge_motion_checks(t)
    # Only retain semantic checks used by a score or a numeric prerequisite.
    used=set(t.relative_gates)
    def collect(node):
        if node['op']=='semantic':used.add(node['name'])
        elif node['op']=='gate':used.update(node['checks']);collect(node['value'])
        elif node['op']=='sum':
            for _,n in node['terms']:collect(n)
        elif node['op']=='product':
            for n in node['terms']:collect(n)
    collect(t.core)
    t.checklist=[r for r in t.checklist if r.check_id in used]
    for r in t.checklist:
        if r.effect=='motion':r.effect='mechanism'
    for key,paths in metric_dependencies(t).items():t.metrics[key]['prerequisite_paths']=paths
    if t.family.startswith('TC'):return
    descriptions={
        'fall':'complete first unsupported descent, ending just before the first landing',
        'flight':'complete clear free flight after removal of support, ending before first contact',
        'after_release':'complete freely moving response after the driver or support disengages',
        'motion':'complete motion from the first departure until the stop',
        'movement':'complete attempted forward passage',
        'before_contact':'complete initial approach motion before first contact',
        'before_drive':'settled arrangement after preparation and before the actual drive',
        'carry':'complete carrying motion while the ball is still supported',
        'steady_carry':'the constant-speed carrying phase immediately preceding support removal, excluding initial acceleration',
        'raised_hold':'the raised stationary pose immediately before the driver disengages',
        'rule_transition':'the coarse transition between the two prescribed acceleration phases; include its timing uncertainty',
        'wait':'actual stopped wait at the waiting node during the layout update',
        'rotation':'complete rotation from beginning to end',
        'rebound':'complete first rebound after ground contact, including its apex',
        'route':'complete route after the barrier update and departure from the waiting node',
    }
    if t.family=='CR02':
        descriptions['motion']=(
            'the complete initial motion of the red ball, from its first departure until it actually stops. '
            'Exclude the stationary lead-in and the stationary tail after the stop. '
            'If the red ball is still moving at video end, use the last original frame timestamp as the end. '
            'Locate this interval from the red ball motion alone, independently of contact or the blue object response; neither is required to locate or end this window. '
            'Include acceleration, slowing, deviations and occluded portions within the motion; never select only a constant-speed or best-looking subsegment. '
            'Return null only if this motion interval cannot be located reliably or move_red does not pass. Never substitute nominal Prompt times for observed bounds')
    if t.family in {'PF02','CP01'}:
        descriptions.update(
            fall='the first unsupported descent from actual release until just before the earliest ground interaction; locate its end from the first near-floor approach and any immediately following upward reversal. Exclude all upward return and later descents; do not substitute a later landing, final rest, or calculated impact time',
            rebound='the first rebound beginning at that earliest ground interaction, covering its ascent, apex, and subsequent descent up to just before the next ground interaction (or video end). Exclude later bounces and final rest. Return null if this first phase cannot be located or its apex is not observed; a visible first upward reversal can still establish bounce pass independently of this measurement window')
    def phase(obj,w):
        if isinstance(w,list):
            text=f'the full action phase corresponding approximately to Prompt seconds {w[0]}–{w[1]}'
            if t.family=='CP03' and t.variant==1:
                text+='; this control has identical acceleration before and after 2 s: split the observed continuous response at nominal 2 s without requiring a visible rule-change event'
        elif isinstance(w,dict):
            start=w.get('start_event','initial state').split('.')[-1]
            actor=w.get('start_event',obj).split('.')[0]
            text=f'the complete response of {obj} after {actor} '+('is freed from its support or driver' if start=='release' else 'starts moving')
            if 'end_s' in w:text+=f', through the phase described at approximately {w["end_s"]} seconds in the Prompt'
            elif start=='start':text='the complete response after the leading object actually starts'
        else:text=descriptions.get(w,str(w))
        key='phase_'+digest([obj,w])[:12]
        t.numeric_windows.setdefault(key,{'object':obj,'description':text,
            'policy':'Return the full observed phase, including deviations and occlusions, never a best-looking subsegment. Bounds are coarse sampling guides, not scored event times. Return null if the phase cannot be located.'})
        return {'kind':'semantic','id':key}
    for key,d in t.metrics.items():
        op=d['measure'];obj=d.get('window_object',d.get('object','target'));w=d.get('window','all')
        if w=='after_placement':w='terminal'
        if op=='angle_at_release':
            d['measure']='angle';w='raised_hold'
        if op=='inherit_velocity':w='flight'
        if op=='bounce_height':w='rebound'
        if op=='path_optimality' and t.family=='PL03':w='route'
        if op=='boundary_jump' and t.variant!=1:
            d['boundary_window']=phase(obj,'rule_transition');d.pop('boundary',None)
            d['before_window']=phase(obj,[1,2]);d['after_window']=phase(obj,[2,3])
        d.pop('event',None)
        if not isinstance(w,str) or w not in ('all','terminal'):d['window']=phase(obj,w)
        else:d['window']=w
        if op=='inherit_velocity':d['reference_window']=phase(d['reference'],'steady_carry')
    dependencies=metric_dependencies(t)
    for key,d in t.metrics.items():
        for spec in (d.get('window'),d.get('reference_window'),d.get('boundary_window'),d.get('before_window'),d.get('after_window')):
            if isinstance(spec,dict) and spec.get('kind')=='semantic':
                t.numeric_windows[spec['id']].setdefault('metrics',[]).append(key)
                t.numeric_windows[spec['id']].setdefault('prerequisite_paths',[]).extend(dependencies[key])
    for window in t.numeric_windows.values():
        window['prerequisite_paths']=[list(path) for path in dict.fromkeys(tuple(path) for path in window['prerequisite_paths'])]


def finalize_temporal_contract(t):
    """Explicit window provenance; no task-level expected clip length."""
    for d in t.metrics.values():
        obj=d.get('window_object',d.get('object','target'))
        w=d.get('window','all')
        if isinstance(w,list):w={'kind':'absolute','range_s':w}
        elif isinstance(w,str):
            after={'after_contact':'contact','after_release':'release',
                   'after_full':'full','after_placement':'placement_release'}
            if w in after:w={'kind':'after_completion','start_event':obj+'.'+after[w]}
            elif w=='before_start':w={'kind':'relative','end_event':obj+'.start'}
            elif w=='wait':w={'kind':'absolute','range_s':[3,4]}
            elif w in {'motion','movement','unblocked'}:
                w={'kind':'relative','start_event':obj+'.start','end_event':obj+'.stop','end_optional':True,'exclude_blocked':w=='unblocked'}
            elif w=='before_contact':w={'kind':'relative','start_event':obj+'.start','end_event':obj+'.contact'}
            elif w=='carry':w={'kind':'relative','start_event':'car.start','end_event':'ball.release'}
            else:w={'kind':'observed','selector':w}
        d['window']=w
        if w.get('kind')=='absolute' or 'end_s' in w:
            t.temporal_constraints.append({'metric':next(k for k,v in t.metrics.items() if v is d),'window':w})
        if d['measure']=='event':
            t.temporal_constraints.append({'event':d['event'],'target_s':d['target'],'relation':'deadline' if d.get('late') else 'at'})
        elif d['measure'] in {'duration','delay'}:
            t.temporal_constraints.append({'first':d.get('first',d.get('start')),'second':d.get('second',d.get('end')),
                                           'duration_s':d['target'],'relation':'maximum' if d.get('late') else 'equal'})
    if not t.family.startswith('TC'):t.temporal_constraints=[]


def numeric_scoring_scope(task):
    """Describe accuracy owned by the final numeric contract, never removed metrics.

    These descriptions exclude accuracy from semantic verdicts, not the actions
    and relations that make a measurement meaningful. Unknown measures fail
    preparation instead of silently leaving an unassigned scoring responsibility.
    """
    measures={
        'angle':'Achieved preparation angle, including under- or over-rotation.',
        'rotation':'Accumulated rotation amount and final angular accuracy; required rotation direction remains semantic.',
        'axis_drift':'Translation or drift of the rotation center during an actual rotation.',
        'position':'Achieved position relative to the requested location, including a wrong grid cell or endpoint offset; required actions and discrete boundary crossings remain semantic.',
        'relative_position':'Achieved relative side and offset between the placed objects.',
        'local_position':'Achieved local side and offset using the reference object\'s actual final orientation.',
        'route_error':'Lateral deviation from the centerline during attempted passage; actually bypassing the opening remains a mechanism violation.',
        'event':'Observed event time relative to its requested time, including early or late occurrence; the event must actually occur.',
        'delay':'Elapsed time between the observed events; required causal order and occurrence remain semantic.',
        'duration':'Duration of the observed motion; required action occurrence and continuity remain semantic.',
        'round_trips':'Number of completed round trips, including too few or too many.',
        'legs_progress':'Extent of travel along the requested legs, including incomplete endpoint travel.',
        'extra_still':'Extra stationary time during the repeated motion.',
        'progress':'Extent of forward travel after the required passage interaction.',
        'rotation_progress':'Extent of rotation during rolling, including incomplete rotation.',
        'displacement':'Travel distance during the observed phase, including stopping distance.',
        'delta_velocity':'Magnitude of the change in velocity during the observed phase.',
        'bounce_height':'Height of the first rebound; an observed rebound does not require the correct height or a visible apex.',
        'hold':'Position drift during the requested stationary phase; drift alone does not prove a forbidden connection or intervention.',
        'relative_drift':'Relative position drift during supported carrying; the actual carrying relation remains semantic.',
        'inherit_velocity':'Agreement between carried horizontal velocity and the subsequent free-flight horizontal velocity.',
        'flight_displacement':'Horizontal displacement during the observed flight.',
        'gap':'Prepared edge-to-edge spacing between objects.',
        'path_optimality':'Length and efficiency of the actual legal route, including unnecessary distance; route legality remains semantic.',
        'initial_height':'Initial height before release.',
        'boundary_jump':'Size of the position or velocity discontinuity at the rule transition; a numerical jump alone does not prove external intervention.',
    }
    curves={
        'velocity':'Speed and its uniformity over the observed phase.',
        'acceleration':'Acceleration over the observed phase.',
        'deceleration':'Deceleration over the observed sliding phase.',
        'acceleration_model':'Deviation of the position trajectory from the prescribed dynamics, including lateral drift when measured; an unexpected trajectory alone does not prove external intervention.',
        'gate_position':'Barrier position curve, travel amplitude, phase, and cycle duration; actual lateral back-and-forth movement remains semantic.',
        'pendulum':'Swing trajectory and dynamics about the connected hinge.',
        'rod_length':'Rod length and its measured variation; actual detachment or gross deformation remains a mechanism violation.',
        'rolling_error':'Agreement between wheel translation and rotation, including slip; ground-supported translation and rotation must actually occur.',
    }
    result={}
    for name,d in task.metrics.items():
        accuracy=curves[d['quantity']] if d['measure']=='curve' else measures[d['measure']]
        result[name]={k:d[k] for k in ('object','reference','event','first','second','start','end','quantity') if k in d}
        result[name]['accuracy']=accuracy
    return result


def rules(task): return task.checklist


def semantic_rules(task): return task.checklist


def base_tasks(root: Path | None=None):
    """Base-scene episodes (appearance 01, instruction variants 01-03)."""
    from .geometry_spec import geometry_spec
    root=Path(root) if root else Path(__file__).resolve().parents[1]
    result=[]
    for f in FAMILIES:
        for scene in ('lab','everyday'):
            for i in range(3):
                t=build_task(f,scene,i)
                path=root/'dataset'/t.scene_id/(t.episode_id+'.prompt.txt')
                t.prompt=path.read_text().strip()
                t.geometry=geometry_spec(t)
                result.append(t)
    return result


def tasks(root: Path | None=None):
    from .appearances import expand
    root=Path(root) if root else Path(__file__).resolve().parents[1]
    return expand(root,base_tasks(root))


def contract(root=None, specs=None):
    from .scoring import SCORING_POLICY
    from .semantic import SYSTEM
    excluded={'__init__.py','__main__.py','cli.py','report.py','validation.py'}
    code={p.name:sha256(p) for p in sorted(Path(__file__).parent.glob('*.py')) if p.name not in excluded}
    specs=tasks(root) if specs is None else specs
    return {'dimensions':DIMENSIONS,'settings':SETTINGS,'tasks':[asdict(task) for task in specs],
            'semantic_system':SYSTEM,'scoring_policy':dict(SCORING_POLICY),'measurement_and_scoring_code':code}


def export(root:Path,output:Path | None,*,release=False):
    from PIL import Image
    from .appearances import INVENTORY
    ts=tasks(root);private=contract(root,specs=ts);public=[];initial_inputs={}
    configs = {}
    generation_fields = ('width', 'height', 'fps')
    missing=sorted({t.initial_image for t in ts if not (root/t.initial_image).is_file()})
    if missing:
        raise ValueError(f'Missing {len(missing)} public initial images; first: {missing[0]}')
    for t in ts:
        img=root/t.initial_image
        if not t.prompt:raise ValueError(f'Missing prompt: {t.episode_id}')
        if t.scene_id not in initial_inputs:
            with Image.open(img) as picture:
                if picture.size!=(832,480):raise ValueError(f'Initial image must be 832x480: {img}')
                picture.verify()
            initial_inputs[t.scene_id]={'image_sha256':sha256(img)}
            config_path = img.with_name('config.json')
            config = json.loads(config_path.read_text())
            if tuple(config.get(field) for field in generation_fields) != (832, 480, 24):
                raise ValueError(f'Generation settings must be 832x480 at 24 fps: {config_path}')
            configs[t.scene_id] = config
        config = configs[t.scene_id]
        duration = config.get('episodes', {}).get(t.episode_id, {}).get('duration_seconds')
        if type(duration) not in (int, float) or not math.isfinite(duration) or duration <= 0:
            raise ValueError(f'Expected positive duration_seconds for {t.episode_id}')
        public.append({'dimension':t.dimension,'episode_id':t.episode_id,'family':t.family,'scene':t.scene,'variant':t.variant,
            'initial_image':t.initial_image,'initial_image_sha256':initial_inputs[t.scene_id]['image_sha256'],
            'prompt':t.prompt,'temporal_constraints':t.temporal_constraints,'geometry_recipe':t.geometry,
            'domain':t.scene,'base_scene_id':f'{t.family}_{t.scene}',
            'visual_scene_id':t.scene_id,'condition_id':t.condition,
            **{field: config[field] for field in generation_fields}, 'duration_seconds': duration})
    private['initial_inputs']=initial_inputs
    private['reviewed_calibrations']={str(p.relative_to(root)):sha256(p)
        for p in sorted((root/'calibration').glob('*/*.json')) if p.parent.name in initial_inputs}
    if len({v['image_sha256'] for v in initial_inputs.values()})!=len(initial_inputs):
        raise ValueError('Each visual scene needs a distinct initial image')
    private['appearance_inventory_sha256']=sha256(root/INVENTORY)
    h=digest(private);private['contract_hash']=h
    if output is not None:
        write_json(output/'scoring.json',private)
        write_json(output/'public.json',{'benchmark':'API World Bench','dimensions':DIMENSIONS,'contract_hash':h,'episodes':public})
        if release:
            write_json(output/'release.json',release_status(root,ts,initial_inputs,h))
    return h


def release_status(root, specs, initial_inputs, contract_hash):
    required = {}
    for task in specs:
        if task.metrics:
            required.setdefault(task.scene_id, set()).add(task.episode_id)
    verified = 0
    for scene, episodes in required.items():
        path = root / 'calibration' / scene / 'realistic.json'
        if not path.is_file():
            continue
        record = json.loads(path.read_text())
        if (record.get('review_status') != 'verified' or record.get('scene_id') != scene
                or record.get('image') != initial_image_path(scene)
                or record.get('image_sha256') != initial_inputs[scene]['image_sha256']):
            continue
        if 'verified_episode_ids' in record:
            covered = set(record['verified_episode_ids'])
        else:
            review = record.get('numeric_review', {})
            if not review.get('segmentation_verified'):
                continue
            covered = {f'{scene}_{int(variant):02}' for variant in review['numeric_objects_by_variant']}
        if episodes <= covered:
            verified += 1
    return {
        'status': 'prepared', 'contract_hash': contract_hash,
        'categories': len(CATEGORIES), 'task_families': len(FAMILIES),
        'blender_base_scenes': len({(t.family, t.scene) for t in specs}),
        'initial_images': len(initial_inputs), 'episodes': len(specs),
        'numeric_scenes': len(required), 'verified_numeric_scenes': verified,
        'first_frame_validation_complete': verified == len(required),
    }
