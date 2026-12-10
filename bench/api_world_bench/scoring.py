"""Semantic milestones and independent numerical accuracy."""
from __future__ import annotations

from collections import defaultdict

from .core import B, Check, Measurement, Metric
from .milestones import milestone_score, task_rubric
from .specs import CATEGORIES, DIMENSIONS, FAMILIES, Task, rules, semantic_rules, tasks


SCORING_POLICY = {
    'method': 'semantic_steps_and_ungated_numeric',
    'mixed_semantic_weight': .3,
    'mixed_numeric_weight': .7,
}

FOCUS_OVERRIDES = {
    ('PL02', 'S_optimal'): 'goal',
    ('PL03', 'S_optimal'): 'legal_path',
    ('PL03', 'P_goal'): 'goal',
}


def mean_scores(values):
    if not values or any(value is None for value in values):return None
    return sum(values)/len(values)


def semantic(check):
    if check.verdict not in {'pass','fail',None}:raise ValueError('Invalid semantic verdict')
    if check.error or check.verdict is None:return None
    return 100. if check.verdict=='pass' else 0.


def evaluate_node(node, measurement, trace=None, path='K'):
    op=node['op']
    if op=='metric':value=measurement.metrics.get(node['name'],Metric(node['name'])).score()
    elif op=='semantic':value=semantic(measurement.checks.get(node['name'],Check(node['name'])))
    elif op=='sum':
        terms=[(w,evaluate_node(n,measurement,trace,f'{path}.{i}')) for i,(w,n) in enumerate(node['terms'])]
        value=None if any(v is None for _,v in terms) else sum(w*v for w,v in terms)
    elif op=='product':
        values=[evaluate_node(n,measurement,trace,f'{path}.{i}') for i,n in enumerate(node['terms'])]
        value=100.
        for v in values:value=None if v is None or value is None else value*v/100
    elif op=='gate':
        value=evaluate_node(node['value'],measurement,trace,path+'.value')
        for name in node['checks']:
            state=semantic(measurement.checks.get(name,Check(name)))
            value=None if state is None or value is None else value*state/100
    else:raise ValueError(f'Unknown score operation: {op}')
    if trace is not None:trace[path]={'expression':node,'score':value}
    return value


def numeric_expression(node):
    """Keep each numerical group and its relative weights as declared by the task."""
    op = node['op']
    if op == 'metric':
        return node
    if op == 'semantic':
        return None
    if op == 'gate':
        return numeric_expression(node['value'])
    if op == 'sum':
        present = [(weight, value) for weight, child in node['terms']
                   if (value := numeric_expression(child)) is not None]
        total = sum(weight for weight, _ in present)
        return {'op': 'sum', 'terms': [(weight / total, value) for weight, value in present]} if present else None
    if op == 'product':
        present = [value for child in node['terms'] if (value := numeric_expression(child)) is not None]
        return {'op': 'product', 'terms': present} if present else None
    raise ValueError(f'Unknown score operation: {op}')


def branches(node, weight=1.):
    op = node['op']
    if op == 'sum':
        for fraction, child in node['terms']:
            yield from branches(child, weight * fraction)
    elif op == 'gate':
        yield from branches(node['value'], weight)
    else:
        yield weight, node


def names(node, kind):
    op = node['op']
    if op == kind:
        yield node['name']
    elif op == 'product':
        for child in node['terms']:
            yield from names(child, kind)
    elif op == 'gate':
        yield from names(node['value'], kind)
    elif op == 'sum':
        for _, term in node['terms']:
            yield from names(term, kind)


def focus_check(task, name):
    family = task.family
    custom = FOCUS_OVERRIDES.get((family, name))
    if custom:
        return custom
    if family == 'CR04' and name.startswith('response_car'):
        car = int(name[-1])
        if car > task.parameters['disconnect']:
            return 'disconnect'
    ends = {path[-1] for path in task.metrics[name]['prerequisite_paths']}
    if len(ends) != 1:
        raise ValueError(f'No unique semantic focus for {task.episode_id}/{name}')
    return ends.pop()


def semantic_weights(task):
    """Map the original subitem weights onto their corresponding action scores."""
    for weight, node in branches(task.core):
        checks = tuple(dict.fromkeys(names(node, 'semantic')))
        if not checks:
            checks = tuple(dict.fromkeys(focus_check(task, name) for name in names(node, 'metric')))
        if not checks:
            raise ValueError(f'Missing action criteria for {task.episode_id}')
        mix = None
        if task.family == 'TC04' and checks == ('priority_crossing',) and node['op'] == 'semantic':
            mix = ('common_departure', .2)
        if task.family == 'CR03' and checks == ('propagation',):
            mix = ('drive', .2)
        if mix:
            precondition, share = mix
            yield weight * share, (precondition,)
            yield weight * (1 - share), checks
        else:
            yield weight, checks


def semantic_total(task, check_scores):
    total = 0.
    for weight, checks in semantic_weights(task):
        score = mean_scores([check_scores[check] for check in checks])
        if score is None:
            return None
        total += weight * score
    return total


def ratio_score(a,b,sa,sb,target):
    if sa!='valid' or sb!='valid':return 0.
    if a.relative_value is None or b.relative_value is None:return 0.
    if a.relative_value<=0 or b.relative_value<=0:return 0.
    return B(b.relative_value/a.relative_value,target)


def relative_state(_task,m):
    if m.status=='invalid_submission' or m.relative_status!='measured':return 'invalid'
    return 'valid'


def score_all(measurements:dict[str,Measurement],specs:list[Task]|None=None,selected=None):
    specs=tasks() if specs is None else specs
    known={t.episode_id for t in specs}
    if set(measurements)-known:raise ValueError('Unknown observation episode IDs')
    if selected is not None and (not selected or set(selected)-known):raise ValueError('Invalid diagnostic selection')
    ms={t.episode_id:measurements.get(t.episode_id,Measurement(t.episode_id,status='invalid_submission',errors=['Video missing'])) for t in specs}
    if selected is None:selected={k for k,m in ms.items() if m.status!='not_evaluated'}
    selected=set(selected);complete=selected==known
    numeric_failed={k for k,m in ms.items() if m.status!='invalid_submission' and (
        m.status=='evaluator_error' or m.errors or any(v.status=='evaluator_error' for v in m.metrics.values()))}
    numeric_pending={k for k,m in ms.items() if m.status!='invalid_submission' and (
        m.status in {'pending','pending_numeric','not_evaluated'} or any(v.status=='pending' for v in m.metrics.values()))}
    semantic_failed={k for k,m in ms.items() if m.status!='invalid_submission' and any(c.error for c in m.checks.values())}
    semantic_pending={t.episode_id for t in specs if ms[t.episode_id].status!='invalid_submission' and (
        ms[t.episode_id].status=='pending_semantic' or
        any(ms[t.episode_id].checks.get(r.check_id,Check(r.check_id)).verdict is None for r in rules(t)))}
    groups={f'{f}_{scene}':[] for f in ('PF01','PF02','PF03','PF04') for scene in ('lab','everyday')}
    for t in specs:
        if t.family in {'PF01','PF02','PF03','PF04'}:
            groups.setdefault(t.scene_id,[]).append(t)
    for group in groups.values():
        ids={t.episode_id for t in group}
        if ids&numeric_failed:numeric_failed|=ids
        if ids&selected and ids&numeric_pending:numeric_pending|=ids
    numeric_blocked=numeric_failed|numeric_pending
    failed=numeric_failed|semantic_failed
    pending=numeric_pending|semantic_pending
    blocked=failed|pending
    relative={};pairs={}
    for scene_id,group in groups.items():
        values={t.episode_id:defaultdict(list) for t in group}
        group_pairs={}
        for i,a in enumerate(group):
            for b in group[i+1:]:
                condition_a,condition_b=a.condition,b.condition
                if condition_a==condition_b:continue
                ma,mb=ms[a.episode_id],ms[b.episode_id]
                value=None if {a.episode_id,b.episode_id}&numeric_blocked else ratio_score(
                    ma,mb,relative_state(a,ma),relative_state(b,mb),b.relative_target/a.relative_target)
                values[a.episode_id][condition_b].append(value)
                values[b.episode_id][condition_a].append(value)
                group_pairs[f'{a.episode_id}:{b.episode_id}']=value
        for key,rows in values.items():
            relative[key]=mean_scores([mean_scores(r) for r in rows.values()]) if len(rows)>=2 else 0.
        pairs[scene_id]=group_pairs
    episodes={};scores={}
    for t in specs:
        eid=t.episode_id
        m=ms[eid];trace={}
        rubric=task_rubric(t)
        check_scores={name:milestone_score(spec,m.checks.get(name,Check(name))) for name,spec in rubric.items()}
        semantic_score=semantic_total(t,check_scores) if rubric else None
        expression=numeric_expression(t.core)
        k0=evaluate_node(expression,m,trace,'numeric') if expression is not None and eid not in numeric_blocked else None
        has_relative=t.relative_target is not None
        r=None;rf=1.
        if t.family in {'PF01','PF02','PF03','PF04'}:r=relative[t.episode_id]
        elif t.family=='PF05':
            r=B(m.relative_value,t.relative_target) if relative_state(t,m)=='valid' and m.relative_value is not None else 0.
        if has_relative:rf=None if r is None else .9+.001*r
        if eid in numeric_blocked:r=rf=None
        numeric_score=None if k0 is None or rf is None else k0*rf
        if m.status=='invalid_submission':
            semantic_score=0. if rubric else None
            numeric_score=0. if expression is not None else None
            core=0.
        elif eid in blocked:
            core=None
        elif expression is None:
            core=semantic_score
        elif not rubric:
            core=numeric_score
        else:
            core=(SCORING_POLICY['mixed_semantic_weight']*semantic_score+
                  SCORING_POLICY['mixed_numeric_weight']*numeric_score)
        scores[t.episode_id]=core
        penalties=[]
        for rule in rules(t):
            c=m.checks.get(rule.check_id,Check(rule.check_id))
            if c.verdict=='fail':penalties.append({'check_id':c.check_id,'effect':rule.effect,'verdict':c.verdict,'evidence':c.evidence,'reason':c.reason})
        episodes[t.episode_id]={'family':t.family,'scene':t.scene,'variant':t.variant,'status':m.status,
            'score_status':'evaluation_failed' if t.episode_id in failed else 'pending' if t.episode_id in pending else 'determinate',
            'score':round(core,1) if core is not None else None,
            'K0':k0 if has_relative else None,'K':core,'R':r,'F_relative':rf,
            'semantic_score':semantic_score,'numeric_score':numeric_score,
            'capabilities':{rule.check_id:{'question':rule.question,'scope':rule.scope,'window_s':rule.window_s,
                'milestones':rubric[rule.check_id],'semantic_score':check_scores[rule.check_id],
                **vars(m.checks.get(rule.check_id,Check(rule.check_id)))} for rule in semantic_rules(t)},
            'core_expression':t.core,'components':trace,'metric_definitions':t.metrics,
            'penalties':penalties,'measurement':m.to_dict()}
        if has_relative:episodes[t.episode_id]['A_phys']=k0
        episodes[t.episode_id].update(visual_scene_id=t.scene_id,condition_id=t.condition)
    ts=[t for t in specs if t.episode_id in selected]
    def aggregate(ids):return mean_scores([scores[k] for k in ids])
    def grouped(group):
        families={f:aggregate([t.episode_id for t in group if t.family==f]) for f in FAMILIES}
        categories={c:mean_scores([families[f] for f in FAMILIES if f.startswith(c) and any(t.family==f for t in group)]) for c in CATEGORIES}
        combined=mean_scores([categories[c] for c in CATEGORIES if any(t.family.startswith(c) for t in group)])
        return families,categories,combined
    def publish(value):return round(value,1) if value is not None else None
    def publish_map(values):return {k:publish(v) for k,v in values.items()}
    families,categories,combined=grouped(ts)
    scenes={}
    for scene in ('lab','everyday'):
        fs,cs,total=grouped([t for t in ts if t.scene==scene])
        scenes[scene]={'families':publish_map(fs),'categories':publish_map(cs),'overall':publish(total) if complete else None}
    numeric=[ms[t.episode_id].metrics.get(k,Metric(k)) for t in ts for k in t.metrics]
    checks=[ms[t.episode_id].checks.get(r.check_id,Check(r.check_id)) for t in ts for r in semantic_rules(t)]
    errors=[{'episode_id':t.episode_id,'check_id':c.check_id,'error':c.error} for t in ts for c in ms[t.episode_id].checks.values() if c.error]
    evaluation_status='evaluation_failed' if selected&failed else 'pending' if selected&pending else 'completed'
    result={'benchmark':'API World Bench','dimensions':DIMENSIONS,'benchmark_scope':'complete' if complete else 'diagnostic_subset','selected_episodes':sorted(selected),
        'evaluation_status':evaluation_status,'score_method':SCORING_POLICY['method'],'scoring_policy':dict(SCORING_POLICY),
        'episodes':episodes,'pairs':pairs,'families':publish_map(families),'categories':publish_map(categories),'scenes':scenes,
        'overall':publish(combined) if complete else None,'subset_score':publish(combined) if not complete else None,
        'coverage':{'numeric_measurable':sum(m.status=='measured' for m in numeric),'numeric_total':len(numeric),
                    'calibration_objects':sum(len(ms[t.episode_id].calibration.get('by_object',{})) for t in ts),
                    'calibrated_object_axes':{axis:sum(axis in c.get('axes',[]) and c.get('status')=='measured' for t in ts for c in ms[t.episode_id].calibration.get('by_object',{}).values()) for axis in ('x','y')},
                    'numeric_failed':sum(m.status=='fail' for m in numeric),
                    'numeric_skipped_fail':sum(m.status=='skipped_semantic_fail' for m in numeric),
                    'numeric_rule_zero':sum(m.status=='missing_event' for m in numeric),
                    'semantic_determined':sum(c.verdict in {'pass','fail'} and not c.error for c in checks),'semantic_total':len(checks),
                    'episodes_determined':sum(episodes[k]['score_status']=='determinate' for k in selected),'episodes_total':len(selected),
                    'evaluator_failed_episodes':len(selected&failed),'pending_episodes':len(selected&(pending-failed))},
        'service_errors':errors,'interpretation':(
            f"Mixed tasks use {SCORING_POLICY['mixed_semantic_weight']:.0%} semantic milestone credit "
            f"and {SCORING_POLICY['mixed_numeric_weight']:.0%} numerical accuracy. "
            "Semantic-only tasks use milestone credit. Unmeasurable numerical items score zero. "
            "Published scores are rounded to one decimal. The seven categories have equal weight.")}
    appearances=defaultdict(list)
    for task in ts:
        if task.is_base_episode or task.variant>3:continue
        baseline=f'{task.family}_{task.scene}_{task.variant:02}'
        if baseline not in selected:continue
        # A fourth instruction changes the relative physics comparisons. Compare
        # the unadjusted physical score to isolate the shared instruction.
        value_key='K0' if task.family in {'PF01','PF02','PF03','PF04'} else 'K'
        a,b=[episodes[key][value_key] for key in (baseline,task.episode_id)]
        appearances[task.scene_id].append(b-a if a is not None and b is not None else None)
    if appearances:
        result['appearance_deltas']={scene:publish(mean_scores(deltas)) for scene,deltas in appearances.items()}
    return result
