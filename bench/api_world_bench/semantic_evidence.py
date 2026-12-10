"""Brief semantic evidence and requested consecutive original frames."""
from __future__ import annotations

import math
import numpy as np



INITIAL_POLICY = """Keep each answer brief: for each check return check_id, verdict, evidence_s, reason, refine_range_s, and completed_steps. Cite usually one or two key times in chronological order (at most three), with one short sentence linking those times to visible states; for a direction change cite both sides of the change. For release or approach, include its earliest clearly observed beginning among the evidence times, not just a later outcome. Do not produce a detailed observation list or expanded analysis.
Judge each listed step against its criterion. In completed_steps, give only positively supported step IDs for that check and one to three chronological video times per step. A supported early step earns credit even if the check fails or a later step is uncertain. For a required sequence, use evidence of steps in the actual order for the same action. Do not give credit for an inferred unobserved action based solely on a final state or the generation instruction. Return an empty list when no step is supported. Step weights and final scores are computed by the evaluator.
In the initial answer, if essential evidence is insufficient or contradictory, return verdict=null and ALWAYS provide refine_range_s=[start,end] in original video seconds, explaining the missing visible evidence in reason. Every null verdict requires a nonempty increasing interval within the supplied first and last original frame timestamps. Select the relevant interval covering preparation, interaction, and immediate outcome, not just an assumed instant. For a first-contact or first-rebound ambiguity include the observed release and preceding approach; never anchor only on an assumed late contact. Request the relevant observed part of the video even when additional frames may not resolve the ambiguity. All requested intervals will be supplied together in one supplemental round as consecutive original full frames in this same conversation. They are additional views of the same action, not new events. Initial pass/fail answers must use refine_range_s=null.
After supplemental frames, return ONLY pass or fail for each requested check and refine_range_s=null. If the complete evidence still does not support a pass, return fail and explain the missing evidence; do not request a third judgment. A fail due to insufficient evidence may have an empty evidence_s list; never invent evidence times. Do not request more frames solely because a measurement-only feature or window is unavailable. Return requested measurement windows separately, including null when unavailable; missing measurement evidence does not invalidate a supported semantic pass."""


def finite(x):
    return type(x) in (float,int) and math.isfinite(x)


def validate_initial_evidence(rows,duration,last_pts,*,allow_refinement=True):
    result={}
    for row in rows:
        times=row.get('evidence_s')
        if (not isinstance(times,list) or len(times)>3
            or any(not finite(t) or not 0<=t<=duration for t in times)):
            raise ValueError('Initial evidence requires at most three finite video times')
        if not isinstance(row.get('reason'),str) or not row['reason'].strip() or len(row['reason'])>320:
            raise ValueError('Initial evidence requires one brief reason of at most 320 characters')
        if 'refine_range_s' not in row:raise ValueError('Missing refine_range_s')
        bounds=row['refine_range_s']
        if row['verdict'] is None:
            if (not allow_refinement or not isinstance(bounds,list) or len(bounds)!=2
                or not all(finite(t) for t in bounds) or not 0<=bounds[0]<bounds[1]<=last_pts):
                raise ValueError('A pending initial check requires an increasing refinement interval within original PTS; only one round is allowed')
        elif bounds is not None:
            raise ValueError('A pass/fail check must have refine_range_s=null')
        if any(a>b for a,b in zip(times,times[1:])):
            raise ValueError('Evidence times must be chronological')
        result[row['check_id']]={'format':'brief','verdict':row['verdict'],'evidence_s':times,
                                 'refine_range_s':bounds}
    return result


def validate_final_checks(checks):
    """Only binary judgments may leave the completed semantic evaluation."""
    for c in checks.values():
        if c.verdict not in {'pass','fail'}:
            raise ValueError('Semantic review did not produce a final binary verdict')


def refinement_frames(video,requests):
    """Cover each closed interval with consecutive frames, bracketing non-frame endpoints."""
    selected=set();regions=[]
    for key,bounds in requests.items():
        lo=max(0,int(np.searchsorted(video.times,bounds[0],side='right'))-1)
        hi=min(len(video.frames)-1,int(np.searchsorted(video.times,bounds[1],side='left')))
        selected.update(range(lo,hi+1))
        regions.append({'check_id':key,'range_s':bounds,'frame_range':[lo,hi],
                        'actual_range_s':[float(video.times[lo]),float(video.times[hi])]})
    return sorted(selected),regions
