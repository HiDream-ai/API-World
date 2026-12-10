"""Deterministic event intervals from visible instance tracks and mask separation."""
from __future__ import annotations
import numpy as np
from .core import Event
from .specs import SETTINGS


def event_at(name,t,left,right,reason):
    return Event(name,float(t[right]),int(right),'measured','SAM/OpenCV: '+reason,[float(t[left]),float(t[right])])


def confirmed_transition(t,before,after,observed=None):
    """No hidden frame can bridge a boundary. Confirmation affects confidence, not PTS."""
    hold=SETTINGS['motion_confirm_s']
    for right in range(1,len(t)):
        if not after[right] or after[right-1]:continue
        left=right-1
        if not before[left]:
            if observed is None:continue
            candidates=np.flatnonzero(before[:right])
            if not len(candidates):continue
            left=int(candidates[-1])
            if t[right]-t[left]>.5 or not np.all(observed[left:right+1]):continue
        end=np.searchsorted(t,t[right]+hold)
        if end>=len(t) or not np.all(after[right:end+1]):continue
        yield left,right


def detect_interactions(video,task,tracks,annotation):
    t=video.times;events={};scale=video.original_size[0]/832;f=task.family
    if f=='TC01' and 'occluder' in annotation.get('objects',{}):
        wall=annotation['objects']['occluder']['bbox_px'];boxes=np.array(tracks.get('target',{}).get('bbox',[[None]*4]*len(t)),float)
        visible=np.isfinite(boxes).all(1);ids=np.flatnonzero(visible)
        if len(ids) and ids[0]>0:
            i=int(ids[0]);events['target.first']=event_at('target.first',t,i-1,i,'first SAM contour at the visible occluding boundary')
        clear=visible&(boxes[:,0]>wall[2]+2*scale)
        boundaries=list(confirmed_transition(t,visible&~clear,clear))
        if boundaries:
            left,right=boundaries[0];events['target.full']=event_at('target.full',t,left,right,'complete trailing contour passes the actual occluder')
    return events
