"""Weighted graph routing and observed edge travel, including repeated edges."""
from __future__ import annotations
import heapq
import itertools
import math
import numpy as np


def shortest_path(nodes,edges,start,goal,keys=None,gates=None,blocked=()):
    """Dijkstra over (node, single held key, opened-gate set). No key replacement."""
    keys=keys or {};gates=gates or {};blocked={frozenset(e) for e in blocked};adj={k:[] for k in nodes}
    for a,b,length in edges:
        if not math.isfinite(length) or length<=0:raise ValueError('Edges require positive finite lengths')
        if frozenset((a,b)) in blocked:continue
        adj[a].append((b,length));adj[b].append((a,length))
    counter=itertools.count();initial=(start,None,frozenset());queue=[(0,next(counter),initial)];best={initial:0.}
    while queue:
        distance,_,state=heapq.heappop(queue);node,held,opened=state
        if distance!=best[state]:continue
        if node==goal:return distance
        following=[]
        if held is None and node in keys:following.append(((node,keys[node],opened),0.))
        for neighbor,length in adj[node]:
            gate=gates.get(frozenset((node,neighbor)));new_opened=opened
            if gate is not None and gate not in opened:
                if held!=gate:continue
                new_opened=opened|{gate}
            following.append(((neighbor,held,new_opened),length))
        for new,cost in following:
            alt=distance+cost
            if alt<best.get(new,float('inf')):best[new]=alt;heapq.heappush(queue,(alt,next(counter),new))
    return float('inf')


def observed_distance(points,nodes,edges,tolerance):
    """Map each sample onto an edge; include reversals and reject unobserved forks."""
    p=np.asarray(points,float)
    if len(p)<2 or not np.isfinite(p).all():return None,'Unobserved path cannot be bridged'
    mapping=[]
    for point in p:
        candidates=[]
        for j,(a,b,length) in enumerate(edges):
            pa=np.asarray(nodes[a]);pb=np.asarray(nodes[b]);delta=pb-pa
            u=float(np.dot(point-pa,delta)/np.dot(delta,delta));uc=np.clip(u,0,1)
            residual=float(np.linalg.norm(point-(pa+uc*delta)))
            if residual<=tolerance and -.05<=u<=1.05:candidates.append((residual,j,float(uc)))
        if not candidates:return None,'Observed point outside legal graph corridor'
        candidates.sort();mapping.append(candidates[0][1:])
    total=0.
    for (ea,ua),(eb,ub) in zip(mapping,mapping[1:]):
        a,b,length=edges[ea]
        if ea==eb:total+=abs(ub-ua)*length;continue
        c,d,length2=edges[eb];shared=set((a,b))&set((c,d))
        if not shared:return None,'Samples jump across a graph branch or missing intermediate edge'
        junction=next(iter(shared));dist1=(ua if junction==a else 1-ua)*length;dist2=(ub if junction==c else 1-ub)*length2
        total+=dist1+dist2
    return total,None
