"""Visible appearance checks for the colored rigid objects in SU05.

Reacquisition uses initial appearance and dimensions, never the requested
destination or turn angle. Ambiguous or occluded matches are left unmeasured.
"""
import cv2
import numpy as np


def appearance_reference(frame, region, color=None):
    # First-frame instance masks can be clipped by a holder. Search a bounded
    # neighbourhood of that identity, not a desired destination.
    ys,xs=np.nonzero(region)
    if not len(xs):return None
    margin=max(5,int(.5*min(np.ptp(xs)+1,np.ptp(ys)+1)))
    search_region=cv2.dilate(region.astype(np.uint8),np.ones((2*margin+1,2*margin+1),np.uint8)).astype(bool)
    hsv=cv2.cvtColor(frame,cv2.COLOR_RGB2HSV)
    selected=region&(hsv[:,:,1]>=65)&(hsv[:,:,2]>=45)
    if color=='red':selected&=(hsv[:,:,0]<10)|(hsv[:,:,0]>170)
    if color=='blue':selected&=(hsv[:,:,0]>85)&(hsv[:,:,0]<135)
    if selected.sum()<30:
        selected=search_region&(hsv[:,:,1]>=80)&(hsv[:,:,2]>=45)
        if color=='red':selected&=(hsv[:,:,0]<10)|(hsv[:,:,0]>170)
        if color=='blue':selected&=(hsv[:,:,0]>85)&(hsv[:,:,0]<135)
    if selected.sum()<30:return None
    histogram=np.bincount(hsv[:,:,0][selected],minlength=180)
    hue=int(np.argmax(histogram))
    distance=np.minimum(abs(hsv[:,:,0].astype(float)-hue),180-abs(hsv[:,:,0].astype(float)-hue))
    selected&=distance<=12
    if selected.sum()<.20*region.sum():return None
    saturation=float(np.median(hsv[:,:,1][selected]))
    reference={'hue':hue,'saturation':max(80.,saturation*.45),'color':color}
    candidates=appearance_candidates(frame,reference)
    candidates=[c for c in candidates if (c['mask']&search_region).sum()>=.25*c['area']]
    if len(candidates)>1:
        # Disconnected colored pieces of the same rigid body may border a
        # neutral cabin. Only combine pieces contained in its initial region.
        combined=np.logical_or.reduce([c['mask'] for c in candidates])
        hull=cv2.convexHull(cv2.findNonZero(combined.astype(np.uint8)))
        rect=cv2.minAreaRect(hull);shape=np.sort(rect[1])
        if max(shape)>1.5*max(np.ptp(xs)+1,np.ptp(ys)+1):return None
        filled=np.zeros(region.shape,np.uint8);cv2.fillPoly(filled,[hull],1)
        x,y,w,h=cv2.boundingRect(hull)
        candidates=[{'mask':filled.astype(bool),'area':int(filled.sum()),'colored':sum(c['colored'] for c in candidates),
            'center':list(rect[0]),'bbox':[x,y,x+w,y+h],'shape':shape,
            'angle':rect[2]+(90 if rect[1][0]<rect[1][1] else 0)}]
    if len(candidates)!=1:return None
    candidate=candidates[0];reference.update(candidate)
    reference['image']=frame
    return reference


def appearance_candidates(frame,reference):
    hsv=cv2.cvtColor(frame,cv2.COLOR_RGB2HSV)
    distance=abs(hsv[:,:,0].astype(float)-reference['hue']);distance=np.minimum(distance,180-distance)
    tolerance=8 if reference.get('color')=='red' else 12
    mask=((distance<=tolerance)&(hsv[:,:,1]>=reference['saturation'])&(hsv[:,:,2]>=45)).astype(np.uint8)
    close_size=7
    if reference.get('color')=='blue' and 'shape' in reference:
        close_size=max(7,int(min(reference['shape'])*.25)//2*2+1)
    mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((close_size,close_size),np.uint8))
    contours,_=cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    results=[]
    for contour in contours:
        if cv2.contourArea(contour)<30:continue
        contour=cv2.convexHull(contour)
        rect=cv2.minAreaRect(contour);shape=np.sort(rect[1])
        if min(shape)<4:continue
        filled=np.zeros(mask.shape,np.uint8);cv2.drawContours(filled,[contour],-1,1,-1)
        colored=int((filled&mask).sum())
        if cv2.contourArea(contour)/np.prod(shape)<.80:continue
        if 'shape' in reference:
            if np.any(abs(shape-reference['shape'])>np.maximum(3.,.20*reference['shape'])):continue
            if not .55*reference['colored']<=colored<=1.65*reference['colored']:continue
        x,y,w,h=cv2.boundingRect(contour)
        angle=rect[2]+(90 if rect[1][0]<rect[1][1] else 0)
        results.append({'mask':filled.astype(bool),'area':int(filled.sum()),'colored':colored,
                        'center':list(rect[0]),'bbox':[x,y,x+w,y+h],
                        'shape':shape,'angle':angle})
    return results


def directed_orientation(frame,candidate,reference):
    """Resolve the 180 degree contour ambiguity from visible interior texture."""
    phase=candidate['angle']-reference['angle']
    ys,xs=np.nonzero(reference['mask'])
    points=np.column_stack((xs,ys)).astype(float)
    original=reference['image'][ys,xs].astype(float)
    original-=original.mean(axis=0)
    scores=[]
    scale=float(np.sqrt(np.prod(candidate['shape'])/np.prod(reference['shape'])))
    for angle in [phase,phase+180]:
        radians=np.radians(angle)
        matrix=np.array([[np.cos(radians),-np.sin(radians)],[np.sin(radians),np.cos(radians)]])*scale
        mapped=(points-reference['center'])@matrix.T+candidate['center']
        sampled=cv2.remap(frame,mapped[:,0].astype(np.float32).reshape(-1,1),
                          mapped[:,1].astype(np.float32).reshape(-1,1),cv2.INTER_LINEAR).reshape(-1,3).astype(float)
        sampled-=sampled.mean(axis=0)
        score=float(np.sum(original*sampled)/max(1e-9,np.linalg.norm(original)*np.linalg.norm(sampled)))
        scores.append(score)
    best=int(np.argmax(scores))
    if scores[best]<.55 or scores[best]-scores[1-best]<.15:return None
    return float((phase+180*best+180)%360-180)
