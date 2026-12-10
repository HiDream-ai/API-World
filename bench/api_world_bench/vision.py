"""Observable image geometry and instance tracks, independent of answer trajectories."""
from __future__ import annotations
import cv2
import numpy as np
from .specs import SETTINGS
from .geometry_spec import interaction_objects


def to_world(points,calibration):
    p=np.asarray(points,float)
    if calibration.get('status')!='measured':return np.full_like(p,np.nan)
    flat=p.reshape(-1,2);out=np.full_like(flat,np.nan);valid=np.isfinite(flat).all(1)
    # OpenCV maps NaN coordinates to (0, 0); that is not an observation.
    if valid.any():out[valid]=cv2.perspectiveTransform(flat[valid].reshape(1,-1,2),np.asarray(calibration['matrix'],float))[0]
    return out.reshape(p.shape)


def scene_calibration(video,annotation):
    import hashlib
    if annotation.get('frame_sha256')!=hashlib.sha256(video.frames[0].tobytes()).hexdigest():
        return {'status':'fail','reason':'Geometry is not bound to this actual first frame'}
    return dict(annotation.get('calibration',{'status':'fail','reason':'No first-frame calibration'}))


def object_calibration(calibration,obj):
    return calibration.get('by_object',{}).get(obj,calibration)


def calibration_validity(video,tracks,annotation):
    """Validate frozen 1D assumptions; never rescale a moving or deforming object."""
    calibration=scene_calibration(video,annotation);failures={};n=len(video.times)
    for obj,tr in tracks.items():
        cal=object_calibration(calibration,obj)
        if cal.get('view')!='axis_only':continue
        boxes=np.asarray(tr.get('bbox',[]),float)
        if boxes.shape!=(n,4):continue
        axes=cal.get('axes',[]);bad=np.zeros(n,bool)
        first=annotation.get('objects',{}).get(obj,{}).get('bbox_px')
        if first is None:continue
        for axis in axes:
            j=0 if axis=='x' else 1;reference=first[j+2]-first[j]
            if reference<=0:continue
            size=boxes[:,j+2]-boxes[:,j]
            good=np.isfinite(size)&np.array([s=='observed' for s in tr.get('status',['observed']*n)])
            bad|=good&(abs(size-reference)>max(2*video.original_size[0]/832,.04*reference))
        for i in np.flatnonzero(bad):
            stop=np.searchsorted(video.times,video.times[i]+.25)
            if stop<n and stop-i>=4 and bad[i:stop+1].all():
                failures[obj]={'from_frame':int(i),'reason':'Frozen one-axis reference size changed; depth/rigidity assumption no longer supported'};break
    # Static background features detect camera drift, excluding all tracked objects.
    camera_guard={obj for obj in tracks if object_calibration(calibration,obj).get('view')=='axis_only'
                  or 'fixed_camera' in object_calibration(calibration,obj).get('assumptions',[])}
    if n>=2 and len(video.frames)==n and camera_guard:
        static=np.ones(video.frames[0].shape[:2],np.uint8)*255
        for tr in tracks.values():
            for box in tr.get('bbox',[]):
                if len(box)!=4 or not np.isfinite(np.asarray(box,float)).all():continue
                a,b,c,d=np.asarray(box,int);static[max(0,b-4):d+5,max(0,a-4):c+5]=0
        gray=cv2.cvtColor(video.frames[0],cv2.COLOR_RGB2GRAY);features=cv2.goodFeaturesToTrack(gray,150,.02,8,mask=static)
        if features is not None and len(features)>=12:
            previous_check=0
            for i in range(1,n,max(1,int(n/20))):
                current=cv2.cvtColor(video.frames[i],cv2.COLOR_RGB2GRAY)
                points,ok,_=cv2.calcOpticalFlowPyrLK(gray,current,features,None)
                if points is None or ok is None:continue
                valid=ok.ravel().astype(bool)
                if valid.sum()<12:continue
                displacement=np.linalg.norm(points[valid]-features[valid],axis=2).ravel()
                transform,inliers=cv2.estimateAffinePartial2D(features[valid],points[valid],method=cv2.RANSAC,ransacReprojThreshold=2.)
                coherent=transform is not None and inliers is not None and inliers.sum()>=max(12,.75*valid.sum())
                if coherent and np.quantile(displacement,.25)>max(2.,2*video.original_size[0]/832):
                    for obj in camera_guard:
                        previous=failures.get(obj,{}).get('from_frame',n)
                        failures[obj]={'from_frame':min(previous,previous_check+1),'reason':'Observed background drift invalidates fixed-camera scale'}
                    break
                previous_check=i
    return failures


def components(mask):
    n,labels,stats,centers=cv2.connectedComponentsWithStats(mask.astype(np.uint8),8)
    return [{'area':int(stats[i,4]),'center':centers[i].tolist(),
             'bbox':[int(stats[i,0]),int(stats[i,1]),int(stats[i,0]+stats[i,2]),int(stats[i,1]+stats[i,3])],
             'mask':labels==i} for i in range(1,n) if stats[i,4]>=8]


def color_mask(rgb,color):
    hsv=cv2.cvtColor(rgb,cv2.COLOR_RGB2HSV);h,s,v=cv2.split(hsv)
    hue={'red':(h<12)|(h>170),'blue':(h>92)&(h<135),'green':(h>34)&(h<92),'yellow':(h>15)&(h<36)}.get(color)
    return np.zeros(h.shape,np.uint8) if hue is None else ((hue)&(s>65)&(v>35)).astype(np.uint8)


def wheel_profile(frame,mask):
    """Observed angular texture, independent of the wheel's translation."""
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours:return None
    contour=max(contours,key=cv2.contourArea)
    if len(contour)<5:return None
    (cx,cy),(w,h),_=cv2.fitEllipse(contour)
    if min(w,h)<24 or max(w,h)>1.15*min(w,h):return None
    if cv2.contourArea(contour)<.85*np.pi*w*h/4:return None
    radius=np.sqrt(w*h)/2
    angles=np.arange(720)*2*np.pi/720;radii=np.linspace(.3,.8,24)*radius
    xx=(cx+radii[:,None]*np.cos(angles)).astype(np.float32)
    yy=(cy+radii[:,None]*np.sin(angles)).astype(np.float32)
    gray=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY).astype(np.float32)
    samples=cv2.remap(gray,xx,yy,cv2.INTER_LINEAR)
    values=np.abs(np.roll(samples,-1,axis=1)-np.roll(samples,1,axis=1)).mean(0)
    # Low angular frequencies mostly describe lighting, not rotating texture.
    spectrum=np.fft.rfft(values);spectrum[:3]=0
    profile=np.fft.irfft(spectrum,n=720)
    return profile if np.std(profile)>=.5 else None


def wheel_rotation(reference,current,prior):
    """Register visible texture; continuous optical flow resolves winding."""
    if reference is None or current is None:return None
    correlation=np.fft.ifft(np.fft.fft(current)*np.conj(np.fft.fft(reference))).real
    correlation/=np.linalg.norm(current)*np.linalg.norm(reference)
    angles=np.arange(720)/2;angles+=360*np.round((prior-angles)/360)
    selected=np.abs(angles-prior)<20
    index=int(np.argmax(np.where(selected,correlation,-1)))
    if correlation[index]<.5:return None
    left,peak,right=correlation[(index-1)%720],correlation[index],correlation[(index+1)%720]
    curvature=left-2*peak+right
    if curvature>=-1e-8:return None
    offset=.5*(left-right)/curvature
    if abs(offset)>.5:return None
    return float(angles[index]+offset/2)


def visible_rigid_box_center(frame,mask,initial_size,occluders):
    """Locate a partly hidden rigid box from three independently visible sides."""
    points=cv2.findNonZero(mask.astype(np.uint8))
    if points is None:return None
    x,y,w,h=cv2.boundingRect(points);width,height=initial_size
    if min(width,height)<8 or w>width+3 or h>height+3:return None
    # At least one complete transverse extent must still be visible. There is
    # no centre estimate from an arbitrary small patch or a hidden object.
    complete_x=abs(w-width)<=3;complete_y=abs(h-height)<=3
    if not (complete_x or complete_y):return None
    xs=[x+w/2] if complete_x else [x+width/2,x+w-width/2]
    ys=[y+h/2] if complete_y else [y+height/2,y+h-height/2]
    support=cv2.dilate(mask.astype(np.uint8),np.ones((5,5),np.uint8)).astype(bool)
    for occluder in occluders:
        pixels=cv2.findNonZero(occluder.astype(np.uint8))
        if pixels is None:continue
        a,b,c,d=cv2.boundingRect(pixels)
        support[max(0,b-2):b+d+2,max(0,a-2):a+c+2]=False
    edge=cv2.Canny(cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY),25,60);edge[~support]=0
    distance=cv2.distanceTransform((edge==0).astype(np.uint8),cv2.DIST_L2,3)
    candidates=[]
    for cx in xs:
        for cy in ys:
            horizontal=np.linspace(cx-width/2,cx+width/2,max(8,int(width)+1))
            vertical=np.linspace(cy-height/2,cy+height/2,max(8,int(height)+1))
            sides=[np.column_stack((horizontal,np.full_like(horizontal,cy+sign*height/2))) for sign in (-1,1)]
            sides += [np.column_stack((np.full_like(vertical,cx+sign*width/2),vertical)) for sign in (-1,1)]
            evidence=[]
            for side in sides:
                q=np.rint(side).astype(int)
                if (q<0).any() or (q[:,0]>=frame.shape[1]).any() or (q[:,1]>=frame.shape[0]).any():evidence.append(0.);continue
                evidence.append(float(np.mean(distance[q[:,1],q[:,0]]<=2.5)))
            if sum(value>=.5 for value in evidence)>=3 and max(evidence)>=.8:
                candidates.append((sum(evidence),np.array([cx,cy])))
    candidates.sort(key=lambda item:item[0],reverse=True)
    if not candidates or (len(candidates)>1 and candidates[0][0]-candidates[1][0]<.25):return None
    return candidates[0][1]


def object_seed(task,annotation,obj,shape):
    row=annotation.get('objects',{}).get(obj,{})
    if annotation.get('frame_size')!=[shape[1],shape[0]]:return None
    value=row.get('seed_px')
    return np.asarray(value,float) if value is not None else None


def track(video,task,masks=None,annotation=None):
    cv2.setRNGSeed(0)
    annotation=annotation or {};result={};anomalies=[]
    for obj,prompt in {**task.objects,**interaction_objects(task)}.items():
        rigid_car=task.family=='PF09' and obj=='car'
        rotation_required=(task.family in {'SU05','PF07'} and obj in {'reference','target'})
        rotation_calibration=scene_calibration(video,annotation) if rotation_required else {}
        row={'pixel':[],'bbox':[],'area':[],'status':[],'angle_deg':[],'rotation_deg':[],'mask_source':'sam3' if masks is not None else 'color_diagnostic'}
        prior=object_seed(task,annotation,obj,video.frames[0].shape)
        color=next((c for c in ('red','blue','green','yellow') if c in prompt.lower()),None)
        initial_area=None;initial_extent=None;initial_box_size=None
        initial_instance=annotation.get('objects',{}).get(obj,{})
        if initial_instance.get('segmentation',{}).get('status')=='measured':
            initial_area=initial_instance['initial_mask_area_px']
            a,b,c,d=initial_instance['bbox_px'];initial_box_size=(c-a,d-b)
            initial_extent=float(np.hypot(c-a,d-b))
        identity_gray=None;identity_features=None;identity_center=None
        previous_gray=None;features=None;rotation=0.;rotation_valid=True;rotation_center=None
        initial_rotation_shape=None;initial_rotation_axis=None
        reference_color=None
        if task.family=='SU05' and obj=='reference' and prior is not None:
            sx,sy=np.rint(prior).astype(int)
            sample=cv2.cvtColor(video.frames[0][max(0,sy-1):sy+2,max(0,sx-1):sx+2],cv2.COLOR_RGB2HSV)
            candidate=np.median(sample.reshape(-1,3),axis=0)
            if candidate[1]>=35:reference_color=candidate
        initial_wheel_profile=None
        appearance=None
        if task.family=='SU05':
            from .rigid import appearance_reference,appearance_candidates,directed_orientation
            from .instances import contour_mask
            region=contour_mask(initial_instance,video.frames[0].shape[:2])
            if not region.any() and masks is not None:region=masks.get(obj,{}).get(0,region)
            appearance=appearance_reference(video.frames[0],region,'red' if obj=='target' else 'blue')
        for i,frame in enumerate(video.frames):
            mask=masks.get(obj,{}).get(i) if masks is not None else color_mask(frame,color)
            candidates=components(mask) if mask is not None else []
            if len(candidates)>1 and prior is None:
                # No indiscriminate union of same-class objects.
                chosen=None
            elif candidates:
                chosen=min(candidates,key=lambda c:np.linalg.norm(np.asarray(c['center'])-prior)) if prior is not None else candidates[0]
                # SAM already retains the instance ID. A displacement gate based
                # on its last visible position would permanently reject an
                # object carried behind a gripper and revealed elsewhere.
                if masks is None and prior is not None and np.linalg.norm(np.asarray(chosen['center'])-prior)>max(100,3*np.sqrt(chosen['area'])):
                    chosen=None
            else:chosen=None
            visible_instance=None;directed=None
            if appearance is not None:
                matches=appearance_candidates(frame,appearance)
                if len(matches)==1:
                    visible_instance=matches[0]
                    # An independently visible complete instance can reacquire
                    # an object after the SAM ID has followed an occluding hand.
                    chosen=visible_instance
                    if obj=='reference':directed=directed_orientation(frame,chosen,appearance)
                elif chosen is not None:
                    # Do not publish a gripper as the box when its original
                    # chromatic appearance no longer supports the SAM mask.
                    hsv=cv2.cvtColor(frame,cv2.COLOR_RGB2HSV)
                    hue=abs(hsv[:,:,0].astype(float)-appearance['hue']);hue=np.minimum(hue,180-hue)
                    support=(hue<=12)&(hsv[:,:,1]>=appearance['saturation'])&(hsv[:,:,2]>=45)
                    if (support&chosen['mask']).sum()<.35*appearance['colored']:chosen=None
            row.setdefault('orientation_deg',[]).append(directed)
            if chosen:
                if masks is not None and task.family.startswith('PL') and obj=='target' and initial_extent is not None:
                    # A carried key can split the SAME instance into visible
                    # pieces. Keep bounded fragments, without filling the gap.
                    for part in sorted(candidates,key=lambda c:np.linalg.norm(np.asarray(c['center'])-chosen['center'])):
                        if part is chosen:continue
                        box=[min(chosen['bbox'][j],part['bbox'][j]) for j in (0,1)]+[max(chosen['bbox'][j],part['bbox'][j]) for j in (2,3)]
                        if np.linalg.norm(np.asarray(box[2:])-box[:2])>1.15*initial_extent:continue
                        union=chosen['mask']|part['mask'];ys,xs=np.nonzero(union)
                        chosen={'mask':union,'bbox':box,'area':int(union.sum()),'center':[float(xs.mean()),float(ys.mean())]}
                x0,y0,x1,y1=chosen['bbox'];center=np.array([(x0+x1)/2,(y0+y1)/2])
                if initial_area is None and i<6:
                    initial_area=chosen['area'];initial_extent=float(np.hypot(x1-x0,y1-y0));initial_box_size=(x1-x0,y1-y0)
                full=initial_area is None or chosen['area']>=.65*initial_area
                if not full:anomalies.append(i)
                points=cv2.findNonZero(chosen['mask'].astype(np.uint8))
                rect=cv2.minAreaRect(points);(_, _),(w,h),angle=rect
                angle=angle+(90 if w<h else 0)
                measured_center=center if full else None
                if ((not full and task.family.startswith('PL')) or rigid_car) and identity_center is not None:
                    gray_now=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)
                    feature_center=rigid_feature_center(identity_gray,gray_now,identity_features,identity_center,chosen['mask'])
                    if feature_center is not None:measured_center=feature_center
                edge_center=None
                if measured_center is None and task.family=='PL02' and obj=='target' and initial_box_size is not None:
                    occluders=[frames[i] for role,frames in masks.items() if role!=obj and i in frames] if masks is not None else []
                    edge_center=visible_rigid_box_center(frame,chosen['mask'],initial_box_size,occluders)
                    if edge_center is not None:measured_center=edge_center
                row['pixel'].append(measured_center.tolist() if measured_center is not None else [None,None]);row['bbox'].append(chosen['bbox'])
                row.setdefault('position_source',[]).append('unobserved' if measured_center is None else 'visible_rigid_edges' if edge_center is not None else 'sam_contour' if measured_center is center else 'visible_rigid_features')
                row['area'].append(chosen['area']);row['status'].append('observed' if full else 'partial')
                row['angle_deg'].append(float(angle) if full and max(w,h)>1.25*min(w,h) else None)
                prior=center
            else:
                row['pixel'].append([None,None]);row['bbox'].append([None]*4);row['area'].append(None);row['status'].append('unobserved');row['angle_deg'].append(None)
                row.setdefault('position_source',[]).append('unobserved')
            if task.family.startswith('PL') or rigid_car:
                identity_gray=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)
                identity_center=np.array(row['pixel'][-1],float) if row['pixel'][-1][0] is not None else None
                identity_features=cv2.goodFeaturesToTrack(identity_gray,60,.01,2,mask=chosen['mask'].astype(np.uint8)*255) if chosen else None
            if not rotation_required:
                row['rotation_deg'].append(None)
                continue
            gray=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY)
            rotation_source='visible_features'
            feature_support=chosen['mask'] if chosen is not None else None
            if chosen is not None and reference_color is not None:
                hsv=cv2.cvtColor(frame,cv2.COLOR_RGB2HSV).astype(float)
                hue=np.abs(hsv[:,:,0]-reference_color[0]);hue=np.minimum(hue,180-hue)
                chromatic=(hue<=12)&(hsv[:,:,1]>=max(20,.4*reference_color[1]))&(hsv[:,:,2]>=.4*reference_color[2])
                # The gripper can overlap the reference mask. Retain features
                # supported by the reference's observed first-frame appearance.
                support=cv2.dilate(chromatic.astype(np.uint8),np.ones((3,3),np.uint8)).astype(bool)
                feature_support=chosen['mask']&support
            if chosen is None:rotation_valid=False
            if i==0 and chosen is not None:rotation_center=np.asarray(row['pixel'][-1],float)
            if i and rotation_valid:
                if features is None or len(features)<4:rotation_valid=False
                else:
                    nxt,ok,_=cv2.calcOpticalFlowPyrLK(previous_gray,gray,features,None,winSize=(21,21),maxLevel=3)
                    good=ok.ravel().astype(bool) if ok is not None else np.zeros(len(features),bool)
                    if nxt is not None and good.any():
                        coords=np.rint(nxt[:,0]).astype(int);hh,ww=chosen['mask'].shape
                        inside=(coords[:,0]>=0)&(coords[:,0]<ww)&(coords[:,1]>=0)&(coords[:,1]<hh)
                        visible=np.zeros(len(features),bool);visible[inside]=feature_support[coords[inside,1],coords[inside,0]]
                        back,back_ok,_=cv2.calcOpticalFlowPyrLK(gray,previous_gray,nxt,None,winSize=(21,21),maxLevel=3)
                        good&=visible
                        if back is None or back_ok is None:good[:]=False
                        else:good&=back_ok.ravel().astype(bool)&(np.linalg.norm(back-features,axis=2).ravel()<1.)
                    if good.sum()<4:rotation_valid=False
                    else:
                        old=features[good];new=nxt[good];calib=rotation_calibration
                        tolerance=1.5
                        if calib.get('status')=='measured' and calib.get('view')!='frontoparallel':
                            if not annotation.get('objects',{}).get(obj,{}).get('coplanar'):rotation_valid=False
                            old=to_world(old,calib);new=to_world(new,calib)
                            if calib.get('plane')=='XY':old[...,1]*=-1;new[...,1]*=-1
                            tolerance=.005
                        transform,inliers=cv2.estimateAffinePartial2D(old,new,method=cv2.RANSAC,ransacReprojThreshold=tolerance)
                        if transform is None or inliers.sum()<4 or not .9<np.linalg.norm(transform[0,:2])<1.1:rotation_valid=False
                        else:
                            rotation+=float(np.degrees(np.arctan2(transform[1,0],transform[0,0])))
                            if task.family=='SU05' and obj=='reference' and calib.get('view')=='frontoparallel' and rotation_center is not None:
                                rotation_center=transform[:,:2]@rotation_center+transform[:,2]
                                row['pixel'][-1]=rotation_center.tolist();row['position_source'][-1]='visible_rigid_features'
            if rotation_valid and chosen is not None and task.family=='SU05' and obj=='reference' and rotation_calibration.get('view')=='frontoparallel':
                shape=np.sort(np.asarray(rect[1],float))
                if initial_rotation_shape is None:initial_rotation_shape=shape;initial_rotation_axis=angle
                # Elongated contours retaining their original extents supply an axis modulo
                # 180 degrees. Visible optical flow retains winding direction;
                # this independent axis removes accumulated flow drift.
                complete=(initial_rotation_shape[1]>1.25*initial_rotation_shape[0]
                          and chosen['area']>=.65*initial_area
                          and np.all(abs(shape-initial_rotation_shape)<=np.maximum(3.,.05*initial_rotation_shape)))
                if complete:
                    phase=angle-initial_rotation_axis
                    rotation=phase+180*round((rotation-phase)/180)
                    rotation_center=np.asarray(rect[0],float)+.5
                    row['pixel'][-1]=rotation_center.tolist();row['position_source'][-1]='observed_rigid_contour'
                    rotation_source='observed_rigid_contour'
            if rotation_valid and chosen is not None and full and task.family=='PF07' and rotation_calibration.get('view')=='frontoparallel':
                profile=wheel_profile(frame,chosen['mask'])
                if i==0:initial_wheel_profile=profile
                absolute=wheel_rotation(initial_wheel_profile,profile,rotation)
                if absolute is not None:rotation=absolute;rotation_source='visible_angular_texture'
            row['rotation_deg'].append(rotation if rotation_valid else None)
            if task.family=='SU05' and obj=='reference' and visible_instance is not None:
                row['pixel'][-1]=visible_instance['center']
                row['position_source'][-1]='verified_visible_appearance'
                if directed is not None:
                    if rotation_valid:
                        rotation=directed+360*round((rotation-directed)/360)
                        row['rotation_deg'][-1]=rotation
                    elif i and row['orientation_deg'][-2] is not None and row['rotation_deg'][-2] is not None:
                        delta=(directed-row['orientation_deg'][-2]+180)%360-180
                        if abs(delta)<90:
                            rotation=row['rotation_deg'][-2]+delta;rotation_valid=True
                            row['rotation_deg'][-1]=rotation
                    rotation_center=np.asarray(visible_instance['center'],float)
            row.setdefault('rotation_source',[]).append(rotation_source if rotation_valid else 'unobserved')
            if chosen is not None:
                feature_mask=feature_support.astype(np.uint8)*255
                if task.family=='PF07':
                    radius=max(3,int(min(chosen['bbox'][2]-chosen['bbox'][0],chosen['bbox'][3]-chosen['bbox'][1])*.12))
                    feature_mask=cv2.erode(feature_mask,np.ones((radius,radius),np.uint8))
                features=cv2.goodFeaturesToTrack(gray,60,.01,3,mask=feature_mask)
            else:features=None
            previous_gray=gray
        result[obj]=row
    return result,sorted(set(anomalies))


def rigid_feature_center(previous,current,features,center,visible_mask):
    """Locate a rigid reference using only features visible in adjacent images."""
    if previous is None or features is None or len(features)<4:return None
    points,ok,_=cv2.calcOpticalFlowPyrLK(previous,current,features,None,winSize=(15,15),maxLevel=2)
    if points is None or ok is None:return None
    back,back_ok,_=cv2.calcOpticalFlowPyrLK(current,previous,points,None,winSize=(15,15),maxLevel=2)
    if back is None or back_ok is None:return None
    coords=np.rint(points[:,0]).astype(int);h,w=visible_mask.shape
    inside=(coords[:,0]>=0)&(coords[:,0]<w)&(coords[:,1]>=0)&(coords[:,1]<h)
    visible=np.zeros(len(points),bool);visible[inside]=visible_mask[coords[inside,1],coords[inside,0]]
    valid=ok.ravel().astype(bool)&back_ok.ravel().astype(bool)&visible&(np.linalg.norm(back-features,axis=2).ravel()<1.)
    if valid.sum()<4:return None
    transform,inliers=cv2.estimateAffinePartial2D(features[valid],points[valid],method=cv2.RANSAC,ransacReprojThreshold=1.)
    if transform is None or inliers is None or inliers.sum()<4 or not .95<np.linalg.norm(transform[0,:2])<1.05:return None
    predicted=transform[:,:2]@np.asarray(center)+transform[:,2]
    if np.linalg.norm(predicted-center)>30:return None
    return predicted
