"""SAM masks and deterministic first-frame geometry; no language-model client."""
from __future__ import annotations
import gc
import hashlib
import re
from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from .core import digest, sha256
from .geometry import empty_observation
from .geometry_spec import geometry_spec
from .specs import SETTINGS


def mask_box(mask):
    y,x=np.nonzero(mask)
    return [int(x.min()),int(y.min()),int(x.max()),int(y.max())] if len(x) else None


def center(mask):
    b=mask_box(mask)
    return np.array([(b[0]+b[2])/2,(b[1]+b[3])/2])


def quadrilateral(mask):
    contours,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    if not contours:return None
    c=max(contours,key=cv2.contourArea);perimeter=cv2.arcLength(c,True)
    proposals=[cv2.approxPolyDP(c,e*perimeter,True).reshape(-1,2) for e in (.01,.015,.02,.025,.03)]
    proposals.append(cv2.boxPoints(cv2.minAreaRect(c)))
    boundary=cv2.morphologyEx(mask.astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8))
    distance=cv2.distanceTransform(1-boundary,cv2.DIST_L2,5)
    tolerance=max(1.,SETTINGS['geometry_reprojection_px']*mask.shape[1]/832)
    contour=c.reshape(-1,2).astype(float)
    for polygon in proposals:
        if len(polygon)!=4 or not cv2.isContourConvex(polygon.astype(np.float32)):continue
        p=polygon.astype(float);center=p.mean(0);p=p[np.argsort(np.arctan2(p[:,1]-center[1],p[:,0]-center[0]))]
        lines=[]
        for a,b in zip(p,np.roll(p,-1,axis=0)):
            delta=b-a;length=np.linalg.norm(delta)
            if length<8:break
            along=(contour-a)@delta/length;offsets=contour-a;off=abs(delta[0]*offsets[:,1]-delta[1]*offsets[:,0])/length
            selected=contour[(off<=tolerance)&(along>=0)&(along<=length)]
            if len(selected)<2 or np.ptp((selected-a)@delta/length)<.7*length:break
            vx,vy,x,y=cv2.fitLine(selected.astype(np.float32),cv2.DIST_L2,0,.01,.01).ravel()
            lines.append((np.array([x,y]),np.array([vx,vy])))
        if len(lines)!=4:continue
        refined=[]
        for i in range(4):
            a,u=lines[i-1];b,v=lines[i]
            matrix=np.column_stack((u,-v))
            if abs(np.linalg.det(matrix))<.1:break
            refined.append(a+np.linalg.solve(matrix,b-a)[0]*u)
        if len(refined)!=4:continue
        p=np.asarray(refined)
        if np.any(p<0) or np.any(p[:,0]>mask.shape[1]-1) or np.any(p[:,1]>mask.shape[0]-1):continue
        filled=np.zeros(mask.shape,np.uint8);cv2.fillPoly(filled,[np.round(p).astype(np.int32)],1)
        if np.count_nonzero(filled.astype(bool)&mask)/max(1,np.count_nonzero(filled.astype(bool)|mask))<.94:continue
        supported=True
        for a,b in zip(p,np.roll(p,-1,axis=0)):
            samples=np.round(np.linspace(a,b,max(12,int(np.linalg.norm(b-a))))).astype(int)
            if np.mean(distance[samples[:,1],samples[:,0]]<=tolerance)<.9:supported=False;break
        if supported:return np.roll(p,-int(np.argmin(p.sum(1))),axis=0)
    return None


def visible_grid(frame):
    """Validate a complete 3x3 grid using independent internal line evidence."""
    import itertools
    gray=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY);edges=cv2.Canny(gray,35,90)
    joined=cv2.morphologyEx(edges,cv2.MORPH_CLOSE,np.ones((3,3),np.uint8));polygons=[]
    minimum=frame.shape[0]*frame.shape[1]*.03
    for contour in cv2.findContours(joined,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)[0]:
        if cv2.contourArea(contour)<minimum:continue
        p=cv2.approxPolyDP(contour,.015*cv2.arcLength(contour,True),True).reshape(-1,2)
        if len(p)!=4 or not cv2.isContourConvex(p):continue
        c=p.mean(0);p=p[np.argsort(np.arctan2(p[:,1]-c[1],p[:,0]-c[0]))];p=np.roll(p,-int(np.argmin(p.sum(1))),axis=0)
        polygons.append(p)
    # Long repeated rails survive small contour gaps and wood grain connections.
    lines=cv2.HoughLinesP(edges,1,np.pi/180,threshold=45,minLineLength=int(min(frame.shape[:2])*.14),maxLineGap=12)
    positions=[[],[]]
    for x0,y0,x1,y1 in ([] if lines is None else lines[:,0]):
        dx=x1-x0;dy=y1-y0;length=float(np.hypot(dx,dy))
        if abs(dx)<=max(2,.025*abs(dy)):positions[0].append(((x0+x1)/2,length))
        if abs(dy)<=max(2,.025*abs(dx)):positions[1].append(((y0+y1)/2,length))
    quartets=[]
    for rows in positions:
        groups=[]
        for position,length in sorted(rows):
            if groups and position-groups[-1][-1][0]<=max(6,min(frame.shape[:2])*.025):groups[-1].append((position,length))
            else:groups.append([(position,length)])
        groups=sorted(groups,key=lambda group:-sum(length for _,length in group))[:16]
        coords=sorted(sum(x*w for x,w in group)/sum(w for _,w in group) for group in groups)
        valid=[]
        for q in itertools.combinations(coords,4):
            spacing=np.diff(q)
            if min(spacing)>=min(frame.shape[:2])*.06 and max(spacing)/min(spacing)<1.15:valid.append(q)
        quartets.append(valid)
    for x,y in itertools.product(*quartets):
        w=x[-1]-x[0];h=y[-1]-y[0]
        if w*h>=minimum and .7<w/h<1.4:polygons.append(np.array([[x[0],y[0]],[x[-1],y[0]],[x[-1],y[-1]],[x[0],y[-1]]]))
    candidates=[]
    for p in polygons:
        transform=cv2.getPerspectiveTransform(p.astype(np.float32),np.array([[0,0],[300,0],[300,300],[0,300]],np.float32))
        rectified=cv2.warpPerspective(edges,transform,(301,301))>0;coverage=[]
        for position in (0,100,200,300):
            lo=max(0,position-6);hi=min(301,position+7)
            coverage.extend([np.mean(np.any(rectified[8:293,lo:hi],axis=1)),np.mean(np.any(rectified[lo:hi,8:293],axis=0))])
        if min(coverage)>=.8:candidates.append((float(np.mean(coverage)),cv2.contourArea(p.astype(np.float32)),p))
    if not candidates:return None
    candidates.sort(key=lambda row:(-row[0],-row[1]));best=candidates[0][2]
    if any(np.linalg.norm(p.mean(0)-best.mean(0))>20 for _,_,p in candidates[1:]):return None
    mask=np.zeros(frame.shape[:2],np.uint8);cv2.fillPoly(mask,[np.round(best).astype(np.int32)],1)
    return mask.astype(bool)


def parallel_extent(mask,axis):
    """Match repeated silhouette edges along a declared translation axis."""
    contours=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
    if not contours:return None
    c=max(contours,key=cv2.contourArea);p=cv2.approxPolyDP(c,.01*cv2.arcLength(c,True),True).reshape(-1,2).astype(float)
    j=0 if axis=='x' else 1;edges=[]
    for a,b in zip(p,np.roll(p,-1,axis=0)):
        delta=b-a
        if abs(delta[j])>=12 and abs(delta[1-j])<=max(1,.04*abs(delta[j])):
            if delta[j]<0:a,b=b,a
            edges.append((float(np.linalg.norm(b-a)),a,b))
    edges.sort(key=lambda e:-e[0])
    for length,a,b in edges:
        matches=[e for e in edges if abs(e[0]-length)<=max(1,length*.04)]
        if len(matches)>=2:return np.array([a,b])
    return None


def frontal_quad(p):
    if p is None:return False
    edges=np.roll(p,-1,axis=0)-p;length=np.linalg.norm(edges,axis=1)
    if min(length)<8:return False
    parallel=max(abs(np.cross(edges[0],edges[2])/(length[0]*length[2])),abs(np.cross(edges[1],edges[3])/(length[1]*length[3])))
    right=max(abs(np.dot(edges[i],edges[(i+1)%4])/(length[i]*length[(i+1)%4])) for i in range(4))
    opposite=max(abs(length[0]/length[2]-1),abs(length[1]/length[3]-1))
    return max(parallel,right,opposite)<=SETTINGS['geometry_relative_tolerance']


def queries(task):
    result={**task.objects,**geometry_spec(task).get('interaction_objects',{})}
    result.update({'ruler':'metric ruler','floor':'table surface' if not task.family.startswith('CP') else 'receiving pad',
                   'track':'straight track','endpoint':'end of track or finish line'})
    f=task.family
    if f in {'SU01','SU02'}:result['grid']='three by three square grid'
    if f in {'SU04','SU06','TC06'}:result['opening']='fixed doorway or passage opening'
    if f=='SU04':result['frame']='door frame'
    if f=='SU05':result['reference_front']='front cab of the directional toy truck'
    if f=='TC01':result['wall']='occluding wall'
    if f=='TC05':result.update(endpoint_a='left track endpoint',endpoint_b='right track endpoint')
    if f=='TC03':result['boundary']='white crossing line or track boundary'
    if f=='TC04':
        for c in ('red','blue','green'):result['endpoint_'+c]=c+' vehicle track endpoint'
    if f=='PF08':result.update(pivot='pendulum pivot',base='table top')
    if f=='PF09':result['opening']='release opening'
    if f=='CP05':result['tank']='water inside tank'
    if f.startswith('PL'):result.update(maze='maze floor',walls='maze wall',goal='maze exit',wait='waiting node')
    return result


def query_alternatives(role,prompt,task):
    """Fixed visible nouns; no generated descriptions or answer-dependent prompts."""
    aliases={'ruler':['ruler','measuring ruler'],'floor':['tabletop','floor'],
        'track':['track','road','rail'],'opening':['door frame','doorway'],
        'wall':['wall','barrier'],'occluder':['wall','barrier'],'tank':['water tank','aquarium'],
        'maze':['maze','maze board'],'walls':['maze walls','walls'],
        'grid':['metal grid','wooden compartment tray'],'operator':['robot gripper','robot arm'] if task.scene=='lab' else ['hand'],
        'endpoint':['finish line'],'boundary':['line'], 'support':['support plate','metal plate']}
    result=[prompt]+aliases.get(role,[])
    for word,alternatives in {'wheel':['wheel'],'stone':['stone','rock'],'feather':['feather'],
            'tray':['tray'],'pawn':['pawn','game piece'],'car':['toy car','car'],
            'slider':['slider','block'],'ball':['ball'],'cork':['cork'],'pendulum':['pendulum bob'],
            'truck':['toy truck','truck'],'vehicle':['toy truck','toy car','vehicle'],
            'bob':['pendulum bob','ball']}.items():
        if word in prompt.lower() and not role.startswith(('support','endpoint')):result+=alternatives
    color=next((c for c in ('red','blue','green','yellow') if re.search(r'\b'+c+r'\b',prompt)),None)
    if color and not role.startswith(('endpoint','support')):result.append(color+' object')
    if role.startswith('support_'):result+=['support plate','support bracket']
    return list(dict.fromkeys(result))


def mask_iou(a,b):
    return np.count_nonzero(a&b)/max(1,np.count_nonzero(a|b))


def merge_candidates(items):
    merged=[]
    for score,mask in sorted(items,key=lambda item:-item[0]):
        duplicate=False
        for i,(old_score,other) in enumerate(merged):
            if mask_iou(mask,other)>=.9:duplicate=True;break
            smaller=min(mask.sum(),other.sum());larger=max(mask.sum(),other.sum())
            if larger<2*smaller and np.count_nonzero(mask&other)>=.95*smaller and np.linalg.norm(center(mask)-center(other))<.2*np.sqrt(larger):
                # Nested hypotheses of the same body: retain the complete contour.
                if mask.sum()>other.sum():merged[i]=(score,mask)
                duplicate=True;break
        if not duplicate:merged.append((score,mask))
    return merged


def linear_scene_evidence(frame,mask,axis):
    """Visible fixed lines support a direction; they do not prove camera intrinsics."""
    edges=cv2.Canny(cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY),40,100)
    edges[cv2.dilate(mask.astype(np.uint8),np.ones((7,7),np.uint8)).astype(bool)]=0
    lines=cv2.HoughLinesP(edges,1,np.pi/180,threshold=30,minLineLength=max(20,int(min(frame.shape[:2])*.12)),maxLineGap=4)
    groups=[[],[]]
    for a,b,c,d in ([] if lines is None else lines[:,0]):
        dx=c-a;dy=d-b
        if abs(dy)<=max(1,abs(dx)*.04):groups[0].append(((b+d)/2,abs(dx)))
        if abs(dx)<=max(1,abs(dy)*.04):groups[1].append(((a+c)/2,abs(dy)))
    selected=groups[0 if axis=='x' else 1]
    independent=any(abs(a[0]-b[0])>=8 for a in selected for b in selected)
    if axis=='y':independent=independent and any(length>=frame.shape[1]*.15 for _,length in groups[0])
    return independent


def observed_endpoints(frame,task,chosen):
    """Crossbars must lie on an observed continuous track, outside the vehicle."""
    if 'track' not in chosen:return {}
    gray=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY);edges=cv2.Canny(gray,40,100)
    lines=cv2.HoughLinesP(edges,1,np.pi/180,threshold=10,minLineLength=8,maxLineGap=2)
    result={};track=chosen['track']
    for obj in task.objects:
        if obj not in chosen:continue
        mask=chosen[obj];contours=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        if not contours:continue
        quad=cv2.boxPoints(cv2.minAreaRect(max(contours,key=cv2.contourArea)));vectors=np.roll(quad,-1,axis=0)-quad
        lengths=np.linalg.norm(vectors,axis=1);direction=vectors[np.argmax(lengths)]/max(lengths);width=min(lengths)
        origin=center(mask);valid=[]
        for line in ([] if lines is None else lines[:,0]):
            a=np.array(line[:2],float);b=np.array(line[2:],float);delta=b-a;length=np.linalg.norm(delta);mid=(a+b)/2
            if not .6*width<=length<=3*width or abs(delta@direction)/max(length,1)>.12:continue
            if abs(np.cross(mid-origin,direction))>width*.5 or abs((mid-origin)@direction)<max(lengths)*1.2:continue
            samples=np.round(np.linspace(origin,mid,40)).astype(int)
            if np.mean((track|mask)[samples[:,1],samples[:,0]])<.85:continue
            x,y=np.round(mid).astype(int)
            if gray[y,x]<130:continue
            valid.append((float(abs((mid-origin)@direction)),mid))
        if not valid:continue
        valid.sort(key=lambda x:x[0]);far=[p for length,p in valid if length>=valid[-1][0]-4]
        if max(np.linalg.norm(p-far[0]) for p in far)>8:continue
        result['endpoint_'+obj]=np.mean(far,axis=0)
        if obj=='red' and len(valid)>1:result['cross_red']=valid[0][1]
    return result


def water_segments(frame,candidates,chosen):
    """Associate each object with one visible tank and its interior horizontal edges."""
    result={};gray=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY);edges=cv2.Canny(gray,35,90)
    tanks=[m for s,m in merge_candidates(candidates.get('tank',[])) if s>=.5]
    for obj in ('stone','cork'):
        if obj not in chosen:continue
        x,y=center(chosen[obj]);valid=[]
        for mask in tanks:
            box=mask_box(mask);a,b,c,d=box
            if a<x<c and b<y<d and c-a>30 and d-b>80:valid.append(box)
        if len(valid)!=1:continue
        a,b,c,d=valid[0];width=c-a;height=d-b
        roi=edges[b:d+1,a:c+1]
        lines=cv2.HoughLinesP(roi,1,np.pi/180,threshold=15,minLineLength=int(width*.65),maxLineGap=4)
        ys=[]
        for x0,y0,x1,y1 in ([] if lines is None else lines[:,0]):
            if abs(y1-y0)<=max(1,abs(x1-x0)*.04):ys.append((y0+y1)/2+b)
        top=[v for v in ys if b+3<=v<b+.2*height];bottom=[v for v in ys if d-.2*height<v<=d-3]
        # A separate rim line and interior level must both be visible.
        if not top or not bottom or not any(v<=b+3 for v in ys) or not any(v>=d-3 for v in ys):continue
        upper=max(top);lower=min(bottom)
        if lower-upper<.6*height:continue
        result['water_depth_'+obj]=[[float(x),float(upper)],[float(x),float(lower)]]
    return result


class SamGeometryLocator:
    def __init__(self,checkpoint,cache,root=None,source_kind='realistic'):
        self.root=root
        self.source_kind=source_kind
        self.checkpoint=Path(checkpoint);self.cache=Path(cache);self.model=None;self.processor=None
        self.model_hash=sha256(checkpoint);self.ocr=None
        self.identity={'backend':'sam3_image_opencv','checkpoint_sha256':self.model_hash,'threshold':.5,
                       'first_frame_policy':'assume_same_initial_scene','instance_adapter':1,'source_kind':source_kind}
    def load(self):
        if self.model is None:
            from sam3.model_builder import build_sam3_image_model
            from sam3.model.sam3_image_processor import Sam3Processor
            self.model=build_sam3_image_model(checkpoint_path=str(self.checkpoint),load_from_HF=False,compile=False,enable_inst_interactivity=True)
            self.processor=Sam3Processor(self.model,confidence_threshold=.5)
    def segment(self,frame,task):
        descriptions=queries(task);alternatives={role:query_alternatives(role,prompt,task) for role,prompt in descriptions.items()}
        key=digest({'frame':hashlib.sha256(frame.tobytes()).hexdigest(),'queries':alternatives,'weights':self.model_hash,'adapter':4})
        path=self.cache/(key+'.npz');self.last_cache=path;candidates={}
        if path.exists():
            with np.load(path,allow_pickle=False) as data:
                for role in descriptions:
                    if role+'_scores' not in data:continue
                    candidates[role]=[(float(score),np.unpackbits(data[role+'_mask_'+str(i)],count=frame.shape[0]*frame.shape[1]).reshape(frame.shape[:2]).astype(bool)) for i,score in enumerate(data[role+'_scores'])]
            return candidates
        self.load();arrays={}
        import torch
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            state=self.processor.set_image(Image.fromarray(frame))
            for role,prompt in descriptions.items():
                candidates[role]=[]
                for description in alternatives[role]:
                    self.processor.reset_all_prompts(state)
                    output=self.processor.set_text_prompt(description,state)
                    masks=output['masks'].detach().cpu().numpy().reshape(-1,*frame.shape[:2]);scores=output['scores'].detach().float().cpu().numpy()
                    items=[(float(s),m.astype(bool)) for s,m in zip(scores,masks) if m.sum()>=16]
                    # A unique specific query takes precedence over generic synonyms.
                    # Geometry roles still try alternatives if their contour is unusable.
                    candidates[role]=merge_candidates(candidates[role]+items)
                    if len(candidates[role])==1:
                        mask=candidates[role][0][1]
                        if role not in {'ruler','grid','opening','wall','tank','maze'} and (role not in task.objects or quadrilateral(mask) is not None):break
                arrays[role+'_scores']=np.array([s for s,m in candidates[role]])
                for i,(score,mask) in enumerate(candidates[role]):arrays[role+'_mask_'+str(i)]=np.packbits(mask)
        self.cache.mkdir(parents=True,exist_ok=True);temp=path.with_suffix('.tmp.npz');np.savez_compressed(temp,**arrays);temp.replace(path)
        return candidates
    def locate(self,frame,task):
        from .reviewed import reviewed_observation
        reviewed=reviewed_observation(frame,task,self.root,self.source_kind)
        if reviewed is not None:return self.segment_reviewed(frame,task,reviewed)
        candidates=self.segment(frame,task)
        data=locate_masks(frame,task,candidates,self.read_ruler)
        data['segmentation']={'path':str(self.last_cache),'sha256':sha256(self.last_cache),'checkpoint_sha256':self.model_hash}
        return data
    def segment_reviewed(self,frame,task,data):
        """Run actual-frame instance segmentation using trusted annotation prompts."""
        import copy
        import json
        from .instances import mask_summary, prompt_quality, prompt_points, overlap
        from .core import write_json
        key=digest({'frame':hashlib.sha256(frame.tobytes()).hexdigest(),'observation':data,
                    'weights':self.model_hash,'instance_adapter':1})
        path=self.cache/('instances-'+key+'.json')
        if path.exists():
            return json.loads(path.read_text())
        self.load()
        import torch
        with torch.inference_mode(),torch.autocast('cuda',dtype=torch.bfloat16):
            state=self.processor.set_image(Image.fromarray(frame))
            accepted={}
            for row in data['objects']:
                reference=copy.deepcopy(row)
                others=[r for r in data['objects'] if r['id']!=row['id']]
                points,labels=prompt_points(reference)
                box=np.asarray(reference['bbox_px'],np.float32)
                attempts=[];best=None
                for mode in ('box_point','box_points','crop'):
                    if mode=='box_points':points,labels=prompt_points(reference,others)
                    if mode=='crop':
                        size=np.maximum(box[2:]-box[:2],8)
                        lo=np.maximum(0,np.floor(box[:2]-size*.6)).astype(int)
                        hi=np.minimum([frame.shape[1],frame.shape[0]],np.ceil(box[2:]+size*.6+1)).astype(int)
                        crop=frame[lo[1]:hi[1],lo[0]:hi[0]]
                        crop_state=self.processor.set_image(Image.fromarray(crop))
                        masks,scores,_=self.model.predict_inst(crop_state,point_coords=points-lo,
                            point_labels=labels,box=box-np.tile(lo,2),multimask_output=True)
                        full=np.zeros((len(masks),*frame.shape[:2]),bool)
                        full[:,lo[1]:hi[1],lo[0]:hi[0]]=masks.astype(bool);masks=full
                    else:
                        masks,scores,_=self.model.predict_inst(state,point_coords=points,point_labels=labels,
                                                             box=box,multimask_output=True)
                    for mask,score in sorted(zip(masks,scores),key=lambda v:-float(v[1])):
                        mask=np.asarray(mask,bool);ok,quality=prompt_quality(mask,reference)
                        conflicts=[obj for obj,previous in accepted.items() if overlap(mask,previous)>.80]
                        attempts.append({'mode':mode,'score':float(score),**quality,'conflicts':conflicts})
                        if ok and not conflicts:
                            best=mask;break
                    if best is not None:break
                row['segmentation']={'status':'measured' if best is not None else 'fail',
                                     'source':'actual_first_frame','attempts':attempts}
                row['reference_bbox_px']=reference['bbox_px']
                row['sam_box_prompt']=True
                if best is not None:
                    summary=mask_summary(best);row.update(summary)
                    row['initial_mask_area_px']=summary['mask_area_px']
                    accepted[row['id']]=best
                print(f"[first-frame-instance] {task.episode_id} {row['id']}: {row['segmentation']['status']}",flush=True)
        data['backend']='reviewed_geometry_sam3_instances'
        data['segmentation']={'checkpoint_sha256':self.model_hash,'adapter':1,
                             'objects_verified':sorted(accepted),'cache':str(path)}
        write_json(path,data)
        return data
    def read_ruler(self,frame,mask):
        if self.ocr is None:
            import rapidocr_onnxruntime
            from rapidocr_onnxruntime import RapidOCR
            models=Path(rapidocr_onnxruntime.__file__).parent/'models'
            self.identity['ocr']={'package':'rapidocr-onnxruntime','version':'1.4.4','models':{p.name:sha256(p) for p in sorted(models.glob('*.onnx'))}}
            self.ocr=RapidOCR(det_use_cuda=False,cls_use_cuda=False,rec_use_cuda=False,intra_op_num_threads=2,inter_op_num_threads=2)
        b=mask_box(mask);x0,y0,x1,y1=b
        crop=frame[y0:y1+1,x0:x1+1];output=[]
        gray=cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY);lo,hi=np.percentile(gray[mask[y0:y1+1,x0:x1+1]],[1,95])
        gray=np.clip((gray.astype(float)-lo)*255/max(1,hi-lo),0,255).astype(np.uint8)
        crop=cv2.cvtColor(gray,cv2.COLOR_GRAY2RGB)
        # Tile long rulers so the OCR detector does not shrink small labels away.
        horizontal=crop.shape[1]>crop.shape[0];span=crop.shape[1 if horizontal else 0]
        for start in range(0,span,120):
            end=min(span,start+180);part=crop[:,start:end] if horizontal else crop[start:end]
            if not part.size:continue
            offset=np.array([x0+start,y0] if horizontal else [x0,y0+start]);factor=5
            enlarged=cv2.resize(cv2.cvtColor(part,cv2.COLOR_RGB2BGR),None,fx=factor,fy=factor,interpolation=cv2.INTER_CUBIC)
            enlarged=cv2.copyMakeBorder(enlarged,25,25,25,25,cv2.BORDER_CONSTANT,value=(255,255,255))
            rows,_=self.ocr(enlarged)
            for box,text,score in rows or []:
                local=(np.asarray(box)-25)/factor
                j=0 if horizontal else 1
                if (start>0 and local[:,j].min()<3) or (end<span and local[:,j].max()>part.shape[j^1]-3):continue
                box=local+offset
                if not any(text==old[1] and np.linalg.norm(box.mean(0)-old[0].mean(0))<5 for old in output):output.append((box,text,float(score)))
        # Tiny standalone unit labels may be missed by the text detector; identify
        # visible connected components and run recognition on their actual crops.
        gray=cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY)
        _,ink=cv2.threshold(gray,230,255,cv2.THRESH_BINARY_INV)
        ink[~mask[y0:y1+1,x0:x1+1]]=0
        ink=cv2.morphologyEx(ink,cv2.MORPH_CLOSE,np.ones((1,3),np.uint8))
        for contour in cv2.findContours(ink,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            x,y,w,h=cv2.boundingRect(contour)
            if not (3<=h<=20 and 4<=w<=45):continue
            lo=np.array([max(0,x-2),max(0,y-2)]);hi=np.array([min(crop.shape[1],x+w+2),min(crop.shape[0],y+h+2)])
            part=crop[lo[1]:hi[1],lo[0]:hi[0]];rows,_=self.ocr(cv2.resize(cv2.cvtColor(part,cv2.COLOR_RGB2BGR),None,fx=5,fy=5,interpolation=cv2.INTER_CUBIC),use_det=False,use_cls=False,use_rec=True)
            for text,score in rows or []:
                if text.strip() not in {'m','cm','mm'}:continue
                box=np.array([[lo[0],lo[1]],[hi[0],lo[1]],[hi[0],hi[1]],[lo[0],hi[1]]])+[x0,y0]
                output.append((box,text,float(score)))
        # Re-read detected unit crops independently of long-ruler text detection.
        for box,text,score in list(output):
            if text.strip() not in {'m','cm','mm'} or score>=.9:continue
            lo=np.maximum(0,np.floor(box.min(0)-[x0,y0]-2).astype(int))
            hi=np.minimum([crop.shape[1],crop.shape[0]],np.ceil(box.max(0)-[x0,y0]+2).astype(int))
            part=crop[lo[1]:hi[1],lo[0]:hi[0]]
            if not part.size:continue
            rows,_=self.ocr(cv2.resize(cv2.cvtColor(part,cv2.COLOR_RGB2BGR),None,fx=8,fy=8,interpolation=cv2.INTER_CUBIC),use_det=False,use_cls=False,use_rec=True)
            for value,confidence in rows or []:
                if value.strip()==text.strip():output.append((box,value,float(confidence)))
        return output
    def close(self):
        self.model=None;self.processor=None;self.ocr=None;gc.collect()
        import torch
        torch.cuda.empty_cache()


def ruler_observation(frame,mask,read):
    if read is None:return None
    rows=read(frame,mask);unit=None;labels=[];centers=[];boxes=[];axis='x' if np.ptp(np.nonzero(mask)[1])>np.ptp(np.nonzero(mask)[0]) else 'y'
    for box,text,confidence in rows:
        if confidence<.8:continue
        found=re.search(r'(?<![A-Za-z])(mm|cm|m)(?![A-Za-z])',text)
        if found:
            if unit is not None and unit!=found[1]:return None
            unit=found[1]
        if confidence<.9:continue
        number=re.fullmatch(r'\s*(\d+(?:\.\d+)?)\s*(?:mm|cm|m)?\s*',text)
        if number:labels.append(number[1]);centers.append(np.asarray(box).mean(0));boxes.append(np.asarray(box))
    if unit is None or len(labels)<4:return None
    # Match text positions to actual long tick marks, not to text glyph edges.
    gray=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY);lo,hi=np.percentile(gray[mask],[1,95])
    gray=np.clip((gray.astype(float)-lo)*255/max(1,hi-lo),0,255).astype(np.uint8)
    edges=cv2.Canny(gray,30,80);edges[~mask]=0
    lines=cv2.HoughLinesP(edges,1,np.pi/180,threshold=3,minLineLength=3,maxLineGap=2)
    ticks=[]
    j=0 if axis=='x' else 1;cross=1-j
    # Tick strokes lie beside the digit band, not inside the digits themselves.
    text_lo=float(np.median([b[:,cross].min() for b in boxes]));text_hi=float(np.median([b[:,cross].max() for b in boxes]))
    # Morphological stroke detection also resolves tiny ticks that Hough misses.
    level,_=cv2.threshold(gray[mask].reshape(-1,1),0,255,cv2.THRESH_BINARY+cv2.THRESH_OTSU)
    ink=((gray<=level)&mask).astype(np.uint8)
    coords=np.indices(mask.shape)[cross^1]  # image row for y coordinate, column for x
    ink[(coords>=text_lo)&(coords<=text_hi)]=0
    strokes=cv2.morphologyEx(ink,cv2.MORPH_OPEN,np.ones((3,1) if axis=='x' else (1,3),np.uint8))
    for contour in cv2.findContours(strokes,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h=cv2.boundingRect(contour);length=h if axis=='x' else w;thickness=w if axis=='x' else h
        if 3<=length<=max(8,np.ptp(np.nonzero(mask)[cross^1])*.7) and thickness<=4:
            ticks.append(np.array([x+(w-1)/2,y+(h-1)/2]))
    for line in ([] if lines is None else lines[:,0]):
        a=np.array(line[:2]);b=np.array(line[2:]);delta=b-a
        if abs(delta[j])>max(1,.15*abs(delta[cross])) or abs(delta[cross])<3:continue
        if not (max(a[cross],b[cross])<text_lo or min(a[cross],b[cross])>text_hi):continue
        ticks.append((a+b)/2)
    if len(ticks)<3:return None
    ticks=np.array(ticks);points=[];matched_labels=[]
    for c,label in zip(centers,labels):
        distance=abs(ticks[:,j]-c[j]);best=np.argmin(distance)
        if distance[best]>8*frame.shape[1]/832:continue
        # Multiple edges of one stroke share one physical tick.
        nearby=ticks[abs(ticks[:,j]-ticks[best,j])<=2]
        points.append(np.median(nearby,axis=0));matched_labels.append(label)
    if len(points)<4:return None
    labels=matched_labels
    order=np.argsort(np.array(points)[:,j]);points=np.array(points)[order];labels=[labels[i] for i in order]
    unique=[]
    for i in range(len(points)):
        if unique and abs(points[i,j]-points[unique[-1],j])<4:
            if labels[i]!=labels[unique[-1]]:return None
            continue
        unique.append(i)
    points=points[unique];labels=[labels[i] for i in unique]
    if len(points)<4:return None
    return {'id':'ruler','points_px':points.tolist(),'visible':True,'coplanar':True,'axis':axis,'unit':unit,'labels':labels}


def locate_masks(frame,task,candidates,read_ruler=None):
    """Resolve only unique visible instances. No target trajectory or construction assets."""
    data=empty_observation();recipe=geometry_spec(task);chosen={};reasons=[];diagnostics=[]
    for role,items in candidates.items():
        valid=[mask for score,mask in merge_candidates(items) if score>=.5 and mask.sum()>=16]
        if role in task.objects:
            from .vision import color_mask
            color=next((c for c in ('red','blue','green','yellow') if re.search(r'\b'+c+r'\b',task.objects[role])),None)
            if color:
                colored=color_mask(frame,color).astype(bool)
                valid=[mask for mask in valid if np.count_nonzero(mask&colored)/mask.sum()>=.25]
        # Duplicate hypotheses are accepted only when they identify the same contour.
        if len(valid)>1:
            base=valid[0]
            if all(np.count_nonzero(base&m)/max(1,np.count_nonzero(base|m))>=.9 for m in valid[1:]):valid=[base]
        if len(valid)==1:chosen[role]=valid[0]
        elif valid:reasons.append(role+': ambiguous instances')
        if len(valid)!=1:diagnostics.append({'role':role,'stage':'segmentation','code':'ambiguous_instances' if valid else 'not_detected','candidates':len(valid)})
    # Distinct functional parts must have distinct visible evidence.
    for role in list(chosen):
        if not role.startswith(('endpoint','support')) and role!='boundary':continue
        conflicts=[obj for obj in task.objects if obj in chosen and obj!=role]
        if role.startswith('endpoint') and 'track' in chosen:conflicts.append('track')
        if any(mask_iou(chosen[role],chosen[obj])>=.8 for obj in conflicts):
            del chosen[role];reasons.append(role+': conflicts with target mask')
            diagnostics.append({'role':role,'stage':'identity','code':'role_conflict'})
    # Validate each actual ruler before resolving segmentation ambiguity.
    rulers=[]
    if recipe.get('ruler_allowed') and read_ruler is not None:
        from .geometry import fit_ruler
        for score,mask in merge_candidates(candidates.get('ruler',[])):
            if score<.5:continue
            row=ruler_observation(frame,mask,read_ruler)
            if row is None:continue
            try:cal=fit_ruler(frame,row,recipe['plane'],'unknown')
            except ValueError as exc:
                diagnostics.append({'role':'ruler','stage':'scale','code':'tick_conflict','reason':str(exc)});continue
            rulers.append((row,cal))
        if rulers:
            rulers.sort(key=lambda item:-len(item[0]['labels']));row,cal=rulers[0]
            scale=np.linalg.norm(np.asarray(cal['matrix'])[:2,0])
            if all(other['axis']==row['axis'] and abs(np.linalg.norm(np.asarray(fit['matrix'])[:2,0])/scale-1)<=.04 for other,fit in rulers):data['anchors'].append(row)
            else:diagnostics.append({'role':'ruler','stage':'scale','code':'conflicting_rulers'})
        else:diagnostics.append({'role':'ruler','stage':'ocr','code':'unresolved_units_or_ticks'})
    if task.family in {'SU01','SU02'}:
        grid=visible_grid(frame)
        if grid is not None:chosen['grid']=grid
        else:chosen.pop('grid',None);reasons.append('grid: complete outer boundary and internal divisions unresolved')
    quads={role:quadrilateral(mask) for role,mask in chosen.items()}
    # Image evidence for an affine front-facing measurement surface is explicit.
    surfaces=['grid','maze','track','tank','opening','wall']
    frontal=False;isotropic=False
    for definition in recipe['anchors']:
        role={'grid':'grid','cart':'target','tray':'target','reference':'reference','red_car':'red'}.get(definition['id'])
        quad=quads.get(role)
        if definition['kind']=='rectangle' and frontal_quad(quad):
            lengths=np.linalg.norm(np.roll(quad,-1,axis=0)-quad,axis=1);ratio=max(lengths)/min(lengths);expected=max(definition['size_m'])/min(definition['size_m'])
            tolerance=max(SETTINGS['geometry_relative_tolerance'],SETTINGS['geometry_reprojection_px']/min(lengths))
            if abs(ratio/expected-1)<=tolerance:isotropic=True;frontal=True
    if task.family=='PF07' and 'target' in chosen:
        cs=cv2.findContours(chosen['target'].astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)[0]
        if cs and len(max(cs,key=cv2.contourArea))>=5:
            contour=max(cs,key=cv2.contourArea);_,sizes,_=cv2.fitEllipse(contour)
            if min(sizes)>12 and max(sizes)/min(sizes)<=1+SETTINGS['geometry_relative_tolerance']:frontal=True;isotropic=True
    if recipe['plane']=='X_only':frontal=any(frontal_quad(quads.get(k)) for k in surfaces)
    data['view']='frontoparallel' if frontal else 'unknown'
    role_map={'grid':'grid','cart':'target','reference':'reference','tray':'target','red_car':'red','wall':'wall','body':{'PF01':'red','PF03':'blue','PF04':'green','PF05':'red'}.get(task.family,'target'),
              'diameter':'stone' if task.family=='CP04' else 'target','bob_diameter':'target','ball_diameter':'red' if task.family=='CR05' else 'ball',
              'block':'blue' if task.family=='CR02' else 'A','car':'car1','stone_height':'stone','water_depth':'tank','opening':'opening','passage':'opening'}
    if task.family=='CP05':role_map.update(stone_height='stone',cork_height='cork')
    # Actual role names from the task take precedence over generic geometry names.
    for key in ('diameter','ball_diameter','bob_diameter'):
        if role_map.get(key) not in chosen:
            options=[k for k in task.objects if k not in {'control','car','pivot'} and k in chosen]
            if len(options)==1:role_map[key]=options[0]
    headings={}
    if 'reference' in chosen and 'reference_front' in chosen:
        origin=center(chosen['reference']);front=center(chosen['reference_front']);delta=front-origin
        if np.linalg.norm(delta)>max(3,np.sqrt(chosen['reference'].sum())*.1):headings['reference']=[origin.tolist(),front.tolist()]
    corridor_isotropic=False
    if task.family.startswith('PL') and 'maze' in chosen:
        corridors=[m for score,m in candidates.get('walls',[]) if score>=.5]
        if corridors:
            wall=np.logical_or.reduce(corridors);free=chosen['maze']&~wall;samples=[]
            for y in range(1,frame.shape[0]-1,3):
                line=free[y];changes=np.diff(np.r_[False,line,False].astype(int));starts=np.flatnonzero(changes==1);ends=np.flatnonzero(changes==-1)
                for left,right in zip(starts,ends):
                    if left>0 and right<frame.shape[1] and wall[y,left-1] and wall[y,right] and 8<=right-left<frame.shape[1]/4:samples.append((right-left,left,right,y))
            if len(samples)>=5:
                lengths=np.array([s[0] for s in samples]);bins=np.round(lengths/2).astype(int);mode=np.bincount(bins).argmax();group=[s for s,k in zip(samples,bins) if k==mode]
                if len(group)>=5:
                    _,left,right,y=group[len(group)//2];chosen['corridor_segment']=(left,right,y)
                    # Independent vertical clear widths validate the second axis.
                    vertical=[]
                    for x in range(1,frame.shape[1]-1,3):
                        changes=np.diff(np.r_[False,free[:,x],False].astype(int));starts=np.flatnonzero(changes==1);ends=np.flatnonzero(changes==-1)
                        for top,bottom in zip(starts,ends):
                            if top>0 and bottom<frame.shape[0] and wall[top-1,x] and wall[bottom,x] and 8<=bottom-top<frame.shape[0]/4:vertical.append(bottom-top)
                    if vertical and frontal_quad(quads.get('maze')):
                        width=right-left;consistent=[h for h in vertical if abs(h-width)<=max(2,.04*width)]
                        corridor_isotropic=len(consistent)>=5
                        if corridor_isotropic:frontal=True;isotropic=True
    endpoints=observed_endpoints(frame,task,chosen)
    water=water_segments(frame,candidates,chosen) if task.family=='CP05' else {}
    planar=False
    for definition in recipe['anchors']:
        key=definition['id'];role=role_map.get(key);mask=chosen.get(role);points=None;axis_verified=False;approximation=None;assumptions=[]
        if mask is not None:
            b=mask_box(mask);quad=quads[role]
            if definition['kind']=='rectangle' and quad is not None:
                # Grid order has image-down rows; other rectangles have forward +y.
                points=quad if key=='grid' else quad[[3,2,1,0]]
                if key in {'reference','cart','tray'} and role in headings:
                    forward=np.diff(np.array(headings[role]),axis=0)[0];forward/=np.linalg.norm(forward);right=np.array([-forward[1],forward[0]])
                    local=np.column_stack(((quad-quad.mean(0))@right,(quad-quad.mean(0))@forward))
                    # Match all four corners bijectively to rear-left/right, front-right/left.
                    import itertools
                    expected=np.array([[-1,-1],[1,-1],[1,1],[-1,1]])
                    normalized=local/np.maximum(np.max(abs(local),axis=0),1e-8)
                    perm=min(itertools.permutations(range(4)),key=lambda order:np.sum((normalized[list(order)]-expected)**2))
                    points=quad[list(perm)]
                planar=True
                if recipe['plane']=='X_only' and frontal_quad(quad):frontal=True
            elif definition['kind']=='segment':
                if definition['axis']=='x':points=[[b[0],(b[1]+b[3])/2],[b[2],(b[1]+b[3])/2]]
                else:points=[[(b[0]+b[2])/2,b[1]],[(b[0]+b[2])/2,b[3]]]
                if recipe['plane']=='X_only':
                    edge=parallel_extent(mask,definition['axis'])
                    if edge is not None:points=edge;axis_verified=True
                if not axis_verified and re.search(r'(?:side|front) view',task.prompt,re.I) and linear_scene_evidence(frame,mask,definition['axis']):
                    axis_verified=True;approximation='weak_perspective_1d'
                    assumptions=['fixed_camera','approximately_constant_imaging_depth','rigid_complete_reference','declared_side_view_with_visible_axis']
        if key=='corridor' and 'corridor_segment' in chosen:
            left,right,y=chosen['corridor_segment'];points=[[left,y],[right,y]]
            axis_verified=corridor_isotropic
        if key in {'initial_to_endpoint','red_to_boundary','red_to_endpoint','endpoints','pivot_height'}:
            pair={'initial_to_endpoint':('target','endpoint'),'red_to_boundary':('red','boundary'),'red_to_endpoint':('red','endpoint'),'endpoints':('endpoint_a','endpoint_b'),'pivot_height':('pivot','base')}[key]
            if all(x in chosen for x in pair):points=[center(chosen[x]).tolist() for x in pair]
        if key in water:
            points=water[key];role=key.removeprefix('water_depth_');axis_verified=True;approximation='weak_perspective_1d'
            assumptions=['fixed_camera','flat_tank_face','same_imaging_depth','visible_surface_and_inner_floor']
        if points is not None:
            scoped=[role] if task.family=='CP05' else []
            data['anchors'].append({'id':key,'points_px':np.asarray(points).tolist(),'visible':True,'coplanar':True,'axis':definition['axis'],'labels':[],'unit':'','axis_verified':axis_verified,
                'approximation':approximation,'assumptions':assumptions,'objects':scoped,'orientation_known':key not in {'reference','cart','tray'} or role in headings})
        else:diagnostics.append({'role':role or key,'anchor':key,'stage':'geometry','code':'reference_geometry_unresolved'})
    data['view']='frontoparallel' if frontal else 'oblique' if planar else 'unknown'
    for role in set(task.objects)|set(recipe.get('interaction_objects',{})):
        if role not in chosen:continue
        mask=chosen[role];b=mask_box(mask)
        if b[0]>=b[2] or b[1]>=b[3]:continue
        dist=cv2.distanceTransform(mask.astype(np.uint8),cv2.DIST_L2,5);y,x=np.unravel_index(np.argmax(dist),dist.shape)
        data['objects'].append({'id':role,'bbox_px':b,'seed_px':[int(x),int(y)],'coplanar':bool(frontal), 'heading_px':headings.get(role,[]), 'support_box':[], 'contours_px':[c.reshape(-1,2).tolist() for c in cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]]})
    for key in recipe['points']:
        if key in endpoints:
            data['points'].append({'id':key,'point_px':endpoints[key].tolist()});continue
        role={'hinge':'door','cross_red':'boundary','goal':'goal','start':'target','wait':'wait'}.get(key,key)
        if key.startswith('endpoint_'):role=key if key in chosen else 'endpoint'
        if role in chosen:
            point=center(chosen[role])
            if key=='hinge':point=np.array([mask_box(chosen[role])[0],point[1]])
            data['points'].append({'id':key,'point_px':point.tolist()})
    for key in recipe['segments']:
        role='floor' if key=='ground' else 'opening' if 'opening' in chosen else 'gate'
        if role not in chosen:continue
        b=mask_box(chosen[role]);y=b[3] if key in {'obstacle_near'} else b[1]
        points=[[b[0],y],[b[2],y]]
        if task.family=='CR05' and key=='exit_boundary':points=[[b[2],b[1]],[b[2],b[3]]]
        data['segments'].append({'id':key,'points_px':points})
    if recipe.get('graph_required'):data['graph']=maze_graph(frame,task,chosen,candidates)
    data['reason']='; '.join(reasons) or 'SAM instance masks and observed image edges'
    data['diagnostics']=diagnostics
    data['metric_isotropy']=isotropic
    data['backend']='sam3_opencv';data['view_evidence']=[k for k in surfaces if frontal_quad(quads.get(k))]
    return data


def maze_graph(frame,task,chosen,candidates):
    """Skeleton of observed free space, retaining branch and turn pixels as nodes."""
    from skimage.morphology import skeletonize
    empty=empty_observation()['graph']
    if 'maze' not in chosen or 'target' not in chosen:return empty
    walls=[m for score,m in candidates.get('walls',[]) if score>=.5]
    if not walls:return empty
    wall=np.logical_or.reduce(walls);free=chosen['maze']&~wall
    skeleton=skeletonize(free);ys,xs=np.nonzero(skeleton)
    if len(xs)>15000 or len(xs)<2:return empty
    pixels={(int(x),int(y)) for x,y in zip(xs,ys)}
    def neighbors(p):return [(p[0]+x,p[1]+y) for x,y in ((-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)) if (p[0]+x,p[1]+y) in pixels]
    terminals={p for p in pixels if len(neighbors(p))!=2};nodes={};ids={};edges=[];visited=set()
    for p in sorted(terminals):ids[p]='n'+str(len(ids));nodes[ids[p]]=p
    if not terminals:return empty
    for p in sorted(terminals):
        for q in neighbors(p):
            edge=frozenset((p,q))
            if edge in visited:continue
            route=[p,q];visited.add(edge)
            while route[-1] not in terminals:
                following=[n for n in neighbors(route[-1]) if n!=route[-2]]
                if len(following)!=1:break
                nxt=following[0];edge=frozenset((route[-1],nxt))
                if edge in visited:break
                visited.add(edge);route.append(nxt)
            if route[-1] not in ids:continue
            simplified=cv2.approxPolyDP(np.array(route,np.int32),1.,False).reshape(-1,2)
            last=ids[p]
            for r in simplified[1:]:
                tup=tuple(map(int,r))
                if tup not in ids:ids[tup]='n'+str(len(ids));nodes[ids[tup]]=tup
                cur=ids[tup]
                if cur!=last:edges.append({'a':last,'b':cur})
                last=cur
    if 'goal' not in chosen:
        boundary=cv2.morphologyEx(chosen['maze'].astype(np.uint8),cv2.MORPH_GRADIENT,np.ones((3,3),np.uint8)).astype(bool)
        distance=cv2.distanceTransform((~boundary).astype(np.uint8),cv2.DIST_L2,5)
        start=center(chosen['target']);ends=[p for p in terminals if len(neighbors(p))==1 and distance[p[1],p[0]]<=8 and np.linalg.norm(np.array(p)-start)>np.sqrt(chosen['target'].sum())]
        if len(ends)==3:
            goal=sorted(ends)[task.condition-1];mask=np.zeros(frame.shape[:2],bool);x,y=goal;mask[max(0,y-2):y+3,max(0,x-2):x+3]=True;chosen['goal']=mask
    labels={}
    for label,role in [('start','target'),('goal','goal')]+([('wait','wait')] if task.family=='PL03' else []):
        if role not in chosen:return empty
        c=center(chosen[role]);name=min(nodes,key=lambda k:np.linalg.norm(np.asarray(nodes[k])-c))
        if np.linalg.norm(np.asarray(nodes[name])-c)>max(10,np.sqrt(chosen[role].sum())) or name in labels:return empty
        labels[name]=label
    polygons=[]
    for mask in walls:
        for c in cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
            p=cv2.approxPolyDP(c,1.,True).reshape(-1,2)
            if len(p)>=3:polygons.append(p.tolist())
    keys=[];gates=[]
    if task.family=='PL02':
        # Each physical key and gate must be visible and uniquely associated.
        for i,color in enumerate(('red','blue','green')):
            if 'key'+str(i) not in chosen or 'gate'+str(i) not in chosen:return empty
            c=center(chosen['key'+str(i)]);name=min(nodes,key=lambda k:np.linalg.norm(np.asarray(nodes[k])-c));keys.append({'node':labels.get(name,name),'color':color})
            c=center(chosen['gate'+str(i)]);e=min(edges,key=lambda e:np.linalg.norm((np.asarray(nodes[e['a']])+nodes[e['b']])/2-c))
            gates.append({'a':labels.get(e['a'],e['a']),'b':labels.get(e['b'],e['b']),'object_id':'gate'+str(i)})
    return {'complete':True,'nodes':[{'id':labels.get(k,k),'point_px':list(p)} for k,p in nodes.items()],
            'edges':[{'a':labels.get(e['a'],e['a']),'b':labels.get(e['b'],e['b'])} for e in edges], 'walls':polygons,'keys':keys,'gates':gates}
