"""First-frame observations and public dimensions. No construction asset reader."""
from __future__ import annotations
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from .core import digest, write_json
from .geometry_spec import geometry_spec
from .specs import SETTINGS


def validate_observation(data,task,shape):
    if data.get('frame_id')!=0:raise ValueError('Geometry may only cite frame 0')
    if data.get('view') not in {'frontoparallel','oblique','unknown'}:raise ValueError('Unknown viewing geometry')
    h,w=shape[:2]
    def point(p):
        p=np.asarray(p,float)
        if p.shape!=(2,) or not np.isfinite(p).all() or not (0<=p[0]<w and 0<=p[1]<h):raise ValueError('Point outside actual first frame')
    def box(b):
        if len(b)!=4:raise ValueError('Invalid complete-object box')
        point(b[:2]);point(b[2:])
        if b[0]>=b[2] or b[1]>=b[3]:raise ValueError('Degenerate box')
    recipe=geometry_spec(task);allowed={a['id'] for a in recipe['anchors']}|({'ruler'} if recipe.get('ruler_allowed') else set())
    for key,ids in [('anchors',allowed),('objects',set(task.objects)|set(recipe.get('interaction_objects',{}))),('points',set(recipe['points'])),('segments',set(recipe['segments']))]:
        seen=set()
        for row in data.get(key,[]):
            if row['id'] not in ids or row['id'] in seen:raise ValueError('Unknown/duplicate geometry ID: '+row['id'])
            seen.add(row['id'])
            if key=='objects':
                box(row['bbox_px']);point(row['seed_px'])
                x,y=row['seed_px'];a,b,c,d=row['bbox_px']
                if not (a<=x<=c and b<=y<=d):raise ValueError('Seed outside object')
                if row.get('support_box'):box(row['support_box'])
                if len(row.get('heading_px',[])) not in {0,2}:raise ValueError('Heading needs two visible points')
                for p in row.get('heading_px',[]):point(p)
                if row.get('rotation_marker_px') is not None:
                    point(row['rotation_marker_px']);x,y=row['rotation_marker_px']
                    if not (a<=x<=c and b<=y<=d):raise ValueError('Rotation marker outside object')
            elif key=='points':point(row['point_px'])
            else:
                for p in row['points_px']:point(p)
                if key=='segments' and len(row['points_px'])!=2:raise ValueError('Boundary needs two points')
    graph=data.get('graph',{})
    ids=set()
    for n in graph.get('nodes',[]):
        if n['id'] in ids:raise ValueError('Duplicate graph node')
        ids.add(n['id']);point(n['point_px'])
    for e in graph.get('edges',[])+graph.get('gates',[]):
        if e['a'] not in ids or e['b'] not in ids or e['a']==e['b']:raise ValueError('Invalid observed edge')
    for k in graph.get('keys',[]):
        if k['node'] not in ids or k['color'] not in {'red','blue','green'}:raise ValueError('Invalid observed key')
    for gate in graph.get('gates',[]):
        if gate['object_id'] not in {'gate0','gate1','gate2'}:raise ValueError('Invalid gate identity')
    for wall in graph.get('walls',[]):
        if len(wall)<3:raise ValueError('Incomplete wall polygon')
        for p in wall:point(p)
    return data


def empty_observation(reason=''):
    return {'frame_id':0,'view':'unknown','anchors':[],'objects':[],'points':[],'segments':[],
            'graph':{'complete':False,'nodes':[],'edges':[],'keys':[],'gates':[],'walls':[]},'reason':reason}


def project(points,matrix):
    p=np.asarray(points,float)
    if p.size==0:return p
    return cv2.perspectiveTransform(p.reshape(1,-1,2),np.asarray(matrix,float))[0].reshape(p.shape)


def supported_points(frame,points,rectangle=False):
    """Refine only against local observed edges, never target motion."""
    gray=cv2.cvtColor(frame,cv2.COLOR_RGB2GRAY);edges=cv2.Canny(gray,40,120)
    factor=max(frame.shape[1]/832,frame.shape[0]/480)
    # Thick grid rails locate the initial intersection within a wider search area;
    # the returned point must still be an actual observed corner/edge.
    radius=max(2,round((8 if rectangle else SETTINGS['geometry_reprojection_px'])*factor));out=[]
    corners=cv2.goodFeaturesToTrack(gray,2000,.01,max(2,round(3*factor))) if rectangle else None
    for x,y in points:
        if rectangle:
            tolerance=max(2,round(SETTINGS['geometry_reprojection_px']*factor));a=max(0,int(x)-tolerance);b=max(0,int(y)-tolerance)
            ys,xs=np.nonzero(edges[b:min(edges.shape[0],int(y)+tolerance+1),a:min(edges.shape[1],int(x)+tolerance+1)])
            if len(xs) and np.min((xs+a-x)**2+(ys+b-y)**2)<=tolerance**2:
                # Keep a line-intersection estimate already supported by edges.
                # Snapping to an inner texture corner can shrink a small object.
                out.append([float(x),float(y)]);continue
        if corners is not None:
            candidates=corners[:,0];dist=np.linalg.norm(candidates-[x,y],axis=1);j=int(np.argmin(dist))
            if dist[j]<=radius:out.append(candidates[j].tolist());continue
        a=max(0,int(x)-radius);b=max(0,int(y)-radius)
        ys,xs=np.nonzero(edges[b:min(edges.shape[0],int(y)+radius+1),a:min(edges.shape[1],int(x)+radius+1)])
        if not len(xs):raise ValueError('Anchor lacks local edge evidence')
        distance=(xs+a-x)**2+(ys+b-y)**2;j=int(np.argmin(distance));out.append([float(xs[j]+a),float(ys[j]+b)])
    return np.asarray(out,float)


def fit_anchor(frame,row,definition,plane,view):
    points=np.asarray(row['points_px'],float)
    if not row.get('visible') or not row.get('coplanar'):raise ValueError('Anchor not visibly in the measurement plane')
    kind=definition['kind'];size=definition['size_m'];axis=definition['axis']
    if kind=='rectangle':
        if points.shape!=(4,2):raise ValueError('Planar rectangle requires four visible corners')
        if not row.get('reviewed'):points=supported_points(frame,points,True)
        if not cv2.isContourConvex(points.astype(np.float32)) or abs(cv2.contourArea(points.astype(np.float32)))<64*(frame.shape[1]/832)**2:raise ValueError('Degenerate planar rectangle')
        w,h=size;world=np.array([[0,0],[w,0],[w,h],[0,h]],float)
        if definition['id']=='grid':world=np.array([[-.45,.45],[.45,.45],[.45,-.45],[-.45,-.45]])
        if view=='frontoparallel':
            # A frontal rectangle supplies an affine plane. Projective terms
            # fitted to subpixel corner noise explode far from a small anchor.
            matrix=np.eye(3)
            matrix[:2]=np.linalg.lstsq(np.c_[points,np.ones(4)],world,rcond=None)[0].T
        else:matrix,_=cv2.findHomography(points,world,0)
        back=project(world,np.linalg.inv(matrix));residual=float(np.max(np.linalg.norm(back-points,axis=1)))
    else:
        if len(points)!=2:raise ValueError('Scale anchor requires exactly two endpoints')
        if view!='frontoparallel' and not (row.get('axis_verified') and (plane=='X_only' or row.get('approximation')=='weak_perspective_1d')):raise ValueError('One length cannot calibrate arbitrary perspective; need a planar rectangle or readable ruler ticks')
        if row.get('axis_verified'):view='axis_only'
        if not row.get('reviewed'):points=supported_points(frame,points)
        delta=points[1]-points[0];pixels=float(np.linalg.norm(delta))
        if pixels<12*frame.shape[1]/832:raise ValueError('Scale anchor too small to resolve')
        direction=delta/pixels
        if axis=='x':u=direction;v=np.array([-u[1],u[0]])*(1 if plane=='XZ_down' else -1)
        else:v=direction;u=np.array([v[1],-v[0]])*(1 if plane=='XZ_down' else -1)
        basis=np.stack((u,v))*size[0]/pixels
        matrix=np.eye(3);matrix[:2,:2]=basis;matrix[:2,2]=-basis@points[0];residual=0.
    if not np.isfinite(matrix).all() or abs(np.linalg.det(matrix))<1e-12:raise ValueError('Degenerate first-frame transform')
    if residual>SETTINGS['geometry_reprojection_px']*frame.shape[1]/832:raise ValueError('Reprojection check failed')
    return {'status':'measured','matrix':matrix.tolist(),'plane':plane,'anchor':definition,
            'points_px':points.tolist(),'residual_px':residual,'view':view,'method':kind,'source':'video_first_frame_and_public_dimensions',
            'objects':row.get('objects',[]),'approximation':row.get('approximation'),
            'assumptions':row.get('assumptions',[]),'orientation_known':row.get('orientation_known',True)}


def fit_ruler(frame,row,plane,view):
    unit=row.get('unit');labels=row.get('labels',[]);points=np.asarray(row['points_px'],float)
    if unit not in {'m','cm','mm'} or len(labels)!=len(points) or len(points)<4:raise ValueError('At least four readable metric ticks required')
    values=np.array([float(x) for x in labels])*{'m':1,'cm':.01,'mm':.001}[unit]
    if not np.isfinite(values).all():raise ValueError('Inconsistent ruler labels')
    j=0 if row['axis']=='x' else 1;positions=points[:,j]
    if np.ptp(positions)<12:raise ValueError('Unresolved ruler spacing')
    # Consensus removes isolated OCR errors, never rewrites observed text.
    import itertools
    tolerance=max(2*frame.shape[1]/832,SETTINGS['geometry_relative_tolerance']*np.ptp(positions))
    fits=[]
    for a,b in itertools.combinations(range(len(values)),2):
        if values[a]==values[b] or positions[a]==positions[b]:continue
        slope=(positions[b]-positions[a])/(values[b]-values[a]);offset=positions[a]-slope*values[a]
        residual=abs(positions-(slope*values+offset));good=residual<=tolerance
        if good.sum()>=max(4,math.ceil(.8*len(values))):
            slope,offset=np.polyfit(values[good],positions[good],1)
            residual=abs(positions-(slope*values+offset));good=residual<=tolerance
            if good.sum()>=max(4,math.ceil(.8*len(values))):fits.append((int(good.sum()),float(np.mean(residual[good])),slope,good))
    if not fits:raise ValueError('Ruler spacing conflicts with visible labels')
    fits.sort(key=lambda f:(-f[0],f[1]));best=fits[0]
    if any(f[0]==best[0] and abs(f[2]/best[2]-1)>.04 for f in fits):raise ValueError('Conflicting ruler scale hypotheses')
    good=best[3];rejected=[{'label':labels[i],'point_px':points[i].tolist()} for i in range(len(labels)) if not good[i]]
    points=points[good];values=values[good];labels=[label for label,keep in zip(labels,good) if keep]
    if not (np.all(np.diff(values)>0) or np.all(np.diff(values)<0)):raise ValueError('Inconsistent ruler labels')
    # Independently spaced labels validate a one-axis scale only. No inference of the perpendicular metric axis.
    definition={'id':'ruler','kind':'segment','size_m':[float(abs(values[-1]-values[0]))],'axis':row['axis'],'priority':-1,
                'description':'Visible labelled ruler','prompt_evidence':[], 'tick_labels':labels,'unit':unit}
    fitted=fit_anchor(frame,{**row,'points_px':[points[0].tolist(),points[-1].tolist()]},definition,plane,'frontoparallel')
    fitted['view']='axis_only'
    measured=project(points,fitted['matrix'])[:,0 if row['axis']=='x' else 1]
    error=float(np.max(abs(measured-abs(values-values[0])))/max(np.ptp(values),1e-8))
    if error>SETTINGS['geometry_relative_tolerance']:raise ValueError('Ruler spacing conflicts with visible labels')
    fitted['ruler_relative_error']=error
    fitted['rejected_ticks']=rejected
    fitted['ruler_points_px']=points.tolist()
    return fitted


def build_geometry(frame,task,data):
    validate_observation(data,task,frame.shape);recipe=geometry_spec(task)
    result={'source':'video_first_frame','frame_id':0,'frame_sha256':hashlib.sha256(frame.tobytes()).hexdigest(),
            'frame_size':[frame.shape[1],frame.shape[0]],'recipe':recipe,'objects':{},'layout':{},'interaction_regions':{},
            'observation':data,'calibration':{'status':'fail','reason':'No reliable first-frame scale'}}
    for row in data['objects']:
        a,b,c,d=row['bbox_px'];result['objects'][row['id']]={**row,'width_px':c-a,'height_px':d-b}
        if row.get('support_box'):result['interaction_regions'][row['id']]=[row['support_box']]
    if recipe['plane'] in {'none','pixels'}:
        result['calibration']={'status':'not_applicable','plane':recipe['plane'],'reason':'No metric geometry needed'}
        return result
    candidates=[];failures=[];definitions={a['id']:a for a in recipe['anchors']}
    for row in data['anchors']:
        try:
            fitted=fit_ruler(frame,row,recipe['plane'],data['view']) if row['id']=='ruler' else fit_anchor(frame,row,definitions[row['id']],recipe['plane'],data['view'])
            if recipe['plane']=='X_only' and fitted['anchor']['axis']!='x':raise ValueError('Ruler axis does not match the declared horizontal motion')
            candidates.append(fitted)
        except (ValueError,cv2.error,np.linalg.LinAlgError) as exc:failures.append({'anchor':row['id'],'reason':str(exc)})
    result['anchor_failures']=failures
    result['diagnostics']=data.get('diagnostics',[])
    if not candidates:
        reasons=[f['reason'] for f in failures]+[f.get('reason',f['code']) for f in result['diagnostics'] if f.get('stage') in {'geometry','ocr','scale'}]
        result['calibration']['reason']='; '.join(dict.fromkeys(reasons)) or data.get('reason') or 'No reliable first-frame scale'
        result['calibration']['reason_codes']=list(dict.fromkeys(f['code'] for f in result['diagnostics']))
        return result
    for candidate in candidates:
        if data.get('reviewed_reference') and data.get('metric_isotropy') and data['view']=='frontoparallel':
            candidate['view']='frontoparallel'
            candidate['assumptions']=['reviewed_frontoparallel_measurement_plane','fixed_camera','same_imaging_depth']
        candidate['axes']=['x','y'] if candidate['method']=='rectangle' or (data.get('metric_isotropy',False) and candidate['view']=='frontoparallel') else [candidate['anchor']['axis']]
    candidates.sort(key=lambda x:(x['anchor']['priority'],0 if x['method']=='rectangle' else 1))
    fitted=candidates[0];matrix=np.asarray(fitted['matrix']);fitted['object_scale_fallback']=fitted['anchor']['priority']>=2
    # Independent anchors may expose nonuniform rescaling or a wrongly identified
    # dimension. A secondary object mismatch never silently rescales a fixed ruler.
    conflicts=[];unit_conflicts=[]
    for other in candidates[1:]:
        if fitted['objects'] and other['objects'] and not set(fitted['objects'])&set(other['objects']):continue
        if other['anchor']['axis'] not in fitted['axes']:continue
        pp=np.asarray(other['points_px']);actual=project(pp,matrix);expected=other['anchor']['size_m']
        lengths=[np.linalg.norm(actual[1]-actual[0])]
        if len(expected)==2 and 'y' in fitted['axes']:lengths.append(np.linalg.norm(actual[2]-actual[1]))
        if any(abs(a-b)/b>SETTINGS['geometry_relative_tolerance'] for a,b in zip(lengths,expected)):
            conflicts.append(other['anchor']['id'])
        if fitted['anchor']['id']=='ruler' and any(a/b>10 or a/b<.1 for a,b in zip(lengths,expected)):
            unit_conflicts.append(other['anchor']['id'])
    if unit_conflicts:
        result['calibration']={'status':'fail','reason':'Ruler unit/scale conflicts by an order of magnitude with an independent public dimension',
                               'conflicts':unit_conflicts};return result
    fitted['conflicting_anchors']=conflicts
    if conflicts and fitted['object_scale_fallback']:
        result['calibration']={'status':'fail','reason':'Conflicting first-frame object scale anchors','conflicts':conflicts};return result
    if fitted['anchor']['id']=='ruler' and len(fitted['axes'])<2:
        expanded=[c for c in candidates if len(c['axes'])==2 and not c['objects'] and c['anchor']['id'] not in conflicts]
        ruler_points=np.asarray(fitted['ruler_points_px'])
        ruler_values=np.asarray(fitted['anchor']['tick_labels'],float)*{'m':1,'cm':.01,'mm':.001}[fitted['anchor']['unit']]
        reference=abs(ruler_values-ruler_values[0]);compatible=[]
        for candidate in expanded:
            projected=project(ruler_points,candidate['matrix']);distances=np.linalg.norm(projected-projected[0],axis=1)
            if max(abs(distances-reference))/max(np.ptp(reference),1e-8)<=SETTINGS['geometry_relative_tolerance']:compatible.append(candidate)
        expanded=compatible
        if expanded:
            # All layout points and objects must use the same coordinate origin.
            fitted=dict(expanded[0]);fitted['validated_by']='ruler';fitted['conflicting_anchors']=conflicts
            matrix=np.asarray(fitted['matrix'])
    result['calibration']=dict(fitted)
    result['calibration']['by_object']={}
    for obj in task.objects:
        available=[c for c in candidates if not c['objects'] or obj in c['objects']]
        if not fitted['objects']:available=[fitted]+[c for c in available if c is not fitted]
        result['calibration']['by_object'][obj]=dict(available[0]) if available else {'status':'fail','axes':[],'reason':'No calibration supports this object'}
    result['calibration']['available_axes']=sorted(set(axis for c in candidates for axis in c['axes']))
    layout=result['layout'];points={r['id']:project([r['point_px']],matrix)[0].tolist() for r in data['points']}
    segments={r['id']:project(r['points_px'],matrix).tolist() for r in data['segments']}
    layout['points']=points;layout['segments']=segments
    layout['endpoints']={k.removeprefix('endpoint_'):v for k,v in points.items() if k.startswith('endpoint_')}
    if 'cross_red' in points:layout['cross_red']=points['cross_red']
    if 'ground' in segments:layout['ground_y']=float(np.mean(np.array(segments['ground'])[:,1]))
    if 'hinge' in points:layout.update(hinge_world=points['hinge'],door_length_m=1.15,door_thickness_m=.05)
    if all(k in segments for k in ['obstacle_near','obstacle_far']):layout['gate_near_far_y']=[float(np.mean(np.array(segments[k])[:,1])) for k in ['obstacle_near','obstacle_far']]
    if 'exit_boundary' in segments:layout['clear_boundary']=float(np.mean(np.array(segments['exit_boundary'])[:,0 if task.family=='CR05' else 1]))
    if recipe.get('graph_required'):
        layout.update(observed_graph(frame,data['graph'],matrix,task))
        for role in ('start','goal','wait'):
            if role in layout.get('nodes',{}):layout['points'].setdefault(role,layout['nodes'][role])
    for obj in result['objects'].values():
        if len(obj.get('heading_px',[]))==2:
            direction=np.diff(project(obj['heading_px'],matrix),axis=0)[0]
            obj['heading_rad']=float(np.arctan2(direction[1],direction[0]))
    return result


def observed_graph(frame,graph,matrix,task):
    result={'graph_status':'fail','graph_reason':'Incomplete visible graph'}
    if not graph.get('complete'):return result
    pixels={n['id']:n['point_px'] for n in graph['nodes']}
    required={'start','goal'}|({'wait'} if task.family=='PL03' else set())
    if not required<=set(pixels):return result
    nodes={k:project([p],matrix)[0].tolist() for k,p in pixels.items()};edges=[];seen=set()
    walls=[np.asarray(w,np.float32) for w in graph.get('walls',[])]
    if not walls:return {**result,'graph_reason':'No visible wall evidence for graph validation'}
    for row in graph['edges']:
        a,b=row['a'],row['b'];key=frozenset((a,b))
        if key in seen:continue
        seen.add(key);pa=np.array(pixels[a]);pb=np.array(pixels[b])
        samples=np.linspace(pa,pb,max(3,int(np.linalg.norm(pb-pa)/2)))
        if any(cv2.pointPolygonTest(w,tuple(map(float,p)),False)>0 for w in walls for p in samples):
            return {**result,'graph_reason':'Proposed edge crosses a visible wall'}
        length=float(np.linalg.norm(np.array(nodes[b])-nodes[a]))
        if length<=0:return result
        edges.append({'from':a,'to':b,'length_m':length})
    if not edges:return result
    colors={'red':0,'blue':1,'green':2}
    gate_edges={g['object_id']:[g['a'],g['b']] for g in graph['gates']}
    return {'graph_status':'measured','nodes':nodes,'edges':edges,'start':'start','goal':'goal',
            'exits':['goal']*3,'keys':{k['node']:colors[k['color']] for k in graph['keys']},
            'gate_edges':gate_edges,'source':'observed_first_frame_passages'}


def save_geometry(geometry,frame,path):
    write_json(path.with_suffix('.json'),geometry)
    picture=Image.fromarray(frame);draw=ImageDraw.Draw(picture)
    for obj,row in geometry['objects'].items():
        for contour in row.get('contours_px',[]):
            if len(contour)>1:draw.line([tuple(p) for p in contour]+[tuple(contour[0])],fill='cyan',width=1)
        draw.rectangle(row['bbox_px'],outline='lime',width=2);draw.text(tuple(row['bbox_px'][:2]),obj,fill='lime')
    for anchor in geometry['observation']['anchors']:
        points=anchor['points_px']
        if len(points)>1:draw.line([tuple(p) for p in points],fill='yellow',width=2)
        for x,y in points:draw.ellipse((x-3,y-3,x+3,y+3),fill='yellow')
    label=geometry['calibration']['status']
    if label=='fail':label+=': '+geometry['calibration'].get('reason','')[:150]
    else:label+=' '+','.join(geometry['calibration'].get('axes',[]))
    draw.text((4,4),label,fill='yellow')
    picture.save(path.with_suffix('.png'))


def geometry_summary(geometry):
    cal=geometry['calibration'];status=cal['status']
    if status=='fail':return status+' — '+cal.get('reason','Unresolved geometry')
    if status=='not_applicable':return status
    objects=cal.get('by_object',{})
    axes=','.join(sorted(set(axis for c in objects.values() for axis in c.get('axes',[])))) or ','.join(cal.get('axes',[]))
    return status+'; axes='+axes+'; localized='+str(len(geometry['objects']))
