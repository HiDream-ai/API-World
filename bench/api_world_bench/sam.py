"""Single-GPU SAM3 adapter retaining one instance ID per target."""
from __future__ import annotations
import gc
import hashlib
import os
from pathlib import Path
import cv2
import numpy as np
from .core import digest,sha256,write_json
from .vision import object_seed
from .geometry_spec import interaction_objects
from .instances import contour_mask, overlap


def default_checkpoint():
    return Path(os.environ.get('SAM3_CHECKPOINT', 'checkpoints/sam3.pt')).expanduser()


class SamTracker:
    def __init__(self,checkpoint:Path,cache:Path):
        self.checkpoint=checkpoint;self.cache=cache;self.predictor=None;self.model_hash=sha256(checkpoint)
        self.last_diagnostics={}
    def load(self):
        if self.predictor is None:
            from sam3.model_builder import build_sam3_video_predictor
            self.predictor=build_sam3_video_predictor(checkpoint_path=str(self.checkpoint),gpus_to_use=[0],compile=False)
    def predict(self,video,task,annotation=None):
        annotation=annotation or {};shape=video.frames[0].shape[:2]
        if annotation.get('frame_sha256')!=hashlib.sha256(video.frames[0].tobytes()).hexdigest():annotation={}
        roles={**task.objects,**interaction_objects(task)}
        if task.family=='TC01':roles['target']='red object'
        seeds={obj:object_seed(task,annotation,obj,video.frames[0].shape) for obj in roles}
        boxes={obj:row['bbox_px'] for obj,row in annotation.get('objects',{}).items() if row.get('sam_box_prompt') and obj in roles}
        independent=[obj for obj,row in annotation.get('objects',{}).items() if row.get('sam_independent_prompt') and obj in roles]
        verified={obj:row for obj,row in annotation.get('objects',{}).items() if obj in roles and row.get('segmentation',{}).get('status')=='measured'}
        key=digest({'video':sha256(video.path),'checkpoint':self.model_hash,'objects':roles,'seeds':{k:v.tolist() if v is not None else None for k,v in seeds.items()},'shape':shape,'adapter':11,'verified_instances':verified,**({'boxes':boxes} if boxes else {}),**({'independent':independent} if independent else {})})
        directory=self.cache/key;archive=directory/'masks.npz'
        self.last_diagnostics={}
        if archive.exists():
            import json
            if (directory/'diagnostics.json').exists():self.last_diagnostics=json.loads((directory/'diagnostics.json').read_text())
            with np.load(archive,allow_pickle=False) as data:
                return {obj:{i:np.unpackbits(data[f'{obj}_{i}'],count=int(np.prod(shape))).reshape(shape).astype(bool) for i in range(len(video.frames)) if f'{obj}_{i}' in data} for obj in roles}
        self.load();frames_dir=directory/'frames';frames_dir.mkdir(parents=True,exist_ok=True)
        for i,frame in enumerate(video.frames):cv2.imwrite(str(frames_dir/f'{i:06d}.jpg'),cv2.cvtColor(frame,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_JPEG_QUALITY,100])
        outputs={obj:{} for obj in roles};ids={obj:{} for obj in roles}
        seeded=[obj for obj in roles if seeds[obj] is not None and obj not in independent]
        groups=([seeded] if seeded else [])+[[obj] for obj in roles if obj not in seeded]
        try:
            for group in groups:
                session=self.predictor.handle_request({'type':'start_session','resource_path':str(frames_dir),'offload_video_to_cpu':True})['session_id']
                chosen={}
                try:
                    for index,obj in enumerate(group):
                        seed=seeds[obj]
                        if seed is not None:
                            chosen[obj]=100+index
                            points=[[float(seed[0]/shape[1]),float(seed[1]/shape[0])]];labels=[1]
                            if obj in boxes:
                                a,b,c,d=boxes[obj]
                                points=[[a/shape[1],b/shape[0]],[c/shape[1],d/shape[0]]]+points;labels=[2,3]+labels
                            request={'type':'add_prompt','session_id':session,'frame_index':0,'points':points,'point_labels':labels,'obj_id':chosen[obj],'rel_coordinates':True}
                            response=self.predictor.handle_request(request)
                            if obj in verified:
                                self.last_diagnostics[obj]=self.refine_initial(request,response,verified[obj],shape)
                        else:
                            chosen[obj]=None
                            self.predictor.handle_request({'type':'add_prompt','session_id':session,'frame_index':0,'text':roles[obj]})
                    for response in self.predictor.handle_stream_request({'type':'propagate_in_video','session_id':session,'propagation_direction':'both','start_frame_index':0}):
                        fi=int(response['frame_index']);out=response['outputs'];masks=np.asarray(out['out_binary_masks']);objids=np.asarray(out['out_obj_ids'])
                        if masks.ndim==4:masks=masks[:,0]
                        for obj in group:
                            if chosen[obj] is None and len(masks)==1:chosen[obj]=int(objids[0])
                            if chosen[obj] is None:continue
                            matched=np.flatnonzero(objids==chosen[obj])
                            if len(matched)!=1:continue
                            mask=masks[matched[0]].astype(bool)
                            if mask.shape!=shape:raise ValueError('SAM output shape differs from original frame')
                            outputs[obj][fi]=mask;ids[obj][fi]=chosen[obj]
                finally:self.predictor.handle_request({'type':'close_session','session_id':session})
                for obj in group:print(f'SAM3 {task.episode_id} {obj}: {len(outputs[obj])} frames',flush=True)
            arrays={'shape':np.asarray(shape)}
            for obj,frames in outputs.items():
                for fi,mask in frames.items():arrays[f'{obj}_{fi}']=np.packbits(mask)
            temp=archive.with_suffix('.tmp.npz');np.savez_compressed(temp,**arrays);temp.replace(archive)
            write_json(directory/'identities.json',ids)
            write_json(directory/'diagnostics.json',self.last_diagnostics)
        finally:
            for p in frames_dir.glob('*.jpg'):p.unlink()
            frames_dir.rmdir()
        return outputs
    def refine_initial(self,request,response,row,shape):
        """Correct the video instance using actual-frame mask evidence before propagation."""
        reference=contour_mask(row,shape);attempts=[]
        request={**request,'points':list(request['points']),'point_labels':list(request['point_labels'])}
        for attempt in range(4):
            output=response.get('outputs',{})
            masks=np.asarray(output.get('out_binary_masks',[]));ids=np.asarray(output.get('out_obj_ids',[]))
            if masks.ndim==4:masks=masks[:,0]
            matched=np.flatnonzero(ids==request['obj_id'])
            mask=masks[matched[0]].astype(bool) if len(matched)==1 else np.zeros(shape,bool)
            iou=overlap(mask,reference)
            attempts.append({'iou':iou,'area_px':int(mask.sum()),'extra_points':len(request['points'])-3})
            if iou>=.70:return {'initial_status':'verified','attempts':attempts}
            if attempt==3:break
            added=False
            for difference,label in ((reference&~mask,1),(mask&~reference,0)):
                distance=cv2.distanceTransform(difference.astype(np.uint8),cv2.DIST_L2,5)
                if float(distance.max())<1.5:continue
                y,x=np.unravel_index(np.argmax(distance),shape)
                request['points'].append([float(x/shape[1]),float(y/shape[0])]);request['point_labels'].append(label);added=True
            if not added:break
            response=self.predictor.handle_request(request)
        return {'initial_status':'fail','reason':'video_initial_instance_differs_from_verified_mask','attempts':attempts}
    def close(self):
        if self.predictor is not None:
            self.predictor.shutdown();self.predictor=None;gc.collect()
            import torch
            torch.cuda.empty_cache()
