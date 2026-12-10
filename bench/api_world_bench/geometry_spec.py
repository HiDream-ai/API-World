"""Public first-frame geometry recipes, expressed in task units, never scene coordinates."""
from __future__ import annotations
import re


def geometry_spec(task):
    f=task.family
    semantic={'PF06','CR01','CC01','CC02','CC03','CC04'}
    if f in semantic:return {'plane':'none','anchors':[],'points':[],'segments':[]}
    plane='XZ_down' if f in {'PF02','PF07','PF08','PF09','CP01','CP02','CP03','CP04','CP05'} else 'XY'
    if f in {'TC01','TC02','TC03','TC05','PF01','PF03','PF04','PF05','CR02','CR03','CR04'}:plane='X_only'
    result={'plane':plane,'anchors':[],'points':[],'segments':[]}
    if f=='TC01':result['initially_hidden_objects']=['target']
    def anchor(key,size,hint,priority=2,axis='x',proof=None):
        # Evidence must name an explicitly published static length. Values derived
        # from a grid count carry that count in the human-readable description.
        values=list(size) if isinstance(size,(tuple,list)) else [size]
        required=proof or values
        sentences=re.split(r'(?<=[.!?])\s+',task.prompt)
        evidence=[]
        for value in required:
            matches=[s for s in sentences if any(abs(float(n)-value)<1e-8 for n in
                re.findall(r'(\d+(?:\.\d+)?)\s*m(?![\w/²³^])',s))]
            if not matches:return
            evidence.append(matches[0])
        result['anchors'].append({'id':key,'size_m':values,'kind':'rectangle' if len(values)==2 else 'segment',
            'axis':axis,'priority':priority,'description':hint,'prompt_evidence':list(dict.fromkeys(evidence))})
    if f in {'SU01','SU02'}:
        anchor('grid',[.9,.9],'Four OUTER corners of the complete 3 by 3 grid: image top-left, top-right, bottom-right, bottom-left. Three cells of 0.30 m per side.',0,proof=[.3])
    elif f=='SU03':result['plane']='pixels'
    elif f=='SU04':
        anchor('opening',1.2,'Full fixed doorway width, left hinge to opposite side, along world +x.',0)
        anchor('cart',[.4,.5],'Cart rectangular footprint, width across route then length along route. Corners: rear-left, rear-right, front-right, front-left.')
    elif f=='SU05':anchor('reference',[.2,.4],'Reference truck footprint, width then front-to-back length. Corners rear-left, rear-right, front-right, front-left. Use the actual visible front.')
    elif f=='SU06':
        anchor('opening',.4,'Fixed narrow opening clear width, left to right.',0)
        anchor('tray',[.6,.2],'Initial tray footprint, long edge left-right, short edge front-back. Corners rear-left, rear-right, front-right, front-left.')
    elif f=='TC01':anchor('wall',.64,'Occluding wall body left-to-right width; exclude the wider top panel.',0)
    elif f=='TC02':anchor('initial_to_endpoint',.6,'Initial target center to the visible fixed finish line/platform endpoint, along the track.',1)
    elif f=='TC03':
        anchor('red_to_boundary',.6,'Initial red center to visible event boundary, along the red track.',1)
        anchor('red_to_endpoint',.9,'Initial red center to visible red endpoint, along the red track.',1)
    elif f=='TC04':anchor('red_car',[.16,.08],'Red vehicle complete footprint, length along its heading then width. Corners rear-right, front-right, front-left, rear-left.')
    elif f=='TC05':anchor('endpoints',.6,'Fixed A and B endpoint inner faces, left to right.',0)
    elif f=='TC06':
        anchor('passage',.12,'Fixed passage clear width, left to right, perpendicular to driving direction.',0)
        anchor('cart',[.08,.1],'Cart footprint: width across route, length along route. Corners rear-left, rear-right, front-right, front-left.')
    elif f in {'PF01','PF03','PF04','PF05'}:
        length={'PF01':.16,'PF03':.16,'PF04':.2,'PF05':.08}[f]
        anchor('body',length,'Full target body length parallel to the horizontal track, left to right. For PF05 use red slider; exclude spring and support.')
    elif f in {'PF02','PF07','CP01','CP02','CP03'}:
        anchor('diameter',.2,'Visible full ball/wheel diameter, vertically top to bottom, in its motion plane.',axis='y',proof=[.1])
    elif f=='PF08':
        anchor('pivot_height',.6,'Vertical segment from pivot center down to the table at the same depth.',0,axis='y')
        anchor('bob_diameter',.06,'Full bob diameter vertically top to bottom.',axis='y',proof=[.03])
    elif f=='PF09':
        anchor('opening',.08,'Full release opening clear horizontal width, same imaging depth as the ball.',0)
        anchor('ball_diameter',.06,'Full ball diameter vertically top to bottom.',axis='y',proof=[.03])
    elif f=='CR02':anchor('block',.08,'Blue block full horizontal extent along track, left to right.')
    elif f=='CR03':anchor('block',.08,'Block A full horizontal extent along track, left to right.')
    elif f=='CR04':anchor('car',.12,'Powered car 1 full length along track, left to right; exclude couplings.')
    elif f=='CR05':anchor('ball_diameter',.06,'Red ball full diameter horizontally left to right in the action plane.',proof=[.03])
    elif f in {'PL01','PL02','PL03'}:
        if f!='PL03':anchor('node_spacing',.1,'Two adjacent visible grid/path node centers horizontally left to right; not an arbitrary pair of junctions.',0)
        anchor('corridor',.1 if f=='PL02' else .08,'Fixed passage clear width on a horizontal cross-section, left to right.',0)
        if f!='PL01':anchor('cart',[.04,.06],'Cart footprint: transverse width then longitudinal length. Corners rear-left, rear-right, front-right, front-left.')
    elif f=='CP04':anchor('stone_height',.12,'Complete stone vertical extent, top to bottom; exclude support and receiving pad.',axis='y')
    elif f=='CP05':
        for obj in ('stone','cork'):
            anchor('water_depth_'+obj,1.2,'Water surface down to inner tank floor of the '+obj+' tank; exclude external rim.',0,axis='y')
            anchor(obj+'_height',.08,'Complete vertical extent of '+obj+' at its initial imaging depth.',axis='y')
    if f in {'SU04','SU06','TC06','CR05'}:result['segments']+=['obstacle_near','obstacle_far','exit_boundary']
    if f=='SU04':result['points']+=['hinge']
    if f in {'TC02','TC05','TC06','CR05'}:result['points']+=['endpoint_target' if f!='CR05' else 'endpoint_car']
    if f=='TC03':result['points']+=['cross_red','endpoint_red','endpoint_blue']
    if f=='TC04':result['points']+=['endpoint_red','endpoint_blue','endpoint_green']
    if f in {'PF02','PF09','CP01','CP03','CP04'}:result['segments']+=['ground']
    if f=='PF08':result['points']+=['pivot']
    if f.startswith('PL'):result['points']+=['start','goal']+(['wait'] if f=='PL03' else [])
    result['graph_required']=f.startswith('PL')
    result['ruler_allowed']=task.scene=='lab'
    result['interaction_objects']=interaction_objects(task)
    return result


def interaction_objects(task):
    """Additional visible parts needed by temporal objectives."""
    return {'occluder':'occluding wall'} if task.family=='TC01' else {}
