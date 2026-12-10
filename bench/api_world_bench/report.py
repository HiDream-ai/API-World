from __future__ import annotations
import csv
import json
from pathlib import Path
from .core import write_json


def render_report(result,observations,out:Path):
    out.mkdir(parents=True,exist_ok=True)
    write_json(out/'report.json',result);write_json(out/'observations.json',observations)
    write_json(out/'summary.json',{k:v for k,v in result.items() if k not in {'episodes','pairs'}})
    with (out/'episodes.csv').open('w',newline='') as f:
        fields=['episode_id','family','scene','variant','status','score','score_status','K','R','semantic_score','numeric_score']
        writer=csv.DictWriter(f,fields);writer.writeheader()
        for eid,row in result['episodes'].items():
            writer.writerow({'episode_id':eid,**{k:row[k] for k in fields if k!='episode_id'}})
    with (out/'metrics.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['episode_id','metric','status','value','unit','raw_score','definition','reason','evidence','window','measurement_notes'])
        for eid,row in result['episodes'].items():
            for name,m in row['measurement']['metrics'].items():
                w.writerow([eid,name,m['status'],json.dumps(m['value'],ensure_ascii=False),m['unit'],m['raw_score'],json.dumps(row['metric_definitions'].get(name),ensure_ascii=False),m['reason'],json.dumps(m['evidence']),json.dumps(m.get('window',{}),ensure_ascii=False),json.dumps(m.get('measurement_notes',[]))])
    with (out/'checks.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['episode_id','source','check_id','question','verdict','evidence_frame_ids','window_s','reason','error','semantic_score','completed_steps'])
        for eid,row in result['episodes'].items():
            for key,c in row['capabilities'].items():
                w.writerow([eid,'vlm',key,c.get('question',''),c['verdict'],json.dumps(c['evidence']),json.dumps(c.get('window_s')),c['reason'],c.get('error'),c['semantic_score'],json.dumps(c['completed_steps'])])
    with (out/'summary.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['scope','name','score'])
        name='overall' if result['benchmark_scope']=='complete' else 'subset_score'
        w.writerow(['benchmark',name,result[name]])
        selected=[result['episodes'][eid] for eid in result['selected_episodes']]
        for scope in ('families','categories'):
            for name,value in result[scope].items():
                if any(row['family']==name if scope=='families' else row['family'].startswith(name) for row in selected):
                    w.writerow([scope,name,value])
        for scene,data in result['scenes'].items():
            for name,value in data['categories'].items():
                if any(row['scene']==scene and row['family'].startswith(name) for row in selected):
                    w.writerow([scene,name,value])
    payload=json.dumps({'result':result,'observations':observations},ensure_ascii=False,allow_nan=False).replace('<','\\u003c')
    html='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>API World Bench</title><style>
body{font:15px system-ui;max-width:1400px;margin:auto;padding:24px;background:#f4f6f8;color:#192638}header,section{padding:20px;background:white;margin:12px 0;border-radius:8px}.grid{display:grid;grid-template-columns:1fr 1fr;gap:16px}table{border-collapse:collapse;width:100%;font-size:13px}td,th{border-bottom:1px solid #ddd;text-align:left;padding:6px;vertical-align:top}pre{white-space:pre-wrap;overflow-wrap:anywhere;font-size:12px}video{width:100%}.stage{position:relative}canvas{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}.pill{display:inline-block;padding:8px;background:#edf2fa;margin:4px}select,input{padding:8px;max-width:100%}button{cursor:pointer}@media(max-width:850px){.grid{display:block}}</style>
<header><h1>API World Bench</h1><div id="summary"></div><p>WEIGHT_SUMMARY Unmeasurable numerical items score zero. Failed or incomplete evaluations have no final score. Diagnostic subsets do not report a full Overall score.</p><a href="report.json">Full JSON</a> · <a href="episodes.csv">Episode CSV</a> · <a href="metrics.csv">Measurement CSV</a> · <a href="summary.csv">Summary CSV</a><p><input id="filter" placeholder="Filter tasks, scenes, or status"><select id="episodes"></select></p></header>
<div class="grid"><section><h2 id="title"></h2><div class="stage"><video id="video" controls></video><canvas id="canvas"></canvas></div><p id="frame"></p><details><summary>First-frame segmentation and calibration</summary><img id="geometry" style="width:100%"><a id="geometry-json">Calibration JSON</a></details><h3>Events and original frames</h3><div id="events"></div><h3>Quantitative Measurement</h3><div id="metrics"></div></section><section><h3>Core scores and adjustment factors</h3><pre id="factors"></pre><h3>Semantic Verification</h3><div id="checks"></div><details><summary>Rule expressions and component aggregation</summary><pre id="components"></pre></details><details><summary>Calibration, diagnostics, and errors</summary><pre id="diagnostics"></pre></details></section></div>
<script id="payload" type="application/json">PAYLOAD</script><script>
const data=JSON.parse(document.getElementById('payload').textContent),r=data.result,o=data.observations,$=id=>document.getElementById(id),fmt=x=>x==null?'—':typeof x==='number'?x.toFixed(3):String(x);let selected;
const score=x=>x==null?'—':x.toFixed(1),status=x=>({evaluation_failed:'Evaluation failed',pending:'Evaluation in progress',completed:'Evaluation complete',determinate:'Determinate',measured:'Score determined',fail:'Failed: zero score',skipped_semantic_fail:'Skipped: semantic failure',evaluator_error:'Evaluator error',missing_event:'Rule-based zero'})[x]||x;
function pill(s){const p=document.createElement('span');p.className='pill';p.textContent=s;$('summary').append(p)}
pill(status(r.evaluation_status));pill((r.benchmark_scope==='complete'?'Overall ':'Diagnostic subset ')+score(r.benchmark_scope==='complete'?r.overall:r.subset_score));for(const [k,v] of Object.entries(r.categories))if(v!=null)pill((r.dimensions?.[k]||k)+' ('+k+') '+score(v));pill('Determinate numerical scores '+r.coverage.numeric_measurable+'/'+r.coverage.numeric_total);pill('Unmeasurable numerical items '+r.coverage.numeric_failed);if(r.coverage.numeric_skipped_fail)pill('Archived semantic skips '+r.coverage.numeric_skipped_fail);pill('Determinate semantic checks '+r.coverage.semantic_determined+'/'+r.coverage.semantic_total);pill('Episodes with evaluation errors '+r.coverage.evaluator_failed_episodes);
function table(id,headers,rows){const tab=document.createElement('table');for(const [i,row] of [headers,...rows].entries()){const tr=document.createElement('tr');for(const val of row){const td=document.createElement(i?'td':'th');if(val instanceof Node)td.append(val);else td.textContent=typeof val==='object'?JSON.stringify(val):fmt(val);tr.append(td)}tab.append(tr)}$(id).replaceChildren(tab)}
function jump(ids){const b=document.createElement('button');b.textContent=(ids||[]).join(', ');b.onclick=()=>{const obs=o[selected],id=ids[0];if(obs&&obs.frames[id])$('video').currentTime=obs.frames[id].time_s};return b}
function choose(){selected=$('episodes').value;const row=r.episodes[selected];if(!row)return;const m=row.measurement,obs=o[selected];$('title').textContent=selected+' · '+score(row.score)+' · '+status(row.score_status);$('video').src=obs?.media||'';const sz=obs?.original_size||[832,480];$('canvas').width=sz[0];$('canvas').height=sz[1];
$('geometry').src=obs?.geometry_overlay||'';$('geometry').hidden=!obs?.geometry_overlay;$('geometry-json').href=obs?.geometry_overlay?.replace(/\\.png$/,'.json')||'';
$('factors').textContent=JSON.stringify(Object.fromEntries(['semantic_score','numeric_score','K0','A_phys','R','F_relative','K','score'].filter(k=>row[k]!=null).map(k=>[k,row[k]])),null,2);
table('metrics',['Item','Observation','Score','Status','Reason','Measurement notes','Window / coverage'],Object.entries(m.metrics).map(([k,v])=>[k,v.value,v.raw_score,status(v.status),v.reason,v.measurement_notes,v.window]));
table('events',['Event','Scoring time: midpoint (s)','Localization interval (s)','Status','Evidence'],Object.values(m.events).map(e=>[e.name,e.time_s,e.bracket_s,e.status,jump(e.frame_id==null?[]:[e.frame_id])]));
table('checks',['Capability','Semantic score','Evidence','Completed steps','Rationale'],Object.values(row.capabilities).map(c=>[c.check_id,c.semantic_score,jump(c.evidence),c.completed_steps,c.reason]));
$('components').textContent=JSON.stringify({core:row.core_expression,components:row.components},null,2);$('diagnostics').textContent=JSON.stringify({calibration:m.calibration,diagnostics:m.diagnostics,errors:m.errors,penalties:row.penalties},null,2)}
function options(){const term=$('filter').value.toLowerCase();$('episodes').replaceChildren();for(const [id,row] of Object.entries(r.episodes)){if(!(`${id} ${row.status} ${status(row.score_status)}`.toLowerCase().includes(term)))continue;const option=document.createElement('option');option.value=id;option.textContent=id+' '+score(row.score);$('episodes').append(option)}choose()}
$('episodes').onchange=choose;$('filter').oninput=options;options();
function draw(){const c=$('canvas'),ctx=c.getContext('2d');ctx.clearRect(0,0,c.width,c.height);const obs=o[selected];if(obs){let i=0;for(let j=0;j<obs.frames.length;j++){if(obs.frames[j].time_s<=$('video').currentTime)i=j;else break}const frame=obs.frames[i];$('frame').textContent='frame_id '+i+' · PTS '+frame.pts+' × '+frame.time_base+' · '+frame.time_s.toFixed(4)+' s';for(const [name,tr] of Object.entries(obs.tracks)){const p=tr.pixel[i];if(!p||p[0]==null)continue;ctx.strokeStyle='#00ddaa';ctx.fillStyle='#00ddaa';ctx.beginPath();ctx.arc(p[0],p[1],5,0,Math.PI*2);ctx.stroke();ctx.fillText(name,p[0]+8,p[1]);}}requestAnimationFrame(draw)}draw();
</script></html>'''
    weights = result['scoring_policy']
    weight_summary = (f"Mixed scores use {weights['mixed_semantic_weight']:.0%} semantic milestone credit "
                      f"and {weights['mixed_numeric_weight']:.0%} numerical accuracy.")
    (out/'index.html').write_text(html.replace('WEIGHT_SUMMARY',weight_summary).replace('PAYLOAD',payload))
