"""Post-hoc native-image gating. Uses cached OCR scores, no oracle angle input.

Angles are weak-perspective aspect proxies assuming 4.5:1 plates and yaw only.
Thresholds are selected on val; reused native test is explicitly exploratory.
"""
import argparse
import json
from pathlib import Path
import cv2
import numpy as np
import torch
from train_corner_regressor import TinyCornerRegressor
from yaw_gate import angle_proxy,THRESHOLDS
from compare_public import read_csv,write_csv,digest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('manifest','data-root','model','native-config','scores','output'):p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--split',choices=['val','test'],required=True);p.add_argument('--gate-config',type=Path)
    a=p.parse_args()
    if a.output.exists():raise ValueError('Use a new output directory')
    cfg=json.loads(a.native_config.read_text());mh=digest(a.model);dh=digest(a.manifest)
    if mh!=cfg['model_sha256'] or dh!=cfg['manifest_sha256']:raise ValueError('Native lock mismatch')
    gate=json.loads(a.gate_config.read_text()) if a.gate_config else None
    if a.split=='test' and not gate:raise ValueError('Test needs val gate config')
    if gate and (gate['model_sha256']!=mh or gate['manifest_sha256']!=dh):raise ValueError('Gate lock mismatch')
    scores=read_csv(a.scores);index={}
    for r in scores:
        if r['split']!=a.split:raise ValueError('Score split mismatch')
        if r['method']!='baseline' and float(r['margin'])!=cfg['margins'][r['method']]:continue
        index.setdefault(r['image_id'],{})[r['method']]=r
    model=TinyCornerRegressor();model.load_state_dict(torch.load(a.model,map_location='cpu',weights_only=True)['model_state'])
    model.eval();torch.set_num_threads(4)
    rows=[r for r in read_csv(a.manifest) if r['split']==a.split and r['source']=='uc3m']
    angles={}
    with torch.no_grad():
        for r in rows:
            im=cv2.imdecode(np.fromfile(a.data_root/r['path'],np.uint8),cv2.IMREAD_COLOR)
            h,w=im.shape[:2]
            rgb=cv2.cvtColor(cv2.resize(im,(160,96),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
            x=torch.from_numpy(rgb.transpose(2,0,1).copy()).float().unsqueeze(0)/255
            corners=model(x)[0].numpy().reshape(4,2)*np.float32([w-1,h-1])
            angles[r['image_id']]=angle_proxy(corners)
    methods=('annotated_homography','learned_homography')
    policies=[('baseline','baseline',90)]
    for method in methods:
        thresholds=THRESHOLDS if a.split=='val' else sorted(set([60,gate['thresholds'][method]]))
        policies.append((method+'_always',method,-1))
        policies.extend((method+f'_gt{t}',method,t) for t in thresholds)
    results=[];decisions=[]
    for policy,method,t in policies:
        selected=[]
        for identity,items in index.items():
            angle=angles[identity]
            trigger=method!='baseline' and (t==-1 or (angle is not None and angle>t))
            r=items[method] if trigger else items['baseline'];b=items['baseline']
            item=dict(image_id=identity,policy=policy,estimated_angle=angle,triggered=int(trigger),
                exact=int(r['exact']),cer=float(r['cer']),confidence=float(r['confidence']),
                corrected=int(int(r['exact'])>int(b['exact'])),harmed=int(int(r['exact'])<int(b['exact'])))
            selected.append(item)
        decisions.extend(selected)
        results.append(dict(policy=policy,n=len(selected),exact=sum(r['exact'] for r in selected),
            accuracy=float(np.mean([r['exact'] for r in selected])),cer=float(np.mean([r['cer'] for r in selected])),
            confidence=float(np.mean([r['confidence'] for r in selected])),triggered=sum(r['triggered'] for r in selected),
            corrected=sum(r['corrected'] for r in selected),harmed=sum(r['harmed'] for r in selected)))
    a.output.mkdir(parents=True);write_csv(a.output/'summary.csv',results);write_csv(a.output/'decisions.csv',decisions)
    if a.split=='val':
        thresholds={}
        for method in methods:
            options=[r for r in results if r['policy'].startswith(method+'_gt')]
            best=sorted(options,key=lambda r:(-r['exact'],r['cer'],-int(r['policy'].split('_gt')[-1])))[0]
            thresholds[method]=int(best['policy'].split('_gt')[-1])
        lock=dict(selection_split='val',thresholds=thresholds,model_sha256=mh,manifest_sha256=dh,
            estimator='acos(clamp(mean horizontal edge / mean vertical edge / 4.5)); yaw-only approximation')
        (a.output/'locked_gate.json').write_text(json.dumps(lock,indent=2))
        print('Selected thresholds:',thresholds,flush=True)
    (a.output/'metadata.json').write_text(json.dumps(dict(split=a.split,model_sha256=mh,manifest_sha256=dh,
        exploratory_reuse_of_native_test=a.split=='test',angle_is_proxy=True),indent=2))
    print(json.dumps(results,indent=2),flush=True)


if __name__=='__main__':main()
