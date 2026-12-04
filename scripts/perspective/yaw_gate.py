"""Controlled yaw sweep with predicted-corner gating; fixed existing CNN/OCR.

Synthetic reference plates have aspect 4.5, yaw only, focal length 2*width.
Angle proxy acos(observed/reference aspect) is NOT calibrated real-camera pose.
Known synthetic angles are used only for diagnostic oracle gates and errors.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import cv2
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'src'))
from sampling_ablation import rectify
from compare_public import read_csv, write_csv, digest

ANGLES=[0,15,30,45,60,70,75]
THRESHOLDS=[0,30,45,60,70,90]
ASPECT=4.5


def box_points(points):
    x0,y0=points.min(0);x1,y1=points.max(0)
    return np.float32([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])


def angle_proxy(points):
    if not np.isfinite(points).all() or not cv2.isContourConvex(points) or cv2.contourArea(points)<1:
        return None
    width=(np.linalg.norm(points[1]-points[0])+np.linalg.norm(points[2]-points[3]))/2
    height=(np.linalg.norm(points[3]-points[0])+np.linalg.norm(points[2]-points[1]))/2
    return float(np.degrees(np.arccos(np.clip(width/max(height,1e-6)/ASPECT,0,1))))


def conditional_rectify(image, predicted_corners, baseline_input, threshold=30, margin=.08):
    """Runtime CNN branch. Caller supplies the same baseline OCR crop as before.

    Requires predicted corners in image coordinates. No true angles or OCR
    confidence are used in the gate; CNN inference still runs on every image.
    """
    if not 0 <= threshold <= 90:raise ValueError('Threshold must be in [0,90]')
    points=np.asarray(predicted_corners,np.float32)
    if points.shape!=(4,2):raise ValueError('Expected four corners')
    angle=angle_proxy(points)
    info=dict(estimated_angle=angle,triggered=False,failed=angle is None)
    if angle is None or angle<=threshold:return baseline_input,info
    try:output=rectify(image,points,margin)
    except ValueError:
        info['failed']=True
        return baseline_input,info
    info['triggered']=True
    return output,info


def synthetic_view(image, points, angle, sign=1):
    # Compose the canonicalization and yaw transforms; rasterize only once.
    # 0 degrees is the canonicalized synthetic reference, NOT the native photo.
    width=float(np.clip(max(np.linalg.norm(points[1]-points[0]),np.linalg.norm(points[2]-points[3])),64,640))
    height=width/ASPECT
    canvas_w=int(np.ceil(width*1.7));canvas_h=int(np.ceil(height*1.9))
    xy=np.float32([[-width/2,-height/2],[width/2,-height/2],[width/2,height/2],[-width/2,height/2]])
    theta=np.radians(angle*sign);f=2*width
    z=f-xy[:,0]*np.sin(theta)
    projected=np.stack([f*xy[:,0]*np.cos(theta)/z+canvas_w/2,
                        f*xy[:,1]/z+canvas_h/2],axis=1).astype(np.float32)
    H=cv2.getPerspectiveTransform(points.astype(np.float32),projected)
    view=cv2.warpPerspective(image,H,(canvas_w,canvas_h),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return view,projected


def predict(model, torch, image, points):
    h,w=image.shape[:2];lo=points.min(0);hi=points.max(0);size=hi-lo
    x0,y0=np.maximum(np.floor(lo-.25*size).astype(int),0)
    x1,y1=np.minimum(np.ceil(hi+.25*size).astype(int),[w-1,h-1])
    crop=image[y0:y1+1,x0:x1+1]
    rgb=cv2.cvtColor(cv2.resize(crop,(160,96),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
    tensor=torch.from_numpy(rgb.transpose(2,0,1).copy()).float().unsqueeze(0)/255
    with torch.no_grad():q=model(tensor)[0].numpy().reshape(4,2)
    return (q*np.float32([x1-x0,y1-y0])+np.float32([x0,y0])).astype(np.float32)


def generate(a):
    import torch
    from train_corner_regressor import TinyCornerRegressor
    if a.output.exists():raise ValueError('Choose new output directory')
    lock=json.loads(a.native_config.read_text())
    mh=digest(a.model);dh=digest(a.manifest)
    if mh!=lock['model_sha256'] or dh!=lock['manifest_sha256']:raise ValueError('Native model/data lock mismatch')
    if a.split=='test':
        if not a.gate_config:raise ValueError('Test requires validation gate config')
        gate=json.loads(a.gate_config.read_text())
        if gate['model_sha256']!=mh or gate['manifest_sha256']!=dh or gate['angles']!=ANGLES:
            raise ValueError('Gate config mismatch')
    rows=[r for r in read_csv(a.manifest) if r['split']==a.split and r['source']=='uc3m' and r['artifact']=='day']
    model=TinyCornerRegressor();model.load_state_dict(torch.load(a.model,map_location='cpu',weights_only=True)['model_state'])
    model.eval();torch.set_num_threads(4)
    a.output.mkdir(parents=True);records=[]
    for i,r in enumerate(rows):
        image=cv2.imdecode(np.fromfile(a.data_root/r['path'],np.uint8),cv2.IMREAD_COLOR)
        if image is None:raise FileNotFoundError(r['path'])
        points=np.fromstring(r['corners'],sep=' ',dtype=np.float32).reshape(4,2)
        sign=1 if int(hashlib.sha256(r['image_id'].encode()).hexdigest()[:8],16)%2 else -1
        for angle in ANGLES:
            view,truth=synthetic_view(image,points,angle,sign)
            predicted=predict(model,torch,view,truth)
            estimate=angle_proxy(predicted)
            nmae=float(np.linalg.norm(predicted-truth,axis=1).mean()/np.linalg.norm(truth.max(0)-truth.min(0)))
            base=rectify(view,box_points(truth),.25)
            for method in ('baseline','annotated_homography','learned_homography'):
                failed=False
                if method=='baseline':crop=base
                else:
                    try:crop=rectify(view,truth if method=='annotated_homography' else predicted,lock['margins'][method])
                    except ValueError:crop=base;failed=True
                name=f'{r["image_id"]}_yaw{angle}_{method}.png'
                if not cv2.imwrite(str(a.output/name),crop):raise IOError(name)
                records.append(dict(image_id=r['image_id'],angle=angle,sign=sign,estimated_angle='' if estimate is None else estimate,
                    method=method,path=name,plate_text=r['plate_text'],failed=int(failed),corner_nmae=nmae,
                    split=a.split))
        if (i+1)%50==0:print('Sources generated',i+1,'/',len(rows),flush=True)
    write_csv(a.output/'inputs.csv',records)
    meta=dict(split=a.split,source_count=len(rows),angles=ANGLES,thresholds=THRESHOLDS,model_sha256=mh,manifest_sha256=dh,
              native_margins=lock['margins'],reference_aspect=ASPECT,focal_length='2*reference_width',
              gate_config=json.loads(a.gate_config.read_text()) if a.gate_config else None,
              protocol='daytime only; canonicalized synthetic yaw; both signs balanced by source hash; frozen existing CNN; annotated ROI')
    (a.output/'metadata.json').write_text(json.dumps(meta,indent=2))
    print('Generated',len(records),'OCR inputs',flush=True)


def score(a):
    from fast_plate_ocr import LicensePlateRecognizer
    from alpr.metrics import visible_pair,levenshtein
    from review_ocr_visual import prediction_values
    if (a.input/'scores.csv').exists():raise ValueError('Scores already exist')
    rows=read_csv(a.input/'inputs.csv');details=[]
    ocr=LicensePlateRecognizer('cct-s-v2-global-model',device='cpu')
    for start in range(0,len(rows),32):
        group=rows[start:start+32]
        images=[cv2.cvtColor(cv2.imread(str(a.input/r['path'])),cv2.COLOR_BGR2RGB) for r in group]
        predictions=ocr.run(images,return_confidence=True)
        if len(predictions)!=len(group):raise ValueError('OCR result count mismatch')
        for r,p in zip(group,predictions):
            text,conf=prediction_values(p);pred,gt=visible_pair(text,r['plate_text'])
            if not gt:raise ValueError('Empty visible text')
            details.append(dict(**r,exact=int(pred==gt),cer=levenshtein(pred,gt)/len(gt),confidence=conf))
        if start%640==0:print('OCR',min(start+32,len(rows)),'/',len(rows),flush=True)
    write_csv(a.input/'scores.csv',details)
    analyze(a.input)


def analyze(folder):
    meta=json.loads((folder/'metadata.json').read_text())
    rows=read_csv(folder/'scores.csv');samples={}
    for r in rows:
        for key in ('angle','exact','failed'):r[key]=int(r[key])
        for key in ('cer','confidence','corner_nmae'):r[key]=float(r[key])
        r['estimated_angle']=float(r['estimated_angle']) if r['estimated_angle'] else None
        samples.setdefault((r['image_id'],r['angle']),{})[r['method']]=r
    config=meta.get('gate_config')
    thresholds=THRESHOLDS if meta['split']=='val' else sorted(set([60]+list(config['thresholds'].values())))
    policies=[('baseline','baseline',None,'none')]
    for method in ('annotated_homography','learned_homography'):
        policies.append((method+'_always',method,None,'always'))
        for t in thresholds:
            policies.append((method+f'_estimated_gt{t}',method,t,'estimated'))
        # Oracle angle gate is diagnostic, never described as deployable.
        policies.append((method+'_known_gt60',method,60,'known'))
    summary=[];decisions=[]
    for name,method,threshold,mode in policies:
        chosen=[]
        for (identity,angle),sample in samples.items():
            estimate=sample['learned_homography']['estimated_angle']
            trigger=mode=='always' or (mode=='known' and angle>threshold) or (mode=='estimated' and estimate is not None and estimate>threshold)
            selected=sample[method] if trigger else sample['baseline']
            base=sample['baseline']
            item=dict(image_id=identity,angle=angle,policy=name,triggered=int(trigger),exact=selected['exact'],
                      cer=selected['cer'],confidence=selected['confidence'],failed=selected['failed'],
                      corrected=int(selected['exact']>base['exact']),harmed=int(selected['exact']<base['exact']))
            chosen.append(item)
        decisions.extend(chosen)
        for angle in ['all']+ANGLES:
            group=[r for r in chosen if angle=='all' or r['angle']==angle]
            summary.append(dict(policy=name,angle=angle,n=len(group),exact=sum(r['exact'] for r in group),
                accuracy=float(np.mean([r['exact'] for r in group])),cer=float(np.mean([r['cer'] for r in group])),
                confidence=float(np.mean([r['confidence'] for r in group])),trigger_rate=float(np.mean([r['triggered'] for r in group])),
                corrected=sum(r['corrected'] for r in group),harmed=sum(r['harmed'] for r in group),failures=sum(r['failed'] for r in group)))
    write_csv(folder/'policy_summary.csv',summary);write_csv(folder/'policy_decisions.csv',decisions)
    estimation=[]
    for angle in ANGLES:
        group=[v['learned_homography'] for (_,a),v in samples.items() if a==angle]
        valid=[r for r in group if r['estimated_angle'] is not None]
        estimation.append(dict(angle=angle,n=len(group),invalid=len(group)-len(valid),
            mean_estimate=float(np.mean([r['estimated_angle'] for r in valid])) if valid else None,
            angle_mae=float(np.mean([abs(r['estimated_angle']-angle) for r in valid])) if valid else None,
            corner_nmae=float(np.mean([r['corner_nmae'] for r in group]))))
    write_csv(folder/'angle_estimation.csv',estimation)
    if meta['split']=='val':
        selected={}
        for method in ('annotated_homography','learned_homography'):
            options=[r for r in summary if r['angle']=='all' and r['policy'].startswith(method+'_estimated_gt')]
            best=sorted(options,key=lambda r:(-r['exact'],r['cer'],-int(r['policy'].split('_gt')[-1])))[0]
            selected[method]=int(best['policy'].split('_gt')[-1])
        lock=dict(selection_split='val',thresholds=selected,angles=ANGLES,model_sha256=meta['model_sha256'],
                  manifest_sha256=meta['manifest_sha256'],rule='max visible exact, min CER, prefer larger threshold on ties',
                  strict_greater_than=True,reference_aspect=ASPECT)
        (folder/'locked_gate.json').write_text(json.dumps(lock,indent=2))
        print('Locked thresholds:',selected,flush=True)
    print(json.dumps([r for r in summary if r['angle']=='all' and (r['policy']=='baseline' or 'always' in r['policy'] or 'gt60' in r['policy'])],indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    g=sub.add_parser('generate')
    for name in ('manifest','data-root','model','native-config','output'):g.add_argument('--'+name,type=Path,required=True)
    g.add_argument('--split',choices=['val','test'],required=True);g.add_argument('--gate-config',type=Path)
    s=sub.add_parser('score');s.add_argument('--input',type=Path,required=True)
    z=sub.add_parser('analyze');z.add_argument('--input',type=Path,required=True)
    a=p.parse_args()
    if a.command=='generate':generate(a)
    elif a.command=='score':score(a)
    else:analyze(a.input)
