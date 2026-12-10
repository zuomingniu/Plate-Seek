"""Private own-data fine-tuning and frozen OCR gating evaluation, by vehicle.

Uses the previously fixed V001-010/train, V011-012/val, V013-016/test split.
No OCR training. Native crop framing must match the supplied labels.
"""
import argparse
import json
import sys
from pathlib import Path
import cv2
import numpy as np
from compare_public import read_csv, write_csv, digest
from sampling_ablation import rectify

def aspect(q):
    return float((np.linalg.norm(q[1]-q[0])+np.linalg.norm(q[2]-q[3])) /
                 max(np.linalg.norm(q[3]-q[0])+np.linalg.norm(q[2]-q[1]),1e-6))

def angle(q, reference):
    if not np.isfinite(q).all() or not cv2.isContourConvex(q) or cv2.contourArea(q)<1:
        return None
    return float(np.degrees(np.arccos(np.clip(aspect(q)/reference,0,1))))

def train(a):
    import torch
    from torch.utils.data import DataLoader
    from train_public_corners import PublicCorners
    from train_corner_regressor import TinyCornerRegressor,evaluate
    if a.output.exists(): raise ValueError('Fresh output required')
    rows=read_csv(a.labels)
    for r in rows:
        n=int(r['plate_id'][1:]); r['split']='train' if n<=10 else 'val' if n<=12 else 'test'
        r['path']=str(Path(r['path']).relative_to('own'))
    groups={s:[r for r in rows if r['split']==s] for s in ('train','val','test')}
    assert len(rows)==73 and len({r['plate_id'] for r in rows})==16
    assert all(groups.values())
    reference=float(np.median([aspect(np.fromstring(r['corners'],sep=' ').reshape(4,2)) for r in groups['train'] if r['artifact']=='clean']))
    torch.manual_seed(253); np.random.seed(253); torch.set_num_threads(4)
    loaders={s:DataLoader(PublicCorners(a.labels.parent,g),batch_size=16,shuffle=s=='train') for s,g in groups.items() if s!='test'}
    model=TinyCornerRegressor()
    model.load_state_dict(torch.load(a.init,map_location='cpu',weights_only=True)['model_state'])
    before=evaluate(model,loaders['val'],torch.device('cpu'))[0]
    opt=torch.optim.AdamW(model.parameters(),lr=.0001,weight_decay=.0001)
    loss_fn=torch.nn.SmoothL1Loss(beta=.02)
    a.output.mkdir(parents=True)
    write_csv(a.output/'manifest.csv',rows)
    protocol=dict(counts={s:len(g) for s,g in groups.items()},vehicles={s:sorted({r['plate_id'] for r in g}) for s,g in groups.items()},
      init_path=str(a.init.resolve()),init_sha256=digest(a.init),labels_path=str(a.labels.resolve()),labels_sha256=digest(a.labels),
      reference_aspect=reference,aspect_source='median of TRAIN frontal-reference annotations only; proxy, not physical pose',
      seed=253,epochs=30,learning_rate=.0001,batch_size=16,margin_cnn=.08,margin_annotated=.25,margin_baseline=.25,
      fixed_threshold=30,threshold_candidates=[0,15,30,45,60,75,90],ocr='cct-s-v2-global-model',
      baseline_val_corner_px=before,test_previously_seen=True,checkpoint_selection='minimum val corner error among epochs 1-30')
    (a.output/'protocol.json').write_text(json.dumps(protocol,indent=2))
    history=[]; best=float('inf')
    for epoch in range(1,31):
        model.train(); losses=[]
        for x,y in loaders['train']:
            opt.zero_grad(); loss=loss_fn(model(x),y); loss.backward(); opt.step(); losses.append(loss.item())
        mean,p95=evaluate(model,loaders['val'],torch.device('cpu'))
        record=dict(epoch=epoch,train_loss=float(np.mean(losses)),val_corner_px=mean,val_p95_px=p95)
        history.append(record)
        if mean<best:
            best=mean; torch.save(dict(model_state=model.state_dict(),epoch=epoch),a.output/'best.pt')
        (a.output/'training.json').write_text(json.dumps(history,indent=2))
        print(json.dumps(record),flush=True)
    print('Counts:',protocol['counts'],'Reference aspect:',reference,flush=True)

def generate(a):
    import torch
    from train_corner_regressor import TinyCornerRegressor
    cfg=json.loads((a.output/'protocol.json').read_text())
    if a.split=='test':
        lock=json.loads((a.output/'locked_gate.json').read_text())
        assert lock['model_sha256']==digest(a.output/'best.pt') and lock['manifest_sha256']==digest(a.output/'manifest.csv')
    target=a.output/a.split
    if target.exists():raise ValueError('Split output already exists')
    models={}
    torch.set_num_threads(4)
    for name,path in [('before',Path(cfg['init_path'])),('after',a.output/'best.pt')]:
        m=TinyCornerRegressor();m.load_state_dict(torch.load(path,map_location='cpu',weights_only=True)['model_state']);m.eval();models[name]=m
    target.mkdir(); records=[]
    for r in read_csv(a.output/'manifest.csv'):
        if r['split']!=a.split:continue
        im=cv2.imdecode(np.fromfile(Path(cfg['labels_path']).parent/r['path'],np.uint8),cv2.IMREAD_COLOR)
        h,w=im.shape[:2];q=np.fromstring(r['corners'],sep=' ',dtype=np.float32).reshape(4,2)
        lo=q.min(0);hi=q.max(0); box=np.float32([lo,[hi[0],lo[1]],hi,[lo[0],hi[1]]])
        base=rectify(im,box,.25)
        crops=[('baseline',base,None,0),('annotated',rectify(im,q,.25),None,0)]
        rgb=cv2.cvtColor(cv2.resize(im,(160,96),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
        x=torch.from_numpy(rgb.transpose(2,0,1).copy()).float().unsqueeze(0)/255
        for name,m in models.items():
            with torch.no_grad(): p=m(x)[0].numpy().reshape(4,2)*np.float32([w-1,h-1])
            theta=angle(p,cfg['reference_aspect']); failed=0
            try:crop=rectify(im,p,.08)
            except ValueError:crop=base;failed=1
            crops.append((name,crop,theta,failed))
        for name,crop,theta,failed in crops:
            filename=r['image_id']+'_'+name+'.png';assert cv2.imwrite(str(target/filename),crop)
            records.append(dict(image_id=r['image_id'],plate_id=r['plate_id'],plate_text=r['plate_text'],method=name,path=filename,angle='' if theta is None else theta,failed=failed))
    write_csv(target/'inputs.csv',records)
    print('Generated',a.split,len(records),flush=True)

def score(a):
    from fast_plate_ocr import LicensePlateRecognizer
    from review_ocr_visual import prediction_values
    from alpr.metrics import visible_pair,levenshtein
    target=a.output/a.split
    if (target/'scores.csv').exists():raise ValueError('Already scored')
    inputs=read_csv(target/'inputs.csv'); records=[]
    ocr=LicensePlateRecognizer('cct-s-v2-global-model',device='cpu')
    for start in range(0,len(inputs),32):
        batch=inputs[start:start+32]
        preds=ocr.run([cv2.cvtColor(cv2.imread(str(target/r['path'])),cv2.COLOR_BGR2RGB) for r in batch],return_confidence=True)
        assert len(preds)==len(batch)
        for r,p in zip(batch,preds):
            text,conf=prediction_values(p); pred,gt=visible_pair(text,r['plate_text']);assert gt
            records.append(dict(**r,exact=int(pred==gt),cer=levenshtein(pred,gt)/len(gt),confidence=conf))
    write_csv(target/'scores.csv',records)
    cfg=json.loads((a.output/'protocol.json').read_text()); samples={}
    for r in records:samples.setdefault(r['image_id'],{})[r['method']]=r
    if a.split=='val': thresholds=cfg['threshold_candidates']
    else:thresholds=sorted(set([30,json.loads((a.output/'locked_gate.json').read_text())['threshold']]))
    policies=[('baseline','baseline',-1),('annotated_always','annotated',-1),('before_always','before',-1),('before_gt30','before',30),('after_always','after',-1)]
    policies += [('after_gt'+str(t),'after',t) for t in thresholds]
    summaries=[]; decisions=[]
    for name,method,t in policies:
        selected=[]
        for identity,items in samples.items():
            r=items[method];base=items['baseline'];trigger=t<0 or (r['angle']!='' and float(r['angle'])>t)
            chosen=r if trigger else base
            selected.append(dict(image_id=identity,plate_id=r['plate_id'],policy=name,exact=chosen['exact'],cer=chosen['cer'],confidence=chosen['confidence'],triggered=int(trigger and method!='baseline'),corrected=int(chosen['exact']>base['exact']),harmed=int(chosen['exact']<base['exact'])))
        decisions+=selected
        summaries.append(dict(policy=name,n=len(selected),correct=sum(r['exact'] for r in selected),accuracy=float(np.mean([r['exact'] for r in selected])),cer=float(np.mean([r['cer'] for r in selected])),confidence=float(np.mean([r['confidence'] for r in selected])),triggered=sum(r['triggered'] for r in selected),corrected=sum(r['corrected'] for r in selected),harmed=sum(r['harmed'] for r in selected)))
    write_csv(target/'summary.csv',summaries);write_csv(target/'decisions.csv',decisions)
    if a.split=='val':
        best=sorted([r for r in summaries if r['policy'].startswith('after_gt')],key=lambda r:(-r['correct'],r['cer'],-int(r['policy'][8:])))[0]
        lock=dict(threshold=int(best['policy'][8:]),selection_split='val',tie_break='max exact, min CER, highest threshold',model_sha256=digest(a.output/'best.pt'),manifest_sha256=digest(a.output/'manifest.csv'),reference_aspect=cfg['reference_aspect'],fixed_threshold=30)
        (a.output/'locked_gate.json').write_text(json.dumps(lock,indent=2))
    print(json.dumps(summaries,indent=2),flush=True)

def report(a):
    cfg=json.loads((a.output/'protocol.json').read_text())
    hist=json.loads((a.output/'training.json').read_text())
    lock=json.loads((a.output/'locked_gate.json').read_text())
    best=min(hist,key=lambda r:r['val_corner_px'])
    text=['# Self-collected data: CNN fine-tuning and angle gating','',
      'This is a separate own-data experiment. The frozen UC3M configuration is not replaced. No photos or plate strings are included in this report.','',
      '## Protocol','',
      '- Real annotated images: 44 train / 11 validation / 18 test, from 10 / 2 / 4 disjoint vehicles. Original vehicle assignment is retained.',
      '- Start from the UC3M-fine-tuned CNN; fine-tune for 30 epochs with AdamW, learning rate 0.0001, batch size 16, seed 253. Frozen cct-s-v2-global-model OCR.',
      '- Input: the newly organized, EXIF-upright, lossless native-resolution crops with a one-plate-size contextual margin. This differs from older standalone image framing; old all-73 results are not directly comparable.',
      f"- Best epoch: {best['epoch']}; validation corner error on the 160x96 input: {cfg['baseline_val_corner_px']:.4f} -> {best['val_corner_px']:.4f} pixels.",
      f"- Reference aspect ratio: {cfg['reference_aspect']:.6f}, estimated using only training vehicles' frontal-reference corner annotations. Do not reuse UC3M's 4.5 ratio on this dataset.",
      '- Angle is an aspect-based yaw proxy, not calibrated physical pose. Gates use predicted corners only. ROI localization still uses annotations.',
      '- Keep CNN correction margin 0.08, annotated correction margin 0.25, baseline margin 0.25; OCR canvas 128x64. Invalid corrections fall back to baseline.',
      '- Fixed 30-degree gate was specified before this evaluation. Separately, validation chooses among 0,15,30,45,60,75,90 by maximum exact accuracy, minimum mean CER, then highest threshold.',
      f"- Validation-selected threshold: {lock['threshold']} degrees; strictly greater than 90 never triggers. No tuning after test.",
      '- Before = UC3M checkpoint applied directly to this own-data framing; after = same architecture after this own-data fine-tuning. Before is not the historical self-data-only pilot model.','']
    for split in ('val','test'):
        text += [f'## {split} results','','| Policy | Correct | Exact accuracy | Mean CER | Mean confidence | Triggered | Fixed / harmed vs baseline |','|---|---:|---:|---:|---:|---:|---:|']
        for r in read_csv(a.output/split/'summary.csv'):
            text.append(f"| {r['policy']} | {r['correct']}/{r['n']} | {float(r['accuracy'])*100:.2f}% | {float(r['cer']):.5f} | {float(r['confidence']):.5f} | {r['triggered']} | {r['corrected']} / {r['harmed']} |")
        text.append('')
    text += ['## Interpretation and limitations','',
      '- Fine-tuning improves transfer from the public-data model under the new own-data input framing.',
      '- Fixed 30 degrees achieves 18/18 on the test subset versus 17/18 baseline, triggering on 8 images. However, it decreases validation accuracy from 10/11 to 8/11; the validation-selected gate disables correction and returns 17/18 on test.',
      '- This is conflicting small-sample evidence, not proof of a general gain or a reason to select 30 using the test result. Only 2 validation and 4 test vehicles are present.',
      '- These test vehicles have appeared in earlier experiments; this is exploratory reuse, not a new untouched test set. All 73 images must not be combined and presented as held-out accuracy.',
      '- Annotated homography uses true corners and is a reference rather than an automatic method. Homography itself is not trained. Corner-error optimization does not directly optimize OCR, and different margins mix framing and geometric effects.',
      '- Confidence is the mean OCR output-slot score, not a calibrated probability. Accuracy/CER use the existing project scorer; these own-data labels have complete text.',
      '- The trained weights and per-image records remain local under private/own_gate_finetune30. No upload was performed.','',
      '## Reproduction','',
      'Run from repository root; use a PyTorch environment for train/generate and the frozen OCR environment for score. Each output directory must be fresh.','',
      '```powershell',
      'python scripts/perspective/own_gate_experiment.py train --labels "private/drive_ready_L/Yuxin Xie/labels_L.csv" --init results/uc3m_corners_finetune30/best.pt --output private/own_gate_finetune30',
      'python scripts/perspective/own_gate_experiment.py generate --output private/own_gate_finetune30 --split val',
      'python scripts/perspective/own_gate_experiment.py score --output private/own_gate_finetune30 --split val',
      'python scripts/perspective/own_gate_experiment.py generate --output private/own_gate_finetune30 --split test',
      'python scripts/perspective/own_gate_experiment.py score --output private/own_gate_finetune30 --split test',
      'python scripts/perspective/own_gate_experiment.py report --output private/own_gate_finetune30',
      '```','',f"Model SHA256: `{lock['model_sha256']}`",f"Manifest SHA256: `{lock['manifest_sha256']}`",'']
    path=Path(__file__).resolve().parents[2]/'docs/perspective/own_gating.md'
    path.write_text('\n'.join(text),encoding='utf-8');print(path)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['train','generate','score','report']);p.add_argument('--output',type=Path,required=True);p.add_argument('--labels',type=Path);p.add_argument('--init',type=Path);p.add_argument('--split',choices=['val','test'])
    a=p.parse_args();globals()[a.stage](a)
