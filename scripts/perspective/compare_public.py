"""Native-view UC3M comparison, split into PyTorch generation and frozen-OCR scoring.

Only val may sweep margins. Test requires a val-selected locked config.
All methods are conditioned on the same annotated loose plate crop.
"""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys
import cv2
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'src'))
from sampling_ablation import rectify


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def generate(a):
    import torch
    from train_corner_regressor import TinyCornerRegressor
    if a.output.exists():
        raise ValueError('Choose a new output directory')
    config = json.loads(a.config.read_text()) if a.config else None
    model_hash = digest(a.model)
    manifest_hash = digest(a.manifest)
    if a.split == 'test' and config is None:
        raise ValueError('Test requires --config selected on val')
    if config and (config['model_sha256'] != model_hash or config['manifest_sha256'] != manifest_hash):
        raise ValueError('Locked model/manifest mismatch')
    if config and config['selection_split'] != 'val':
        raise ValueError('Config not selected on validation')
    methods = [('baseline', .25)]
    for method in ('annotated_homography', 'learned_homography'):
        margins = [config['margins'][method]] if config else [0., .08, .25]
        methods.extend((method, m) for m in margins)
    rows = [r for r in read_csv(a.manifest) if r['split'] == a.split and r['source'] == 'uc3m']
    if not rows:
        raise ValueError('Empty split')
    model = TinyCornerRegressor()
    model.load_state_dict(torch.load(a.model, map_location='cpu', weights_only=True)['model_state'])
    model.eval(); torch.set_num_threads(4)
    a.output.mkdir(parents=True)
    records = []
    with torch.no_grad():
        for index, row in enumerate(rows):
            image = cv2.imdecode(np.fromfile(a.data_root/row['path'], np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(row['path'])
            h, w = image.shape[:2]
            points = np.asarray([float(x) for x in row['corners'].split()], np.float32).reshape(4,2)
            x0,y0 = points.min(0); x1,y1 = points.max(0)
            box = np.float32([[x0,y0],[x1,y0],[x1,y1],[x0,y1]])
            base = rectify(image, box, .25)
            rgb = cv2.cvtColor(cv2.resize(image,(160,96),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
            tensor = torch.from_numpy(rgb.transpose(2,0,1).copy()).float().unsqueeze(0)/255
            predicted = model(tensor)[0].numpy().reshape(4,2)*np.float32([w-1,h-1])
            error = float(np.linalg.norm(predicted-points,axis=1).mean()/max(np.linalg.norm(points.max(0)-points.min(0)),1e-6))
            for method, margin in methods:
                failed = False
                if method == 'baseline':
                    crop = base
                else:
                    try:
                        crop = rectify(image, points if method == 'annotated_homography' else predicted, margin)
                    except ValueError:
                        crop = base; failed = True
                name = f'{row["image_id"]}_{method}_{margin:g}.png'
                if not cv2.imwrite(str(a.output/name),crop):
                    raise IOError(name)
                records.append(dict(image_id=row['image_id'], plate_id=row['plate_id'], artifact=row['artifact'],
                    method=method, margin=margin, plate_text=row['plate_text'], path=name, failed=int(failed),
                    corner_nmae=error if method=='learned_homography' else '', split=a.split))
            if (index+1)%100==0:
                print('Generated',index+1,'/',len(rows),flush=True)
    write_csv(a.output/'inputs.csv',records)
    metadata=dict(split=a.split,model_sha256=model_hash,manifest_sha256=manifest_hash,
        protocol='native views; annotated loose crops; fixed 128x64 bilinear; baseline .25 margin',
        model=str(a.model.resolve()),manifest=str(a.manifest.resolve()),input_count=len(rows))
    (a.output/'metadata.json').write_text(json.dumps(metadata,indent=2))
    print('Generation complete:',len(records),'OCR inputs',flush=True)


def score(a):
    from fast_plate_ocr import LicensePlateRecognizer
    from alpr.metrics import visible_pair, levenshtein
    from review_ocr_visual import prediction_values
    meta=json.loads((a.input/'metadata.json').read_text())
    if (a.input/'scores.csv').exists():
        raise ValueError('Scores already exist; no accidental repeated test evaluation')
    rows=read_csv(a.input/'inputs.csv')
    ocr=LicensePlateRecognizer('cct-s-v2-global-model',device='cpu')
    details=[]
    for start in range(0,len(rows),32):
        group=rows[start:start+32]
        images=[cv2.cvtColor(cv2.imread(str(a.input/r['path'])),cv2.COLOR_BGR2RGB) for r in group]
        preds=ocr.run(images,return_confidence=True)
        if len(preds)!=len(group):raise ValueError('OCR count mismatch')
        for r,p in zip(group,preds):
            text,confidence=prediction_values(p)
            pred,gt=visible_pair(text,r['plate_text'])
            if not gt:raise ValueError('No visible characters')
            details.append(dict(**r,exact=int(pred==gt),cer=levenshtein(pred,gt)/len(gt),confidence=confidence))
        if start%320==0:print('OCR',min(start+32,len(rows)),'/',len(rows),flush=True)
    write_csv(a.input/'scores.csv',details)
    summary=[]
    for scope in ('all','day','night'):
        baseline={r['image_id']:r for r in details if r['method']=='baseline' and (scope=='all' or r['artifact']==scope)}
        keys=sorted({(r['method'],r['margin']) for r in details})
        for method,margin in keys:
            group=[r for r in details if r['method']==method and r['margin']==margin and (scope=='all' or r['artifact']==scope)]
            if not group:continue
            errors=[float(r['corner_nmae']) for r in group if r['corner_nmae']!='']
            summary.append(dict(scope=scope,method=method,margin=float(margin),n=len(group),
                exact=sum(r['exact'] for r in group),visible_exact_accuracy=float(np.mean([r['exact'] for r in group])),
                mean_cer=float(np.mean([r['cer'] for r in group])),mean_confidence=float(np.mean([r['confidence'] for r in group])),
                corrected=sum(r['exact']>baseline[r['image_id']]['exact'] for r in group),
                harmed=sum(r['exact']<baseline[r['image_id']]['exact'] for r in group),
                failures=sum(int(r['failed']) for r in group),corner_nmae=float(np.mean(errors)) if errors else ''))
    write_csv(a.input/'summary.csv',summary)
    if meta['split']=='val':
        margins={}
        for method in ('annotated_homography','learned_homography'):
            options=[r for r in summary if r['scope']=='all' and r['method']==method]
            selected=sorted(options,key=lambda r:(-r['exact'],r['mean_cer'],r['margin']))[0]
            margins[method]=selected['margin']
        config=dict(selection_split='val',model_sha256=meta['model_sha256'],manifest_sha256=meta['manifest_sha256'],
                    margins=margins,selection_rule='max visible exact, min mean CER, then min margin',ocr='cct-s-v2-global-model')
        (a.input/'locked_config.json').write_text(json.dumps(config,indent=2))
    print(json.dumps([r for r in summary if r['scope']=='all'],indent=2),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest='command',required=True)
    g=sub.add_parser('generate')
    for name in ('manifest','data-root','model','output'):g.add_argument('--'+name,type=Path,required=True)
    g.add_argument('--split',choices=['val','test'],required=True)
    g.add_argument('--config',type=Path)
    s=sub.add_parser('score');s.add_argument('--input',type=Path,required=True)
    a=p.parse_args()
    generate(a) if a.command=='generate' else score(a)
