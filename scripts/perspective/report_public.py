"""Summarize locked native-view test with paired image-cluster bootstrap CIs."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import numpy as np


def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,required=True)
    a=p.parse_args()
    meta=json.loads((a.results/'metadata.json').read_text())
    if meta['split']!='test':raise ValueError('Report requires test results')
    rows=read(a.results/'scores.csv')
    summary=read(a.results/'summary.csv')
    base={r['image_id']:int(r['exact']) for r in rows if r['method']=='baseline'}
    methods=sorted({r['method'] for r in rows if r['method']!='baseline'})
    intervals={}
    for method in methods:
        clusters=defaultdict(list)
        selected=[r for r in rows if r['method']==method]
        if len({r['image_id'] for r in selected})!=len(selected):raise ValueError('Multiple test candidates')
        for r in selected:
            # Each scene can contain several different plates.
            clusters[r['image_id'].rsplit('_',1)[0]].append(int(r['exact'])-base[r['image_id']])
        totals=np.array([sum(v) for v in clusters.values()]);counts=np.array([len(v) for v in clusters.values()])
        rng=np.random.default_rng(253)
        samples=rng.integers(0,len(totals),(5000,len(totals)))
        boot=totals[samples].sum(1)/counts[samples].sum(1)
        intervals[method]={'accuracy_difference':float(totals.sum()/counts.sum()),
                           'ci95':np.percentile(boot,[2.5,97.5]).tolist(),'scene_clusters':len(totals)}
    (a.results/'paired_uncertainty.json').write_text(json.dumps(intervals,indent=2))
    lines=['# UC3M-LP native-view perspective comparison','',
      'Frozen OCR: cct-s-v2-global-model. 30-epoch public-data fine-tuning of the existing self-collected spatial corner CNN.',
      'The preparer retains type A standard single-row plates: 2,498 crops (train 1,620; validation 398; test 480).',
      'Checkpoint chosen by validation corner error; margins chosen by validation visible exact match, then mean CER.',
      'Test uses only locked choices. All paths use annotated loose plate crops; this is not end-to-end plate detection.',
      'Scores ignore masked characters using the existing project scorer; exact means all visible characters match, not a complete registration.',
      '', '| Scope | Method | Margin | Correct / N | Visible exact | Mean CER | Confidence | Corrected / harmed |',
      '| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in summary:
        lines.append(f"| {r['scope']} | {r['method']} | {float(r['margin']):.2f} | {r['exact']}/{r['n']} | {float(r['visible_exact_accuracy']):.2%} | {float(r['mean_cer']):.4f} | {float(r['mean_confidence']):.5f} | {r['corrected']}/{r['harmed']} |")
    lines+=['','## Training and validation','',
      'Training: 1,620 public crops, initialized from spatial_corner_regressor_pilot30.pt; AdamW, learning rate .0003, batch size 32, seed 253, 30 CPU epochs.',
      'Best checkpoint: epoch 25, validation mean corner error 2.016666 px on a 160x96 coordinate canvas.',
      'On 398 validation crops, original CNN with .08 margin: 312/398 (78.39%). Public-finetuned CNN with the same .08 margin: 326/398 (81.91%).',
      'Validation normalized corner error (mean distance / plate-box diagonal) changed from .117732 to .013725.',
      'Fine-tuned CNN without margin: 294/398 (73.87%); with .08 margin: 326/398 (81.91%). This supports investigating framing independently of corner precision.',
      'Validation confidence for the .08 candidate changed from .947858 to .953547. These are validation diagnostics, not an additional held-out comparison.',
      '', '## Paired uncertainty','', '95% percentile bootstrap intervals for accuracy difference versus baseline; resampling original scene IDs, 5,000 replicates, seed 253.']
    for method,r in intervals.items():
        low,high=r['ci95']
        lines.append(f"- {method}: {100*r['accuracy_difference']:+.2f} percentage points; 95% CI [{100*low:+.2f}, {100*high:+.2f}], {r['scene_clusters']} scene clusters.")
    lines+=['','## Scope limits','',
      '- Native-view evaluation only: no calibrated 0–60 degree sweep or contour baseline is included here.',
      '- Baseline margin is fixed at .25; corrected methods use val-selected margins. Their scores combine geometry and framing changes.',
      '- The manifest uses the existing preparer plate-level train/val split. Different plates from the same training scene may cross that development split; official test remains separate.',
      '- Annotated corners are oracle localization information, not a guaranteed OCR upper bound.',
      '- Confidence is the mean OCR output-slot score, not a calibrated probability of a correct plate.',
      '- Five duplicate-vertex ordering cases were repaired from valid source polygons before training; no samples were removed.',
      '', 'Model SHA256: `'+meta['model_sha256']+'`', 'Manifest SHA256: `'+meta['manifest_sha256']+'`']
    (a.results/'UC3M_Perspective_Results.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(intervals,indent=2))


if __name__=='__main__':main()
