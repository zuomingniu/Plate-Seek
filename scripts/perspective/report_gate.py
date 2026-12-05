"""Report native exploratory gating and the controlled yaw sweep separately."""
import argparse
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
from compare_public import read_csv


def intervals(decisions):
    base={(r['image_id'],r.get('angle','native')):int(r['exact']) for r in decisions if r['policy']=='baseline'}
    output={}
    for policy in sorted({r['policy'] for r in decisions if r['policy']!='baseline'}):
        clusters=defaultdict(list)
        for r in decisions:
            if r['policy']!=policy:continue
            key=(r['image_id'],r.get('angle','native'))
            clusters[r['image_id'].rsplit('_',1)[0]].append(int(r['exact'])-base[key])
        totals=np.array([sum(v) for v in clusters.values()]);counts=np.array([len(v) for v in clusters.values()])
        rng=np.random.default_rng(253);idx=rng.integers(0,len(totals),(5000,len(totals)))
        values=totals[idx].sum(1)/counts[idx].sum(1)
        output[policy]=dict(delta=float(totals.sum()/counts.sum()),ci95=np.percentile(values,[2.5,97.5]).tolist(),scenes=len(totals))
    return output


def table(rows,synthetic=False):
    lines=['| Policy | Correct / N | Visible exact | Mean CER | Confidence | Triggered | Corrected / harmed |',
           '| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
    for r in rows:
        trigger=f"{float(r['trigger_rate']):.1%}" if synthetic else r['triggered']
        lines.append(f"| {r['policy']} | {r['exact']}/{r['n']} | {float(r['accuracy']):.2%} | {float(r['cer']):.4f} | {float(r['confidence']):.5f} | {trigger} | {r['corrected']}/{r['harmed']} |")
    return lines


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--root',type=Path,required=True);a=p.parse_args()
    native=a.root/'results/uc3m_native_gate_test';synth=a.root/'results/uc3m_yaw_gate_test'
    native_lock=json.loads((a.root/'results/uc3m_native_gate_val/locked_gate.json').read_text())
    synth_lock=json.loads((a.root/'results/uc3m_yaw_gate_val/locked_gate.json').read_text())
    native_rows=read_csv(native/'summary.csv');synth_rows=read_csv(synth/'policy_summary.csv')
    native_ci=intervals(read_csv(native/'decisions.csv'));synth_ci=intervals(read_csv(synth/'policy_decisions.csv'))
    (native/'paired_uncertainty.json').write_text(json.dumps(native_ci,indent=2))
    (synth/'paired_uncertainty.json').write_text(json.dumps(synth_ci,indent=2))
    lines=['# Angle-gated rectification results','',
      'Existing UC3M-finetuned CNN (30 epochs, best epoch 25) and frozen OCR were reused. No additional model training was performed.',
      'The new component estimates a yaw proxy from predicted corners and corrects only when that estimate is strictly greater than the threshold.',
      'Threshold candidates were 0, 30, 45, 60, 70, 90; 90 means never correct. Each branch selects a threshold using validation visible exact match, then CER. Fixed 60 is also reported.',
      '', '## What the angle means','',
      'Let r be the mean horizontal-edge length divided by mean vertical-edge length of the CNN quadrilateral. The estimate is acos(clamp(r/4.5, 0, 1)) in degrees.',
      'This assumes a rectangular 4.5:1 plate and yaw-dominated weak perspective. It is a geometric compression proxy, not calibrated physical pose in a real photo. Pitch, plate proportions, and corner errors can bias it.',
      'The automatic policies never use the known synthetic angle. Policies named known_gt60 are oracle-angle diagnostics. gt in policy names means greater than, not ground truth.',
      '', '## Native images: exploratory follow-up','',
      'Native test has 480 crops from the previously evaluated test set. The new strategy was developed after native baseline results were seen, so these are exploratory results requiring new independent confirmation.',
      'Val-selected thresholds: '+json.dumps(native_lock['thresholds']), '']
    lines+=table(native_rows)
    lines+=['','## Controlled synthetic yaw','',
      'Daytime only: 341 validation sources and 424 test sources. Angles: 0, 15, 30, 45, 60, 70, 75 degrees; signs are deterministically balanced by source hash.',
      'Source annotations define a canonical 4.5:1 planar reference; width is clamped to 64–640 pixels and focal length is 2*width. Canonicalization and yaw are composed before one rasterization. 0 degrees is the synthetic canonical reference, not the native photo.',
      'Every method receives the same synthesized image. Predicted corners come from an annotated loose crop (25% padding), so this is not end-to-end detection.',
      'Averages below weight all seven angles equally: 2,968 views from 424 sources. They are not 2,968 independent plates and should not be compared directly with native test accuracy.',
      'The underlying source test photos were already used in the native experiment. The synthetic conditions are new, but not an independent new dataset.',
      'Val-selected thresholds: '+json.dumps(synth_lock['thresholds']), '']
    lines+=table([r for r in synth_rows if r['angle']=='all'],True)
    t=synth_lock['thresholds']['learned_homography']
    policies=['baseline','learned_homography_always','learned_homography_estimated_gt60',f'learned_homography_estimated_gt{t}']
    policies=list(dict.fromkeys(policies))
    lines+=['','## CNN accuracy by synthetic angle','', '| Angle | '+' | '.join(policies)+' |','| --- | '+' | '.join(['---:']*len(policies))+' |']
    for angle in [0,15,30,45,60,70,75]:
        values=[]
        for policy in policies:
            r=next(r for r in synth_rows if r['policy']==policy and r['angle']==str(angle))
            values.append(f"{float(r['accuracy']):.2%}")
        lines.append('| '+str(angle)+' | '+' | '.join(values)+' |')
    lines+=['','## Angle-estimator check on synthetic test','', '| True absolute yaw | Mean estimate | Mean absolute error | Invalid quads |', '| ---: | ---: | ---: | ---: |']
    for r in read_csv(synth/'angle_estimation.csv'):
        lines.append(f"| {r['angle']} | {float(r['mean_estimate']):.2f} | {float(r['angle_mae']):.2f} | {r['invalid']} |")
    lines+=['','## Uncertainty','', '95% percentile bootstrap accuracy differences versus baseline, 5,000 resamples of original scene IDs. All derived angles stay together within a cluster. Intervals are exploratory, not multiplicity-adjusted.']
    for label,ci in [('Native',native_ci),('Synthetic',synth_ci)]:
        for policy,r in ci.items():
            if ('gt60' not in policy and f'_gt{t}' not in policy) and label=='Synthetic':continue
            low,high=r['ci95']
            lines.append(f"- {label} {policy}: {100*r['delta']:+.2f} pp; 95% CI [{100*low:+.2f}, {100*high:+.2f}].")
    lines+=['','## Limitations','',
      '- Scores concern visible characters only; masked UC3M characters are ignored using the existing project scorer.',
      '- Annotated-corner correction is an oracle-localization reference; only CNN-based correction avoids using true corners for the correction step.',
      '- Confidence is a mean output-slot score, not a calibrated correctness probability.',
      '- The angle proxy, known-angle gate, and physical camera pose must not be conflated.',
      '- Contour-corner detection is still not implemented in this experiment.',
      '- Full train/val scene grouping and new independent test data would strengthen confirmation.']
    out=a.root/'docs/perspective/uc3m_angle_gating.md';out.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    angles=[0,15,30,45,60,70,75]
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),constrained_layout=True)
    labels={'baseline':'No correction','learned_homography_always':'CNN: always correct',
            'learned_homography_estimated_gt60':'CNN: estimated yaw >60',
            f'learned_homography_estimated_gt{t}':f'CNN: val-selected >{t}'}
    always_y=[100*float(next(r for r in synth_rows if r['policy']=='learned_homography_always' and r['angle']==str(angle))['accuracy']) for angle in angles]
    selected_y=[100*float(next(r for r in synth_rows if r['policy']==f'learned_homography_estimated_gt{t}' and r['angle']==str(angle))['accuracy']) for angle in angles]
    equal_curve=np.allclose(always_y,selected_y)
    if equal_curve:labels['learned_homography_always']=f'CNN: always / val-selected >{t} (same accuracy)'
    for policy in policies:
        if equal_curve and policy==f'learned_homography_estimated_gt{t}':continue
        yy=[100*float(next(r for r in synth_rows if r['policy']==policy and r['angle']==str(angle))['accuracy']) for angle in angles]
        axes[0].plot(angles,yy,marker='o',label=labels[policy],linewidth=1.8)
    axes[0].set(xlabel='Known synthetic yaw (degrees)',ylabel='Visible exact match (%)',title='Frozen CNN: conditional correction')
    axes[0].grid(alpha=.2);axes[0].legend(fontsize=8)
    estimation=read_csv(synth/'angle_estimation.csv')
    axes[1].plot(angles,[float(r['mean_estimate']) for r in estimation],marker='o',label='Mean predicted-corner estimate')
    axes[1].plot([0,75],[0,75],'--',color='gray',label='Ideal estimate')
    axes[1].set(xlabel='Known synthetic yaw (degrees)',ylabel='Estimated yaw proxy (degrees)',title='Angle-estimator bias')
    axes[1].grid(alpha=.2);axes[1].legend(fontsize=8)
    fig.suptitle('UC3M synthetic daytime sweep: 424 source plates, seven angles',fontsize=12)
    fig.savefig(a.root/'docs/figures/perspective_gating.png',dpi=180)
    plt.close(fig)
    print('Report:',out)
    print('Native CNN >30 CI:',native_ci.get('learned_homography_gt30'))
    print('Synthetic selected CNN CI:',synth_ci.get(f'learned_homography_estimated_gt{t}'))


if __name__=='__main__':main()
