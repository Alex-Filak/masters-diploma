"""Render the unified grid comparison from frozen replay outputs."""
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'medium'
NAMES = dict(primary='Main test', balanced='Balanced sample', unseen='External sources',
             external='Additional sample', new='Confirmation sample')

def rows(p):
    with p.open(newline='') as f:
        return list(csv.DictReader(f))

def pct(x):
    return f'{100*float(x):.2f}%'

def main():
    data = {(r['panel'],r['group'],r['policy']):r for r in rows(OUT/'quality.csv')}
    ci = {(r['panel'],r['group'],r['metric']):r for r in rows(OUT/'intervals.csv')}
    assert len(rows(ROOT/'medium-input-time.csv'))==575
    doc=['# Should smaller images also use a full frame and one selected detail?', '',
        'Keep the two native crops for the 337–671 px branch. In the main test, switching to a resized frame and a grid-selected crop lost 15 local edits net and prevented one false alarm. Early exits decreased. The proposal remains an experiment.', '',
        'The comparison uses the same images and the frozen research threshold (0.3147090803648728). Only images without detected faces, with both sides ≥336 px and a long side of 337–671 px, can change. On these images both methods call PROBE once with a batch of two views and take the higher score.', '',
        '- **Current** — the CNN ranks four native corner crops. PROBE sees the winner and its diagonal opposite.',
        '- **Unified** — PROBE sees the resized image and one native crop selected over the grid. Images of 512 × 512 px have nine candidates.',
        '- **Control** — the resized image and the original winning corner. This isolates the effect of replacing the opposite native crop with the overview, keeping the winning crop fixed.', '',
        'For larger eligible images both versions use the current grid policy. Face routing, other experts, fusion, thresholds and stopping rules stay fixed. All metrics refer to the end-to-end cascade. Expert scores are cached where possible.', '',
        '## Main test, 4,703 images','',
        '| Policy | Accuracy | Recall | FPR | Precision | Recall at ≤5% FPR | Early exits | Expert calls |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for k,label in [('current','Current'),('whole_corner','Control'),('unified','Unified')]:
        v=data['primary','all',k]
        doc.append('| '+label+' | '+' | '.join(pct(v[m]) for m in ['accuracy','recall','fpr','precision','matched_recall','early'])+f" | {int(v['calls']):,} |")
    doc += ['', 'Recall at ≤5% FPR uses a retrospective test threshold for each policy. All other columns use the frozen threshold. The bounded early decisions match each policy’s exhaustive binary decisions.', '',
            '## Local edits in the affected branch', '',
            '| Main test policy | Detected / 289 | Recall | False alarms / 211 | FPR |',
            '|---|---:|---:|---:|---:|']
    for k,label in [('current','Current'),('whole_corner','Control'),('unified','Unified')]:
        v=data['primary','medium_local',k]
        doc.append(f"| {label} | {v['tp']} | {pct(v['recall'])} | {v['fp']} | {pct(v['fpr'])} |")
    v=data['primary','medium_local','unified']
    assert (int(v['gained']),int(v['lost']))==(6,21)
    doc += ['', 'Of the 289 changed-branch positives, 136 come from FLUX Object and 153 from Qwen Image Edit. The 64 Nano Banana 2 examples in this branch are all genuine controls. The unified rule recovered 6 missed edits and lost 21. Replacing just the opposite crop accounts for 12 of the 15 net losses in the sequential comparison. This contrast changes both coverage and resolution, so it cannot identify resizing alone as the cause.', '',
            '## Paired checks on the five samples','',
            'Arrows show current → unified. Accuracy and Recall use the whole sample. Local Recall uses all positive local edits on that sample. The final column is the 95% interval for the change in local Recall in percentage points, from 5,000 paired resamples of photo IDs.', '',
            '| Sample | Images | Affected | Accuracy | Recall | Local Recall | Local Recall Δ, 95% interval (pp) |',
            '|---|---:|---:|---:|---:|---:|---:|']
    for panel,label in NAMES.items():
        def pair(group,metric):
            return ' → '.join(pct(data[panel,group,policy][metric]) for policy in ('current','unified'))
        z=ci[panel,'local','recall']
        doc.append(f"| {label} | {data[panel,'all','current']['n']} | {data[panel,'medium','current']['n']} | {pair('all','accuracy')} | {pair('all','recall')} | {pair('local','recall')} | [{100*float(z['lo']):+.2f}, {100*float(z['hi']):+.2f}] |")
    doc += ['', 'This is a retrospective check. The samples have different class mixtures and may share sources. Report them separately. Both the additional and confirmation samples use PIPE local edits.', '',
            '## Compute and reproduction', '',
            'On one CPU thread after 20 warm-ups, mean input preparation increased from 9.69 ms to 21.24 ms on 575 affected images. This averages +1.41 ms across all 4,703 images before expert execution. The unified version required 17 extra expert calls. Full wall-clock inference was not remeasured.', '',
            '1. Run [time_medium.py](../time_medium.py) for preparation times. Run [medium_score.py](../medium_score.py) with the server CPU wrapper for the changed inputs. Matching whole-frame scores, corners and exact centers at 512 × 512 are reused on the main, additional and confirmation samples with FP32 spot checks. All other views are scored on CPU. Keep the score files for replay. To rescore, use a fresh output directory.',
            '2. Run [medium_analyze.py](../medium_analyze.py) to regenerate [metrics](quality.csv), [paired intervals](intervals.csv) and [individual decisions](predictions.csv.gz) from the expert outputs.',
            '3. Run [medium_check.py](../medium_check.py) to compare the changed examples to an independent evaluation of the frozen fusion heads. Run [medium_report.py](../medium_report.py) to rebuild this summary.','']
    (OUT/'README.md').write_text('\n'.join(doc))
if __name__=='__main__':
    main()
