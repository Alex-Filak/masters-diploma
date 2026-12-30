"""Rebuild the comparison and paired timing summary from the numerical artifacts."""
from pathlib import Path
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent / 'pairs'
NAMES = dict(primary='Main test', balanced='Balanced sample', unseen='External sources',
             external='Additional sample', new='Confirmation sample')
METHODS = dict(current='Current diagonal', unified='Full frame + grid winner',
               top2='Two highest scores', spread='Winner + least overlap',
               cover='Largest area, then CNN', diverse='Diverse pair', extra='Optional third')
DEPLOYED = ['current','diverse','extra']


def timing():
    r=pd.read_csv(OUT/'paired-time.csv')
    data=pd.read_csv(OUT/'primary-plans.csv')
    output=pd.read_csv(OUT/'predictions.csv.gz')
    main=output[(output.panel=='primary')&output.medium].set_index('example_id')
    assert len(data)==575 and len(main)==575
    assert len(r)==240 and r.example_id.nunique()==120
    assert r.groupby(['label','stage','method']).size().to_dict()=={
        (y,stage,method):n for y in (0,1) for stage,n in [('warmup',10),('test',50)]
        for method in ('current','extra')}
    assert main.loc[r.example_id,'third_view'].eq(1).all()
    for method in ['current','extra']:
        q=r[r.method==method]
        delta=abs(q.probability.to_numpy()-main.loc[q.example_id,method+'_probe'].to_numpy())
        assert delta.max()<0.0003, (method,delta.max())
    records=[]
    for metric in ['wall_s','cpu_s']:
        table=r[r.stage=='test'].pivot(index='example_id',columns='method',values=metric)
        assert len(table)==100 and not table.isna().any().any()
        delta=table.extra-table.current
        rng=np.random.default_rng(977)
        lo,hi=np.quantile(rng.choice(delta,size=(5000,len(delta))).mean(1),[.025,.975])
        records.append(dict(metric=metric,current=table.current.mean(),extra=table.extra.mean(),
                            current_p95=table.current.quantile(.95),extra_p95=table.extra.quantile(.95),
                            additional=delta.mean(),lo=lo,hi=hi))
    pd.DataFrame(records).to_csv(OUT/'time-summary.csv',index=False)
    add=data.diverse_prep_ms.mean()-data.base_ms.mean()
    third=data.extra.str.split().str.len().eq(3)
    assert third.sum()==272
    weighted=records[0]['additional']*third.sum()/4703
    weighted+=((data.extra_prep_ms-data.base_ms)[~third].sum()/1000)/4703
    return ['## CPU overhead','',
        f'The original selector and tensor preparation took {data.base_ms.mean():.2f} ms on average on the 575 eligible inputs. The diverse pair took {data.diverse_prep_ms.mean():.2f} ms. The grid timer includes the shared enumeration of candidate policies. The additional preparation averaged {add*575/4703:.2f} ms across the 4,703 main test inputs. Both methods run two views in one PROBE batch.', '',
        'The third view was distinct on 272 of 4,703 inputs (5.78%). On this subset, we timed the two methods on the same decoded images in randomized order on one Ryzen 9 7950X CPU thread. Each had 20 warm-ups, followed by 50 genuine and 50 modified images. Times cover selection, view preparation and PROBE inference. The model was already loaded.', '',
        '| Seconds per affected image | Two views | Three views | Paired increase (95% interval) |',
        '|---|---:|---:|---:|']+[
        f"| {label} | {t['current']:.3f} | {t['extra']:.3f} | {t['additional']:+.3f} [{t['lo']:+.3f}, {t['hi']:+.3f}] |"
        for label,t in zip(['Elapsed time','Thread CPU time'],records)]+['',
        f'The estimated increase for PROBE across the full main-test mix was {weighted:.3f} s per image. This estimate weights the extra view by how often it was needed and includes selection on the remaining eligible images. Changes to downstream calls are shown separately. Total cascade latency was not remeasured.','']


def main():
    q=pd.read_csv(OUT/'quality.csv').set_index(['panel','group','policy'])
    ci=pd.read_csv(OUT/'intervals.csv').set_index(['panel','group','policy','metric'])
    at=lambda k,g,p:q.loc[(k,g,p)]
    lines=['# Choosing native crops with one shared CNN','',
        'The shared CNN can rank candidates on both smaller and larger images. On the main test, selecting two high-scoring crops with low overlap recovered four local edits net and reduced false alarms by one. Adding a third crop instead recovered five net with unchanged false alarms. Neither alternative consistently improved quality across sources. The default stays unchanged.', '',
        '## What changed', '',
        'Only images without detected faces that fit a 336 × 336 window and have a long edge of 337–671 px enter this comparison. All grid variants rank the same positions with the same CNN weights as the large-image selector. A 512 × 512 example has nine possible windows. PROBE processes the selected views together and keeps their maximum. All other inputs, the cascade threshold (0.3147090803648728), fusion, and early-exit bounds stay fixed.', '',
        '| Method | How the views are chosen |',
        '|---|---|',
        '| Current diagonal | Highest-ranked corner and its diagonal opposite. |',
        '| Full frame + grid winner | Resized frame and best native grid crop. See the [earlier comparison](../medium/README.md). |',
        '| Two highest scores | Two distinct grid positions with the highest CNN scores. |',
        '| Winner + least overlap | Best crop and the highest-ranked crop among those with the least overlap with it. |',
        '| Largest area, then CNN | Maximize the area of the union, breaking ties by the sum of the two predicted edit fractions. |',
        '| Diverse pair | Maximize the product of the CNN weights multiplied by one minus the squared overlap fraction. |',
        '| Optional third | Keep the current diagonal and include the highest-ranked grid crop if it is distinct. |', '',
        'For the diverse pair, each weight is the sigmoid of the CNN score, trained to estimate the fraction of edited pixels. Overlap is the intersection area divided by the area of one 336 × 336 window. The pair objective is the determinant of their weighted mask Gram matrix. It has no fitted trade-off coefficient.', '',
        '## Main test, 4,703 images','',
        '| Method | Accuracy | Recall | FPR | Precision | Recall at ≤5% FPR | Early exits | Expert calls |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for key,label in METHODS.items():
        z=at('primary','all',key)
        lines.append('| '+label+' | '+' | '.join(f'{z[col]:.2%}' for col in
            ['accuracy','recall','fpr','precision','matched_recall','early'])+f" | {int(z.calls):,} |")
    lines+=['','Only the column for Recall at ≤5% FPR uses a retrospective threshold. All other metrics use the frozen threshold. Bounded early exit reproduced every exhaustive binary decision within each policy. An expert call may contain more than one view.', '',
        '## Affected local-edit examples on the main test', '',
        'There are 289 edits (136 FLUX Object and 153 Qwen Image Edit) and 211 genuine controls. These counts exclude unaffected images. The 64 Nano Banana 2 inputs in this branch are all genuine controls. Coverage describes the spatial union of the native windows, averaged over this subset. It does not measure overlap with a ground-truth edit.', '',
        '| Method | Detected | Recall | False alarms | FPR | Gained / lost vs current | Native coverage |',
        '|---|---:|---:|---:|---:|---:|---:|']
    for key,label in METHODS.items():
        z=at('primary','medium_local',key)
        cov=f'{z.native_coverage:.1%}' if pd.notna(z.native_coverage) else '—'
        lines.append(f'| {label} | {int(z.tp)} | {z.recall:.2%} | {int(z.fp)} | {z.fpr:.2%} | {int(z.gained)} / {int(z.lost)} | {cov} |')
    lines+=['', '## Do the gains transfer?', '',
        'Each cell shows true detections / false alarms among eligible local-edit images. The two PIPE checks have different sample sizes but use the same source. The samples are retrospective. Avoid pooling them or treating these exploratory comparisons as independent replications.', '',
        '| Sample | Edits / controls | Current | Diverse pair | Optional third |',
        '|---|---:|---:|---:|---:|']
    for k,label in NAMES.items():
        z=at(k,'medium_local','current')
        counts=[at(k,'medium_local',name) for name in DEPLOYED]
        lines.append(f'| {label} | {int(z.positive)} / {int(z.n-z.positive)} | '+' | '.join(
            f'{int(r.tp)} / {int(r.fp)}' for r in counts)+' |')
    lines+=['','The following 95% intervals are in percentage points of Recall change against current, using 5,000 paired resamples of photo IDs. Results are descriptive and unadjusted for the number of strategies compared.', '']
    for key in ['diverse','extra']:
        r=ci.loc['primary','medium_local',key,'recall']
        delta=at('primary','medium_local',key).recall-at('primary','medium_local','current').recall
        lines.append(f'- {METHODS[key]} on the main subset, {100*delta:+.2f} pp [{100*r.lo:+.2f}, {100*r.hi:+.2f}].')
    lines+=['']+timing()
    lines+=['## Reproduction', '',
        'Use the server CPU wrapper from the research project root to run the [selection](../pair_choose.py), [missing-view inference](../pair_score.py), [timing](../pair_time.py) and [live checks](../pair_live.py). The server has the images and original weights. The ranking step is independent of PROBE and image labels. Identical windows and unchanged pairs reuse archived FP32 scores. For a fresh run, keep the old output files separate from the new ones.', '',
        'The [replay](../pair_replay.py), [independent verification](../pair_check.py) and [report](../pair_report.py) use the saved numerical data alone. See [quality](quality.csv), [paired intervals](intervals.csv), [scores and expert counts](predictions.csv.gz) and [paired timings](paired-time.csv).', '',
        'Live inference accepts `--crop-policy grid-diverse` or `--crop-policy grid-extra`. The current default is `grid`. Only the optional third policy can use three views.', '']
    (OUT/'README.md').write_text('\n'.join(lines))

if __name__=='__main__':main()
