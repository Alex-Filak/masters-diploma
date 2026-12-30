"""Create the numerical comparison on the server only after the consistency checks pass."""
import verify
from verify import read,HERE

def pct(x):
    return '%.2f%%'%(100*float(x))
def delta(r):
    return '%+.2f [%+.2f, %+.2f]'%tuple(100*float(r[z]) for z in ('delta','lo','hi'))

def main():
    verify.main()
    policy={'corner':'Corners','grid':'Grid','heat':'Heatmap'}
    q={(r['panel'],r['subset'],r['policy']):r for r in read('quality.csv')}
    ci={(r['panel'],r['subset'],r['policy'],r['metric']):r for r in read('intervals.csv')}
    masks={r['policy']:r for r in read('masks.csv')}
    perf={r['policy']:r for r in read('selectors.csv') if r['panel']=='primary' and r['subset']=='eligible'}
    labels={'primary':'Main','balanced':'Balanced','unseen':'External sources','external':'Additional','new':'Confirmation'}
    out=['# PROBE detail selection','',
         'Live inference uses Grid. Use `--crop-policy corners` to replay the original selector. The experiment changes only the 336 × 336 detail paired with the full frame on eligible large images. All detector weights, thresholds and stopping rules stay fixed.', '',
         '## End-to-end classification','',
         'The first four metrics and early exits use the frozen threshold. The last column is a retrospective ranking comparison.','',
         '| Dataset | Policy | Accuracy | Recall | FPR | Precision | Early exits | Recall at ≤5% FPR |',
         '|---|---|---:|---:|---:|---:|---:|---:|']
    for name in labels:
        for k in policy:
            r=q[name,'all',k]
            out.append('| '+' | '.join([labels[name],policy[k]]+[pct(r[v]) for v in ('accuracy','recall','fpr','precision','early','matched_recall')])+' |')
    out+=['','## Main test by task','',
          'Counts refer to detections and false alarms with the original threshold. Gains and losses compare the same fake images against the corner policy.','',
          '| Subset | Policy | Found | False alarms | Recall | FPR | Newly found | Newly missed |',
          '|---|---|---:|---:|---:|---:|---:|---:|']
    for sub,l in [('local','All local edits'),('local_eligible','Eligible local edits'),('generation','Generation'),('face','Face swap')]:
        for k in policy:
            r=q['primary',sub,k]
            out.append('| '+' | '.join([l,policy[k],r['tp']+'/'+r['positive'],r['fp']+'/'+str(int(r['n'])-int(r['positive'])),
                           pct(r['recall']),pct(r['fpr']),r['gained'],r['lost']])+' |')
    out+=['','## Differences from corners on the main test','',
          'Percentage points with paired 95% bootstrap intervals. A positive FPR difference means more false alarms.','',
          '| Subset | Policy | Accuracy | Recall | FPR | Recall at ≤5% FPR |',
          '|---|---|---:|---:|---:|---:|']
    for sub,l in [('all','All'),('local','All local edits'),('local_eligible','Eligible local edits'),('generation','Generation')]:
        for k in ('grid','heat'):
            out.append('| '+' | '.join([l,policy[k]]+[delta(ci['primary',sub,k,z]) for z in ('accuracy','recall','fpr','matched_recall')])+' |')
    out+=['','## Coverage and cost','',
          'The coverage test uses 81 labelled edit masks. Timing covers crop selection on eligible main-test images. It excludes decoding and detector inference.','',
          '| Policy | Crops touching edit | Mean edit fraction | Mean CPU, ms | P95 CPU, ms | Extra CPU per main-test input, ms |',
          '|---|---:|---:|---:|---:|---:|']
    for k in policy:
        m=masks[k]; p=perf[k]
        out.append('| '+' | '.join([policy[k],str(int(m['images'])-int(m['missed']))+'/81',pct(m['mean_coverage'])]+
                         ['%.2f'%float(p[z]) for z in ('cpu_mean_ms','cpu_p95_ms','weighted_extra_ms')])+' |')
    out+=['','[Experiment design](protocol.md) · [Raw metrics](quality.csv) · [Parity checks](parity.csv) · [Paired uncertainty](intervals.csv)','']
    temp=HERE/'README.md.tmp'
    temp.write_text('\n'.join(out))
    temp.replace(HERE/'README.md')
if __name__=='__main__':main()
