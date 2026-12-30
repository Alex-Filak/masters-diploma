"""Cross-check point estimates from the saved decisions using only the standard library."""
from pathlib import Path
import math,csv,gzip,json,collections
HERE=Path(__file__).resolve().parent
def read(n):
    path=HERE/n
    with (gzip.open if n.endswith('gz') else open)(path,'rt') as s:
        return list(csv.DictReader(s))

def main():
    threshold=0.3147090803648728
    predictions=read('predictions.csv.gz')
    results={(r['panel'],r['policy']):r for r in read('quality.csv') if r['subset']=='all'}
    assert len(predictions)==8123
    assert len(results)==20
    details=read('details.csv.gz')
    choices=read('choices.csv.gz')
    def key(r):return r['panel'],r['example_id']
    assert len({key(r) for r in predictions})==8123
    eligible={key(r) for r in predictions if r['eligible']=='True'}
    assert {key(r) for r in details}=={key(r) for r in choices}==eligible
    assert len(eligible)==len(choices)==len(details)==2267
    scores={key(r):r for r in details}
    for r in choices:
        for alt in ('grid','heat'):
            if all(r[alt+a]==r['corner'+a] for a in ('_x','_y')):
                assert scores[key(r)]['corner']==scores[key(r)][alt]
    for (panel,k),q in results.items():
        rows=[r for r in predictions if r['panel']==panel]
        assert len(rows)==int(q['n'])
        assert all(r[k]==r['archived'] for r in rows if key(r) not in eligible)
        positives=[float(r[k]) for r in rows if r['label']=='True']
        negatives=sorted((float(r[k]) for r in rows if r['label']=='False'),reverse=True)
        assert len(positives)+len(negatives)==len(rows)
        tp=sum(x>threshold for x in positives)
        fp=sum(x>threshold for x in negatives)
        matched=sum(x>negatives[len(negatives)//20] for x in positives)/len(positives)
        calls=sum(int(r[k+'_calls']) for r in rows)
        for col,v in dict(tp=tp,fp=fp,accuracy=(tp+len(negatives)-fp)/len(rows),
                        recall=tp/len(positives),precision=tp/(tp+fp),fpr=fp/len(negatives),
                        matched_recall=matched,calls=calls,saved=1-calls/int(q['possible'])).items():
            assert math.isclose(v,float(q[col]),abs_tol=1e-10),(panel,k,col,v,q[col])
    print("Verified",len(results),"panel-policy pairs on",len(predictions),"inputs.")
if __name__=='__main__':main()
