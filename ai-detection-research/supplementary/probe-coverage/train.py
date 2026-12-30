"""Learn a spatial edit mask using only the archived selector cohort."""
from selectors_full import *
import pandas as pd
from torch.nn import functional as F
import time,os
sys.path.insert(0,str(Path('scripts/adaptive_image_router/ablation/probe_center/orientation/select2').resolve()))
import images as old
torch.set_num_threads(1)
torch.manual_seed(9165)
cv2.setNumThreads(1)
torch.use_deterministic_algorithms(True)

def main(dst):
    data=old.cohort()
    teacher=pd.read_csv(old.O/'teacher.csv').iloc[::2].reset_index(drop=True)
    assert data[['group','source','train']].equals(teacher[['group','source','train']])
    train=data.train.to_numpy(bool)
    assert train.sum()==828 and (~train).sum()==120
    assert set(data.group[train]).isdisjoint(data.group[~train])
    print("Cohort",len(data),data.groupby('train').group.nunique().to_dict(),flush=True)
    xx=[];yy=[]
    for i,r in enumerate(data.itertuples()):
        a,b,m=old.pair(i,r)
        mask=cv2.resize(np.asarray(m,dtype='float32')/255,(24,24),interpolation=cv2.INTER_AREA)
        xx.extend([dense_maps(a),dense_maps(b)])
        yy.extend([np.zeros_like(mask),mask])
        if i%200==0:print("prepared",i,flush=True)
    x=torch.from_numpy(np.stack(xx))
    y=torch.from_numpy(np.stack(yy))
    tr,va=torch.where(torch.tensor(train.repeat(2)))[0],torch.where(torch.tensor(~train.repeat(2)))[0]
    m=Heat()
    m.sd[:],m.mean[:]=torch.std_mean(torch.log1p(x[tr]),dim=(0,1,2))
    m.sd.clamp_(min=1e-3)
    print("Parameters",sum(t.numel() for t in m.parameters()),flush=True)
    opt=torch.optim.AdamW(m.parameters(),lr=.004)
    def loss(v,t):
        b=F.binary_cross_entropy_with_logits(v,t,pos_weight=torch.tensor(3.))
        nonempty=t.sum((1,2))>0
        pred=v.sigmoid()[nonempty]
        target=t[nonempty]
        dice=1-(2*(pred*target).sum((1,2))+1)/((pred+target).sum((1,2))+1)
        return b+.3*dice.mean()
    history=[];best=np.inf
    for epoch in range(24):
        m.train()
        for ids in tr[torch.randperm(len(tr))].split(64):
            opt.zero_grad()
            a,t=x[ids],y[ids]
            if torch.rand(())>.5: a,t=a.flip(2),t.flip(2)
            v=m(a)
            loss(v,t).backward()
            opt.step()
        m.eval()
        with torch.no_grad():
            cost=float(loss(m(x[va]),y[va]))
        history.append(dict(epoch=epoch+1,valid_loss=cost))
        if cost<best:
            best=cost
            np.savez_compressed(dst,**{k:v.numpy() for k,v in m.state_dict().items()})
        print(epoch+1,round(cost,5),round(best,5),flush=True)
    pd.DataFrame(history).to_csv(HERE/'training.csv',index=False)
    print("COMPLETE",flush=True)
if __name__=='__main__':main(sys.argv[1])
