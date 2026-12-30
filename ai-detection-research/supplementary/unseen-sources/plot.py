"""Visualize the paired intervals for the mix sensitivity analysis."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import csv
root=Path(__file__).resolve().parent
with (root/'mixture.csv').open() as f:
    data=[r for r in csv.DictReader(f) if r['model']=='omniaid-dino-v2']
plt.rcParams.update({'svg.fonttype':'none','svg.hashsalt':'external900','font.family':'DejaVu Sans',
                     'font.size':12,'text.color':'#172a44','axes.labelcolor':'#172a44','xtick.color':'#43576b'})
fig,axs=plt.subplots(1,2,figsize=(12,5.25),sharey=True)
fig.subplots_adjust(left=.133,right=.973,top=.70,bottom=.263,wspace=.31)
fig.text(.032,.908,'Каскад и OmniAID-DINO v2 при разной доле подмен лица',weight='bold',size=19)
fig.text(.032,.832,'Разница в процентных пунктах. Положительные значения означают преимущество каскада.',color='#43576b')
fig.text(.033,.73,'Доля подмен',weight='bold',size=11)
for ax,key,title,lim,ticks in zip(axs,['accuracy','matched_recall'],['Accuracy при рабочем пороге','Recall при FPR ≤ 5%'],[(-6,11),(-15,28)],[[-5,0,5,10],[-10,0,10,20]]):
    ax.set_frame_on(False)
    ax.set_title(title,fontsize=13,loc='left',pad=11,weight='bold')
    ax.tick_params(length=0,pad=8,axis='both')
    ax.set(ylim=(-.65,4.65),xlim=lim,xticks=ticks,yticks=range(5),yticklabels=['33,3%','20%','10%','5%','0%'])
    ax.axvline(0,color='#8698aa',lw=1.2,zorder=1)
    for i,r in enumerate(data):
        j=4-i
        v,lo,hi=[float(r[key+s])*100 for s in ('_full_minus_model','_lo','_hi')]
        ax.axhline(j,color='#e7edf3',lw=1,zorder=0)
        ax.plot([lo,hi],[j,j],lw=3,color='#8badd1',solid_capstyle='round')
        ax.scatter(v,j,s=90,c='#1058a5',edgecolors='white',linewidth=1,zorder=3)
        label=('%+.2f'%v).replace('.',',').replace('-','−')
        ax.annotate(label,(hi,j),xytext=(7,0),textcoords='offset points',va='center',size=11,weight='bold')
fig.text(.032,.107,'Точки показывают разницу, отрезки — 95%-е парные bootstrap-интервалы. В каждой задаче поровну оригиналов',size=10.6,color='#43576b')
fig.text(.032,.054,'и подделок. Оставшийся вес делится поровну между генерацией и локальными правками.',size=10.6,color='#43576b')
fig.savefig(root/'mixture.svg',metadata={'Date':None})

