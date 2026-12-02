"""Regenerate the descriptive paired-latency figure; requires matplotlib."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

root=Path(__file__).resolve().parent
data=json.loads((root/'study/analysis.json').read_text())
names={'l1-4':'Matvec (L1/4)','l1-2':'Matmul (L1/2)','l1-89':'Prefix sum (L1/89)',
       'l1-82':'Depthwise conv (L1/82)','l1-42':'Overlapping pool (L1/42)',
       'l2-56':'GEMM + sigmoid + sum (L2/56)'}
colors={'multi':'#067D75','single':'#BA4A19','unresolved':'#747C86'}
fig,axes=plt.subplots(1,2,figsize=(12,6),sharey=True,gridspec_kw={'width_ratios':[1.1,1]})
for ax in axes:
 ax.axvspan(1/1.01,1.01,color='#e6e9ed',zorder=0)
 ax.axvline(1,color='#444444',lw=.8,zorder=1)
 ax.grid(axis='x',alpha=.15)
 ax.spines[['top','right']].set_visible(False)
 ax.set_ylim(5.6,-.6)
 for p in data['pairs']:
  y=list(names).index(p['task'])+(p['seed']-502)*.20
  if p['winner']=='missing': continue
  ratios=p['ratios'];color=colors[p['winner']]
  ax.plot([min(ratios),max(ratios)],[y,y],color=color,lw=2)
  ax.scatter(ratios,[y]*4,s=10,color=color,alpha=.6)
  ax.scatter(p['median_ratio'],y,s=35,color=color,zorder=3)
axes[0].set_xlim(.58,1.10)
axes[1].set_xlim(.975,1.085)
axes[0].set_yticks(range(6),list(names.values()))
axes[0].set_title('All effect sizes',fontsize=11)
axes[1].set_title('Detail near parity (large single wins outside view)',fontsize=10)
axes[0].text(.71,0,'Three pairs missing: token reservation limit',va='center',fontsize=9)
axes[1].text(.993,0,'Not measured',va='center',fontsize=9)
for ax in axes:
 ax.set_xlabel('Single latency / multi latency\n< 1 favors single; > 1 favors multi',fontsize=10)
fig.suptitle('Broad comparison: 4 multi wins, 4 single wins, 7 unresolved, 3 missing',fontsize=13,y=.98)
handles=[Line2D([],[],color=c,marker='o',label=w.title()) for w,c in colors.items()]
fig.legend(handles=handles,loc='lower center',ncol=3,bbox_to_anchor=(.56,.045),frameon=False)
fig.text(.02,.02,'Within each task, top to bottom: seeds 501 / 502 / 503. Lines span four timing rounds; dots show their median.\nThe gray band marks the 1% decision margin. Timing repeats are not independent search runs.',fontsize=9)
fig.tight_layout(rect=[0,.13,1,.94])
fig.savefig(root/'paired_comparison.png',dpi=180)
fig.savefig(root/'paired_comparison.pdf')
print('Saved paired_comparison.png and paired_comparison.pdf')
