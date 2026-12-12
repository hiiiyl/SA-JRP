"""Paired policy comparison and fleet-size figure for the 64 benchmark missions."""
from pathlib import Path
import sys
import json
import numpy as np
from scipy.stats import t
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
import os

root = Path(__file__).resolve().parent
file = Path(sys.argv[1]) if len(sys.argv)>1 else root/'results/policies.jsonl'
out = root/'analysis/results'
out.mkdir(parents=True, exist_ok=True)
names = {'opt':'Proposed', 'reference':'Service-aware', 'closure':'Exact closure',
         'completion_zero':'Completion, zero', 'reservation':'Reservation',
         'completion_shared':'Completion, shared', 'fixed':'Fixed wallet'}
rows = list(map(json.loads,(root/'results/bench.jsonl').read_bytes().splitlines()))
rows += list(map(json.loads,file.read_bytes().splitlines()))
R = {(x['arm'],x['seed']): x for x in rows}
assert len(R)==len(rows)==640
seeds = sorted(k for a,k in R if a=='opt')
assert len(seeds)==64
cases = [R['opt',k] for k in seeds]
assert [(x['n'],x['c'],x['j']) for x in cases]==[(n,c,j) for n in (24,32) for c in range(4) for j in range(8)]
stats = {}
for a in [*names,'alns','flow','mca']:
    v = [R[a,k] for k in seeds]
    for x,y in zip(v,cases):
        assert x['tape']==y['tape'] and x['completed']<=y['released']
        assert x['charged']<=200000 and not x['fallbacks']
        if a not in ('completion_shared','fixed'):
            assert not x['collision'] and not x['charged']
        if not x['collision']:
            assert x['checks']==y['checks']
    rate = np.array([x['completed']/y['h'] for x,y in zip(v,cases)])
    z = (np.array([x['throughput'] for x in cases])-rate).reshape(8,8)
    w = z.var(axis=1,ddof=1)/8
    k = 6 if a in names else 3
    half = t.ppf(1-.025/k,7*w.sum()**2/(w@w))*np.sqrt(w.sum())/8 if w.sum() else 0.
    stats[a] = dict(rate=rate.mean(), deliveries=sum(x['completed'] for x in v),
        contacts=sum(x['collision'] for x in v), by_size=rate.reshape(2,32).mean(axis=1).tolist(),
        gain=z.mean(), interval=[z.mean()-half,z.mean()+half], wins=int((z>0).sum()),
        ties=int((z==0).sum()),losses=int((z<0).sum()))
(out/'policies.json').write_text(json.dumps(stats,indent=2))
if 'TIMES_DIR' in os.environ:
    for f in ('times','timesbd','timesi'):
        fm.fontManager.addfont(str(Path(os.environ['TIMES_DIR'])/(f+'.ttf')))
plt.rcParams.update({'font.family':'Times New Roman' if 'Times New Roman' in fm.get_font_names() else 'DejaVu Serif',
    'font.size':9,'pdf.fonttype':42,'axes.linewidth':.65,'axes.edgecolor':'#363638'})
fig, axes = plt.subplots(1,2,figsize=(7.05,2.72),sharey=True)
fig.subplots_adjust(left=.195,right=.98,top=.85,bottom=.18,wspace=.15)
for j,ax in enumerate(axes):
    y = np.arange(7)[::-1]
    x = [stats[a]['by_size'][j] for a in names]
    ax.barh(y,x,height=.69,color=['#ad3843']+['#548fb5']*4+['#a0c7cc']*2,edgecolor='#303035',linewidth=.4)
    ax.axhline(1.5,ls='--',lw=.55,color='#555')
    ax.set_yticks(y,list(names.values()))
    ax.tick_params(length=2.5,width=.6)
    ax.set_xticks([0,.3,.6,.9,1.2])
    ax.set_xlim(0,1.48)
    ax.set_xlabel('Deliveries per scheduled step')
    ax.set_title(['24 UAVs','32 UAVs'][j])
    ax.text(-.06,1.04,'ab'[j],transform=ax.transAxes,weight='bold',fontsize=12)
    for h,r in zip(y,x):
        ax.text(r+.028,h,f'{r:.3f}',va='center',fontsize=8)
fig.savefig(out/'policies.pdf',bbox_inches='tight',pad_inches=.055)

