from analyze import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
from matplotlib import font_manager as fm
import os
if 'TIMES_DIR' in os.environ:
    for f in ('times','timesbd','timesi'):
        fm.fontManager.addfont(str(Path(os.environ['TIMES_DIR'])/(f+'.ttf')))
font='Times New Roman' if 'Times New Roman' in fm.get_font_names() else 'DejaVu Serif'
plt.rcParams.update({'font.family':font,'font.size':9,'axes.labelsize':9,'xtick.labelsize':8.4,'ytick.labelsize':8.4,'axes.linewidth':.65,'axes.edgecolor':'#363638','ytick.major.width':.65,'xtick.major.width':.65,'xtick.major.size':2.6,'ytick.major.size':2.6,'pdf.fonttype':42,'axes.unicode_minus':True})
path=target
cool=['#b5d4e6','#538db4','#173e56']
warm=['#f8d3cc','#e98977','#a73542']
mix=['#7676aa','#b1b4db','#dfb5c0','#ed8077']
teal=['#a2c7cd','#145e67']
def axes(n=2,height=4.55):
    fig,ax=plt.subplots(n,2,figsize=(7.05,height),squeeze=False)
    fig.subplots_adjust(left=.09,right=.98,top=.885 if n>1 else .84,bottom=.107 if n>1 else .185,hspace=.56,wspace=.38)
    return fig,ax.ravel()
def save(fig,key):
    fig.savefig(path/(key+'.pdf'),bbox_inches='tight',pad_inches=.055)
    plt.close(fig)
def label(ax,k,title,ylabel):
    ax.text(-.185,1.04,'abcdef'[k],transform=ax.transAxes,weight='bold',fontsize=12)
    ax.set_title(title,pad=5,fontsize=9.5)
    ax.set_ylabel(ylabel,labelpad=3)
    ax.yaxis.set_major_locator(MaxNLocator(5,min_n_ticks=3))
    ax.axhline(0,color='#404040',lw=.6)
def group(ax,names,y,pal,err=None,fmt=None):
    y=np.array(y)
    m,w=y.shape
    width=.76/m
    for j,arr in enumerate(y):
        x=np.arange(w)+(j-(m-1)/2)*width
        ax.bar(x,arr,width*.97,color=pal[j],edgecolor='#404042',linewidth=.34)
        if err is not None:
            ax.errorbar(x,arr,yerr=err[j],fmt='none',capsize=2,elinewidth=.7,capthick=.7,color='#303035')
        if fmt:
            for i,v in enumerate(arr):
                ax.annotate(format(v,fmt),(x[i],v+(0 if err is None else err[j,i])),xytext=(0,3),textcoords='offset points',ha='center',size=7.8)
    ax.set_xticks(range(w),names)
    ax.set_ylim(0,np.max(y+(0 if err is None else err))*(1.2 if fmt else 1.12))
    ax.set_xlim(-.53,w-.47)
def legend(ax,names,pal):
    ax.legend([Patch(facecolor=c,edgecolor='#333333',lw=.35) for c in pal],names,frameon=False,ncol=len(names),loc='upper right',handlelength=1,handletextpad=.35,columnspacing=.9,fontsize=8,borderaxespad=.25)
def avg(x):
    return np.mean(x,axis=-1),t.ppf(.975,x.shape[-1]-1)*x.std(axis=-1,ddof=1)/np.sqrt(x.shape[-1])
C=rows('confirm')
fig,aa=axes()
for i,ax in enumerate(aa):
    fleet=24 if i%2==0 else 32
    cells=np.arange(2)+2*(i//2)+4*(i%2)
    sample=np.array([[[r['throughput'] for r in C if r['policy']==a and r['c']==c] for c in cells] for a in ('base','memory','opt')])
    y,err=avg(sample)
    pal=(cool,warm)[i%2]
    group(ax,['Distributed','Rotating'],y,pal,err)
    label(ax,i,('%d UAVs, '%fleet)+['compact','wide'][i//2]+' district','Deliveries per step')
    ax.set_ylim(0,max(ax.get_ylim()[1]*1.16,1.65 if i<2 else 2.0))
    legend(ax,['Reference','No search','Full'],pal)
save(fig,'conditions')
fig,aa=axes()
for i,ax in enumerate(aa):
    stage=i%2
    cols=[0,1,2] if i<2 else [3,4]
    names=['≥2 steps','≥4 steps','≥8 steps'] if i<2 else ['Hover','Return move']
    sample=np.array([without[:,stage,cols].T,full[:,stage,cols].T])
    y,err=avg(sample)
    pal=[cool[0],cool[2]] if not stage else [warm[0],warm[2]]
    group(ax,names,y,pal,err,'.1f')
    ax.set_ylim(0,56 if i<2 else 15)
    label(ax,i,['Approaching pickup','Carrying an order'][stage]+['',' after ≥4 steps'][i//2],'Stage decisions (%)')
    legend(ax,['No penalty','Full'],pal)
save(fig,'behavior')
def single(ax,labels,v,lo,hi,colors):
    x=np.arange(len(v))
    ax.bar(x,v,.65,color=colors,edgecolor='#353535',linewidth=.4)
    ax.errorbar(x,v,yerr=[v-lo,hi-v],fmt='none',color='#272727',capsize=2.4,elinewidth=.8,capthick=.8)
    ax.set_xticks(x,labels)
    for k,x1 in enumerate(v):
        ax.annotate(f'{x1:.3f}',(k,hi[k]),xytext=(0,3),textcoords='offset points',ha='center',size=8)
    ax.set_ylim(min(0,lo.min()*1.24),hi.max()*1.22)
fig,aa=axes(2,4.85)
fig.subplots_adjust(bottom=.12,hspace=.64)

for i,ax in enumerate(aa):
    if i==0:
        data=Y.values()
        triples=np.array([ci(x,4) for x in data])
        labels=['Neither','Generation','Scoring','Both']
    elif i==1:
        triples=np.asarray([ci(v,5) for v in contrasts[:4]])
        labels=['Gen. only','Score only','Gen. after\nscoring','Score after\ngeneration']
    elif i==2:
        triples=np.array([B['abl'][a][1:] for a in ['noPenalty','deep','oldCost','memory']])
        labels=['No visit\npenalty','Five-step\nwindow','Original\ncost','No\nsearch']
    else:
        triples=np.array([B['bench'][a][1:] for a in ['flow','mca','alns']])
        labels=['Flow','MCA','ALNS']
    single(ax,labels,*triples.T,[mix,cool[:2]+warm[:2],mix,warm][i])
    label(ax,i,['Penalty placement','Increment from each use','Effects of individual decisions','Proposed minus alternative'][i],['Deliveries per step','Gain per step','Gain per step','Gain per step'][i])
save(fig,'effects')
A=release()
fig,aa=axes(1,2.62)
for i,ax in enumerate(aa):
    data=A[:,:,:,i+1]
    diff=data[:,1]-data[:,0]
    triples=np.array([ci(x,4) for x in diff.T])
    single(ax,['First','Second','Third','Fourth'],*triples.T,(cool[:2]+warm[1:]))
    label(ax,i,['Additional deliveries','Additional priority units'][i],'Gain per mission')
    ax.set_xlabel('Release quarter')
    print(triples)
save(fig,'waves')
fig,aa=axes(1,2.75)
fig.subplots_adjust(wspace=.4)
A=rows('timing')
small=json.loads((root/'small.json').read_bytes())
v=np.array([z['policy'] for z in small])
mu,err=avg(v)
ref=np.array([z['opt'] for z in small])
group(aa[0],list('ABCDEFGH'),[ref,mu],['#eda45b','#427bb0'],np.stack([np.zeros(8),err]))
label(aa[0],0,'Two-vehicle instances','Orders per mission')
aa[0].set_ylim(0,3.85)
aa[0].set_xlabel('Instance')
legend(aa[0],['Optimal expectation','Proposed'],['#eda45b','#427bb0'])
x=np.array([[v for r in A if r['n']==n for v in r['ms']] for n in [48,64,96]])
q=np.percentile(x,[50,95],axis=1)
group(aa[1],['48','64','96'],q,teal,fmt='.1f')
label(aa[1],1,'Computation time','Time per decision (ms)')
aa[1].axhline(128,color='#b24838',ls='--',lw=.9)
aa[1].set_ylim(0,192)
aa[1].set_xlabel('Number of UAVs')
legend(aa[1],['Median','95th percentile'],teal)
save(fig,'quality')
