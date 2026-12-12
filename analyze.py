"""Recompute estimates from the final mission records, without the simulator."""
import sys
import json
from pathlib import Path
import numpy as np
from scipy.stats import t

if not __debug__:
    raise RuntimeError("Run without -O to enable all checks.")
root = Path(sys.argv[1] if len(sys.argv)>1 else "results")
target = Path("analysis") / root.resolve().name
target.mkdir(exist_ok=True, parents=True)

def save(name, data):
    (target / (name+".json")).write_text(json.dumps(data, indent=2)+"\n")

def read(f):
    return list(map(json.loads,(root/(f+".jsonl")).read_bytes().splitlines()))

rows=read("confirm")
names=['base','memory','opt']
assert len(rows)==768
R={(r['policy'],r['c'],r['j']):r for r in rows}
assert len(R)==768
for c in range(8):
    for j in range(32):
        group=[R[a,c,j] for a in names]
        assert len({r['tape'] for r in group})==1
        for r in group:
            assert r['seed']==49900000+100*c+j
            assert not r['charged'] and not r['collision']
            assert abs(r['completed']/r['h']-r['throughput'])<1e-10
            assert r['checks']==r['h']*(276 if c<4 else 496)
            assert not r['fallbacks'] and r['solved']==r['calls']
def arr(a,k):
    return np.array([[R[a,c,j][k] for j in range(32)] for c in range(8)])
def diff(x):
    u=x.var(axis=1,ddof=1)/32
    hw=t.ppf(.9875,31*u.sum()**2/(u@u))*np.sqrt(u.sum())/8
    block=x.reshape(8,2,16).mean(axis=(0,1))
    boot=np.random.default_rng(499).choice(block,(50000,16)).mean(axis=1)
    return [x.mean(),x.mean()-hw,x.mean()+hw,*np.quantile(boot,[.0125,.9875])]
Y={a:arr(a,'throughput') for a in names}
out={}
for a in names:
    out[a]=dict(Y=Y[a].mean(),jobs=int(arr(a,'completed').sum()),weighted=(arr(a,'weighted_service')/arr(a,'h')).mean(),distance=(arr(a,'task_distance_sum')/arr(a,'h')).mean(),**{k:int(arr(a,k).sum()) for k in ['checks','fallbacks','calls','solved','novel','charged','collision']})
for a in names[:2]:
    x=Y['opt']-Y[a]
    out['vs_'+a]=dict(intervals=diff(x),relative=x.mean()/Y[a].mean(),cells=x.mean(axis=1).tolist(),wins=int((x>0).sum()),ties=int((x==0).sum()),losses=int((x<0).sum()))

save("confirmation",out)
orders={(x["seed"],x["policy"]):x for x in read("orders")}
assert len(orders)==len(R)
extra={}
for key,row in R.items():
    w=orders[row['seed'],row['policy']]
    q=w['quarters']
    assert [sum(col) for col in zip(*q)]==[row['released'],row['completed'],row['weighted_service']]
    extra[key]=dict(reward=w['reward']/row['h'],late=q[2][1]+q[3][1],response=w['response'],delivered=row['completed'])
out={}
for metric in ['reward','late','response','delivered']:
    vals={a:np.array([[extra[a,c,j][metric] for j in range(32)] for c in range(8)]) for a in names}
    out[metric]={a:float(v.mean()) for a,v in vals.items()}
    out[metric]['exploratory']=diff(vals['opt']-vals['base'])
save("service",out)
def paired(f,arms,count,blocks):
    rows=read(f)
    assert len(rows)==count*len(arms)
    R={(r['arm'],r['seed']):r for r in rows}
    seeds=sorted({r['seed'] for r in rows})
    assert len(seeds)==count
    for k in seeds:
        assert len({R[a,k]['tape'] for a in arms})==1
        for a in arms:
            r=R[a,k]
            assert not r['charged'] and not r['collision'] and not r['fallbacks']
            assert r['checks']==r['n']*(r['n']-1)*r['h']//2
            assert abs(r['completed']/r['h']-r['throughput'])<1e-10
    out={}
    for n in ([48,64,96] if f=='scale' else [0]):
        Y={a:np.array([R[a,k]['throughput'] for k in seeds if not n or R[a,k]['n']==n]).reshape(blocks,-1) for a in arms}
        out[n]={}
        for a,x in Y.items():
            z=Y['opt']-x
            m=z.shape[1]
            v=z.var(axis=1,ddof=1)/m
            hw=0 if not v.sum() else t.ppf(1-.025/(3 if f!='abl' else 4),(m-1)*v.sum()**2/(v@v))*np.sqrt(v.sum())/blocks
            out[n][a]=[float(x.mean()),float(z.mean()),float(z.mean()-hw),float(z.mean()+hw)]
    return out
def small():
    rows=json.loads((root/'small.json').read_bytes())
    opt=np.array([x['opt'] for x in rows])
    p=np.array([x['policy'] for x in rows])
    se=np.sqrt((p.var(axis=1,ddof=1)/128).sum())/8
    return dict(opt=opt.mean(),mean=p.mean(),gap=1-p.mean()/opt.mean(),half=1.96*se/opt.mean(),states=sum(x['states'] for x in rows))
def bounds():
    rows=read('bounds')
    assert len(rows)==304 and len(set(x['seed'] for x in rows))==304
    out={}
    for n in [24,32,48,64,96]:
        old,u,y=[sum(r[k] for r in rows if r['n']==n) for k in ['previous','upper','completed']]
        out[n]=[old,u,y,round(100*(1-y/u),2)]
    return out

B=dict(small=small(),bounds=bounds(),scale=paired('scale',['opt','base','memory'],48,4))
B['bench']=paired('bench',['opt','alns','flow','mca'],64,8)[0]
B['abl']=paired('abl',['opt','oldCost','deep','noPenalty','memory'],128,8)[0]
B['ms']={}
for n in [48,64,96]:
    x=np.concatenate([z['ms'] for z in read('timing') if z['n']==n])
    assert len(x)==240
    B['ms'][n]=[float(np.median(x)),float(np.percentile(x,95)),int(sum(x>128))]
for row in read('bounds'):
    assert row['completed']<=row['upper']<=row['previous']
save("experiments",B)
rows=read
def ci(x,k=1):
    a=np.array(x).reshape(8,-1)
    v=a.var(axis=1,ddof=1)/a.shape[1]
    half=t.ppf(1-.025/k,(a.shape[1]-1)*v.sum()**2/(v@v))*np.sqrt(v.sum())/8 if v.sum()>0 else 0
    return np.array([a.mean(),a.mean()-half,a.mean()+half])
D=rows('split')+rows('abl')
R={(r['arm'],r['seed']):r for r in D}
seeds=sorted({r['seed'] for r in D})
assert len(R)==len(D)==896 and len(seeds)==128
for k in seeds:
    for a in ('proposal','ranking'):
        r=R[a,k]
        assert r['tape']==R['opt',k]['tape'] and not any(r[x] for x in ['collision','charged','fallbacks'])
        assert r['checks']==r['h']*r['n']*(r['n']-1)//2
        assert abs(r['completed']/r['h']-r['throughput'])<1e-10
Y={a:np.array([R[a,k]['throughput'] for k in seeds]) for a in ('noPenalty','proposal','ranking','opt')}
u,p,s,b=Y.values()
contrasts=[p-u,s-u,b-s,b-p,b-p-s+u]
results={'means':{a:y.mean() for a,y in Y.items()},'contrasts':[ci(x,5).tolist() for x in contrasts]}
Z={(r['arm'],r['seed']):np.array(r['stats']) for r in rows('diagnostic')}
assert len(Z)==256
def stat(a):
    w=np.array([Z[a,k] for k in seeds])
    assert (w[:,:,0]>0).all()
    return 100*w[:,:,1:]/w[:,:,:1]
without,full=stat('noPenalty'),stat('opt')
results['trajectory']=[v.mean(0).tolist() for v in (without,full)]
results['change']=[[ci(full[:,i,j]-without[:,i,j],10).tolist() for j in range(5)] for i in range(2)]

def release():
    # Figure 4 used the registered run order (replicate, then condition).
    # Keep this order explicit because ci splits the rows into eight blocks.
    data=np.array([orders[k,arm]['quarters'] for k in sorted({k for k,a in orders},key=lambda k:(k%100,k)) for arm in ('base','opt')]).reshape(256,2,4,3)
    assert np.all(data[:,0,:,0]==data[:,1,:,0])
    return data
data=release()
results['orders']=data.sum(0).tolist()
save("mechanisms",results)
if __name__=='__main__':
    counts=data.sum(0)[:,:,1]
    base,full=counts.sum(axis=1)
    print(f"Reference {base:,} | Proposed {full:,} | Gain {full-base:,}")
    print("Deliveries by release quarter (difference):",counts[1]-counts[0])
    print("Estimates:",target)
