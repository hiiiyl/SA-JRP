from collections import defaultdict
import gzip, json
import numpy as np
from scipy.stats import t
from study20 import OUT, specs

def load(p):
    with gzip.open(p,"rt") as f: return json.load(f)

def q(x): return [float(z) for z in np.percentile(x,[50,95,99,100])]

def avg(x): return float(np.mean(x))

def wtl(x): return [int(np.sum(x>0)),int(np.sum(x==0)),int(np.sum(x<0))]

def read(stage):
    result=[]
    expected=list(specs(stage))
    assert len(list((OUT/stage).glob("*.json.gz")))==len(expected)
    for _,c,j,n,h,seed,arms in expected:
        rows=load(OUT/stage/f"{seed}.json.gz")
        assert [r["arm"] for r in rows]==arms and len({r["tape"] for r in rows})==1
        assert all(r["seed"]==seed and r["cell"]==c and r["design"]["n"]==n and
            r["design"]["steps"]==h and r["release_counts"]==rows[0]["release_counts"] and
            r["pair_checks"]==r["audited_pairs"] and r["charged"]==r["true_debit"] and
            r["completed"]==len(r["finishes"]) for r in rows)
        for r in rows:
            if r["arm"]!="r18": assert r["charged"]==r["collision"]==0
        if "A5" in arms: assert rows[1]["decisions"]==rows[-1]["decisions"]
        result.append({r["arm"]:r for r in rows})
    return result

def contrast(gs,a,b):
    x=np.array([g[a]["throughput"]-g[b]["throughput"] for g in gs]).reshape(8,-1)
    n=x.shape[1]
    mu=x.mean()
    v=x.var(axis=1,ddof=1)/n/64
    se=np.sqrt(v.sum())
    df=v.sum()**2/(v@v/(n-1)) if se else np.inf
    cluster=x.reshape(8,-1,16).mean(axis=(0,1))
    rng=np.random.default_rng(8217)
    ci=np.percentile(cluster[rng.integers(0,16,(20000,16))].mean(axis=1),[2.5,97.5])
    return dict(n=x.size,delta=float(mu),ci=(mu+np.array([-1,1])*t.ppf(.975,df)*se).tolist(),
        cluster_ci=ci.tolist(),adjusted_lower=float(mu-t.ppf(.995,df)*se),
        adjusted_p=min(1.,float(10*t.sf(abs(mu/se),df))) if se else 1.,
        dz=float(mu/x.std(ddof=1)) if x.std() else 0.,wtl=wtl(x),
        cells=[dict(delta=avg(z),wtl=wtl(z),ci=(z.mean()+np.array([-1,1])*t.ppf(.975,n-1)*z.std(ddof=1)/np.sqrt(n)).tolist()) for z in x])

def summary(rows):
    return dict(n=len(rows),throughput=avg([r["throughput"] for r in rows]),completion=avg([r["completion_rate"] for r in rows]),
        wait_p90=float(np.percentile([z for r in rows for z in r["responses"]],90)),debit=sum(r["charged"] for r in rows),
        contacts=sum(r["collision"] for r in rows),fallback=sum(r["fallbacks"] for r in rows),
        checks=sum(r["pair_checks"] for r in rows))

def main(destination):
    gs=read("formal")
    sample=[g for g in gs if "A5" in g]
    stats={f"{a}-{b}":contrast(gs,a,b) for a,b in [("A0","r19"),("A0","r18"),("A0","reservation"),("r19","r18"),("r19","reservation")]}
    ab={a:dict(summary=summary([g[a] for g in sample]),delta=contrast(sample,"A0",a)) for a in ["A0","A1","A2","A3","A4","A5"]}
    phases=[d for g in sample for d in g["A0"]["exchange"]]
    records=np.array([r for d in phases for r in d["records"]])
    gaps=records[:,0]-records[:,1]
    assert np.all(gaps>=-1e-9) and np.all(gaps<=records[:,2]+1e-9)
    exchange=dict(states=len(phases),donors=len(records),mean_exact=avg(records[:,0]),mean_weak=avg(records[:,1]),
        mean_gap=avg(gaps),mean_bound=avg(records[:,2]),strict=int(sum(gaps>1e-9)),
        exact_accept=avg([d["accepted"] for d in phases]),weak_accept=avg([round(d["weak_score"],10)>round(d["baseline"],10) for d in phases]),
        scores={k:avg([d[k] for d in phases]) for k in ["baseline","exact_score","weak_score","weak_changes","exact_changes"]},
        weak_group_max=q(records[:,4]),changed=q(records[:,3]))
    stress=defaultdict(list)
    for path in (OUT/"stress").glob("*.gz"):
        r=load(path)
        stress[f'{r["kind"]}-{r["level"]}'].append(r)
    assert len(stress)==9 and all(len(rs)==16 for rs in stress.values())
    def calibration(rs):
        frames=[f for r in rs for f in r["trace"]]
        hits=sum(bool(f["conflicts"]) for f in frames)
        predicted=avg([f["predicted"] for f in frames])/1000000
        return dict(n=len(rs),ticks=len(frames),hits=hits,conditional_rate=hits/len(frames),predicted=predicted,
            error=hits/len(frames)-predicted,zero=avg([f["predicted"]==0 for f in frames]),
            first=[r["contact_tick"] for r in rs if r["collision"]],fallback=sum(r["fallbacks"] for r in rs),
            throughput=avg([r["throughput"] for r in rs]))
    sc=read("scale")
    scale={}
    for n in [24,32,40]:
        scale[n]={}
        for arm in ["A0","r19"]:
            rs=[g[arm] for g in sc if g[arm]["design"]["n"]==n]
            details=[z for r in rs for d in r["exchange"] for z in d["records"]]
            scale[n][arm]=dict(**summary(rs),decision_ms=q([ms for r in rs for ms in r["latency_ms"]]),
                mean_changed=avg([z[3] for z in details]) if details else None,cut_ms=q([z[6] for z in details]) if details else None)
    z=stats["A0-r19"]
    promote=z["adjusted_lower"]>0 and z["cluster_ci"][0]>0 and min(c["delta"] for c in z["cells"])>=0
    out=dict(primary={a:summary([g[a] for g in gs]) for a in ("A0","r19","r18","reservation")},contrasts=stats,
        ablations=ab,exchange=exchange,stress={k:calibration(rs) for k,rs in sorted(stress.items())},
        scale=scale,promote=bool(promote))
    destination.write_text(json.dumps(out,indent=2))
