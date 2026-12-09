from math import inf, sqrt
import numpy as np
from scipy.stats import beta, t

PRIMARY = ("r17", "reservation")

CELL_COUNT = 8

FAMILY_SIZE = len(PRIMARY)*CELL_COUNT

ALPHA = .05

METRICS = ("throughput", "completion_rate", "mission_return", "rate30")

def strata(groups, arm, other, metric):
    values = [[] for _ in range(CELL_COUNT)]
    seen = set()
    for group in groups:
        rows = {r["arm"]:r for r in group}
        a,b = rows[arm],rows[other]
        if a["seed"] in seen or (a["seed"],a["cell"],a["tape"]) != (b["seed"],b["cell"],b["tape"]):
            raise ValueError("missing or repeated pairing identity")
        seen.add(a["seed"])
        if not 0 <= a["cell"] < CELL_COUNT:
            raise ValueError("unexpected cell")
        values[a["cell"]].append(float(a[metric])-float(b[metric]))
    if min(map(len,values)) < 2:
        raise ValueError("at least two independent pairs per cell required")
    return [np.asarray(v) for v in values]

def counts(x):
    return dict(n=len(x),wins=int((x>0).sum()),ties=int((x==0).sum()),losses=int((x<0).sum()),
                p10=float(np.quantile(x,.1)),minimum=float(min(x)))

def cell_result(x):
    n=len(x)
    mean=float(x.mean())
    sem=float(x.std(ddof=1))/sqrt(n)
    two_sided=float(t.ppf(1-ALPHA/2,n-1))*sem
    lower=mean-float(t.ppf(1-ALPHA/FAMILY_SIZE,n-1))*sem
    c=counts(x)
    wins=c["wins"]


    win_lower=float(beta.ppf(ALPHA/FAMILY_SIZE,wins,n-wins+1)) if wins else 0.
    return dict(**c,mean=mean,ci=[mean-two_sided,mean+two_sided],lower_sim=lower,
                win_lower_sim=win_lower,passes=(lower>0 and wins>n/2))

def contrast(groups,arm,other,metric):
    samples=strata(groups,arm,other,metric)
    cells=[cell_result(x) for x in samples]
    point=float(np.mean([z["mean"] for z in cells]))
    v=np.asarray([x.var(ddof=1)/len(x)/CELL_COUNT**2 for x in samples])
    variance=float(v.sum())
    df=variance**2/sum(vv**2/(len(x)-1) for x,vv in zip(samples,v)) if variance else inf
    margin=float(t.ppf(1-ALPHA/2,df))*sqrt(variance)
    return dict(**counts(np.concatenate(samples)),mean=point,ci=[point-margin,point+margin],
                cells=cells,passes_all=all(z["passes"] for z in cells))
