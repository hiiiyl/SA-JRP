from collections import defaultdict
from math import sqrt
from statistics import mean, variance
from scipy.stats import t
from inference18 import ALPHA, CELL_COUNT, FAMILY_SIZE, METRICS, contrast, strata

PRIMARY=("r18","reservation")

SECONDARY=("zero18","full19","r17","fixed","rcsr","rhcr","zero18-newdispatch",
           "reservation-newdispatch","r19-olddispatch")

def design_sensitivity(groups,control):
    cells=[defaultdict(list) for _ in range(CELL_COUNT)]
    for group in groups:
        rows={r["arm"]:r for r in group}
        a,b=rows["r19"],rows[control]
        design=a["design"]
        key=(design["map_id"],design["regime"])
        cells[a["cell"]][key].append((a["completed"]-b["completed"])/design["steps"])
    output=[]
    for strata in cells:
        if len(strata)!=16 or any(len(v)!=2 for v in strata.values()):
            raise ValueError("need the two replications of each registered map/law design")
        points={k:mean(v) for k,v in strata.items()}
        point=mean(points.values())
        components=[variance(v)/(2*16**2) for v in strata.values()]
        total=sum(components)
        df=total**2/sum(v*v for v in components) if total else None
        margin=float(t.isf(ALPHA/FAMILY_SIZE,df))*sqrt(total) if total else 0.
        deletions=[]
        for dimension in (0,1):
            values=sorted({k[dimension] for k in strata})
            deletions.append({str(v):mean(y for k,y in points.items() if k[dimension]!=v) for v in values})
        output.append(dict(mean=point,df=df,lower_sim=point-margin,se=sqrt(total),
                           without_map=deletions[0],without_law=deletions[1],
                           positive_design_means=sum(v>0 for v in points.values())))
    return output

def summarize(groups):
    groups=list(groups)
    comparisons={k:{m:contrast(groups,"r19",k,m) for m in METRICS} for k in (*PRIMARY,*SECONDARY)}
    passed=sum(z["passes"] for k in PRIMARY for z in comparisons[k]["throughput"]["cells"])
    result=dict(seeds=len(groups),family_size=FAMILY_SIZE,alpha=ALPHA,pairs_passing=passed,
                stable_all=(passed==FAMILY_SIZE),comparisons=comparisons)
    if len(groups)==256:
        result["design_sensitivity"]={k:design_sensitivity(groups,k) for k in PRIMARY}
    return result
