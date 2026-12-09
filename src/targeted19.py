from math import sqrt
from statistics import mean, variance
from scipy.stats import t
from study19 import Tape17, audit_row, design17, simulate

CELLS=(2,3,6)

ARMS=("r19","r18")

def specs():
    for c in CELLS:
        for j in range(96):
            yield c,j,13400000+1000*c+j,design17(24 if c<4 else 32,120 if c<4 else 180,c%4,j%16)

def work(spec):
    c,j,seed,design=spec
    tape=Tape17(design,seed)
    rows=[]
    for arm in ARMS:
        row=simulate(tape,seed,arm)
        pairs,bills=audit_row(row,tape)
        if row["audited_pairs"]!=pairs or row["charged"]!=row["true_debit"] or row["ledger_violations"] or row["audit_underprices"]:
            raise ValueError("conditional event or ledger audit differs")
        row.update(cell=c,index=j%16,replicate=j//16,pair_checks=pairs,positive_bills=bills)
        rows.append(row)
    return rows

def inference(pairs):
    ds=[[r["diff"]/r["h"] for r in pairs if r["index"]==i] for i in range(16)]
    if any(len(z)!=6 for z in ds):
        raise ValueError("need six independent seeds per map/law design")
    components=[variance(z)/(6*16**2) for z in ds]
    estimate=mean(mean(z) for z in ds)
    total=sum(components)
    df=total**2/sum(v*v/5 for v in components) if total else None
    low=estimate-(float(t.isf(.05/3,df))*sqrt(total) if total else 0.)
    half=float(t.isf(.025,df))*sqrt(total) if total else 0.
    unstrat=float(t.isf(.025,95))*sqrt(variance([v for z in ds for v in z])/96)
    wins=sum(r["diff"]>0 for r in pairs)
    ties=sum(r["diff"]==0 for r in pairs)
    return dict(mean=estimate,df=df,sem=sqrt(total),lower_sim=low,ci=[estimate-half,estimate+half],
                unstratified_ci=[estimate-unstrat,estimate+unstrat],wins=wins,ties=ties,
                losses=96-wins-ties,passes=low>0 and wins>=49)
