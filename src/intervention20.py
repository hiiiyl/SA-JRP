import copy, gzip, json
from time import perf_counter_ns
from unittest.mock import patch
from study20 import OUT, s, planner20, planner19, Demand20

def work(args):
    _,cell,j,n,h,seed,_=args
    tape=s.Tape17(s.design17(n,h,cell%4,j%16),seed)
    forks=[]
    for option in ("exact","weak","none"):
        record={}
        def decide(net,starts,view,law,ledger,*a,**kw):
            if record:
                return planner20.plan(net,starts,view,law,ledger,*a,**kw)
            timings={}
            choices={}
            for m in ("weak","none","exact"):
                state=ledger if m=="exact" else copy.deepcopy(ledger)
                begin=perf_counter_ns()
                choices[m]=planner20.plan(net,starts,view,law,state,*a,mixer=m,**kw)
                timings[m]=(perf_counter_ns()-begin)/1e6
            if len({d.command for d in choices.values()})>1:
                record.update(tick=view.tick,starts=starts,ms=timings,
                    commands={m:d.command for m,d in choices.items()},scores={m:d.value for m,d in choices.items()})
                return choices[option]
            return choices["exact"]
        with patch.object(s,"demand_for",return_value=Demand20),patch.object(planner19,"plan",decide):
            row=s.simulate(tape,seed,"r19")
            checks,bills=s.audit_row(row,tape)
        forks.append(dict(option=option,common=record,completed=row["completed"],responses=row["responses"],
            charged=row["charged"],fallback=row["fallbacks"],checks=checks,commands=row["commands"],decisions=row["decisions"]))
    assert all(r["common"].get("tick")==forks[0]["common"].get("tick") and r["common"].get("commands")==forks[0]["common"].get("commands") for r in forks)
    folder=OUT/"intervention"
    folder.mkdir(exist_ok=True)
    with gzip.open(folder/f"{seed}.json.gz","wt") as f: json.dump(dict(seed=seed,cell=cell,h=h,forks=forks),f,separators=(",",":"))
