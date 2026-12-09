from contextlib import ExitStack
from unittest.mock import patch
import study17
import audit16
import missions
import planner17
from ceiling import service_ceiling
from replay17 import independent_ceiling, outcomes
from workload17 import Tape17, design17

ARMS = ("r19","full19","r18","zero18","reservation","r17","fixed","rcsr","rhcr",
        "r19-olddispatch","zero18-newdispatch","reservation-newdispatch")

NEW_DISPATCH = frozenset(("r19","full19","zero18-newdispatch","reservation-newdispatch"))

BALANCED = frozenset(("r18","zero18","r19-olddispatch"))

ZERO = frozenset(("r19","zero18","reservation","r19-olddispatch","zero18-newdispatch","reservation-newdispatch"))

STAGES = {"development":(13100000,4),"formal":(13200000,32)}

def specs(stage):
    base,nseeds=STAGES[stage]
    for cell in range(8):
        fleet,horizon=((24,120) if cell<4 else (32,180))
        for j in range(nseeds):
            index=(4*(cell%4)+j if stage=="development" else j)%16
            yield cell,base+100*cell+j,design17(fleet,horizon,cell%4,index)

def dispatch_name(arm):
    if arm not in ARMS:
        raise ValueError(arm)
    if arm in NEW_DISPATCH:
        return "r19"
    return "r18" if arm in BALANCED else "frozen"

def demand_for(arm):
    from balanced18 import BalancedDemand
    from dispatch19 import Demand19
    return {"r19":Demand19,"r18":BalancedDemand,"frozen":missions.ServiceDemand}[dispatch_name(arm)]

def simulate(tape,seed,arm,deadline=None):
    import planner18
    import planner19
    dispatch=dispatch_name(arm)
    with ExitStack() as bindings:
        if dispatch!="frozen":
            bindings.enter_context(patch.object(missions,"ServiceDemand",demand_for(arm)))
        if arm in ("r19","full19","r19-olddispatch"):
            planner=planner19.plan
        elif arm in ("r18","zero18","zero18-newdispatch"):
            planner=planner18.plan
        elif arm in ("reservation","reservation-newdispatch"):
            planner=planner17.reservation
        elif arm=="r17":
            planner=planner17.plan
        else:
            planner=None
        if planner is not None:
            bindings.enter_context(patch.object(missions.recourse,"plan",planner))
        zero_variant=arm in ("r19","zero18","r19-olddispatch","zero18-newdispatch")
        method="zero" if zero_variant else ("full" if planner is not None else arm)
        row=missions.episode(tape,seed,method,deadline)
    row.update(arm=arm,dispatcher=dispatch)
    return row

def audit_row(row,tape):
    arm=row["arm"]


    with patch.object(audit16,"ServiceDemand",demand_for(arm)):
        checks,bills=audit16.verify_row(row,tape)
    if arm in ZERO and (row["charged"]!=0 or row["collision"]):
        raise ValueError("zero-debit controller had positive debit or contact")
    return checks,bills

def work(spec):
    cell,seed,design=spec
    tape=Tape17(design,seed)
    bound=service_ceiling(tape)
    if bound!=independent_ceiling(tape):
        raise ValueError("BFS/DP service bound differs")
    data=[]
    for arm in ARMS:
        row=simulate(tape,seed,arm)
        checks,bills=audit_row(row,tape)
        if row["completed"]>bound["upper"]:
            raise ValueError("service ceiling exceeded")
        eligible,ontime=study17.service_levels(tape,row)
        row.update(cell=cell,pair_checks=checks,positive_bills=bills,ceiling=bound,
                   service_replayed=True,ceiling_replayed=True,
                   risk_replayed=row["charged"] is not None,
                   eligible30=eligible,ontime30=ontime,rate30=ontime/eligible)
        outcomes(row)
        data.append(row)
    return data
