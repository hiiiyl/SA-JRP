from contextlib import ExitStack
from functools import partial
import gzip
import json
import os
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]

import study19 as s
import planner19
import planner20
from dispatch20 import Demand20

OUT=Path(os.environ.get("SAJRP_OUTPUT", ROOT / "reproduced"))

class WithoutCommitted(Demand20):
    committed=False

class WithoutPairs(Demand20):
    pairs=False

def work(spec):
    stage,cell,j,fleet,horizon,seed,arms=spec
    d=s.design17(fleet,horizon,0 if stage=="scale" else cell%4,j%16)
    tape=s.Tape17(d,seed)
    results=[]
    for arm in arms:
        with ExitStack() as bindings:
            if arm.startswith("A"):
                cls={"A1":WithoutCommitted,"A2":WithoutPairs}.get(arm,Demand20)
                mixer={"A4":"none","A5":"weak"}.get(arm,"exact")
                trace=[]
                bindings.enter_context(patch.object(s,"demand_for",return_value=cls))
                bindings.enter_context(patch.object(planner19,"plan",partial(planner20.plan,
                    terminal=arm!="A3", mixer=mixer,trace=trace,paired_scores=(stage=="formal" and j<16 and arm=="A0"))))
                runner="r19"
            else:
                runner=arm
                trace=[]
            row=s.simulate(tape,seed,runner)
            checks,bills=s.audit_row(row,tape)
            row.update(arm=arm,cell=cell,index=j%16,pair_checks=checks,positive_bills=bills,exchange=trace)
            results.append(row)
    folder=OUT/stage
    folder.mkdir(exist_ok=True,parents=True)
    target=folder/f"{seed}.json.gz"
    tmp=target.with_suffix(".tmp")
    with gzip.open(tmp,"wt",encoding="utf8",compresslevel=4) as f:
        json.dump(results,f,separators=(",",":"),allow_nan=False)
    os.replace(tmp,target)
    print(seed,[(r["arm"],r["completed"],r["fallbacks"]) for r in results],flush=True)

def specs(stage):
    base={"development":20500000,"formal":20600000,"scale":20700000}[stage]
    for cell in range(8 if stage!="scale" else 3):
        fleet,horizon=((24,120) if cell<4 else (32,180))
        if stage=="scale": fleet,horizon=(24,32,40)[cell],120
        for j in range({"development":1,"formal":32,"scale":8}[stage]):
            arms=["A0","r19","r18","reservation"]
            if stage=="development" or stage=="formal" and j<16: arms+=["A1","A2","A3","A4","A5"]
            if stage=="scale": arms=["A0","r19"]
            yield stage,cell,j,fleet,horizon,base+100*cell+j,arms
