from collections import defaultdict
from contextlib import ExitStack
from dataclasses import replace
from functools import partial, wraps
from time import perf_counter_ns
from unittest.mock import patch
from study20 import s, Demand20, planner20, planner19
import closure

def sample(n,seed,h,deadline=None):
    tape=s.Tape17(replace(s.design17(n,h,0,1),delay=0,loss=0.),seed)
    ticks=[]
    detail=[]
    def measure(fn,key):
        @wraps(fn)
        def timed(*args,**kwargs):
            if key=="dispatch": ticks.append(defaultdict(float))
            start=perf_counter_ns()
            try: return fn(*args,**kwargs)
            finally: ticks[-1][key]+=(perf_counter_ns()-start)/1e6
        return timed
    with ExitStack() as stack:
        for obj,func,label in [(Demand20,"dispatch","dispatch"),(planner20,"rollout","rollout"),
            (planner20,"exact_price","verify"),(closure,"relations","pairs"),(closure,"solve","cut")]:
            stack.enter_context(patch.object(obj,func,measure(getattr(obj,func),label)))
        stack.enter_context(patch.object(s,"demand_for",return_value=Demand20))
        stack.enter_context(patch.object(planner19,"plan",partial(planner20.plan,trace=detail)))
        row=s.simulate(tape,seed,"r19",deadline)
        checks,_=s.audit_row(row,tape)
    for d in detail: ticks[d["tick"]]["generation"]=d["generate_ms"]
    for d,ms in zip(ticks,row["latency_ms"]): d["total"]=ms
    return dict(n=n,seed=seed,h=h,deadline=deadline,ticks=ticks,checks=checks,failures=row["solver_failures"],
        fallback=row["fallbacks"],max128=sum(r["total"]>128 for r in ticks),charged=row["charged"])
