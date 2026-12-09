import gzip
import hashlib
import json
import random
from unittest.mock import patch
from study20 import s, OUT, Demand20, planner20
import mismatch_executor as executor

def work(spec):
    index,kind,p=spec
    seed=20800000+index
    tape=s.Tape17(s.design17(24,120,0,index),seed)
    rng=random.Random(seed+731)
    flags=[]
    for t,old in enumerate(tape.flags):
        common=rng.random()
        uniforms=[rng.random() for _ in old]
        flags.append(tuple(int(bit and not (
            kind=="hold" and u<p or kind=="shared" and common<p or
            kind=="jump" and t>=60 and u<p)) for bit,u in zip(old,uniforms)))
    tape.flags=tuple(flags)
    def observe(points,t):
        if kind!="position": return points

        noise=random.Random(seed*1000+t)
        reported=list(points)
        occupied=set(points)
        for i,pt in enumerate(points):
            if noise.random()<p:
                candidates=sorted(set(tape.net.successors(pt))-occupied)
                if candidates:
                    q=noise.choice(candidates)
                    occupied.remove(pt)
                    occupied.add(q)
                    reported[i]=q
        return tuple(reported)
    tape.observation=observe
    demand=Demand20(tape)
    with patch.object(executor,"Demand",return_value=demand),patch.object(executor,"plan",planner20.plan):
        row=executor.simulate(tape.d,seed,"no-pooling",tape,trace=True,depth=5,samples=4)
    row.update(s.missions.service_metrics(tape,demand.finished))
    row.update(kind=kind,level=p,flags_sha256=hashlib.sha256(json.dumps(flags).encode()).hexdigest())
    folder=OUT/"stress"
    folder.mkdir(parents=True,exist_ok=True)
    with gzip.open(folder/f"{seed}-{kind}-{p}.json.gz","wt",encoding="utf8") as f:
        json.dump(row,f,separators=(",",":"))
    return row["collision"]
