from unittest.mock import patch
from study20 import s
from analysis20 import load
import wave_mechanism as wm
from workload17 import Design17

def recover(path):
    rows=load(path)
    first=rows[0]
    tape=s.Tape17(Design17(**first["design"]),first["seed"])
    orders=wm.releases(tape)
    times={}
    with patch.object(wm.service_mix18,"study18",s):
        for r in rows[:3]:
            arm=r["arm"]
            if arm=="A0": r=dict(r,arm="r19")
            times[arm]=wm.recover_times(tape,orders,r)
            assert len(times[arm])==r["completed"]
    return dict(seed=first["seed"],pairs={a+"-"+b:wm.compare_orders(orders,times[a],times[b],tape.d.steps)
        for a,b in [("r19","r18"),("A0","r19"),("A0","r18")]})
