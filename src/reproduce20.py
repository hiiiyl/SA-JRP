from study20 import s
from workload17 import Design17

def replay(r):
    tape=s.Tape17(Design17(**r["design"]),r["seed"])
    new=s.simulate(tape,r["seed"],"r19")
    checks,_=s.audit_row(new,tape)
    for k in ("tape","decisions","commands","finishes","charged","remaining","collision","completed","fallbacks"):
        if new[k]!=r[k]: raise ValueError((r["seed"],k))
    return dict(seed=r["seed"],decisions=new["decisions"],checks=checks,completed=new["completed"])
