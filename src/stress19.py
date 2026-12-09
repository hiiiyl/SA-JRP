from dataclasses import asdict
from hashlib import sha256
import json
from traceback import format_exc
from unittest.mock import patch
import numpy as np
import study19
import workload17

ARMS=("r19","full19","r18","zero18","reservation","r17","fixed","zero18-newdispatch")

HORIZONS=(120,240)

def specs():
    return [(c,j,13350000+100*c+j) for c in range(4) for j in range(4)]

def tapes(c,j,seed):
    area=2+c//2
    with patch.dict(workload17.AREA_PER_UAV,{"compact":area}):
        short,long=[workload17.Tape17(workload17.design17(40,h,c%2,j),seed) for h in HORIZONS]


    if (np.count_nonzero(~short.net.mask)!=40*area or short.net.mask.shape!=long.net.mask.shape
            or not np.array_equal(short.net.mask,long.net.mask)
            or short.net.key!=long.net.key or short.starts!=long.starts or len(set(short.starts))!=40
            or short.offset!=long.offset or short.waves!=long.waves or short.map_id!=long.map_id
            or short.case.truth!=long.case.truth or short.flags!=long.flags[:120] or short.link!=long.link[:120]
            or short.arrivals!=long.arrivals[:120]):
        raise ValueError("matched stress tapes disagree in density or common 120-tick physical prefix")
    material=[short.net.mask.tolist(),short.map_id,short.offset,short.starts,asdict(short.waves),
              asdict(short.case.truth),short.arrivals,short.flags,short.link]
    key=sha256(json.dumps(material,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    return (short,long),key

def endpoints(tape,row):
    eligible,ontime=study19.study17.service_levels(tape,row)
    return dict(eligible30=eligible,ontime30=ontime,rate30=ontime/eligible)

def work(spec):
    c,j,seed=spec
    rows=[]
    errors=[]
    try:
        pair,key=tapes(c,j,seed)
        for tape in pair:
            bound=study19.service_ceiling(tape)
            if bound!=study19.independent_ceiling(tape):
                raise ValueError("independent deadline ceiling differs")
            for arm in ARMS:
                try:
                    row=study19.simulate(tape,seed,arm)
                    checks,bills=study19.audit_row(row,tape)
                    row.update(cell=c,traversable_per_uav=2+c//2,common_prefix=key,ceiling=bound,
                               pair_checks=checks,positive_bills=bills,**endpoints(tape,row))
                    study19.outcomes(row)
                    if (row["completed"]>bound["upper"] or row["charged"]!=row["true_debit"]
                            or row["ledger_violations"] or row["audit_underprices"]
                            or (arm=="full19" and row["remaining"]<tape.d.budget*2//5)):
                        raise ValueError("service bound or fleet risk account differs")
                    rows.append(row)
                except Exception:
                    errors.append(dict(arm=arm,seed=seed,h=tape.d.steps,trace=format_exc()))
    except Exception:
        errors.append(dict(seed=seed,trace=format_exc()))
    return seed,rows,errors
