from hashlib import sha256
from importlib import import_module
import json
from math import sqrt
from statistics import mean, variance
from unittest.mock import patch
import numpy as np
from scipy.stats import t
import study19

STAGES = {"development": (19360000, 2), "formal": (19390000, 16)}

MOTIONS = {"r19": "r19", "reservation": "reservation-newdispatch"}

BASELINES = ("flow", "mca")

AUDIT = ("cycles", "pair_checks", "collision", "charged", "audit_underprices",
         "ledger_violations", "fallbacks", "positive_bills")

def cases(stage):
    base, count = STAGES[stage]
    for cell in range(8):
        fleet, horizon = (24, 120) if cell < 4 else (32, 180)
        for j in range(count):
            index = j if stage == "formal" else (4*(cell % 4)+j) % 16
            design = study19.design17(fleet, horizon, cell % 4, index)
            yield cell, base+100*cell+j, index, design

def dispatch_class(name):
    if name == "r19":
        from dispatch19 import Demand19
        return Demand19
    if name not in BASELINES:
        raise ValueError(f"unknown external dispatch policy {name}")
    return import_module("external_baselines."+name).Demand

def tracked(cls, additions):
    class TrackedDemand(cls):
        def dispatch(self, positions, tick):
            previous = self.assignments.copy()
            view = super().dispatch(positions, tick)
            owners = self.assignments
            if len(set(owners.values())) != len(owners) or any(
                    owners.get(i) != order for i,order in previous.items()):
                raise ValueError("duplicate or reassigned binding order")
            for i, order in sorted(owners.items()):
                if i not in previous:
                    if not 0 <= i < len(positions) or order % 2 or self.descriptions[order].release > tick:
                        raise ValueError("ineligible new pickup commitment")
                    additions.append([tick, int(i), int(order)])
            return view
    return TrackedDemand

def fingerprints(tape):
    order_bytes = json.dumps(tape.arrivals, separators=(",", ":")).encode()
    return dict(tape=tape.digest, orders_sha256=sha256(order_bytes).hexdigest(),
                crop_sha256=sha256(tape.net.mask.tobytes()).hexdigest(),
                crop_offset=list(tape.offset), crop_shape=list(tape.net.mask.shape))

def execute(task):
    case, baselines = task
    cell,seed,index,design = case
    tape = study19.Tape17(design, seed)
    ceiling = study19.service_ceiling(tape)
    marks = fingerprints(tape)
    rows = []
    for motion, engine_arm in MOTIONS.items():
        for name in ("r19", *baselines):
            additions = []
            cls = tracked(dispatch_class(name), additions)
            with patch.object(study19, "demand_for", return_value=cls):
                row = study19.simulate(tape, seed, engine_arm)
            eligible, ontime = study19.study17.service_levels(tape, row)
            row.update(cell=cell, design_index=index, engine_arm=engine_arm, motion=motion,
                       arm=motion+"/"+name, dispatcher=name, assignments=additions,
                       ceiling=ceiling, eligible30=eligible, ontime30=ontime, rate30=ontime/eligible,
                       pair_checks=row["audited_pairs"],positive_bills=row["positive_events"],**marks)
            rows.append(row)
    return seed, rows

def estimate(groups, multiplicity=1):
    if any(len(g)<2 for g in groups) or not groups:
        raise ValueError("each service condition needs replicated paired observations")
    parts = [variance(g)/len(g) for g in groups]
    value, total = mean(mean(g) for g in groups), sum(parts)
    df = total**2/sum(v**2/(len(g)-1) for g,v in zip(groups,parts)) if total else None
    def interval(family_size):
        half = float(t.isf(.025/family_size,df))*sqrt(total)/len(groups) if total else 0.
        return [value-half,value+half]
    values = [v for g in groups for v in g]
    return dict(mean=value, ci95=interval(1), ci_family=interval(multiplicity), df=df, n=len(values),
                wtl=[sum(v>0 for v in values),sum(v==0 for v in values),sum(v<0 for v in values)])

def summarize(records, baselines):
    stats, audit, timings = {}, {}, {}
    for motion in MOTIONS:
        ref = motion+"/r19"
        for name in ("r19",*baselines):
            key = motion+"/"+name
            a = [r["arms"][key] for r in records]
            latencies = [ms for arm in a for ms in arm.pop("latency_ms")]
            timings[key] = dict(intervals=len(latencies), median_ms=float(np.median(latencies)),
                                p95_ms=float(np.percentile(latencies,95)))
            audit[key] = {field: sum(arm[field] for arm in a) for field in AUDIT}
            if name == "r19":
                continue
            groups = [[(r["arms"][ref]["completed"]-r["arms"][key]["completed"])/r["design"]["steps"]
                       for r in records if r["cell"] == cell] for cell in range(8)]
            count = len(baselines) if motion == "r19" else 1
            main = estimate(groups,count)
            main["cells"] = [estimate([g]) for g in groups]
            main["loss_seeds"] = [r["seed"] for r in records if r["arms"][ref]["completed"]<r["arms"][key]["completed"]]
            stats[key] = main
    return dict(paired_tapes=len(records),comparisons=stats,audit=audit,measured_latency=timings,seeds=records)
