from collections import Counter
from contextlib import ExitStack
from functools import partial
from unittest.mock import patch
from district import ServiceDemand
import flight
import recourse

SURFACE = "common-absorbing"

def service_metrics(tape, finished):
    horizon = tape.d.steps
    released = [len(batch) for batch in tape.arrivals]
    counts = Counter(t for t, _, _, _ in finished)
    backlog = pending = 0
    for t, count in enumerate(released, 1):
        pending += count-counts[t]
        backlog += pending
    waits = [t-r for t, r, _, _ in finished]
    return dict(released=sum(released), waves=sum(x > 0 for x in released),
                completion_rate=len(finished)/sum(released), backlog_ticks=backlog,
                mission_return=sum((1+.1*(pr-1))*(1-.5*(t-r)/horizon) for t,r,pr,_ in finished),
                response_sum=sum(waits), late_completions=sum(t > horizon//2 for t in counts.elements()),
                release_counts=released, finishes=[list(entry) for entry in finished])

def episode(tape, seed, arm, deadline=None):
    demand = ServiceDemand(tape)
    with ExitStack() as stack:
        stack.enter_context(patch.object(flight, "Demand", lambda _: demand))
        method = {"full": "sa-jrp", "zero": "no-pooling", "r14-full": "sa-jrp",
                  "price-overlay": "sa-jrp"}.get(arm, arm)
        if arm in ("full", "zero", "price-overlay"):
            stack.enter_context(patch.object(flight, "plan",
                                partial(recourse.plan, price=2. if arm == "price-overlay" else 0.)))
        row = flight.simulate(tape.d, seed, method, tape, trace=True, deadline_ms=deadline,
                              depth=3 if arm == "r14-full" else 5,
                              samples=6 if arm == "r14-full" else 4)
    row.update(service_metrics(tape, demand.finished))
    row.update(arm=arm, surface=SURFACE, district_cells=int((~tape.net.mask).sum()))
    frames = row.pop("trace")
    width = tape.net.mask.shape[1]
    row["commands"] = [[-1 if q is None else int(q[1]*width+q[0]) for q in f["cmd"]] for f in frames]
    row["bills"] = {str(f["t"]): f["debits"] for f in frames if f["debits"]}
    row["balances"] = [f["balance"] for f in frames] if row["charged"] is not None else None
    return row
