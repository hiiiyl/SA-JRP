from dataclasses import astuple, dataclass
from math import sqrt
from statistics import mean, variance
from unittest.mock import patch
from scipy.stats import t
import study19
import service_mix18
from workload17 import Design17, Tape17

PAIRS = {
    "integrated": ("r19", "r18"),
    "joint_zero": ("r19", "zero18"),
    "dispatch_old_motion": ("zero18-newdispatch", "zero18"),
    "dispatch_new_motion": ("r19", "r19-olddispatch"),
    "motion_old_dispatch": ("r19-olddispatch", "zero18"),
    "motion_new_dispatch": ("r19", "zero18-newdispatch"),
}

PHASES = ("initial", "early_repeat", "late_repeat")

METRICS = ("net_pp", "new_only_pp", "old_only_pp", "net_jobs", "saved", "shared_time",
           "new_only_time", "old_only_time", "ontime30_pp")

@dataclass
class OrderCounts:
    released: int = 0
    both: int = 0
    new_only: int = 0
    old_only: int = 0
    saved_both: int = 0
    saved_new_only: int = 0
    saved_old_only: int = 0
    eligible30: int = 0
    new_ontime30: int = 0
    old_ontime30: int = 0

def releases(tape):
    orders = {}
    for tick, batch in enumerate(tape.arrivals):
        for _, _, priority in batch:
            orders[2 * len(orders)] = (tick, priority)
    return orders

def compare_orders(orders, times_a, times_b, horizon):
    rows = [OrderCounts() for _ in PHASES]
    for key, (release, _) in orders.items():
        phase = 0 if release == 0 else (1 if 2 * release < horizon else 2)
        values = rows[phase]
        a, b = times_a.get(key), times_b.get(key)
        values.released += 1
        if a is not None and b is not None:
            values.both += 1
            values.saved_both += b - a
        elif a is not None:
            values.new_only += 1
            values.saved_new_only += horizon - a
        elif b is not None:
            values.old_only += 1
            values.saved_old_only += b - horizon
        if release + 30 <= horizon:
            values.eligible30 += 1
            values.new_ontime30 += a is not None and a <= release + 30
            values.old_ontime30 += b is not None and b <= release + 30
    return [astuple(r) for r in rows]

def recover_times(tape, orders, row):
    if row["released"] != len(orders):
        raise ValueError("full-horizon release count does not match the archive")
    times = {}
    for key, (finish, release, priority, leg) in service_mix18.recover(tape, row).items():
        if orders[key] != (release, priority) or not release < finish <= tape.d.steps or leg <= 0:
            raise ValueError("delivery could not be matched to a physically served order")
        times[key] = finish
    return times

def process(rows):
    first = rows[0]
    tape = Tape17(Design17(**first["design"]), first["seed"])
    orders = releases(tape)
    indexed = {row["arm"]: row for row in rows}
    with patch.object(service_mix18, "study18", study19):
        times = {arm: recover_times(tape, orders, row) for arm, row in indexed.items()}
    pairs = {}
    for key, (a, b) in PAIRS.items():
        rows_by_phase = compare_orders(orders, times[a], times[b], tape.d.steps)
        total = OrderCounts(*map(sum, zip(*rows_by_phase)))
        ra, rb = indexed[a], indexed[b]
        waiting = total.saved_both + total.saved_new_only + total.saved_old_only
        if (total.both + total.new_only != ra["completed"]
                or total.both + total.old_only != rb["completed"]
                or total.new_ontime30 != ra["ontime30"] or total.old_ontime30 != rb["ontime30"]
                or total.eligible30 != ra["eligible30"] or total.eligible30 != rb["eligible30"]
                or waiting != (rb["backlog_ticks"] + rb["completed"]
                               - ra["backlog_ticks"] - ra["completed"])):
            raise ValueError("order decomposition disagrees with the frozen outcomes")
        pairs[key] = rows_by_phase
    return dict(seed=first["seed"], cell=first["cell"], tape=tape.digest, pairs=pairs)

def metrics(v):
    n, both, new_only, old_only, shared, earlier, later, eligible, on_a, on_b = v
    if not (n and eligible and both + new_only + old_only <= n):
        raise ValueError("invalid cohort membership or follow-up denominator")
    return dict(zip(METRICS, (100*(new_only-old_only)/n, 100*new_only/n, 100*old_only/n,
                              new_only-old_only, (shared+earlier+later)/n, shared/n,
                              earlier/n, later/n, 100*(on_a-on_b)/eligible)))

def interval(samples):
    groups = list(samples.values())
    components = [variance(g) / len(g) / len(groups)**2 for g in groups]
    var = sum(components)
    center = mean(mean(g) for g in groups)
    margin = 0.
    if var:
        df = var**2 / sum(c*c / (len(g)-1) for c, g in zip(components, groups))
        margin = float(t.ppf(.975, df)) * sqrt(var)
    return dict(mean=center, ci95=[center-margin, center+margin])

def summarize(records):
    summary = {}
    for pair in PAIRS:
        summary[pair] = {}
        for idx, phase in enumerate((*PHASES, "all")):
            cells = {c: [] for c in range(8)}
            for record in records:
                rows = record["pairs"][pair]
                counts = list(map(sum, zip(*rows))) if phase == "all" else rows[idx]
                cells[record["cell"]].append(metrics(counts))
            if set(map(len, cells.values())) != {32}:
                raise ValueError("expected 32 independent tapes in every formal cell")
            pooled = {k: interval({c: [r[k] for r in g] for c,g in cells.items()})
                      for k in METRICS}
            per_cell = {str(c): {k: mean(r[k] for r in g) for k in METRICS}
                        for c, g in cells.items()}
            diffs = [r["net_jobs"] for g in cells.values() for r in g]
            summary[pair][phase] = dict(metrics=pooled, cell_means=per_cell,
                wins=sum(d > 0 for d in diffs), ties=diffs.count(0), losses=sum(d < 0 for d in diffs))
    return summary
