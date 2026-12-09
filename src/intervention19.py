from dataclasses import asdict
from unittest.mock import patch
import study19
import planner19

def no_exchange(acts, values, pos, codes, width, seed):
    return acts[seed]

def divergence(full, disabled):
    if len(full) != len(disabled):
        raise ValueError("different execution horizons in zero-debit pair")
    return next((tick for tick, (a, b) in enumerate(zip(full, disabled)) if a != b), None)

def once(tape, seed, at_tick):
    original = planner19.plan
    calls = []

    def intervene(network, starts, view, law, ledger, *args, **kwargs):
        if view.tick == at_tick:
            calls.append(view.tick)
            with patch.object(planner19, "mix", no_exchange):
                return original(network, starts, view, law, ledger, *args, **kwargs)
        return original(network, starts, view, law, ledger, *args, **kwargs)

    with patch.object(planner19, "plan", intervene):
        row = study19.simulate(tape, seed, "r19")
    if calls != [at_tick]:
        raise ValueError("single intervention did not make exactly one planning call")
    return row

def check(row, tape, baseline):
    if row["tape"] != baseline["tape"] or row["design"] != asdict(tape.d):
        raise ValueError("exogenous tape or design mismatch")
    if row["dispatcher"] != "r19" or row["surface"] != "common-absorbing":
        raise ValueError("incorrect dispatch or execution surface")
    checks, positive = study19.audit_row(row, tape)
    if positive or checks != row["audited_pairs"] or row["charged"] or row["collision"]:
        raise ValueError("independent zero-debit audit failure")
    if row["remaining"] != tape.d.budget or row["true_debit"] != 0:
        raise ValueError("integer risk budget mismatch")
    return checks

def intervene_seed(baseline, design):
    seed = baseline["seed"]
    tape = study19.Tape17(design, seed)
    check(baseline, tape, baseline)
    with patch.object(planner19, "mix", no_exchange):
        disabled = study19.simulate(tape, seed, "r19")
    checked_disabled = check(disabled, tape, baseline)
    tick = divergence(baseline["commands"], disabled["commands"])
    if tick is None:
        if baseline["decisions"] != disabled["decisions"] or baseline["completed"] != disabled["completed"]:
            raise ValueError("identical issued commands on the same tape failed to reproduce execution")
        first = dict(baseline)
    else:
        first = once(tape, seed, tick)
        if divergence(baseline["commands"], first["commands"]) != tick:
            raise ValueError("the single intervention diverged at the wrong interval")
        if first["commands"][:tick+1] != disabled["commands"][:tick+1]:
            raise ValueError("the single intervention failed to reproduce the complete disabled prefix")
    checked_first = check(first, tape, baseline)


    for row in (disabled, first):
        row.pop("latency_ms", None)
    return dict(seed=seed, cell=baseline["cell"], horizon=design.steps, tape=tape.digest,
                full_completed=baseline["completed"], full_decisions=baseline["decisions"],
                first_divergence=tick, full_at_tick=baseline["commands"][tick] if tick is not None else None,
                independent_pair_checks={"full":baseline["audited_pairs"], "disabled":checked_disabled,
                                         "first-divergence":checked_first},
                interventions={"disabled":disabled, "first-divergence":first})
