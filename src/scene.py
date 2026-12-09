from unittest.mock import patch

import dispatch19
import study19
from external_baseline_study import cases
from prefix_matching19 import conflict


def example(archived):
    _, seed, _, design = next(cases("formal"))
    tape = study19.Tape17(design, seed)
    assert tape.digest == archived["tape"]
    demand = dispatch19.Demand19(tape)
    demand.announce(0)
    keys = sorted(demand.descriptions)
    original_prefixes = dispatch19.prefixes
    original_exchange = dispatch19.exchange
    result = {"mask": tape.net.mask.astype(int).tolist(), "seed": seed}
    adjacency = None

    def capture(*args):
        nonlocal adjacency
        adjacency = args[5]
        return original_prefixes(*args)

    def exchange(agents, orders, costs, paths, codes, width):
        def total(match):
            return costs[agents, match].sum() + sum(
                conflict(paths[a, match[i]], paths[b, match[j]], codes, width)
                for i, a in enumerate(agents) for j, b in enumerate(agents[:i]))

        def route(agent, job):
            segments = paths[agent, job]
            ids = [int(p) for p, action in segments] + [int(adjacency[tuple(segments[-1])])]
            key = keys[job]
            desc = demand.descriptions[key]
            return dict(uav=int(agent), order=int(key), pickup=list(desc.point), drop=list(desc.drop),
                        path=[[p % width, p // width] for p in ids])

        before = total(orders)
        for i in range(len(agents)):
            for j in range(i):
                other = orders.copy()
                other[i], other[j] = orders[j], orders[i]
                if total(other) < before - 1e-7:
                    result["cases"] = [[route(agents[k], match[k]) for k in (j, i)]
                                       for match in (orders, other)]
                    return original_exchange(agents, orders, costs, paths, codes, width)
        raise ValueError("No improving exchange on the recorded mission")

    with patch.object(dispatch19, "prefixes", capture), patch.object(dispatch19, "exchange", exchange):
        demand.dispatch(tape.starts, 0)
    assignments = {v:k for tick,v,k in archived["assignments"] if tick == 0}
    assert assignments == demand.assignments
    return result
