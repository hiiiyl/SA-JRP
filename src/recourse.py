from functools import lru_cache
from time import perf_counter
import numpy as np
from numba import njit
from district import stream
from dispatch_rollout import assign, graph_arrays
from forecast import joint_samples
from model import SCALE
from reference import _goal_distance_map
from survival import Decision, exact_price

@lru_cache(maxsize=12)
def district_fields(shape, key, sites):
    adj, codes = graph_arrays(shape, key)
    width = shape[1]
    distances = []
    for radius in (1., 0.):
        fields = [_goal_distance_map(shape, key, p, radius) for p in sites]
        distances.append(np.minimum(10000, np.asarray(fields)).reshape(len(sites), -1).astype(np.int16))
    cells = np.array([y * width + x for x, y in sites], np.int32)
    return adj, codes, *distances, cells

def scenarios(starts, view, law, depth, samples):
    sites = view.waves.sites
    index = {p: i for i, p in enumerate(sites)}
    order = [job for job in view.current if job] + list(view.pending)
    by_key = {job.key: j for j, job in enumerate(order)}
    agents = np.array([by_key[j.key] if j else -1 for j in view.current], np.int32)
    rng = stream(view.tick + sum((i+1)*(x+179*y) for i, (x, y) in enumerate(starts)),
                 "r16-forecast")
    flags, weights = joint_samples(law, len(starts), depth, samples, rng)
    schedule = [t for t in range(view.tick+1, view.tick+depth+1)
                if t < view.tick+view.remaining and t % view.waves.period == 0
                for _ in range(view.waves.batch)]
    count = len(order) + len(schedule)
    targets = np.zeros((samples, count), np.int32)
    drops = np.full_like(targets, -1)
    release = np.zeros(count, np.int32)
    priority = np.zeros_like(targets)
    for k, job in enumerate(order):
        targets[:, k] = index[job.point]
        drops[:, k] = index[job.drop] if job.drop is not None else -1
        release[k] = job.release
        priority[:, k] = job.priority
    for k, t in enumerate(schedule, len(order)):
        release[k] = t
        for s in range(samples):
            p, q, pr = view.waves.job(t // view.waves.period, rng)
            targets[s, k], drops[s, k], priority[s, k] = index[p], index[q], pr
    state = np.ones(count, np.int32)
    state[agents[agents >= 0]] = 2
    return (agents, state, targets, drops, release, priority, np.ascontiguousarray(flags), weights)

@njit(cache=True)
def congestion_fields(adj, dist, pos, jobs, goals):

    occupied = np.zeros(adj.shape[0])
    pressure = np.zeros_like(occupied)
    for i, p in enumerate(pos):
        occupied[p] = 1.
        j = jobs[i]
        if j < 0:
            continue
        g = goals[j]
        better = [q for q in adj[p] if q >= 0 and dist[g, q] < dist[g, p]]
        for q in better:
            pressure[q] += 1. / len(better)
    base = dist.astype(np.float64)
    cost = base.copy()
    for _ in range(4):
        prev = cost.copy()
        for g in range(len(cost)):
            for p in range(adj.shape[0]):
                if base[g, p] == 0 or adj[p, 0] < 0:
                    continue
                best = 1.e5
                for q in adj[p, 1:]:
                    if q >= 0:
                        best = min(best, prev[g, q]+1.+1.35*occupied[q]+.42*pressure[q])
                cost[g, p] = best
    return cost, pressure

@njit(cache=True)
def moves(pos, jobs, goals, drops, priorities, adj, codes, width, dist, center, route,
          pressure, masses, cap, tick, mode):
    n = len(pos)
    result = np.zeros(n, np.int32)
    order = np.empty(n)
    for i, j in enumerate(jobs):
        rotation = (i+tick) % n
        tie = rotation if mode % 2 == 0 else n-rotation
        order[i] = tie/n + (0. if j < 0 else 3. + .06*priorities[j])
        if mode >= 2 and j >= 0 and drops[j] < 0:
            order[i] += 1.
    spent = 0
    for i in np.argsort(-order):
        p = pos[i]
        j = jobs[i]
        best, selected, selected_cost = 1.e20, 0, spent
        for m, q in enumerate(adj[p]):
            if q < 0:
                continue
            if j < 0:
                score = (.75*pressure[q] if mode >= 2 else 0.) + .18*(m != 0)
            else:
                g = goals[j]
                score = dist[g, q] if mode < 2 else route[g, q]
                score += .042*center[g, q] + .028*(m != 0)

                if drops[j] >= 0 and dist[g, p] <= 2 and mode >= 2:
                    score += .55*dist[drops[j], q]
                if mode >= 2:
                    score += .20*pressure[q]

                score += .001*((m-2*(i % 2)-tick//5) % 8) if m else 0.
            if score >= best:
                continue
            cost = spent
            ok = True
            if m:
                for k in range(n):
                    if i == k:
                        continue
                    dx, dy = p % width-pos[k] % width, p//width-pos[k]//width
                    if abs(dx) <= 2 and abs(dy) <= 2:
                        code = codes[dx+2, dy+2, m, result[k]]
                        if code >= 16:
                            ok = False
                            break
                        old = codes[dx+2, dy+2, 0, result[k]]
                        cost += masses[i, k, code] - masses[i, k, old]
            if ok and cost <= cap:
                best, selected, selected_cost = score, m, cost
        result[i] = selected
        spent = selected_cost
    return result, spent

@lru_cache(maxsize=20)
def mass_table(law, n):
    return np.array([[[law.debit(i, j, bits) for bits in range(16)]
                      for j in range(n)] for i in range(n)], dtype=np.int64)

@njit(cache=True)
def service_value(priority, age, horizon):
    return (1.+.10*(priority-1)) * (1.-.5*min(horizon, age)/horizon)

@njit(cache=True)
def rollout(first, risk, pos0, adj, codes, width, dist, center, cells, route, pressure, masses,
            speeds, jobs0, state0, goals0, drops0, release, priorities, flags, weights,
            tick, remaining, period, renewal):
    horizon = tick+remaining
    n, samples, depth = flags.shape
    total, root_survived = 0., 0.
    for s in range(samples):
        pos, jobs, state = pos0.copy(), jobs0.copy(), state0.copy()
        goals, drops, pr = goals0[s].copy(), drops0[s].copy(), priorities[s]
        earned, alive = 0., True
        for h in range(depth):
            if h == 0:
                action = first
            else:
                assign(jobs, state, goals, release, pos, tick+h, center)
                action, _ = moves(pos, jobs, goals, drops, pr, adj, codes, width, dist,
                                  center, route, pressure, masses, 0, tick+h, 2)
            if h == 0 and risk:
                for i in range(n):
                    for k in range(i):
                        dx, dy = pos[i]%width-pos[k]%width, pos[i]//width-pos[k]//width
                        if abs(dx) <= 2 and abs(dy) <= 2:
                            bit = 2*int(flags[i, s, h])+int(flags[k, s, h])
                            if codes[dx+2, dy+2, action[i], action[k]] & (1 << bit):
                                alive = False
                                break
                    if not alive:
                        break
            if not alive:
                break
            if h == 0:
                root_survived += weights[s]
            for i, j in enumerate(jobs):
                if flags[i, s, h]:
                    pos[i] = adj[pos[i], action[i]]
                if j >= 0 and dist[goals[j], pos[i]] == 0:
                    if drops[j] >= 0:
                        goals[j], drops[j] = drops[j], -1
                    else:
                        earned += service_value(pr[j], tick+h+1-release[j], horizon)
                        jobs[i], state[j] = -1, 3
        if alive and remaining > depth:
            clock = tick + depth
            left = remaining - depth
            assign(jobs, state, goals, release, pos, clock, center)
            for i, j in enumerate(jobs):
                if j < 0:
                    wait = period - clock % period
                    earned += 1.05*renewal*max(0., left-wait-1./renewal)
                    continue
                g = goals[j]
                eta = max(1., (.65*dist[g, pos[i]] + .35*route[g, pos[i]])/speeds[i])
                if drops[j] >= 0:
                    eta += max(1., (dist[drops[j], cells[g]]-.7)/speeds[i])
                credit = service_value(pr[j], clock-release[j]+eta, horizon)
                earned += credit*max(0., min(1., (left-eta+2.)/3.))
                earned += 1.05*renewal*max(0., left-eta)
        total += weights[s]*earned

    return (1.-risk/SCALE)*total/root_survived if root_survived else 0.

def plan(network, starts, view, law, ledger, variant="sa-jrp", *, depth=5, samples=4,
         deadline=None, price=0.):
    reserve = ledger.cap*2//5
    cap = 0 if variant == "no-pooling" else ledger.remaining-reserve
    def checkpoint():
        if deadline is not None and perf_counter() >= deadline:
            raise TimeoutError("expired before commitment")
    try:
        checkpoint()
        if cap < 0 or not np.isfinite(price) or price < 0:
            raise ValueError("invalid available balance or optional price")
        adj, codes, dist, center, cells = district_fields(network.mask.shape, network.key, view.waves.sites)
        width = network.mask.shape[1]
        pos = np.array([y*width+x for x, y in starts], np.int32)
        scene = scenarios(starts, view, law, min(depth, view.remaining), samples)
        jobs, _, goals, drops, _, priorities, _, _ = scene
        route, pressure = congestion_fields(adj, dist, pos, jobs, goals[0])
        masses = mass_table(law, len(pos))
        speeds = np.array([1.-law.threshold(i)/100 for i in range(len(pos))])
        renewal = min(.14, view.waves.batch/(view.waves.period*len(pos)))
        offers = {}
        for limit in sorted({0, cap}):
            for mode in range(4):
                checkpoint()
                action, debit = moves(pos, jobs, goals[0], drops[0], priorities[0], adj, codes,
                                      width, dist, center, route, pressure, masses, limit, view.tick, mode)
                offers[tuple(action)] = int(debit)
        best, picked, risk = -np.inf, None, 0
        for action, debit in offers.items():
            checkpoint()
            value = rollout(np.asarray(action), debit, pos, adj, codes, width, dist, center,
                            cells, route, pressure, masses, speeds, *scene, view.tick,
                            view.remaining, view.waves.period, renewal) - price*debit/SCALE
            if (round(value, 10), -debit) > (round(best, 10), -risk):
                best, picked, risk = value, action, debit
        if not np.isfinite(best):
            raise ArithmeticError("no finite fleet return")
        ends = [int(adj[p, m]) for p, m in zip(pos, picked)]
        command = tuple(None if p == q else (q % width, q//width) for p, q in zip(pos, ends))
        debits = exact_price(starts, command, network, law)
        if sum(debits.values()) != risk or risk > cap:
            raise ArithmeticError("full-fleet price differs from candidate")
        checkpoint()
        return Decision(command, debits, best, price, len(offers), len(offers), reserve)
    except (ArithmeticError, ValueError, TimeoutError, RuntimeError) as error:
        hover = (None,)*len(starts)
        return Decision(hover, exact_price(starts, hover, network, law),
                        0., 0., 0, 0, reserve, True, type(error).__name__ + ": " + str(error))
