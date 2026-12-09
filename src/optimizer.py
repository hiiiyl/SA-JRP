from dataclasses import dataclass
from itertools import product
from math import prod
import random
from time import perf_counter
from allocation import frontier, propagate

EXACT_LIMIT = 256

WIDTH = 48

@dataclass(frozen=True)
class Solution:
    picks: tuple
    risk: int
    utility: int
    nodes: int
    approximate: bool
    timed_out: bool = False

class Component:
    def __init__(self, graph, group, laws, pair_caps):
        self.group = group
        self.values = [tuple(p.utility for p in graph.menus[i]) for i in group]
        self.domains = [range(len(row)) for row in self.values]
        self.size = prod(map(len, self.domains))
        self.edges = []
        indices = {v: k for k, v in enumerate(group)}
        for (i, j), table in graph.edges.items():
            if i not in indices:
                continue
            limit = pair_caps.get((i, j))
            def score(cell):
                hard, mask = cell
                risk = max(law.debit(i, j, mask) for law in laws) if mask else 0
                return -1 if hard or (limit is not None and risk > limit) else risk
            costs = tuple(tuple(score(cell) for cell in row) for row in table)
            self.edges.append((indices[i], indices[j], costs))

    def evaluate(self, picks, cap):
        risk = 0
        for i, j, table in self.edges:
            debit = table[picks[i]][picks[j]]
            if debit < 0:
                return None
            risk += debit
            if risk > cap:
                return None
        return risk, sum(v[k] for v, k in zip(self.values, picks)), tuple(picks)

    def exact(self, cap, meter):
        labels = []
        for picks in product(*self.domains):
            meter.visit()
            label = self.evaluate(picks, cap)
            if label is not None:
                labels.append(label)
        return frontier(labels)

    def search(self, cap, meter, seed):
        rng = random.Random(seed)
        hover = (0,) * len(self.group)
        kept = {hover: self.evaluate(hover, cap)}
        neighbors = [set() for _ in hover]
        for i, j, _ in self.edges:
            neighbors[i].add(j)
            neighbors[j].add(i)
        priority = sorted(range(len(hover)), key=lambda k: (-max(self.values[k]), k))
        weights = [1, 1, 1]
        for sweep, allowance in enumerate((0, cap // 2, cap)):
            current = hover
            for k in priority:
                trials = []
                for action in self.domains[k]:
                    meter.visit()
                    pick = current[:k] + (action,) + current[k+1:]
                    label = self.evaluate(pick, allowance)
                    if label is not None:
                        trials.append(label)
                        kept[pick] = label
                current = max(trials, key=lambda v: (v[1], -v[0]))[2]
            for step in range(5):
                op = step if step < 3 else rng.choices(range(3), weights)[0]
                if op == 0 and self.edges:
                    i, j, _ = max(self.edges, key=lambda e: (e[2][current[e[0]]][current[e[1]]],
                                                               len(neighbors[e[0]]) + len(neighbors[e[1]])))
                    block = (i, j)
                elif op == 1 and self.edges:
                    center = max(range(len(hover)), key=lambda k: (len(neighbors[k]), rng.random()))
                    block = (center, rng.choice(sorted(neighbors[center])))
                else:
                    block = tuple(rng.sample(range(len(hover)), min(2, len(hover))))

                trials = []
                for actions in product(*(self.domains[k] for k in block)):
                    meter.visit()
                    pick = list(current)
                    for k, action in zip(block, actions):
                        pick[k] = action
                    label = self.evaluate(pick, allowance)
                    if label is not None:
                        kept[label[2]] = label
                        trials.append(label)
                best = max(trials, key=lambda v: (v[1], -v[0], v[2]))
                if best[1] > kept[current][1]:
                    weights[op] += 1
                current = best[2]
        return frontier(kept.values())

class Meter:
    def __init__(self, deadline, node_limit):
        self.deadline, self.limit = deadline, node_limit
        self.nodes = 0

    def check(self):
        if self.deadline is not None and perf_counter() >= self.deadline:
            raise TimeoutError

    def visit(self):
        self.nodes += 1
        if self.limit is not None and self.nodes > self.limit:
            raise TimeoutError
        if self.nodes % 32 == 1:
            self.check()

def solve(graph, laws, cap, *, mode="joint", pair_caps=None, exact_limit=EXACT_LIMIT,
          seed=0, deadline=None, node_limit=None, width=WIDTH):
    if not laws or cap < 0:
        raise ValueError("empty model set or negative budget")
    meter = Meter(deadline, node_limit)
    hover = (0,) * len(graph.menus)
    baseline = sum(m[0].utility for m in graph.menus)
    approximate = False
    try:
        meter.check()
        if mode == "greedy":
            comp = Component(graph, tuple(range(len(hover))), laws, pair_caps or {})
            chosen = comp.evaluate(hover, cap)
            while True:
                best, score = chosen, None
                for i, domain in enumerate(comp.domains):
                    for action in domain:
                        meter.visit()
                        trial = comp.evaluate(chosen[2][:i] + (action,) + chosen[2][i+1:], cap)
                        if trial and trial[1] > chosen[1]:
                            gain = trial[1] - chosen[1]
                            rank = (gain / (1 + max(0, trial[0]-chosen[0])), gain, -trial[0])
                            if score is None or rank > score:
                                best, score = trial, rank
                if score is None:
                    break
                chosen = best
            meter.check()
            return Solution(chosen[2], chosen[0], chosen[1], meter.nodes, True)
        fronts = []
        for group in graph.components:
            meter.check()
            comp = Component(graph, group, laws, pair_caps or {})
            if comp.size <= exact_limit:
                front = comp.exact(cap, meter)
            else:
                front = comp.search(cap, meter, seed + group[0])
                approximate = True
            fronts.append(front)
        rows = [[(r, u) for r, u, _ in front] for front in fronts]
        combined = propagate(rows, cap, width if approximate else None)
        risk, utility, choices = combined[-1]
        picks = list(hover)
        for group, front, choice in zip(graph.components, fronts, choices):
            for i, pick in zip(group, front[choice][2]):
                picks[i] = pick
        meter.check()
        return Solution(tuple(picks), risk, utility, meter.nodes, approximate)
    except TimeoutError:
        return Solution(hover, 0, baseline, meter.nodes, True, True)
