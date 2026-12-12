"""Replay the six complete comparator policies using the pinned policy library."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from unittest.mock import patch
import json
import sys
import os
import argparse

ROOT = Path(__file__).resolve().parent
for key in ['OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS']:
    os.environ[key] = '1'
NAMES = {'reference':'r19', 'completion_shared':'r18', 'completion_zero':'zero18',
         'reservation':'reservation', 'fixed':'fixed', 'closure':'r19'}

def replay(job):
    src, x, name = job
    if src not in sys.path:
        sys.path.insert(0, src)
    from study20 import s, planner19, planner20, Demand20
    seed = x['seed']
    tape = s.Tape17(s.design17(x['n'], x['h'], x['c'], x['j']), seed)
    def simulate():
        row = s.simulate(tape, seed, NAMES[name])
        row['checks'], _ = s.audit_row(row, tape)
        return row
    if name == 'closure':
        plan = partial(planner20.plan, terminal=True, mixer='exact', trace=[])
        with patch.object(s, 'demand_for', return_value=Demand20), patch.object(planner19, 'plan', plan):
            r = simulate()
    else:
        r = simulate()
    assert x['tape'] == r['tape'] and x['released'] == r['released']
    return dict(seed=seed, arm=name, **{k:r[k] for k in
                ('tape','completed','collision','charged','checks','fallbacks')})

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('library', type=Path, help='Path to src in the pinned historical checkout')
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--output', type=Path, default=ROOT/'reproduced'/'policies.jsonl')
    args = p.parse_args()
    if not __debug__ or not (args.library/'study20.py').is_file():
        raise RuntimeError('Enable assertions and supply the comparator source directory.')
    cases = [r for r in map(json.loads, (ROOT/'results/bench.jsonl').read_bytes().splitlines()) if r['arm']=='opt']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    tasks = [(str(args.library.resolve()), x, a) for x in cases for a in NAMES]
    with ProcessPoolExecutor(args.jobs) as pool, args.output.open('x') as f:
        for row in pool.map(replay, tasks):
            print(json.dumps(row, separators=(',',':')), file=f, flush=True)

