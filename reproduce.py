"""Run one archived mission or regenerate the complete computational study."""
from pathlib import Path
import argparse
import json
import os
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
SRC = ROOT / 'src'
for var in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[var] = '1'


def simulate(seed):
    sys.path.insert(0, str(SRC))
    import experiments, split, bench
    found = False
    for cohort in ('confirm', 'abl', 'split', 'bench', 'scale'):
        records = (ROOT / 'results' / (cohort + '.jsonl')).read_bytes().splitlines()
        for row in map(json.loads, records):
            if row['seed'] != seed:
                continue
            found = True
            arm = row.get('arm', row.get('policy'))
            n = row.get('n', 24 if row['c'] < 4 else 32)
            sim = experiments.s
            design = sim.design_case(n, row['h'], row['c'] % 4, row['j'] % 16)
            tape = sim.MissionTape(design, seed)
            evaluate = {'split': split.variant, 'bench': bench.test}.get(cohort, experiments.variant)
            result = evaluate(tape, seed, arm)
            for field in ('tape', 'completed', 'checks', 'charged', 'collision', 'fallbacks'):
                if result[field] != row[field]:
                    raise ValueError((seed, arm, field, result[field], row[field]))
            print(cohort, seed, arm, result['completed'], 'deliveries matched')
    if not found:
        raise ValueError('No such seed in the urban cohorts')


def run_all(out, jobs):
    out.mkdir(parents=True, exist_ok=False)
    for name, *args in [('confirm',), ('extract',), ('experiments', 'abl', jobs),
                        ('split',), ('diagnose',), ('bench',), ('experiments', 'scale', jobs),
                        ('bounds',), ('small',), ('timing',)]:
        cmd = [sys.executable, str(SRC / (name + '.py')), *map(str, args)]
        subprocess.run(cmd, cwd=out, check=True)
    subprocess.run([sys.executable, 'analyze.py', str(out)], cwd=ROOT, check=True)


if __name__ == '__main__':
    if not __debug__:
        raise RuntimeError('Assertions are required for the simulation checks.')
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--seed', type=int)
    group.add_argument('--all', action='store_true')
    parser.add_argument('--output', type=Path, default=ROOT/'reproduced'/'study')
    parser.add_argument('--jobs', type=int, default=4, help='Workers for ablations and scaling')
    options = parser.parse_args()
    if options.all:
        run_all(options.output.resolve(), options.jobs)
    else:
        simulate(options.seed)
