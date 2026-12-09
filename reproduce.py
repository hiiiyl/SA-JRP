import argparse
import gzip
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
ARCHIVE = ROOT / "results"


def read(path):
    with gzip.open(path, "rt", encoding="utf8") as stream:
        return json.load(stream)


def run_case(task):
    cohort, filename, output, maps = task
    import study19
    import study20
    from workload17 import Design17

    path = output / cohort / filename
    seed = int(filename.split(".")[0].split("-")[0])
    path.parent.mkdir(parents=True, exist_ok=True)
    if cohort in ("formal", "scale", "intervention"):
        stage = "scale" if cohort == "scale" else "formal"
        spec = next(s for s in study20.specs(stage) if s[-2] == seed)
        if cohort == "intervention":
            import intervention20
            intervention20.work(spec)
        else:
            study20.work(spec)
        return
    if cohort == "stress":
        import stress20
        _, kind, level = filename.removesuffix(".json.gz").split("-")
        stress20.work((seed - 20800000, kind, float(level)))
        return
    if cohort == "city":
        rows = study19.work(next(s for s in study19.specs("formal") if s[1] == seed))
    elif cohort == "dispatch":
        import external_baseline_study as external
        case = next(s for s in external.cases("formal") if s[1] == seed)
        _, rows = external.execute((case, ("flow", "mca")))
    elif cohort == "wide":
        import targeted19
        rows = targeted19.work(next(s for s in targeted19.specs() if s[2] == seed))
    elif cohort == "fleet40":
        import stress19
        _, rows, errors = stress19.work(next(s for s in stress19.specs() if s[2] == seed))
        if errors:
            raise RuntimeError(errors)
    elif cohort in ("layout", "layout-pilot"):
        import external19
        import transfer_replication19
        if cohort == "layout":
            case = next(s for s in transfer_replication19.cases() if s[2] == seed)
            _, rows = transfer_replication19.execute((maps, case))
        else:
            case = next(s for s in external19.cases() if s[2] == seed)
            rows = external19.evaluate((maps, *case))
    elif cohort == "order-pairs":
        import orders20
        rows = orders20.recover(ARCHIVE / "formal" / filename)
    elif cohort.startswith("timing-"):
        import timing20
        archived = read(ARCHIVE / cohort / filename)
        if cohort == "timing-warm":
            timing20.sample(archived["n"], 21000000 + archived["n"], 6)
        rows = timing20.sample(archived["n"], seed, archived["h"], archived["deadline"])
    else:
        city = read(ARCHIVE / "city" / filename)
        baseline = next(r for r in city if r["arm"] == "r19")
        if cohort == "exchange":
            import intervention19
            rows = [intervention19.intervene_seed(baseline, Design17(**baseline["design"]))]
        elif cohort == "city-replay":
            import reproduce20
            rows = reproduce20.replay(baseline)
        elif cohort == "order-waves":
            import wave_mechanism
            arms = set().union(*wave_mechanism.PAIRS.values())
            rows = wave_mechanism.process([r for r in city if r["arm"] in arms])
        elif cohort == "service-mix":
            import service_mix19
            rows = [service_mix19.assess(city)]
        else:
            raise ValueError(cohort)
    with gzip.open(path.with_suffix(".tmp"), "wt", encoding="utf8") as stream:
        json.dump(rows, stream, separators=(",", ":"), allow_nan=False)
    path.with_suffix(".tmp").replace(path)
    print(cohort, seed, flush=True)


def main():
    cohorts = sorted(p.name for p in ARCHIVE.iterdir() if p.is_dir())
    parser = argparse.ArgumentParser()
    parser.add_argument("cohort", choices=cohorts)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--jobs", type=int, default=1)
    parser.add_argument("--output", type=Path, default=ROOT / "reproduced")
    parser.add_argument("--maps", type=Path)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    output = args.output.resolve()
    if output == ARCHIVE or ARCHIVE in output.parents:
        parser.error("choose an output directory outside the archived results")
    if args.cohort.startswith("layout") and not (args.maps and args.maps.is_file()):
        parser.error("supply the Moving AI archive with --maps")
    os.environ["SAJRP_OUTPUT"] = str(output)
    files = sorted((ARCHIVE / args.cohort).glob("*.json.gz"))
    if args.seed is not None:
        files = [p for p in files if int(p.name.split(".")[0].split("-")[0]) == args.seed]
    if not files:
        parser.error("seed is absent from this cohort")
    jobs = [(args.cohort, p.name, output, args.maps) for p in files]
    if args.cohort == "timing-cold" and not os.environ.get("SAJRP_COLD_PROCESS"):
        for _, filename, _, _ in jobs:
            with tempfile.TemporaryDirectory() as cache:
                env = dict(os.environ, NUMBA_CACHE_DIR=cache, SAJRP_COLD_PROCESS="1")
                subprocess.run([sys.executable, __file__, args.cohort, "--seed", filename.split(".")[0],
                                "--output", str(output)], env=env, check=True)
    elif args.jobs == 1:
        for job in jobs:
            run_case(job)
    else:
        with ProcessPoolExecutor(args.jobs) as pool:
            list(pool.map(run_case, jobs))


if __name__ == "__main__":
    main()
