import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

from reproduce import ARCHIVE, ROOT, read


def records(folder):
    for path in sorted(folder.glob("*.json.gz")):
        yield read(path)


def headline(data):
    outcomes = defaultdict(list)
    seeds = set()
    for rows in records(data / "formal"):
        seed = rows[0]["seed"]
        if seed in seeds or len({(r["seed"], r["tape"]) for r in rows}) != 1:
            raise ValueError("unpaired or duplicate mission")
        seeds.add(seed)
        for row in rows:
            outcomes[row["arm"]].append(row["completed"] / row["design"]["steps"])
    if len(seeds) != 256 or any(len(outcomes[k]) != 256 for k in ("r19", "r18", "reservation")):
        raise ValueError("incomplete confirmation cohort")
    for control in ("r18", "reservation"):
        gain = 100 * (mean(outcomes["r19"]) / mean(outcomes[control]) - 1)
        print(f"SA-JRP vs {control}: {gain:+.1f}%")


def load_city(folder):
    keep = ("arm", "seed", "cell", "tape", "throughput", "completed", "design",
            "completion_rate", "mission_return", "rate30")
    return [[{k: row[k] for k in keep} for row in rows] for rows in records(folder)]


def analyze(data, output):
    import analysis20
    import external_baseline_study
    import inference19
    import report19
    import targeted19
    import transfer_replication19
    import wave_mechanism

    output.mkdir(parents=True, exist_ok=True)
    analysis20.OUT = data
    analysis20.main(output / "confirmation.json")
    confirmation = json.loads((output / "confirmation.json").read_text())
    means = confirmation["primary"]
    for control in ("r18", "reservation"):
        gain = 100 * (means["r19"]["throughput"] / means[control]["throughput"] - 1)
        print(f"Deliveries per scheduled step relative to {control}: {gain:+.1f}%")

    city = load_city(data / "city")
    result = inference19.summarize(city)
    result["factorial"] = report19.factorial_effects(city)
    result["orders"] = wave_mechanism.summarize(list(records(data / "order-waves")))
    from scene import SCENE_SEED, urban_scene
    scene_rows = read(data / "dispatch" / f"{SCENE_SEED}.json.gz")
    result["scene"] = urban_scene(next(row for row in scene_rows if row["arm"] == "r19/r19"))
    dispatch = []
    for rows in records(data / "dispatch"):
        first = rows[0]
        dispatch.append(dict(cell=first["cell"], seed=first["seed"], design=first["design"],
                             arms={r["arm"]: r for r in rows}))
    result["external"] = external_baseline_study.summarize(dispatch, ("flow", "mca"))
    result["external"].pop("seeds")
    groups = []
    for row, in records(data / "exchange"):
        jobs = {"full": row["full_completed"]}
        jobs.update({k: v["completed"] for k, v in row["interventions"].items()})
        groups.append([dict(seed=row["seed"], cell=row["cell"], tape=row["tape"],
                            arm=k, throughput=v / row["horizon"]) for k, v in jobs.items()])
    result["interventions"] = {"estimates": {
        arm: inference19.contrast(groups, "full", arm, "throughput")
        for arm in ("disabled", "first-divergence")
    }}
    wide = defaultdict(list)
    for a,b in records(data / "wide"):
        wide[a["cell"]].append(dict(index=a["index"], h=a["design"]["steps"],
                                     diff=a["completed"]-b["completed"]))
    result["wide"] = {k: targeted19.inference(v) for k,v in wide.items()}
    maps = defaultdict(lambda: defaultdict(list))
    for a,b in records(data / "layout"):
        maps[a["design"]["map_id"]][a["cell"]].append(dict(
            delta=a["completed"]-b["completed"], revised=a["completed"], prior=b["completed"]))
    result["layouts"] = {name: transfer_replication19.estimate([cells[i] for i in range(4)])
                         for name,cells in maps.items()}
    timing = defaultdict(list)
    for row in records(data / "timing-warm"):
        if row["deadline"] == 128:
            timing[row["n"]].extend(t["total"] for t in row["ticks"])
    result["warm_ms"] = {n: analysis20.q(times) for n,times in timing.items()}
    (output / "city.json").write_text(json.dumps(result, indent=2), encoding="utf8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, default=ARCHIVE)
    parser.add_argument("--out", type=Path, default=ROOT / "analysis")
    parser.add_argument("--headline", action="store_true")
    args = parser.parse_args()
    if args.headline:
        headline(args.results)
    else:
        analyze(args.results, args.out)
