# SA-JRP

Code and per-seed records for *Risk-Constrained Fleet Dispatch and Motion Planning for Continuous Multi-UAV Pickup and Delivery*.

## Reproduce the abstract results

From the repository root, run the following command with Python 3.10. It reads the archived records using the standard library.

```sh
python analyze.py --headline
```

The independent confirmation cohort contains 256 paired missions. For each arm, the calculation averages the completed deliveries divided by the scheduled horizon of each mission. SA-JRP increases this mean by **11.6%** over completion-aware risk-budget planning and **31.1%** over reservation planning. The initial 256-mission city cohort is reported separately.

## Install the simulation environment

Use CPython 3.10.11. From the repository root, create a virtual environment, install the measured package versions and obtain the reference simulator at its pinned revision.

```sh
python -m venv .venv
```

Activate it with `source .venv/bin/activate` on Linux or macOS, or `.\.venv\Scripts\Activate.ps1` in PowerShell.

```sh
python -m pip install -r requirements.txt
git clone https://github.com/hiiiyl/RCSR-RHCR.git ../RCSR-RHCR
git -C ../RCSR-RHCR checkout 046e98c34411e0ff864ccdfa29079e79ceafe3e8
```

The loader checks the simulator source and map fingerprints. If the checkout is elsewhere, set `RCSR_REFERENCE` to its absolute path. Set the numerical libraries to one thread before simulation. In PowerShell:

```powershell
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
```

In a POSIX shell, use `export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1`.

## Recalculate the estimates and figures

```sh
python analyze.py
python figures.py --fonts /path/to/fonts
```

`analysis/confirmation.json` contains the four-arm estimates, paired contrasts, ablations, safety perturbations and fleet-size panel. `analysis/city.json` contains dispatch and motion contrasts, external dispatch comparisons, exchange interventions, order cohorts and layout replications. The figure command writes Figures 1 and 3–6 as vector PDFs in `figures/`. Figure 1 replays city 9403, mission seed 19390215, using the first 12 executed steps of all 24 UAVs. Figure 2 is the manuscript framework schematic. Use the directory containing the licensed Times New Roman files `times.ttf`, `timesi.ttf` and `timesbd.ttf`; on Windows the command defaults to the system Fonts directory.

## Regenerate individual missions

```sh
python reproduce.py city --seed 13200000
python reproduce.py formal --seed 20600000
python reproduce.py dispatch --seed 19390000
python reproduce.py formal --jobs 4
```

The first three commands reproduce all assigned arms for one seed each. Omitting `--seed` runs the entire named cohort. Outputs go to `reproduced/<cohort>/`; use `--output` for another destination. The recorded arm identifiers are retained so that fresh and archived rows can be joined on seed and arm. `r19` is the proposed whole-component policy, `r18` is the completion-aware risk-budget baseline and `reservation` is reservation planning. In the confirmation cohort, `A0` denotes exact closure and `A1`鈥揱A5` are its ablations. The proposed dispatch and motion implementations are in [dispatch19.py](src/dispatch19.py) and [planner19.py](src/planner19.py).

To compare the first confirmation rerun with the archived execution:

```sh
python -c "from reproduce import read, ROOT; p='formal/20600000.json.gz'; a=read(ROOT/'results'/p); b=read(ROOT/'reproduced'/p); fields=('arm','tape','decisions','commands','finishes','completed','charged','collision'); assert len(a)==len(b) and all(x[k]==y[k] for x,y in zip(a,b) for k in fields); print('Matched',len(a),'arms')"
```

## Per-seed records

Each file under `results/` is gzip-compressed JSON. Paired simulation files contain one row per arm. Replays and derived order records reuse the corresponding mission seed. Counts below refer to files, so the cohorts must not be added together as independent missions.

| Cohort | Files | Experiment |
|---|---:|---|
| `city`, `formal` | 256 each | Initial urban evaluation and independent confirmation |
| `dispatch` | 128 | Proposed, Flow and MCA dispatch under two motion planners |
| `exchange`, `intervention` | 256, 128 | Initial whole-mission and first-decision interventions; confirmation three-way forks |
| `order-waves`, `service-mix`, `order-pairs`, `city-replay` | 256 each | Release waves, service strata, confirmation order pairs and replay of the proposed policy |
| `wide` | 288 | Three selected wide-district conditions, 96 missions each |
| `layout-pilot`, `layout` | 16, 128 | Initial four-layout comparison and independent replication |
| `fleet40`, `scale` | 16, 24 | Matched 120/240-step missions with 40 UAVs; confirmation with 24/32/40 UAVs |
| `stress` | 144 | Nine observation or execution conditions on 16 seeds |
| `timing-cold`, `timing-warm` | 15, 13 | Fresh-process initialization, warmed latency and forced expiry |

For layout runs, download the [Moving AI MAPF map archive](https://movingai.com/benchmarks/mapf/mapf-map.zip) and pass the ZIP directly:

```sh
python reproduce.py layout --seed 18190000 --maps /path/to/mapf-map.zip
```

Order decompositions and intervention replays take the published parent mission records as input. For `stress`, selecting a seed runs all nine perturbation settings for that seed. Timing measurements depend on the processor, JIT cache and system load. Run timing cohorts with one worker. Cold trials start a new process with an empty compilation cache for each observation.

The Flow adapter follows Zhang et al., *Flow-based Task Assignment for Large-scale Online Multi-Agent Pickup and Delivery*. The MCA adapter follows Chen et al., *Integrated Task Assignment and Path Planning for Capacitated Multi-Agent Pickup and Delivery*. Both use the common executor and retain each accepted order through delivery.
