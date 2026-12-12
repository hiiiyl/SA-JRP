# Stagnation-aware rolling-horizon optimization for online multi-UAV pickup and delivery under execution uncertainty

This repository contains the implementation and final simulation results for the paper. The policy tracks progress separately on the way to pickup and delivery. Once a UAV stalls, recent visits affect the cost of individual moves and the ranking of joint fleet plans.

Across 256 paired missions with 24 or 32 UAVs, the reference completed 42,630 deliveries and the proposed policy completed 44,919. Mean deliveries per scheduled step increased by **5.44%**. Of the 2,289 additional deliveries, 1,504 concerned orders released in the second half. The policy without the extra assignment search completed 45,047 deliveries. Its paired difference from the full policy was inconclusive.

## Recalculate the paper's results

Use Python 3.10.11 and run the following commands from the repository root. The archived analysis requires NumPy and SciPy. Figure generation also requires Matplotlib. Neither step requires maps or a simulator checkout.

~~~sh
python -m pip install -r requirements.txt
python analyze.py
python figures.py
python compare_policies.py
~~~

The scripts write estimates and six vector PDF figures to `analysis/results/`. Set `TIMES_DIR` to a directory containing licensed copies of times.ttf, timesbd.ttf and timesi.ttf if Times New Roman is unavailable to Matplotlib. The fallback font is DejaVu Serif.

| Paper result | Archived records under results/ | Analysis output |
|---|---|---|
| Main comparison, Table 2 and Fig. 3 | confirm.jsonl, 256 seeds × 3 policies | confirmation.json, conditions.pdf |
| Order release times and service, Fig. 4 | orders.jsonl, same missions | service.json, mechanisms.json, waves.pdf |
| Individual changes and factorial analysis, Fig. 5a–c | abl.jsonl and split.jsonl, 128 seeds × 7 settings | experiments.json, mechanisms.json, effects.pdf |
| Dispatch comparison, Fig. 5d | bench.jsonl, 64 seeds × 4 policies | experiments.json, effects.pdf |
| Hovering and active returns, Fig. 6 | diagnostic.jsonl, 128 ablation seeds × 2 policies | mechanisms.json, behavior.pdf |
| Complete policies, Table 3 and Fig. 7 | policies.jsonl and bench.jsonl, the same 64 seeds | policies.json, policies.pdf |
| Stochastic optimum, Fig. 8a | small.json, 8 instances × 128 policy samples | experiments.json, quality.pdf |
| Scaling and latency, Table 4 and Fig. 8b | scale.jsonl, 48 seeds × 3 policies, and timing.jsonl, 240 decisions per fleet size | experiments.json, quality.pdf |
| Capacity bounds, Table 5 | bounds.jsonl, 256 main and 48 scaling seeds | experiments.json |

Table 1 describes the design. Figures 1 and 2 illustrate the setting and policy. The results directory contains per-mission measurements and derived counts. A full simulation also generates step-level command traces locally.

## Read the data

Each JSON Lines file holds one record per line. Join records within a study by seed and policy (the field is called arm outside the main comparison). The tape digest identifies common exogenous inputs. The scheduled horizon is h and the fleet size is n. In confirm.jsonl the condition c identifies 24 UAVs for 0–3 and 32 for 4–7. The design index is j modulo 16.

| Identifier | Decision rule |
|---|---|
| base | Service-aware reference |
| opt | Full proposed policy |
| memory | Proposed policy without the additional assignment search |
| noPenalty | Omit both uses of the stagnation penalty |
| proposal, ranking | Apply the penalty only to move generation or only to joint scoring, respectively |
| deep, oldCost | Use five steps or omit the additional service-duration term, respectively |
| alns, flow, mca | Alternative dispatch rules with the same movement planner |

Each row of the quarters array in orders.jsonl lists released orders, deliveries and delivered priority for one release quarter. Each stats array in diagnostic.jsonl has pickup and loaded rows. The six columns count eligible decisions, stalls of at least 2, 4 and 8 steps, hovering after at least 4 steps, and active returns after at least 4 steps. Forced hovering due to delayed reports is excluded.

The main comparison averages paired mission rates equally across eight conditions. Its two planned contrasts use 97.5% intervals. Figure 4 retains the original replicate-first order for the eight blocks of its exploratory intervals. The factorial analysis shares the 128 ablation missions. The small-instance optimum assumes a known release schedule. Large-fleet bounds are relaxations. Timing records are hardware dependent.

## Run the simulator

The simulator and city data are separate upstream inputs. From the repository root, obtain the pinned revision. Set `RCSR_REFERENCE` to its absolute path if it is not in the sibling directory shown here. The loader verifies the input fingerprints.

~~~sh
git clone https://github.com/hiiiyl/RCSR-RHCR.git ../RCSR-RHCR
git -C ../RCSR-RHCR checkout 046e98c34411e0ff864ccdfa29079e79ceafe3e8
python src/check_assignment.py
python src/checks.py
python reproduce.py --seed 49900000
python reproduce.py --seed 51224000
~~~

The first seed checks the three main policies. The second checks the five ablations and two additional penalty settings. Each rerun compares tape identity, delivery counts and risk checks with the archived records.

~~~sh
python reproduce.py --all
python figures.py reproduced/study
~~~

The full run requires a new output directory and uses up to ten worker processes. Run on an otherwise idle machine for timing. The default directory is `reproduced/study/`. Use `--output` for a different location. The original records remain unchanged.

## Reproduce the complete policy comparison

Table 3 combines the proposed policy and three dispatch substitutions in bench.jsonl with six complete comparators in policies.jsonl. The ten rows share the same 64 missions. The historical service-aware planner and the study reference agreed on all 64 delivery counts. They appear once. The shared-budget completion planner incurred contact on three missions. Their original scheduled horizons remain in the denominator. The paired intervals use separate Bonferroni corrections for six complete policies and three dispatch substitutions.

Run this separate comparison after setting up the simulator above. The original implementations are pinned to an earlier revision of this repository. This keeps the comparator code isolated from the current planner. No historical experiment outputs are needed. The following commands use a fresh library directory.

~~~sh
git clone --no-checkout https://github.com/hiiiyl/SA-JRP.git ../SA-JRP-library
git -C ../SA-JRP-library checkout 33223705199d7b9f3a95cbe80be9b1b9adcd68cc -- src
python replay_policies.py ../SA-JRP-library/src --jobs 4
python compare_policies.py reproduced/policies.jsonl
~~~

The replay verifies the shared tape and release counts, then reconstructs service and contact checks from commands. Each row joins to the proposed policy in bench.jsonl by seed and tape. The charged field is in millionths of probability. The shared and fixed budgets are 200000 units. The remaining policies require zero charge. The closure comparator optimizes a single two-plan exchange and uses its own dispatch and scoring rules.

## Code guide

- [Policy](src/policy.py) and [dispatch](src/dispatch.py) assign orders.
- [Motion planning](src/planner.py), [progress history](src/stagnation.py), [assignment search](src/assignment.py) and [move exchange](src/exchange.py) coordinate the fleet.
- [Simulation](src/simulator.py) and [trajectory checks](src/audit.py) evaluate each mission.
- [Small-instance optimization](src/small.py) and [capacity bounds](src/bounds.py) provide benchmarks.
