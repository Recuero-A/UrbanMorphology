# M22 log

## E0, sampler diagnosis of the pedestrian-type collapse (2 Dec 2026, lab server nlpgpu7, 16 workers, 1 thread each)

Fixed arm list of docs/M22_PLAN.md §7; train-H towns UC_1376, UC_3370, DUC_18136, UC_4729; seeds 1–2; 2,048 m core
crops (`scripts/m22_e0_diagnosis.py`, crop rule and arm definitions in its docstring). 48 / 48 runs, 0 failures, about
26 min wall (`scripts/m22_runner.py`). Descriptive, development data, no claim. Medians over 8 runs per arm:

| Arm | Pedestrian-type share | Junctions / km² | Median s per run |
|---|---|---|---|
| Real (same crops, 4 towns) | 0.3 % | 67 | |
| Full A0 | 66 % | 187 | 377 |
| No terrain weights | 84 % | 657 | 787 (2 hit the round cap) |
| No dead-end penalty | 43 % | 52 | 174 |
| No junction reuse | 65 % | 184 | 348 |
| No SMC (one chain) | 64 % | 199 | 107 |
| Pedestrian class masked | 0 % | 89 | 226 |

Reading:
* Junction reuse and SMC are not the cause (no change).
* The terrain weights are not the cause either: removing them makes the collapse worse.
* The two levers are the dead-end penalty (it pushes the sampler to close every end with short pedestrian-type links:
  removing it cuts the share by a third and brings junctions to near real) and the class head's freedom to pick the
  pedestrian class (masking it brings junctions from 187 to 89, closest to real except "no dead-end penalty").
* Spread between towns and seeds is large (e.g. full A0 share 14–81 %); 8 runs per arm is a diagnosis, not a test.

Outputs: outputs/m22/e0/{e0_summary.csv, e0_runs.csv, e0_classes.png, results/}.

## E1 data-quality rule, fixed before it is applied (3 Dec 2026)

Observed while inspecting E1 (exploratory, 12 of 112 accepted towns drawn, and the street-density spread over all 112:
median 10.4, p10 6.3 km/km²): some accepted towns have very few streets inside their GHSL outline (DUC_56870 3.8 km/km²),
which suggests incomplete OSM mapping. The rule below is written and committed BEFORE its threshold is computed:

* **Measure:** vehicular street length inside the settlement outline (`real['vehicular']['unit_native']`) divided by the
  outline area (km/km²), the same for every town.
* **Threshold:** the minimum of the same measure over the 26 M20 train-H towns (accepted and inspected in M20, before
  this question arose). Computed once, recorded here, not changed afterwards.
* **Rule:** an E1 town below the threshold is excluded from M22 training data; the count and ids are reported.
* **Sensitivity:** E2/E3 report their main result with and without the excluded towns.
* **Scope (stated limitation):** towns are GHSL dense urban clusters / urban centres (≥ 1,500 inhabitants per km², ≥ 5,000
  inhabitants on the 1 km grid). Dispersed settlement (e.g. Galician hamlets, GHSL rural clusters) is outside the data and
  outside the claims.

E0 follow-up arm `both_fixes` (no dead-end penalty + pedestrian class masked) added with the PI's go after E0 (not in the
fixed list; reported as a follow-up).
