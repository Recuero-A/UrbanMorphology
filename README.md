# UrbanMorph

**Learning street networks from real cities and generating terrain-aware, explorable 3D neighbourhoods.**

![A generated 1.5 km × 1.5 km city on procedural rolling hills with lakes, rendered in Blender](docs/images/hero_city.jpg)

UrbanMorph learns the structure of real neighbourhoods from OpenStreetMap and elevation data. It generates new
street networks with a neural autoregressive graph model, fills them with procedural blocks, parcels and buildings,
and turns the result into a 3D scene that can be rendered in Blender or walked through in Godot 4. Every model is
evaluated against real cities with protocols that are fixed before the experiments are run.

**Research question.** *Can generative models learn distinct urban morphologies and generate realistic, diverse
neighbourhoods that respond to geography (terrain, rivers, coast) and to planning preferences?*

> **Novelty claims are narrow.** Closely related published work exists (e.g. Neural Turtle Graphics, GlobalMapper,
> Text2City, CityDreamer, constrained or look-ahead road generation, tensor-field street modelling, and learned style
> conditioning). Any claim is limited to specific combinations and their matched evaluation, and is conditional on the
> literature listed as unread: see [`docs/M14_LITERATURE_AND_NOVELTY.md`](docs/M14_LITERATURE_AND_NOVELTY.md) and
> [`docs/M15_LITERATURE.md`](docs/M15_LITERATURE.md).

**Reviewers: start at [`docs/OVERVIEW.md`](docs/OVERVIEW.md)** (names, code map, data sets, reproduction) and
[`scripts/README.md`](scripts/README.md) (every command).

## Pipeline

```
OpenStreetMap extracts ─┐
                        ├─► 512 m tiles: street graphs, buildings, parcels, green, water, elevation (4 m grid)
Elevation models (DEM) ─┘                                    │
                                                             ▼
          terrain-aware street-graph generator (CNN encoder + GRU decoder, mixture-density steps)
                     + constrained sampling (hard feasibility rules, learned potentials, look-ahead, SMC)
                                                             │
                                                             ▼
          procedural blocks → parcels → buildings (heights, roofs, façades) → sidewalks, trees, bridges
                                                             │
                                                             ▼
                 watertight meshes → Blender renders + GLB export → Godot 4 walk / fly viewer
```

| Generated streets on the terrain (mountain pass) | The same city in 3D |
|---|---|
| ![Elevation map with contours and generated streets](docs/images/mountain_pass_elevation.jpg) | ![Blender render of the same city](docs/images/mountain_pass_3d.jpg) |

## Data

* **~600 tiles of 512 m × 512 m** from 9 cities in Spain (Barcelona, Madrid, Valencia), the United States (New York,
  Chicago, Los Angeles) and Japan (Tokyo, Osaka, Nagoya), drawn by stratified sampling on satellite-derived built-up
  density (GHSL), not on OSM itself.
* **Spatial splits.** 3 km blocks are assigned whole to train / validation / test, with a 1 km buffer between splits.
  Test tile IDs are fingerprinted (SHA-256) in the test suite, so a changed split fails the tests.
* **Elevation.** Spain: IGN MDT05 (5 m, LiDAR). US: USGS 3DEP (1 m, LiDAR). Resampled to the 4 m tile grid with
  native-pixel alignment. Japan has no elevation yet: the GSI licence terms for research use are unresolved.
* **Unseen-city generalisation set.** 100 tiles from San Francisco, Girona and Manresa, never used for training or
  selection. San Diego tiles serve the same purpose in Milestone 12.
* **Later evaluation sets.** GEN2 (Alcoi, Tarragona, Santa Barbara, Sacramento; Milestone 14) and a real-city pilot
  of 120 windows in Girona, Manresa, Busan, Daejeon, Arequipa and Cusco with Copernicus GLO-30 elevation (Milestone
  15). Held-out metros for M15 are declared in [`configs/m15_benchmark/`](configs/m15_benchmark/) and not built.
* **Reproducible.** All OSM data comes from dated Geofabrik extracts (one replication timestamp) clipped locally with
  `osmium`; nothing depends on live API state.

## Results by milestone

Each milestone has a design document, a pre-registered evaluation protocol where applicable, and a results document
in [`docs/`](docs/). Negative results are reported as such.

| # | Milestone | Outcome |
|---|---|---|
| 1 | OSM → ML-ready `(3, 128, 128)` raster (Barcelona) | Done |
| 2 | Multi-city dataset: Spain, US, Japan (135 tiles, 9 cities) | Done; quality flags and caveats in [quality reports](outputs/m2/quality/) |
| 3 / 3b | Convolutional VAE baseline; +468 training tiles, spatial latent, road-aware loss | Road IoU on reconstruction 0.05 → 0.82; *generated* layouts not realistic ([M3](docs/MILESTONE_3.md), [M3b](docs/MILESTONE_3B.md)) |
| — | Topology-aware loss (soft-clDice) | No robust connectivity gain; the bottleneck is the prior ([report](docs/ROAD_TOPOLOGY_EXPERIMENT.md)) |
| 4 | Learned autoregressive latent prior (Gated PixelCNN) | Fragmentation roughly halved, diversity kept; target not met ([M4](docs/MILESTONE_4.md)) |
| 5 | Street-graph generator inspired by Neural Turtle Graphics | Connected by construction, no memorisation; street structure not yet realistic ([M5](docs/MILESTONE_5.md)) |
| 6 | Hybrid neural-procedural generation (roads → buildings → green) | Valid buildings and green exported for 3D; country differences lost ([M6](docs/MILESTONE_6.md)) |
| 7 | Hard constraints and street-frontage building patterns | No overlaps or buildings on roads; rows and setbacks closer to real ([M7](docs/MILESTONE_7.md)) |
| 8 | Parcel-aware generation | Parcels fix building alignment; pre-registered criteria not met ([M8](docs/MILESTONE_8.md)) |
| 9 | Tidy subdivision, green zoning, template building shapes | 0 clipped buildings (vs 8,083); too many empty lots; criteria not met ([M9](docs/MILESTONE_9.md)) |
| 10 | Hierarchical street and block generation | Context-noise training halves the street-realism score (1.23 → 0.50); junction-angle criterion still failed ([M10](docs/MILESTONE_10.md)) |
| 11 | Procedural 3D cities: Blender rendering, Godot viewer | 2,823 buildings, all watertight; GLB scenes walkable in Godot ([M11](docs/MILESTONE_11.md)) |
| 12 | Terrain-aware street-graph generator | Terrain fit improves strongly over a terrain-blind model, but part of the gain is street traces in the DEM; a low-pass control keeps about three quarters of it ([M12](docs/MILESTONE_12.md), [results](docs/M12_RESULTS.md)) |
| 13 | Terrain-constrained sampling and look-ahead (SMC, beam, energy-guided) | **Negative result:** gains vanish under leakage controls and density matching. Hard constraints remove all unbridged water crossings and 90 % of spurious bridges ([M13](docs/MILESTONE_13.md), [report](outputs/m13/FINAL_REPORT.md)) |
| 14 | Network-aware inference (dead-end / island potentials, look-ahead, SMC) | Connectivity: unreachable same-land pairs down about 70 % on four unseen cities, realism and diversity kept; adaptive look-ahead no better than random (negative) ([M14 review](docs/M14_FINAL_REVIEW.md), [report](outputs/m14/REPORT.md), [reviewer summary](docs/M14_REVIEWER_SUMMARY.md)) |
| 15 | Optional style guidance (grid, organic, radial, cul-de-sac) on the M13 / M14 samplers | **Pilot:** style control works on flat terrain (grid, radial, organic) but is not retained on terrain within the pre-registered margin; terrain exposure is driven by terrain conditioning; NA-fixed's connectivity gain persists with style on real windows ([results and readiness](docs/M15_RESULTS_AND_READINESS.md), [report](outputs/m15/REPORT.md)) |
| 16 | Style-aware proposals and topology rules on the frozen network; pinned terrain pack of named sites (KAIST, Seoul, Madrid, El Escorial) | Confirmatory evaluation on fresh synthetic sites ([method](docs/M16_METHOD.md), [report](outputs/m16/REPORT.md)) |
| 17 | Excess close junctions: diagnosis and online junction reuse | Excess is mostly junction density; online reuse cuts it for styled generation (organic −0.15, radial −0.10, CIs exclude 0), only directionally for the base samplers; post-hoc cleanup over-corrects ([results](docs/M17_RESULTS.md)) |
| 18 | The strongest defensible paper claim (**in progress**) | M14 result reproduced from stored runs; street distributions vs real; real-city terrain study; leakage-control validation; literature and baselines ([log](docs/M18_LOG.md), [plan](docs/M18_PLAN.md), [audit](docs/M18_AUDIT.md)) |

All Milestone 12–18 numbers come from development data. The held-out test splits have not been evaluated yet.
Milestones 19–21 (whole-town generation, grade-capped connectors, stairs & switchbacks, the pre-registered M20 study):
[`docs/M20_PLAN.md`](docs/M20_PLAN.md), [`docs/M20_LOG.md`](docs/M20_LOG.md), [`docs/M21_ASSESSMENT.md`](docs/M21_ASSESSMENT.md).

## Current work: Milestone 22 (controllable, terrain-aware town generator)

Plan: [`docs/M22_PLAN.md`](docs/M22_PLAN.md). Every decision, with its date and reason: [`docs/M22_LOG.md`](docs/M22_LOG.md).
Runs use [`scripts/m22_runner.py`](scripts/m22_runner.py) (checkpointed jobs, chained stages, core count changeable
while running; stages in [`configs/m22_pipeline.json`](configs/m22_pipeline.json)).

**Current work (29 Dec 2026):** (1) The **all-pairs controls study** finished: only one of the 45 control pairs
interacts beyond seed noise (max drive grade × stairs, on 3 of 11 measures), and six of the eight hard controls hold in
100 % of runs in every pair. It exposed two generator bugs: 20 of 1,920 generations were refused because a main road
went up to 1 point over the drive cap after the graph builder cut it into pieces, and in towns without main roads the
start point could be left off the network (22 of 3,800 runs). Both are fixed (protocol amendment E, before any
development-town run). A labelled rerun of the 48 affected generations (16 unaffected ones checked identical) gives
all 30 towns: the same single coupled pair, and every hard control at 100 % in every pair ("joined to the mains" aside,
which is undefined in towns without main roads). (2) **Baseline tuning** is done (750 runs): Galin P C9, tracer C11, least-cost paths C7, citygen C8; A0 falls
back to its default (each finalist had one empty run, rule D6). No first density sweep covered the training towns'
junction range (P10 26 – P90 148 junctions/km²) except A0's, so four knobs were widened once (knob²), as
pre-registered. All five are now **frozen** (`configs/m22_h2h_frozen_taskA.json`). After widening, least-cost paths
and A0 span the range; Galin P, tracer and citygen still miss one end (citygen stops growing in dense towns). **Ours
also misses the top end** (median 103 junctions/km² at ×2), so the densest towns are compared at our ×2 setting,
flagged. (3) Gu 2024 reproduction: the junction-fed model reproduced (F1 0.727 vs 0.746); the
leak-free model is below published performance (0.094 vs 0.167; labelled, kept in). (4) **Pictures of every frozen
method on the 6 tuning towns** (`outputs/m22/h2h/gallery/`; descriptive, not a test): on matched-density realism,
**ours ranks 5th of 6** there (median 0.52 vs Galin P 0.25; the baselines were tuned on these towns, ours was not).
Most of the gap is one measure: ours has about a third of the real share of links between main roads. **Ours now gets the same tuning
budget** (amendment H, authorised 29 Dec: 12 settings incl. street-shape controls and main-road settings). The composite's median ignores each method's two worst measures (Galin P's jagged streets: sharp bends 8–11× real), and its main-to-main measure rewards fragmented main roads; whether to add secondary scores is open. **Ours re-tuned and frozen** (29 Dec): the minimum-block control (C4) won; matched-density mean 0.35 on the tuning towns (frozen generator 0.54; best baseline, Galin P, 0.30); its density range still misses the dense end after one widening (up to 96 junctions/km² vs 148). (5) **Remaining Task A methods:** rule infill (ours' main
roads + M21's rule-based local streets), the Emilien-style hierarchy (M21's procedural hierarchy, ported) and NTG-style
(terrain-blind turtle, fine-tuned on folds 1–4) are built, smoke-tested on two non-tuning towns and declared (protocol
amendment F) before any tuning. Rule infill (default setting, flagged) and Emilien-style (C7) are tuned and frozen; both stay far below the dense end (up to 32 and 41 junctions/km²). NTG-style trained (stopped by patience, epoch 21 best, 7.7 h), **passed its sanity check** (lower likelihood loss than its pretrained start on 3 training towns; street-like samples, though with no inputs it draws the same graph in every town), was tuned (winner C11: 4-particle sampling with dead-end / island penalties) and is **frozen**; it spans the training towns' density range without widening. Nine Task A methods are now frozen. **Gu 2024** (amendment G) **failed its first sanity check** (scribble instead of streets; its training had stopped at 10 of its published 50 epochs). The resumed training (G2) then diverged at epoch 13 under Gu's own recipe (constant learning rate 1e-3, no gradient clipping). Amendment G3 restarted it from pretraining with gradient clipping as the declared last attempt; it **diverged again at epoch 3**, so Gu is **reported as failing the sanity check and left out** (36 GPU-hours in all). All Task A methods are now settled; the **development-town run is complete** (30 fold-0 towns, 10 method settings × 5 densities; 1,484 of 1,500 runs succeeded in 14.8 h; the 16 failures are all least-cost paths finding no path at the sparsest settings, handled by the registered nearest-density rule, and no town is dropped). Before running the analysis, three extra secondary scores were added (protocol amendment I: the mean and the worst of the six measures, and a corrected main-to-main measure that doesn't reward broken-up main roads); the registered score stays primary. **Development result (negative): ours is not better than any of the 8 baselines on the registered score** (no contrast passes Holm; ours ranks 7th of 9 by median, 0.477), and least-cost paths beats ours on the mean and worst-measure scores. Ours' main weakness is too few local streets joining two different main roads (about 2.2× too few), then blocks per junction; it is among the best on street-link length and big-block share. Details in `docs/M22_LOG.md`. A stand-alone walking folder for sharing the 3D towns (Mac + Windows apps with a town menu, no Godot needed, and a 16-page photo book PDF of the seven towns) is built by `godot/friends_build/build.sh`.
Figures: `outputs/m22/factorial/summary/` (all-pairs maps; post hoc: `outputs/m22/factorial_posthoc/summary/`), `outputs/m22/shape/test/`; see the [log](docs/M22_LOG.md).

**Target generator:** main roads first (learned routing cost, exact router under the maximum drivable grade) →
ordinary streets grown from them (base neural generator, class mix repaired) with a paintable density map →
grade-capped connectors and stairs & switchbacks → a guarantee pass (every street typed drivable is drivable and
connected). API: `generate(terrain, region, start_points, connect_to, density, max_drive_grade, max_path_grade,
stairs_allowed, guarantee_drivable, seed)`.

| Stage | What | Status |
|---|---|---|
| E0 | Why the whole-town generator labels most streets pedestrian-type | Done: the dead-end penalty and the free pedestrian class; no arm gives a usable street layer ([log](docs/M22_LOG.md)) |
| E1 | More training towns (same seeded walk as M20) | Done: 5,000 candidates, 168 accepted results; strict rule stops at 26 + 25 E1 towns (East Asia cannot supply its next town), amendment B (post hoc) gives 26 + 94 E1 towns; 0 excluded by map completeness |
| E2 | Learned main-road cost vs hand cost | Done 4 Dec. Negative: primary (140 towns) learned − hand = −0.004, 95 % CI [−0.009, +0.001], inconclusive; strict (60 towns) −0.007 [−0.014, −0.001], failure. Learned routes are 99.8 % identical to hand routes. Hand cost is kept; no claim of learned main roads |
| E2b (exploratory) | Learned main-road cost without the hand rule | Done (5 Dec; logged 19 Dec). Clearly worse: no-hand − hand = −0.056 [−0.071, −0.041], worse in 99 of 140 towns. It learns a much weaker slope penalty (×1.4 at 10 % vs hand ×2.4). Supports the hand rule |
| Local-street retraining (fixed main roads) | Street model retrained to fill between given main roads | Done 19 Dec, read 22 Dec. Retrained vs old: mixed (junction error 0.77 → 0.58, main-to-main link error 0.51 → 0.60); + block closure: better (0.52, 0.42). The old model over-builds, the retrained one under-builds; drive grade 100 % in all arms |
| E3 prep | Hierarchical generator: main roads routed first (hand cost × valley / coast / built-up preference, 32-neighbour grid, grade-checked smoothing, Steiner tree + loops over start points, connect_to and built-up targets), local streets by the base generator around the fixed mains (classes 0, 1, 3 masked, guided by built-up density, grade and crowding, no training), guarantee pass (reroute steep streets under the cap, stairs only where needed, grade-capped connectors, hard final grade validator) (`scripts/m22_hier.py`) | v2 smoke test (6 train-H towns × 2 seeds, 19 Dec): drivable grade within cap 100 % in 12 / 12 runs, path share 1.5–6 % (was ~18 %), one connected network; junction density still off both ways (median error 62 junctions/km²). Retraining not launched (trigger read on E3) |
| E3 prep: local-street retraining | Retrain the local-street model to fill in streets between FIXED main roads (`scripts/m22_local_train.py`, TNgL_s0 = TNg_s0 fine-tuned; real mains drawn first, never targets; added built-up input channel; 141 E2 towns split by town: 111 train / 30 validation). Arms on the 30 validation towns: v6, retrained, retrained + block closure (dead ends joined by grade-capped connectors when that closes a block); new measures main-to-main link share and blocks/km² (`scripts/m22_v7_compare.py`) | Protocol and readings committed before code (19 Dec). Training running on the lab server (GPU 0, ~16 min/epoch, ≤ 30 epochs); evaluation (smoke v7) runs when it ends |
| Walking-town setting (demo control) | `mode="walking"`: cars guaranteed only on the main roads; local streets kept as paths ≤ 35 % (stairs above 20 %), deleted only above the path cap; every piece reachable on foot (walking-capped connectors); pedestrian measures (path km/km², stairs share, path grade compliance) | Done 23 Dec (Machu Picchu, final checkpoint, seeds 1–3). Car mode bit-identical. Ellipse: paths 0.2 → 8.4 km/km² (real 5.1) but along contours, few blocks; ridge still nearly empty (local stage grows little inside 0.21 km²). E3 tests it like other controls |
| E3 | Test of all developer controls (amendment A: v2 mains + TNgL + block closure, 50 + 21 towns, seeds 1–2, 1,430 jobs) | Done 23 Dec: 1,426 / 1,430 jobs (4 refused by the hard grade validator, 12.1 % edge). Drive / path grade caps, stairs off, connection to the mains, connect_to, walking, same-seed repeat 100 %. Start on the network 97.6 % and region 97.2 %: the guarantee pass empties 4 towns (bug) → reading failure. Density ×0.5 / ×2 / split follows (94 / 98 / 85 %). Realism: junctions and dead ends within the real IQR; blocks and main-to-main links too few; steep share 1.3 % vs 29 % real |
| E3 bug fix (post hoc) | Towns with no main roads were emptied by the guarantee pass; the start point now seeds the network there | Done 28 Dec: 185 / 185 results of the 67 unaffected towns identical; start on the network and region 100 % (labelled post hoc; the pre-registered readings stay "failure"); side effect: "connected to the mains" 97.7 % in towns that have no main roads |
| Street-shape controls | Max bend angle (60°, penalty inside the model's step choice), switchbacks (legs ≥ 40 m), minimum block size (2,500 m², tiny blocks opened by removing a local street); frozen on the KAIST dev site, tested on the 71 E3 towns | Done 28 Dec. Sharp bends −68 % (partial), blocks ≥ 2,500 m² 79 % (fails 95 %; 94 % where a block can be opened), street km 0.73 × controls off (**fails** the ≥ 0.75 "no harm" rule), dead-end share doubles. Exploratory extra-candidates variant: same result (km 0.73). Opt-in, default off; not used in the comparison |
| All-pairs controls study | 2^(10−3) resolution-V factorial over 10 car-mode controls: every main effect and all 45 pairwise interactions; 30 development towns, seed 1 | Done 29 Dec (26 complete towns; 20 of 1,920 generations refused by the main-road check). Coupled (Holm p < 0.05 and above seed noise): only max drive grade × stairs, on 3 of 11 measures; the composite realism has no coupled pair. Hard controls: grade caps, stairs off, region, connect_to, one piece 100 % in every pair; start on the network 99.6 % and joined to the mains 99.0 %, all in 2 towns without main roads. Two generator bugs found and fixed (amendment E); labelled rerun (all 30 towns): same coupled pair, every hard control 100 % (joined-to-mains aside: undefined without main roads) |
| Head-to-head comparison | Same towns, same inputs: Task A (town from scratch) and Task B (local streets between real main roads) against procedural, least-cost, P&M, tensor-field, NTG-style and learned raster baselines; Holm-corrected contrasts | Protocol signed 28 Dec; Fang 2022 and Gu 2024 code reviewed (not reproducible as released, junction leak); amendment B2 binding (GPU use approved 28 Dec); shared vectoriser chosen on 5 tuning towns (closing 2 px, Douglas–Peucker 4 m; clean round-trip error 0.14); Task A runner built and smoke-tested on one tuning town (no comparison read); R / Node installed on the lab server (citygen reproduces the Mac result exactly); Gu 2024 reproduction on its Chicago data done: the junction-fed model 5 reproduced (F1 0.727 vs 0.746), the leak-free model 4 below published performance (0.094 vs 0.167; labelled, kept in); vectoriser re-check unchanged; amendment D (reviewed): baseline inputs per published design, 12 tuning configurations per baseline, two-stage matched-density selection, junction-graph main-road rule, failure rules, KAIST replaced by a 6th training town; baseline tuning done (750 runs; seed noise often exceeds the margins between settings): Galin P C9, tracer C11, least-cost paths C7, citygen C8, A0 default (D6); density knobs widened once (knob²) where the sweep missed the training towns' junction range (26–148 junctions/km²); five baselines frozen 29 Dec (least-cost paths and A0 span the range, Galin P, tracer, citygen miss one end; ours misses the top end too); pictures of all frozen methods on the tuning towns (descriptive): ours 5th of 6 on matched-density realism there, mostly from too few links between main roads; rule infill, Emilien-style and NTG-style built and declared (amendment F, 29 Dec; tuning started), Gu 2024 declared (amendment G) and retraining on the GPUs; development set = E2 fold 0 (no overlap with earlier cities, nearest 326 km); sealed confirmation set drawn 28 Dec by amendment C (rule committed first): 33 hill towns, 19 one-degree blocks, list sha256 6b3cfc91… |
| E4 | Automatic realism test (always density-matched) | Planned |
| E5 | Model size | Planned |
| E6 | Confirmation on the sealed set hold-H2 (drawn after M20's hold-H walk) | Planned |

**Data rules in force** (each fixed and committed before it was applied; details and disclosure text in the log):

| Rule | What it says | Since |
|---|---|---|
| Scope | Small hill towns and small cities: GHSL dense urban clusters / urban centres (≥ 1,500 people/km², ≥ 5,000 people); all have < 3 km² built up. Dispersed hamlets and big cities are outside the data and the claims | 3 Dec |
| Eligibility | M20's frozen rule: built-up-weighted median slope of the town outline ≥ 12 % (bands A/B split at 20 %) | M20 |
| Map completeness | Exclude a town whose vehicular street km per km² of GHSL built-up surface is below the minimum over the 26 M20 train-H towns (threshold 40.3; 0 E1 towns excluded); results reported with and without | 3 Dec |
| Region rotation | Towns taken in strict round robin over region × size strata (no region dominates by walk order) | M20 |
| Rotation amendment B (post hoc) | A stratum that cannot supply its next town drops out of the rotation instead of stopping the walk; decided after seeing the strict stop at 51; E2 reported on both lists (primary: amended, sensitivity: strict) | 4 Dec |
| Countries | No cap; sensitivity runs with ≤ 20 % weight per country and leave-one-country-out (Brazil, Italy) | 3 Dec |
| Flat towns | 5 hill : 1 flat (21 M20 flat towns; PI's decision, the committee proposed 3:1); results per slope band | 4 Dec |
| Slope descriptions | Street grade sampled every 10 m (no up/down cancelling), slope inside the street envelope: **reporting and grouping only**, never a filter, input or road | 4 Dec |
| Density coverage | Counts per density × slope cell before E3; no claim for a cell with < 15 towns (primary set: only low/mid/high density × band A and high density × flat reach 15) | 3 Dec |
| OSM source | Overpass (pin 2026-11-27) until 3 Dec, then Geofabrik extracts (8 / 8 towns identical in the equivalence check); snapshot date recorded per town | 3 Dec |
| Main-road inputs | Main roads use terrain, water and GHSL built-up only; the one use of real streets is the smoke-only connect_to (real main roads crossing the crop border), flagged in every record | 5 Dec |
| Grade measure | One declared measure for every drive-grade check: 8 m terrain (2 × 2 mean of 4 m), bilinear, max over 1 m sub-steps; a main edge over the cap fails the job. Main-road shortcuts are checked as the graph builder cuts them (≤ 30 m pieces; amendment E, 29 Dec) | 19 Dec |
| Local-street training split | Local-street retraining uses only the frozen E2 towns (train-H, E1 primary, flat); validation = E2 fold 0 (30 towns), no town in both; the model never generates main roads (they are its given input) | 19 Dec |
| Local-street readings | Retrained counts as better than v6 only if the median relative error on junctions/km² AND on main-to-main link share both fall on the 30 validation towns; block closure judged the same way against the retrained arm; fixed before training | 19 Dec |
| Walking mode | Default is car mode (unchanged, checked bit-identical); in walking mode drive-grade measures cover mains + kept streets only, and stairs are marked by one rule (declared path grade > 20 %) on every panel, real included | 22 Dec |
| Shape-control test | Readings (bend reduction, block share, no harm ≥ 0.75 street km and every hard control 100 %) and predictions fixed before the 71 test towns ran; dev-site values disclosed as set on KAIST | 28 Dec |
| Comparison towns | Development results on E2 fold 0 only; a "better than" claim only on the sealed confirmation set (amendment C: the 74 E1 towns refused only by the block cap → completeness, ≥ 4 km from training / tuning towns, ≥ 50 km from used cities, ≤ 2 per block → 33 towns), run once after every arm is frozen; it shares regions with training (not a spatial-generalisation test) | 28 Dec |
| Comparison repair pass | Every Task A arm also goes through one shared pass (our guarantee pass + block closure); every arm enters with its main roads (native, or the class rule for class-less output) and only the largest connected main-road network under the cap stays fixed; other arms' streets are re-cut into ~25 m pieces (original points only) before the pass, ours enters exactly as in E3; the pass on raw output is a secondary result | 28 Dec |
| Class-less output | Arms without road classes get main roads = the street segments (junction to junction) with the highest length-weighted betweenness, up to the tuning towns' median real main share (0.198), right after generation | 28 Dec |
| Baseline inputs and tuning | An arm uses an input natively only where its published design has a mechanism for it (cap: Galin P, least-cost paths, citygen; built-up: citygen, least-cost paths; start point: all procedural arms); 12 configurations per arm incl. its default, chosen on 6 training towns by the composite at matched density (two stages); one knob widening allowed if the sweep misses the training towns' junction range (read as: median over the 6 towns at the lowest setting ≤ P10 and at the highest ≥ P90 of the 111 training towns; fixed 29 Dec before computing); no development-town run before every arm is frozen | 28 Dec |
| External code | Third-party code is read in full before running, run for evaluation only, never redistributed (no licence); weights loaded with the safe loader | 28 Dec |
| Sealed data | Nothing in M22 reads hold-H, study-H, dev-H P2, the M12 test split or the M15 / M17 held-out metros | 2 Dec |

**Known weaknesses (to be stated in the paper):**
* two countries (Brazil, Italy) make up 34 % of the 94 E1 towns of the primary list, and East Asia is nearly missing (4 E1 towns, all before the strict stop): its OSM mapping is incomplete, so its stratum ran out of usable candidates and stopped the strict walk;
* the rotation rule was amended after seeing the walk's outcome (amendment B); E2 is reported on both the amended and the strict list;
* E2 was negative: the learned cost barely moved from the hand cost. 18 % of real main-road length is steeper than the 12 % cap on the 30 m DEM and cannot be routed at all; on reachable roads the hand cost beats a straight line (0.68 vs 0.61), on all roads it does not (0.59 vs 0.61);
* one E2 eval town (DUC_21096) failed (terrain patch too small for a gradient) and is missing from the primary analysis;
* the amended walk's density × slope cells are thin: no band-B cell and only one flat cell reaches 15 towns;
* only vehicular streets are in the data, so footway alleys and stairs are not learned from real towns;
* 30 m terrain smooths street grades, and the street–terrain alignment check had no power per town at that resolution;
* some rules were written after inspecting training maps (disclosed in the log);
* hierarchical generator (v2 smoke test, 6 towns): on the declared 8 m grade measure 42–49 % of real street length reads above 12 %, so the cap removes or reroutes far more than reality needs; junction density misses both ways (2.4–2.8× over or under, one collapse) with large seed-to-seed variance; mains switch back on steep hill sides and are heavier than real in rural towns; local streets sometimes run parallel to mains; the guarantee forces one network where real crops have 3–10 pieces; guide weights were set while looking at the smoke towns;
* walking-town setting (demo, Machu Picchu): it stops the grade rule from deleting slopes, but the learned local stage proposes few streets inside small limits and its paths run along contours (14 % stairs vs real 60 %), so the result is not yet a convincing walking town; the 20 % stairs threshold was set by hand;
* E3 (23 Dec): the guarantee pass can delete all local streets in a town (4 of 71 towns), so the start / region controls fail; the generator is much flatter than real towns (1.3 % vs 29 % of length over 12 %); only 11 of the 50 towns unseen in training.
* street-shape controls (28 Dec): they cost about a quarter of the streets on the test towns (flat towns 0.56 ×) and double the dead-end share; the KAIST dev site (a dense city) did not show this, so the dev site was not representative;
* all-pairs study (29 Dec): drive grade × stairs interact; 1 % of generations were refused by the main-road check before the amendment-E fix; the 1 m-step grade measure can miss short steep stretches at 8 m cell borders (up to about 2 points on the bilinear surface), so the cap is a cap on that declared measure;
* density range (29 Dec): at its densest setting ours reaches a median 103 junctions/km², below the training towns' P90 (148), so the densest towns are compared at our ×2 setting; three baselines also miss one end after widening;
* baseline tuning (29 Dec): A0 enters with its default settings (rule D6 disqualified its three finalists for one empty run each); citygen stops growing before its target length in 4 of 6 tuning towns, so its density knob has little range there;
* local-street retraining (19 Dec): was started before the E3 trigger was read (user decision); its validation towns are training-pool towns (development numbers, no paper claim); the block-closure parameters (150 m radius, 200 m connector, 3× detour) were set by hand, not tuned.

## Generated towns

Street networks from the learned terrain-aware generator, built into 3D Latin-style towns and rendered in Blender
(`themes/latin_caribbean/`). Left: a town on the KAIST campus terrain (Daejeon). Right: a desert town in the Petra
basin (Jordan), on the NA-fixed streets of the Petra site benchmark.

| KAIST campus terrain | Petra basin, Jordan |
|---|---|
| ![KAIST town at golden hour](docs/images/kaist_golden_hour.jpg) | ![Petra town from a drone](docs/images/petra_golden_drone.jpg) |
| ![KAIST town from a drone](docs/images/kaist_drone.jpg) | ![Petra street at dusk](docs/images/petra_street_dusk.jpg) |

## Latest analysis (Milestone 18, development data)

**How real streets adapt to terrain** (580 real tiles with LiDAR, 2,147 km of streets). On land steeper than 30 %,
real streets are about 5× flatter than the land, follow the contours, and are built far less densely.

![Real-city terrain study](docs/images/m18_real_terrain.jpg)

**Generated vs real street distributions** on 95 fresh-city tiles (grey = real, blue = model).
* Matched: grade bulk, link length, block area (NA-SMC, M13-SMC).
* Not matched: block shape (generated blocks are less square), junction spacing (too close), and the steep-grade tail
  (about 2× the real share above 20 %).

![Distributions per model](docs/images/m18_distributions.jpg)

**Is the street-erased terrain a valid leakage control?** Only partly.
* About half of its effect is street-bed leakage and half is lost terrain information.
* A probe network can still locate the erased corridors.

![Leakage-control validation](docs/images/m18_erasure.jpg)

## Installation (macOS, Apple Silicon)

Requires Python 3.11 or 3.12, Git and Homebrew. All tools are free.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev,ml]"      # ml = PyTorch (MPS on Apple Silicon, CPU fallback)
brew install osmium-tool        # clips tiles from OSM extracts
```

Optional, for 3D: [Blender](https://www.blender.org/) (5.x, expected at `/Applications/Blender.app` or in the
`BLENDER` environment variable) and [Godot 4](https://godotengine.org/) for the interactive viewer.

## Quick start

```bash
python -m pytest -q                                   # 238 tests, no internet needed; data tests skip if data is absent

# Build the six demo cities (flat, hills, steep, river, mountain pass, coast) with the selected sampler and the
# standard baseline: street generation -> buildings -> Blender renders -> GLB (needs trained models and Blender)
bash scripts/m13_demo_cities.sh                       # -> outputs/m12/cities/m12_<terrain>_TN_s0_tc-{energy,standard}_s2041/

# Walk through it in Godot (absolute paths: --path changes the working directory)
GODOT=/Applications/Godot.app/Contents/MacOS/Godot
C="$PWD/outputs/m12/cities/m12_mountain_pass0_TN_s0_tc-energy_s2041"
$GODOT --path godot/viewer -- --glb "$C/scene.glb" --viewer "$C/viewer.json"

# Aerial elevation maps (hypsometric tint, hillshade, contours) of the demo cities
python scripts/m13_elevation_maps.py
```

Reproducing Milestone 13 end to end (training, selection, confirmatory tiers, ablations, report) uses an unattended,
resumable runner:

```bash
python scripts/m13_run_all.py start --config configs/m13_full.toml --caffeinate
python scripts/m13_run_all.py status
python scripts/m13_report.py                           # -> outputs/m13/FINAL_REPORT.md and figures
```

Data preparation and the commands of earlier milestones are listed in each `docs/MILESTONE_*.md` and in the
collapsed section below.

## Repository layout

```
src/urbanmorph/
  data/, sampling/, splits/, quality/   OSM and GHSL processing, stratified sampling, spatial splits, quality flags
  preprocessing/, metrics/              rasterisation, morphology metrics
  graphs/                               street-graph sequences, generation loop, terrain metrics,
                                        constrained sampler (tc_sampler.py), potentials, repair
  terrain/                              heightfields, hydrology, road feasibility (grades, water, structures)
  models/                               VAE, PixelCNN prior, GraphTurtle / TerrainGraphTurtle, checkpointing
  layout/                               blocks, parcels, building placement
  city3d/                               city format, meshes, façades, terrain mesh, validation, scene assembly
  visualization/                        figures
scripts/                                one entry point per step, prefixed by milestone (m2_…, m12_…, m13_…)
configs/                                every experiment parameter (TOML / JSON); hashes stored with outputs
blender/, godot/viewer/                 Blender scene script and the Godot 4 viewer project
docs/                                   design documents, protocols, results, literature reviews, manuscript draft
tests/                                  unit tests with exact synthetic values + split-integrity checks
```

<details>
<summary><b>Data representation and Milestone 1–3b commands</b></summary>

### Raster representation (Milestones 1–4)

One sample is a **512 m × 512 m** tile in the city's UTM zone, rasterised to **128 × 128 px (4 m/px)** as `uint8`:

| Channel | Meaning | Source (OSM tags) |
|---|---|---|
| 0 | Roads | `highway` ∈ motorway…residential (+ `_link`), living_street, pedestrian: centerlines buffered by estimated width, plus road areas |
| 1 | Buildings | any `building=*` except `building=no` |
| 2 | Green spaces | `leisure` park/garden/…, `landuse` grass/forest/…, `natural` wood/scrub/… |

The channels are independent masks; a pixel is 1 when its centre lies inside a polygon of that layer. From Milestone 5
on, streets are vector graphs and buildings are polygons.

**Caveats.** 77 % of Japanese road segments use class-default widths (7–8 m) where many real streets are about 4 m,
so raster road coverage is inflated in Japan. 18 of the 135 pilot tiles are flagged for incomplete building mapping
(mostly container ports). The study is restricted to well-mapped cities (median OSM/GHSL building coverage ≥ 0.5),
which are mostly in high-income countries.

### Milestone 1 (single Barcelona tile)

```bash
python scripts/download_osm.py            # Overpass download, cached in data/raw/
python scripts/build_raster.py            # -> data/processed/barcelona_eixample_001.{npy,json}
python scripts/visualize.py               # -> outputs/figures/
```

### Milestone 2 (multi-city dataset)

```bash
# A. Sampling plan: city boundaries (9 Nominatim requests) + GHSL tiles (~135 MB, JRC), no OSM
python scripts/m2_plan_sampling.py --calibrate   # first time: freezes density thresholds in configs/m2_pilot.toml
python scripts/m2_plan_sampling.py               # later runs: deterministic

# B. OSM data: download 9 dated Geofabrik extracts once (~3.4 GB), then clip tiles locally
mkdir -p data/raw/osm_extracts && cd data/raw/osm_extracts
for r in europe/spain/cataluna europe/spain/madrid europe/spain/valencia \
         north-america/us/new-york north-america/us/illinois north-america/us/california/socal \
         asia/japan/kanto asia/japan/kansai asia/japan/chubu; do
  f=$(echo $r | tr / _)-latest.osm.pbf
  curl -L -o "$f" "https://download.geofabrik.de/$r-latest.osm.pbf"
  curl -L -o "$f.md5" "https://download.geofabrik.de/$r-latest.osm.pbf.md5"
done
cd ../../..
python scripts/m2_download.py                    # ~2 s per tile, no network

# C. Process, quality-check, split (offline)
python scripts/m2_build_dataset.py

# D. Exploratory comparison and interactive explorer
python scripts/m2_analysis.py
python scripts/m2_explorer.py
```

`latest` extracts change daily; check `snapshot.osm_replication_timestamp` in each tile's `download_info.json`. To
reproduce this dataset exactly, keep the extracts or the per-tile cache in `data/raw/osm/`.

```python
from urbanmorph.data.m2_dataset import load_index, load_m2_sample
index = load_index()
train = index[(index.in_dataset) & (index.split == "train")]
layout, meta = load_m2_sample(train.sample_id.iloc[0], index)   # validated (3,128,128) uint8 + metadata
```

### Milestones 3 and 3b (VAE baseline, controlled experiments)

```bash
python scripts/m3_train.py --smoke               # 2-epoch smoke test
python scripts/m3_sweep.py                       # VAE z{16,32} x beta{0.1,0.5,1} + AE baselines
python scripts/m3_evaluate.py --vae vae_z32_b0.5 --ae ae_z32
python scripts/m3b_expansion_plan.py --write --per-city 60 --spacing 1024   # +468 train-only tiles
python scripts/m3b_experiments.py
```

</details>

## Data attribution

* Map data © [OpenStreetMap contributors](https://www.openstreetmap.org/copyright), ODbL 1.0, via
  [Geofabrik](https://download.geofabrik.de/) extracts and the Overpass API.
* Built-up surface: GHS-BUILT-S R2023A, European Commission JRC (Pesaresi & Politis 2023), CC BY 4.0.
* Elevation, Spain: MDT05 © Instituto Geográfico Nacional (IGN), CC BY 4.0 (scne.es).
* Elevation, United States: USGS 3D Elevation Program (3DEP), public domain; courtesy of the U.S. Geological Survey.

Raw elevation and OSM files are not redistributed (git-ignored). Derived arrays and figures inherit the attribution
requirements above.

## Note for iCloud-synced folders

If the project lives in an iCloud-synced folder, macOS marks files inside `.venv/` as hidden, and Python 3.12 then
ignores the editable-install `.pth` file. The scripts and pytest add `src/` to the import path themselves; in
notebooks, either `pip install .` or move the project out of the synced folder.
