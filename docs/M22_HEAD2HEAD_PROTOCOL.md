# M22 head-to-head comparison: protocol (DRAFT, 28 Dec 2026)

Status: **draft, written before any comparison model is run on any town.** It becomes binding after committee sign-off
(no blocking objection) and is then committed; every later change is a dated amendment in `docs/M22_LOG.md`.
Decided by the chair on the user's instruction ("make the decision to make the study more rigorous and stronger in
comparison to the frontier models similar to ours"; 28 Dec 2026).

## 1. Question

On the same real hill towns, with the same inputs and the same hard limits, how does our controllable generator compare
with the closest published generators (learned and procedural) on (a) realism against the real street network at
matched density, (b) obedience to developer controls, and (c) cost? And is the learned local-street model needed at all?

## 2. Two tasks (same towns, same inputs per task)

**Task A: town from scratch.** Inputs: 30 m terrain (GLO-30), water, GHSL built-up share, start point, region
(E0's 2,048 m crop), max drive grade 12 %. No real streets. Arms:
| Arm | Family | Code |
|---|---|---|
| **Ours** | main roads routed under the cap + learned local streets (TNgL final) + guarantee pass + block closure | `scripts/m22_hier.py` |
| Galin-style procedural | Poisson junction seeds + Gabriel graph + slope-cost least-cost routing (Galin 2010/2011) | `src/urbanmorph/graphs/procedural_terrain.py` (Baseline P, M12) |
| Least-cost paths | `leastcostpath` (R, GPL-3), wheeled-transport slope cost between built-up anchors (Galin 2010 family) | `scripts/m18_ext_leastcostpath.R` |
| Parish–Müller L-system | `t-mw/citygen` (MIT), density map from GHSL | `scripts/m18_citygen` |
| Tensor-field tracer | Chen et al. 2008-style streamlines on terrain-aligned fields | `src/urbanmorph/graphs/field_tracer.py` |
| Unconstrained learned | our terrain-conditioned turtle (TNg, M19 A0 sampler), no routed mains, no guarantee | existing |
| Main roads first + rule infill | our routed main roads (same as ours) + rule-based local streets (grid / random walk, M21 X3) + the same pass: the Task A "is the learning needed?" arm | M21 X3 rule-only local stage |
| Emilien-style hierarchy | our implementation of a Galin 2011 / Emilien 2012 hierarchical procedural generator (no released code found for Emilien 2012 or Nishida 2016) | M21 procedural structure generator (`scripts/m21_structure.py`, branch m21-structure) |
| Neural Turtle Graphics (NTG-style) | our reimplementation of NTG (ICCV 2019) without terrain input (M6 GraphTurtle), retrained on our training towns. The official repository (github nv-tlabs/NTG, checked 28 Dec 2026) holds only the project page and paper, no code | `checkpoints/m6` lineage |

**Task B: local streets between given real main roads.** Inputs: terrain, water, built-up share and the **real main
roads** (OSM classes 0–1) of the town. Arms: Ours (TNgL), Fang et al. 2022 (topography-aware GAN, IJGIS; official code
on figshare, no licence stated; retrained on our training towns; raster output vectorised by one fixed skeleton rule),
NTG-style (our reimplementation, retrained, mains drawn first), rule infill on the same mains (grid / random walk: "is the learning needed?"),
tensor-field tracer seeded on the mains, and Gu et al. 2024 (raster diffusion conditioned on elevation, slope, land use
and junctions; code on figshare 10.6084/m9.figshare.24618942, no licence stated; one model trained on all 111 training
towns, while the paper trained one model per city: disclosed). Our NTG-style reimplementation is checked against an
independent unofficial implementation (github Cewein/Neural-Turtle-Graphics, no licence; evaluation only) on the same
training towns; if they disagree materially, both are reported. Before retraining Fang 2022, one result reported in
its paper is reproduced with its own code and data; if the archive contains trained weights, they are run on our towns
as a sensitivity arm.

RoadWeaver (arXiv 2608.11580) is the closest recent learned system but its code is not released (planned after
acceptance) and it targets flat lane-level HD maps; it is cited, not run. HDMapGen: no code. GraphWalker (IJCAI 2025)
builds maps from GPS trajectories (different task); RoBus offers only a pix2pix raster baseline: cited, not run.

## 3. Towns

* **Development evaluation set:** E2 fold 0, the 30 towns never used to *train* TNgL (19 E1, 6 train-H, 5 flat).
  It is **not neutral**: fold 0 selected TNgL's checkpoint (lowest validation NLL), E2 was read on it, and later design
  choices (block closure as the final arm) came after. Results on it are labelled **development results** everywhere;
  they cannot license a "better" claim on their own. Before any run, check and report that no fold-0 town lies in TNg_s0's
  pretraining cities (M18_LOG); any that does is listed and analysed with and without.
* **Confirmation set (the only basis for a "better" claim):** a fresh set drawn **before any comparison run** by the
  committed sha256 rule from the frozen E1 walk's unused candidates (same eligibility, map-completeness and rotation
  rules), sealed (only the list is committed), and run **once** after every arm is frozen. Drawing it needs the user's
  explicit authorisation. hold-H, study-H, dev-H P2, the M12 test split and the M15 / M17 held-out metros stay sealed.
  **The exact draw rule is §11 (amendment C, 28 Dec 2026), which replaces the phrase "unused candidates" above.**
* **Tuning set (all arms, equal budget):** the KAIST / Gung-dong dev site plus 5 training towns drawn by sha256(id) from
  folds 1–4 (list committed before tuning). KAIST is denser than the typical evaluation town; this is disclosed.
* **Training set (learned arms):** folds 1–4 (111 towns), the same for every learned arm; checkpoints chosen by the same
  rule for every learned arm (best fold-0 validation score of the arm's own training objective).

## 4. Fairness rules

1. **Same inputs and crop** for every arm of a task; arms that cannot use an input (e.g. NTG-style has no terrain) get
   it only through the shared pass.
2. **Two modes per arm:** *native* output, and *+ shared pass* = the same m22 guarantee pass (steep edges rerouted under
   the cap or turned into stairs, grade-capped connectors, hard validator) **and the same block closure** for every arm.
   The primary mode is "+ shared pass"; native is reported beside it.
3. **Ours is frozen now:** TNgL final checkpoint, M22 v2 main roads, guarantee pass, block closure **on**, street-shape
   controls **off** (their 71-town test has not run). "Ours + street-shape controls" is a secondary arm, added only with
   values frozen before the comparison starts.
4. **Matched density:** every arm runs at 5 settings of its own density knob (fixed in the tuning phase); measures are
   compared at the real town's junctions/km² by interpolation between the two bracketing settings (M20 D4b rule). A town
   an arm cannot reach **stays in** the paired analysis with the nearest-density run, flagged; the share of such towns
   is reported per arm. Hard-control compliance is computed from actual runs only, never interpolated. Pareto plots
   show the whole sweep.
5. **Equal tuning budget:** at most 12 configurations × 1 seed per arm on the tuning set, one of which is the arm's
   published default; selected by the composite of §5; frozen before any evaluation town is run.
6. **Learned arms, equal training effort:** the same patience-to-plateau rule for every learned arm (stop after 5
   epochs without improvement of the fold-0 validation score, at most 60 epochs), a training budget per arm at least
   the GPU-hours spent on TNg pretraining + TNgL fine-tuning, GPU-hours reported; each retrained baseline must pass a
   sanity check on its own terms (training loss converged; samples on 3 training towns look like streets by its own
   paper's measure) before it enters the comparison; a failure is reported, not hidden.
7. **Seeds:** 2 per town and setting (1, 2); the town is the unit (mean over seeds).
8. **Runtime** on the same server (≤ 8 cores, nice 19), per town, with and without the shared pass.
9. **Manifest:** one row per town × arm × seed × setting with code and checkpoint hashes, released with the results.

## 5. Measures (fixed now)

* **Composite realism score (primary):** the median over the measures below of |log(gen / real)|, each with a stated
  floor added to both gen and real: dead-end link share (floor 0.01), main-to-main link share (0.01), median link length
  (1 m), blocks per junction (0.01), sharp bends per km > 60° (0.5 / km), share of blocks ≥ 2,500 m² (0.01).
  Junctions/km² (matched by construction), street km/km² and blocks/km² (density) and the grade shares over 12 % and
  20 % (they reward breaking the cap) are **not** in the composite and are reported separately. Secondary: the number
  of the six measures on which ours is closer to real than the baseline, with a sign test over towns.
* **Also reported per measure:** all E3 measures, the angle-class bend table, tiny blocks per km², median block area,
  and the M20 D3 suite composite where its inputs exist.
* **Controls:** for each control an arm supports natively or through the shared pass: drive / path grade compliance,
  stairs off, one connected drivable network, start on the network, nothing outside the region, connect_to reached.
* **Cost:** seconds per town; for learned arms, training GPU-hours.

## 6. Primary contrasts

Family (12 contrasts, Holm step-down over them): **C1** ours vs each of the 8 Task A baselines (including main roads
first + rule infill, the Task A "is the learning needed?" arm); **C2** Task B ours vs rule infill on the same real mains;
**C3** Task B ours vs Fang 2022, vs Gu 2024 and vs NTG-style. Statistic: per town, Δ = composite(baseline) − composite(ours), "+ shared pass" mode, at matched density;
paired bootstrap over towns (10,000 resamples) for the 95 % CI; two-sided bootstrap p = 2·min(P*(Δ ≤ 0), P*(Δ ≥ 0));
Holm step-down at α = 0.05 on those p-values. Readings: "ours better" if Holm-significant with Δ > 0; "ours worse" if
Holm-significant with Δ < 0; else "no difference". On the development set these are development readings; the same
family is run once on the confirmation set for the claim. Every measure is also reported on its own.

## 7. Controls: independence ("orthogonality")

Two levels, kept apart:
* **Satisfaction independence:** every hard control stays satisfied when any other control changes (E3: 100 %; to be
  re-read on the fixed E3 base).
* **Effect independence:** side effects of a control on the soft measures. A control's intended outputs (e.g. density
  → junctions, street km, blocks) are separated from its side effects. An off-diagonal effect counts as cross-talk only
  if its median change exceeds twice the median seed-to-seed absolute difference of that measure in the base setting
  (threshold fixed now). The matrix uses the fixed E3 base (or excludes the 4 formerly emptied towns, stated) and adds
  the street-shape controls (max bend, minimum block) once frozen.
* **All-pairs interaction study (replaces the four 2 × 2 tests; asked for by the user on 28 Dec).** A two-level
  fractional factorial design 2^(10−3), resolution V (128 setting combinations per town), over the ten car-mode
  controls: max drive grade 8 / 16 %, max path grade 20 / 35 %, stairs off / on, guarantee off / on, density × 0.5 / × 2,
  start default / moved, region whole / hexagon, connect_to real border roads / side midpoints, max bend off / 60°,
  minimum block off / 2,500 m². Resolution V means every main effect and all 45 pairwise interactions are estimated
  without being confused with each other (only with interactions of three or more controls, assumed small). Settings are
  set independently by design (the design's columns are uncorrelated), so the study measures how their **effects**
  depend on each other. Towns: the 30 development towns, seed 1 (3,840 runs; the local stage is shared between runs that
  differ only in pass-level controls: at most 64 generations per town). Responses: every control's target (hard-control
  compliance; junctions/km²; sharp bends per km; share of blocks ≥ 2,500 m²) and the realism measures of §5, on the log
  scale (shares with the §5 floors). Analysis: per response, a linear model with all main effects and 2-way
  interactions and town fixed effects; effects with 95 % CIs (town-clustered bootstrap); Holm over the 45 pairs per
  response; a pair is "coupled" for a response if its interaction is Holm-significant and larger than the cross-talk
  threshold above, else "independent". Output: one 10 × 10 interaction map per response. Walking mode changes what
  streets and paths are (it is a regime, not a knob), so it is studied separately: each compatible control × walking
  (2 × 2 from base). Runs after the street-shape controls are frozen.

## 8. What is not claimed

No "state of the art", "better" or "more realistic" claim from the development set; such a claim needs Holm-significant
C1 / C3 readings on the confirmation set. No held-out generalisation before the confirmation look; no perceptual claim
before a human study (IRB question open).

## 9. Sign-off record

* 28 Dec 2026, methods reviewer: six blocking objections (development-set labelling and confirmation set; equal
  training effort for learned arms; unmatched towns kept; ours frozen and closure shared; composite without density
  and grade-share terms; named contrast family and Holm on bootstrap p-values) — all addressed above; non-blocking
  (log-scale interactions, published defaults in the tuning grid, manifest and runtime with / without the pass) adopted.
* 28 Dec 2026, literature & venue reviewer: blocking (1) development-set labelling — addressed in §3 / §8; (2) Task A
  lacked a main-roads-first procedural arm — added "main roads first + rule infill" and "Emilien-style hierarchy (our
  implementation)". Adopted: Gu 2024 added to Task B (code released); independent NTG implementation as a check;
  reproduce one Fang 2022 result before retraining; released weights as a sensitivity arm; junctions/km² kept out of
  the composite (density matching would make it circular). Venue: graphics / procedural modelling (Pacific Graphics 2027,
  CGF journal track); the generator comparison is not sent to CoG or GIScience first (archival venues).
* Status: no blocking objection left open; binding once committed.

## 10. Amendment B2 (28 Dec 2026, before any comparison run)

Replaces the Fang / Gu entries of §2 and the family of §6 (details and reasons: docs/M22_LOG.md, "methods review of
amendment B and revised amendment B2"). Task A gains **Gu 2024 architecture, model-4 inputs, retrained** (no
intersections input); Task B's Fang arm becomes **Fang 2022 T2 baseline, retrained for Task B**, exploratory and
outside the family; Fang's T3 is not reproducible from its release. Family: 11 contrasts (C1: 9 Task A baselines;
C2: rule infill; C3: NTG-style), Holm over 11. Learned arms: same pretraining corpus as TNg_s0 + folds 1–4, the signed
§4.6 budget, checkpoints by each arm's own paper measure. Raster arms: one shared vectoriser chosen by round-trip error
on clean and degraded real rasters, a fixed class rule for class-less output, pre-registered density knobs, raster-space
secondary measures. Binding once committed with the user's approval of GPU use.

## 11. Amendment C: confirmation draw rule (28 Dec 2026; authorised by the user; committed before the draw)

Reason: "the frozen E1 walk's unused candidates" (§3) has two readings. (a) Continue the walk literally (block cap
counting the training towns): only strata R2:town, R3:town and R4:town have unvisited candidates (R1:town and every city
stratum are exhausted), about 1,000 new download-and-build jobs for 30 towns, and a regional mix unlike the development
set, so a failed confirmation could not be told apart from the change of mix. (b) The accepted towns the amendment-B
replay refused: same pipeline, OSM snapshot policy and regions as the development towns, no downloads. A methods review
(docs/M22_LOG.md, 28 Dec) chose (b) with the rule below. The cap no longer counts training towns: that is the amendment.

**Rule** (implemented in `scripts/m22_confirm_draw.py`, committed with this text before it is run):
* Candidates: the E1 accepted results refused only by the amendment-B replay's 2-per-1°-block cap (74 expected).
* Filters, in order, using list and result fields only: (1) map completeness ≥ the frozen threshold (40.26);
  (2) pool centroid more than 4 km from every town of the frozen E2 set (folds 0–4, train-H, E1, flat, which include the
  tuning towns) and from the KAIST / Gung-dong site; (3) more than 50 km from every city or site used in M1–M22 (the
  places of the fold-0 overlap check: M1–M19 boundary cities including TNg_s0's pretraining corpus, M17 / M15 held-out
  metros, site configs, plus KAIST); (4) per 1° block, the two with the smallest M20 sha256 rank (ties: id).
* N = all survivors (expected 31–34), no top-up. If N < 25 nothing is written and the user decides.
* Public (committed after the draw): ordered ids with stratum, region, block and rank; excluded ids with a reason code;
  step counts; input hashes; sha256 of the id text (`configs/m22_confirmation_list.json`, `configs/m22_confirmation_ids.txt`).
* Sealed until the single final run (after every arm is frozen): the towns' files and every per-town measure; the 52
  candidates' existing terrain-description files are not reopened. The training guard already refuses these ids; only
  the final comparison runner may accept them.

**Analysis on the confirmation set.** Primary: all N towns, §6 unchanged (11 contrasts, Holm). Sensitivities, no claim:
(i) the never-read subset (towns absent from `outputs/m22/terrain/terrain_measures.csv`, `outputs/m22/e1_density.json`
and `data/processed/m22/walk/e1/equiv/equiv.json`); (ii) a block-clustered bootstrap; (iii) each contrast against the
distance to the nearest training town. Development results are also reported on fold 0's 25 hill towns, the
population the confirmation set is drawn from.

**Scope and limits (stated in the paper).** Every confirmation town shares its 1° block with two training towns (fold-0
towns with at most one), which can favour the learned arms over the procedural ones; the set supports "better on fresh,
unselected hill towns from the training regions", not spatial generalisation. N is set by availability, not by power:
with Holm over 11 contrasts only large effects can be confirmed, and no difference is not equivalence.
Disclosure text: "Confirmation towns (n = N, hill towns only) were drawn by a rule committed before any comparison run,
from towns that passed every rule of the training-town walk but were refused because their 1° cell already held two
training towns: new towns from the training regions, not a spatially independent test. No generator was run on them
before the final run; real-street summaries existed for 52 of the 74 candidates and were not used in any method choice."


## 12. Amendment D: Task A baseline inputs, tuning grids, density knobs and tuning procedure (28 Dec 2026; reviewed; committed before any tuning run)

Reason: a code reading of the Task A baselines before any tuning found that the least-cost-path and citygen arms did not
receive the built-up input §2 describes, that the tracer had no terrain-aligned field although §2 says so, and that some
density knobs could not reach dense towns. A methods review (docs/M22_LOG.md, 28 Dec) blocked the first draft on six
points; this text answers them. It replaces the corresponding parts of §2, §3, §4.4 and §4.5 for Task A.

**D1. Inputs.** One rule for every arm: an arm uses an input natively only where its published design has a mechanism
for it; otherwise the input reaches it only through the shared pass (which uses terrain, water, the cap, the start point
and the crop, not built-up share).
* *Maximum drive grade 12 %:* Galin-style P (a hard limit on every grid step, separate from its slope-cost scale);
  least-cost paths (`max_slope` 12 %); citygen P&M (the adapter's local-constraint grade limit = 0.12). The tracer
  (Chen 2008 has no slope limit; its frozen M15 default is off) and A0 (unconstrained by definition, §2) get it through
  the pass only.
* *Start point:* Galin P (a forced seed of its window), least-cost paths (the first anchor), citygen (the axiom search
  starts at it), tracer (the first streamline seed of its window). A0: through the pass only.
* *Built-up share (GHSL):* citygen (P&M's population map = built-up share / its 95th percentile in the crop, clipped
  to 1) and least-cost paths (§2 "built-up anchors": after the start point, farthest-point sampling over the top quarter
  of the land cells inside the crop ranked by built-up share). Galin P and the tracer have no density map in their
  published designs; A0's TNg_s0 has a built-up channel that was zero throughout pretraining, so it cannot use it.
  These three arms therefore have no built-up input (disclosed). Ours and the retrained raster arm (B2) use it.
* *Terrain:* the tracer gains a terrain-aligned cross field (major direction along the contour of the 8 m terrain
  smoothed with σ = 64 m) as a field option (D2).

**D2. Grids** (`configs/m22_h2h_grids.json`; 12 configurations per arm; C1 = the published / upstream default with the
D1 inputs; later configurations list only what differs from C1):
* Galin P (M12 Baseline P: slope-cost weight α 4, cost scale gmax 0.164, Gabriel layout, detour ≤ 1.8, 2 Chaikin
  passes): C2 α 1; C3 α 16; C4 gmax 0.12; C5 gmax 0.12 + α 16; C6 relative-neighbourhood layout; C7 RNG + α 16;
  C8 detour 2.5; C9 detour 2.5 + α 16; C10 no Chaikin; C11 4 Chaikin passes; C12 RNG + detour 2.5.
* Tracer (M15 frozen organic field: amplitude 45°, scale 250 m, d_sep 78 m, step 26 m): C2 amplitude 20°; C3 70°;
  C4 scale 125 m; C5 500 m; C6 grid field; C7 radial field; C8 terrain field; C9 terrain 0.5 + organic 0.5;
  C10 terrain 0.5 + grid 0.5; C11 terrain 0.75 + organic 0.25; C12 terrain 0.5 + radial 0.5.
* Least-cost paths (§2 / M18: wheeled-transport cost, critical slope 12 %, 16 neighbours, all ordered anchor pairs,
  merge snap 8 m): C2 Tobler cost (the package default); C3 critical 8 %; C4 critical 16 %; C5 Delaunay pairs;
  C6 relative-neighbourhood pairs; C7 8 neighbours; C8 32 neighbours; C9 critical 8 % + 32 neighbours; C10 Tobler +
  32 neighbours; C11 Delaunay + 32 neighbours; C12 snap 16 m.
* citygen P&M (upstream config.ts: forward angle limit 15°, branch probability 0.4, highway branch probability 0.05,
  snap 50 units; M18 adapter values: rotate limit 90°, prune fraction 0.5): C2 forward 5°; C3 forward 30°; C4 branch
  0.2; C5 branch 0.7; C6 snap 100 units; C7 rotate 30°; C8 highway branch 0.15; C9 forward 30° + branch 0.7;
  C10 forward 5° + branch 0.2; C11 forward 5° + branch 0.7 + snap 100; C12 forward 30° + branch 0.2.
* A0 (E0 "full": dead-end weight 0.644, displacement temperature 0.5): C2 dead-end 0.32; C3 0; C4 pedestrian class
  masked; C5 masked + 0.32; C6 masked + 0; C7–C12 = C1–C6 at temperature 0.7 (these options can only help A0).
Deferred, each declared before its own tuning: rule infill, Emilien-style hierarchy, Gu 2024 (B2), NTG-style and the
Task B arms.

**D3. Density knob** (×0.5 / 0.75 / 1 / 1.5 / 2, §4.4): Galin P seed density × knob; tracer d_sep = 78 m / √knob with
the step fixed at 26 m and a per-window length budget of 6 km × max(1, knob); least-cost paths round(12 × knob)
anchors; citygen target km / km² = knob × 9.77 with its segment limit 2000 × max(1, knob); A0 stop-logit bias
−ln(knob) (0 at ×1). **Bracketing check:** the selected configuration's sweep on the tuning towns must span the real
junctions / km² range of the folds 1–4 towns (10th to 90th percentile); if it does not, the arm's mapping is widened
once (knob² in place of knob) and frozen, logged before any development town. Towns still outside stay in, flagged
(§4.4). Ours is frozen and never widened (its 5 settings are reported on the tuning towns for the bracketing report
only, never compared there: they are TNgL training towns).

**D4. Tuning procedure** (§4.5, two stages). Stage 1: the 12 configurations at ×1, seed 1, on the 6 tuning towns.
Stage 2: the 3 with the lowest mean "+ shared pass" composite run the other 4 knob settings; per town the composite is
interpolated at the town's real junctions / km² between the bracketing settings (nearest setting when not bracketed;
M20 D4b); the lowest mean wins (ties: lower configuration index). The winner's sweep is the D3 bracketing check. C1 is
also run with seed 2 on the 6 towns to show the seed spread beside the selection margins. Native composites and
per-town values are reported. Tuning run times are not §4.8 costs.

**D5. Class rule** (B2 item 7, definition clarified): betweenness on the junction graph of the drivable edges (chains
through degree-2 nodes merged into one segment of summed length; a MultiGraph, parallel segments kept, the flow on the
shortest ones, split equally on a tie; self-loops and pure cycles score 0), lengths in whole decimetres, scores rounded
to 1e-12; segments taken in decreasing score (ties: lower segment id) and added whole until the main share is first
reached (overshoot ≤ one segment). Reasons: per-edge betweenness counts degree-2 vertices as path ends, so the
drawing step of an arm (least-cost paths ~6 m, tracer 26 m) changed which streets became mains; and the per-edge
computation took most of a 19-minute run. The vectoriser check is re-run with this rule on its 5 towns before any
raster arm is tuned; if its chosen setting changes, the new one is adopted; the 9.77 km / km² reference and the 0.198
main share (real networks) are unchanged.

**D6. Failures, records, environment.** A run that crashes or exceeds its time limit (2 h; A0 4 h) is retried once with
the same seed; a second failure, or a pass output with no drivable edge, is a failed run. Tuning: a configuration with
a failed run on any tuning town is ineligible; a town where every configuration failed is dropped from that arm's
selection; if none is eligible, C1 is used, flagged. Evaluation: a failed run is replaced by the arm's nearest
successful knob setting on that town (as §4.4); if none succeeded, the town is dropped from that arm's contrast and
reported (never scored as a win for ours). Every record holds the configuration, its parameters, package versions and
the checksums of every arm file; also tracer budget hits, citygen stop reason and population share, least-cost-path
anchors entered. The server environment is recorded at the first tuning run (`m22_h2h_tune.py manifest`); any change
before the confirmation run is an amendment.

**D7. Tuning set:** the 6 folds 1–4 towns with the smallest sha256(id) (the 5 committed + DUC_1397); the KAIST /
Gung-dong site is dropped: a 3,072 m site-config domain whose arterial connect points feed real streets (against Task
A's no-real-streets rule), dense and unlike the evaluation towns.

**D8. Order:** no development-town run of any arm until every Task A arm is frozen.

**D9. Classes before the pass:** class-less output gets the D5 class rule right after generation (B2: "after
vectorising"), so every arm enters the shared pass the same way: its main roads fixed where connected and under the
cap, the rest local. (Before, class-less arms entered with no mains, and the pass then anchors the whole network on the
single piece nearest the start point — the E3 rule for a town without mains — which removed 99.6 % of the tracer's
streets in a smoke run when its first streamline started on a steep slope.)

## 13. Amendment E: two generator bug fixes before any development-town run (29 Dec 2026; found by the all-pairs study)

Both faults were found in the all-pairs controls study (docs/M22_LOG.md, 29 Dec). §4.3 froze "ours" as of 28 Dec;
these fixes change it, so they are recorded here, before any development-town run of any arm (D8).
* **E1. Main-road shortcuts are checked as the graph builder cuts them.** The declared grade (largest 1 m-step grade)
  can rise when a segment is cut into pieces, because the 1 m steps fall elsewhere. A long main-road shortcut could
  pass the build check while one of its ≤ 30 m pieces failed the final check, which then refused the whole town
  (20 of 1,920 generations; up to 1 point over the cap). Now the builder steps a shortcut back until its pieces pass
  the final check. It acts only where the final check would have refused, so every output that passed is unchanged;
  this was confirmed on synthetic paths (4,000: 2 failures before, 0 after, no passing output changed) and is
  re-checked on 16 study generations. Our main-road stage only; the baselines' shared pass does not use it.
* **E2. A start point with no street in reach gets an access road.** In a town where the main-road stage builds no
  main road (no built-up cluster and no border road), the start point seeds the network and nearby pieces join it by
  connectors of at most 250 m (600 m for a neighbourhood). If none joined, the start stayed off the network, and with
  the guarantee on the town was cut to the piece nearest the start, sometimes a few metres of street (22 of 3,800
  study runs). Now, if nothing joins, the longest piece is joined to the start by the cheapest route under the cap of
  any length, and the other pieces then join as usual. This is in the shared pass, so it applies to every arm. It was
  inactive in all 757 tuning runs (every one had main roads), so the tuning stands. *Addition (same day, after the
  first rerun):* with the bend limit on, every access route was rejected by the bend check (10 runs still missed the
  start). The start point is a hard control and the bend limit an opt-in shape control, so the access road now tries
  the bend limit first and is built without it only if no route keeps it (reported as "bend limit relaxed"; its bends
  are counted by the shape measures). The bend limit is off in the head-to-head, so this cannot act there.
* **Reporting.** The all-pairs reading stays the one fixed before the run (26 complete towns). A post-hoc rerun of the
  affected generations, labelled, is reported beside it. Our 5-setting sweep on the tuning towns for the bracketing
  report runs with the fixed code.

## 14. Amendment F: rule infill, Emilien-style hierarchy and NTG-style arms (29 Dec 2026; committed before any tuning run of these arms)

Declares three of the four arms that D2 deferred. Gu 2024 (B2) is declared separately, before its own tuning. D8 holds:
no development-town run until every Task A arm is frozen. The only runs so far are smoke runs on two folds 1–4 towns
that are not tuning towns (DUC_1207, DUC_10663; outputs outside the repository; docs/M22_LOG.md, 29 Dec).

**F1. Code.**
* `scripts/m22_h2h_arms2.py` holds the three arms. `scripts/m22_h2h.py` registers them through a 3-line hook in
  `main()` that runs only for an arm name not already registered. The hook changes the file's sha256 (frozen record
  6133cc30…, now 4f818ab8…), but no frozen arm's code path changes.
* `scripts/m22_h2h_m21port.py`: the M21 structure generator ported to the crop. Source: branch m21-structure at
  4c78687 (`scripts/m21_structure.py`, `scripts/m21_ablation.py`, `src/urbanmorph/graphs/density_gate.py`). The pieces
  are copied, and every change is marked "PORT". The sampler modules it calls are byte-identical on milestone-19.
* Grids: `configs/m22_h2h_grids2.json`. The frozen `configs/m22_h2h_grids.json` is untouched, and
  `scripts/m22_h2h_tune.py` reads grids2 for arms not in the frozen file.
* Rule proposer parameters: `configs/m22_h2h_rw_params.json`, a copy of M21 X3's KAIST fit (KAIST is a development
  site, not sealed; disclosed).
* Density-gate thresholds: `configs/m22_h2h_rho_c.json` (F2).

**F2. Main roads first + rule infill** (the Task A "is the learning needed?" arm; contrast C1).
* **Main roads:** ours' main roads, built by the same call as ours (`main_roads.route_mains` on the built-up paint ×
  knob, connect_to none, 12 % cap). Checked: on DUC_10663 at ×1 the arm's main roads and ours' have the same length
  (1.6008 km) and reach the same 3 of 3 targets.
* **Local streets:** the M21 X3 rule-only local stage at M21 X1's best settings (`m21_ablation.CFG`):
  * growth only from the network (branch points on existing streets, chosen outward from the start point);
  * 30 m minimum spacing with T-junction snapping, 1,500 m² minimum face, 40 m minimum junction spacing;
  * straightening (displacement temperature 0.3, continuation turn penalty 0.5);
  * the density gate with radial falloff;
  * clean-up: fragments under 200 m dropped, spurs under 60 m pruned, Douglas–Peucker 8 m, other pieces joined to the
    largest by the grade-aware router.
* **Step proposer:** M21 X3's rule proposer; at C1, the grid proposer (straight continuations, right-angle branches,
  fixed 25 m steps) with the X3 KAIST stop probabilities per degree. The learned model is never called, and every run
  asserts zero calls of its heads.
* **The shared pass**, as for every arm.
* **Inherited from M21, disclosed:** the arm runs inside our whole-town sampler (4 particles, K = 8) with the M18
  terrain-moment potentials and hard rules, so it is terrain-aware through them, as in M21.
* **Classes:** native; local streets are class 2 and classes 0–1 are only the main roads.
* **ρ_c:** pooled real vehicular km divided by pooled land km² per slope class (32 m block means of the 4 m crop
  domain, inside the settlement unit within the crop), over the 111 folds 1–4 towns. M21's values are not used
  because 6 of its 26 units are fold-0 towns.

  | Slope class | 0–5 % | 5–10 % | 10–20 % | 20–30 % | > 30 % |
  |---|---|---|---|---|---|
  | ρ_c (km/km²) | 14.98 | 16.23 | 14.18 | 11.28 | 6.87 |

* **Knob:** built-up paint × k (so its main roads equal ours' at every setting) and gate threshold κ·k (κ = 1.25 at
  C1).
* **Grid** (C1 = M21 X1 best with the X3 grid proposer):

  | Config | Change from C1 |
  |---|---|
  | C2 | random-walk proposer |
  | C3 | 20 m steps |
  | C4 | 35 m steps |
  | C5 | branch stop probability × 0.5 |
  | C6 | continuation stop × 3 |
  | C7 | spacing 45 m |
  | C8 | minimum face 2,500 m² |
  | C9 | no radial falloff |
  | C10 | no slope limit on branch points (M21 base) |
  | C11 | straighter random walk (σ_c 30°, σ_b 15°) |
  | C12 | branch points up to the 10–20 % slope class |

**F3. Emilien-style hierarchy** (M21's procedural hierarchy on the crop).
* **Arterials** (ported): centred on the Task A start point (D1). Radials run to the cheapest boundary cell of each
  45° sector (cost ratio < 4, exits ≥ 700 m apart; grade-capped at 12 %, slope-weighted least cost). Up to 5 flat
  sub-centres ≥ 900 m apart; ring links at about 650 m; a collector lattice every 450 m on flat land (capped at 8 %).
  The result is skeletonised into class 0 (radials) and class 1 (the rest), with a fixed arterial seed, as in M21.
* Then the same rule local stage as F2, then the shared pass.
* **Inputs:** terrain and start only, with no built-up input (as M21; disclosed like Galin P).
* **Knob:** gate threshold κ·k.
* **Why ported, not re-implemented:** the protocol names this code (§2); no code exists for Emilien 2012; a
  re-implementation from the paper was estimated at 25–40 h (M18) and would be unvalidated.
* **Grid:**

  | Config | Change from C1 |
  |---|---|
  | C2 | random-walk proposer |
  | C3 | 20 m steps |
  | C4 | 35 m steps |
  | C5 | branch stop × 0.5 |
  | C6 | spacing 45 m |
  | C7 | minimum face 2,500 m² |
  | C8 | no falloff |
  | C9 | no sub-centres |
  | C10 | no collector lattice |
  | C11 | no slope limit on branch points |
  | C12 | branch points up to the 10–20 % class |

**F4. NTG-style** (contrast C1). TerrainGraphTurtle with no terrain channels (the M12 N0 architecture: the M6
GraphTurtle lineage plus the structure head).
* **Pretraining:** `checkpoints/m12/N0_s0`, with the same graph corpus and recipe as TNg_s0 (60 epochs, patience 10;
  best epochs 58 and 55). Before fine-tuning, check that N0_s0's tile list equals TNg_s0's 525 GLO-30 tiles. If it
  does not, retrain N0 on TNg's list (about 1 GPU-hour); this is logged.
* **Fine-tune** (`scripts/m22_ntg_train.py`, `configs/m22_ntg.toml`):
  * from N0_s0's weights and normalisation;
  * on the TNgL tiles (folds 1–4: 1,601 windows, 111 towns; fold 0 as validation: 485 windows), every street a target,
    with no terrain or built-up channel;
  * TNgL's recipe (learning rate 3e-4 → 2e-5, warmup 200, batch 512, start batch 128);
  * §4.6 stopping: patience 5 epochs on fold-0 validation NLL, at most 60 epochs; checkpoint = lowest fold-0 validation
    NLL (NTG's own objective, B2 item 4);
  * budget ≥ TNg pretraining + TNgL fine-tuning (3,312.5 s on the Mac's GPU + 28,380 s on the lab server's CPU =
    8.80 h; *corrected 29 Dec: TNgL ran on the server CPU, not a V100 as first written*); NTG fine-tunes on the server
    CPU, as TNgL did; the plateau and any unused budget are reported.
* **Sanity check (§4.6):** the training loss has converged, and on 3 folds 1–4 towns its validation NLL is no worse
  than N0_s0's and its samples look like streets. NTG is tuned only after it passes.
* **Sampling:** the whole-town sampler as A0 (512 m windows, the learned start head); C1 = K = 1 ancestral sampling,
  displacement temperature 1.0. It is terrain-blind (terrain potentials off, λ_ratio 0, hard terrain rules off), with
  no start point and no built-up input (D1: inputs it cannot use reach it only through the shared pass). Native
  classes.
* **Knob:** stop-logit bias −ln k, as A0.
* **Grid:**

  | Config | Change from C1 |
  |---|---|
  | C2 | T 0.7 |
  | C3 | T 0.5 |
  | C4 | full temperature 0.7 on every head |
  | C5 | top-k (K 8, keep 2) |
  | C6 | top-k, T 0.5 |
  | C7 | energy (K 8) with network potentials only (dead-end / island; no terrain) |
  | C8 | C7 at T 0.5 |
  | C9 | junction reuse 15 m |
  | C10 | junction reuse 15 m, T 0.5 |
  | C11 | SMC (4 particles), network potentials only, T 0.5 |
  | C12 | structure head off |

**F5. Failures, tuning, bracketing.**
* D3–D6 apply unchanged: the five knob settings ×0.5 … ×2, two-stage selection, and one widening (k²) if the
  bracketing check fails. NTG's widened form is −2 ln k.
* Time limits: 2 h for rule infill and Emilien-style; 4 h for NTG-style (as A0).
* Every record's `info` carries the md5 of the arm code, grids, proposer parameters and thresholds, plus the checkpoint
  md5 for NTG.
* Expected from the smoke runs and disclosed now: on very steep towns both M21-based arms build almost nothing at C1.
  Branch points are allowed only up to 10 % slope, so the slope rules bind, not the gate. Both arms may therefore fail
  the bracketing check at the dense end.

## 15. Amendment G: Gu 2024 Task A arm (B2), grid, knob and runner (29 Dec 2026; committed before any tuning run of Gu)

Training set-up and data: docs/M22_LOG.md, "Gu 2024 Task A arm" (29 Dec). Training was launched before this
declaration. That is allowed: training uses no tuning town, and the grid below has only sampling and binarisation
options, so the trained model does not depend on it.
* **Budget (§4.6, B2 item 4):** TNg_s0 3,312.5 s (Mac GPU) + TNgL_s0 28,380 s (server CPU) = 8.80 h. This is the least
  Gu is allowed. The §4.6 patience rule (5 epochs, at most 60, per phase) decides when it stops; a stop before 8.80
  GPU-hours is reported as such. Gu's GPU-hours = wall-clock time × GPUs.
* **Declared deviations from B2:**
  1. Pretraining runs at 64 px (the M12 corpus tile is 512 m at 8 m); fine-tuning and sampling run at 256 px.
  2. The pretraining checkpoint is chosen on TNg_s0's own validation tiles (fold 0 is not in that corpus); the final
     checkpoint by pixel F1 on fold 0, as B2 says.
  3. Fine-tuning uses 1,616 overlapping 2,048 m crops whose centres lie inside the town outline (TNgL: 1,601
     windows). The rule was fixed after seeing only crop counts.
  4. The target is every drivable OSM street in the crop; scoring measures inside the outline, as for every arm.
* **Grid** (`configs/m22_h2h_grids_gu.json`; sampler and binarisation only; the vectoriser is the shared setting of
  check D):

  | Config | Settings |
  |---|---|
  | C1 | 1,000-step ancestral DDPM (posterior variance), one sample, binarise at 0.5 (their > 127) |
  | C2 | binarise at 0.35 |
  | C3 | binarise at 0.65 |
  | C4 | DDIM, 250 steps, η = 0 |
  | C5 | DDIM 250 + binarise at 0.35 |
  | C6 | sampling noise × 0.8 |
  | C7 | noise × 0.8 + binarise at 0.35 |
  | C8 | variance β_t in place of the posterior variance |
  | C9 | mean of 3 samples, binarise at 0.5 |
  | C10 | mean of 3 samples, binarise at 0.35 |
  | C11 | mean of 3 samples, noise × 0.8 |
  | C12 | DDIM, 100 steps |

* **Knob (D3):** built-up channel × 0.5 / 0.75 / 1 / 1.5 / 2, clipped at 1 (B2 item 6); bracketing and the one widening
  (knob²) as D3.
* **Seeds:** noise seed = sha256 of "<town>|<seed>|<sample k>". It is the same across knob settings and
  configurations of a town and seed (common random numbers).
* **D6:** 2 h time limit per run; failures as D6.
* **Runner:** `python scripts/m22_gu_arm.py h2h TOWN SEED KNOB CFG` registers "gu" in its own process and calls
  `m22_h2h.run` (`m22_h2h.py` unchanged by this amendment). Sampling runs in a GPU subprocess and scoring in the CPU
  venv. Each record's `info` holds the Gu checkpoint md5, the md5 of `scripts/m22_gu_arm.py`, the md5 of the release's
  models.py and utils.py, the noise seeds and the vectoriser setting.
* **Checkpoint-rule concern (not a change):** without the junction input, pixel F1 is close to what independent
  placement at the same road share gives (reproduction, 28 Dec). The B2 rule stays, and the validation road share is
  logged beside F1 every epoch.

## 16. Amendment H: ours gets the same tuning budget as each baseline (29 Dec 2026; authorised by the user; committed before any of these runs)

**Why, and when.** §4.3 froze ours on 28 Dec, and §4.5 then gave every baseline up to 12 configurations on the 6 tuning
towns. On those towns ours ranked 5th of 6 on the composite (docs/M22_LOG.md, "Pictures of the frozen Task A arms",
29 Dec). This amendment gives ours the same budget and the same rules. It is written **after** that result was seen,
and the grid aims at the weaknesses it showed (few links between main roads, sharp bends, few large blocks); both facts
are stated in the paper. It uses only training towns, before any development-town run (D8).
* **Grid** (`configs/m22_h2h_grids_ours.json`; C1 = the frozen generator). Street-shape settings are user controls of
  our API (`m22_hier.SHAPE`). The recommended set is bend limit 60°, switchbacks, minimum leg 40 m and minimum block
  2,500 m². Main-road settings are fields of `MainParams`.

  | Config | Change from C1 |
  |---|---|
  | C2 | street-shape controls at the recommended values |
  | C3 | bend limit 60° only |
  | C4 | minimum block 2,500 m² only |
  | C5 | main-road loops at network detour > 1.3 (C1 1.6) |
  | C6 | more main-road spines: one per 0.15 km² of built-up cluster (C1 0.3), up to 24 targets (C1 12) |
  | C7 | C5 + C6 |
  | C8 | main roads also to smaller built-up clusters (smoothed share ≥ 0.08; C1 0.15) |
  | C9 | C2 + C5 |
  | C10 | C2 + C6 |
  | C11 | C2 + C7 |
  | C12 | C2 + C7 + C8 |

* **Procedure:** identical to D4–D6:
  * stage 1: every configuration at ×1, seed 1, on the 6 tuning towns (C1 already run);
  * stage 2: the top 3 at the other four settings;
  * selection by the matched-density composite;
  * D6 eligibility and failure rules;
  * the D3 bracketing check, with **one widening (knob²) allowed for ours too**, which §4.3 had denied.
* **Code** (default path unchanged; C1 records stay valid):
  * `m22_e3.run` passes a setting's `main_params` to `MainParams`;
  * `m22_h2h.run_ours` takes the configuration's `shape_cfg` / `main_params`;
  * `m22_h2h_tune.grid` reads the grid above.

  These change the sha256 of `scripts/m22_e3.py` and `scripts/m22_h2h.py`.
* **Smoke check** on DUC_10663 (non-tuning; ×1). C2 and C12 run.

  | Config | Main roads | Main-to-main link share |
  |---|---|---|
  | C1 | 1.6 km | 0 |
  | C12 | 7.8 km | 0.53 |

* **Frozen once selected:** the selected configuration replaces C1 as "ours" in every later run. "Ours (frozen 28 Dec
  + E)" stays reported beside it as a secondary arm.

## 17. Amendment G2: Gu's fine-tuning runs its published 50 epochs (29 Dec 2026; before any Gu tuning run)

**What happened:** Gu's fine-tuning stopped by the §4.6 patience rule after epoch 10 (best fold-0 pixel F1 at epoch
5; 14.5 GPU-hours in all, above the 8.80 h floor). The §4.6 sanity check then **failed**. On 3 training towns
(DUC_10663, UC_1478, DUC_1207; median-road-share crop each) the samples are a uniform scribble of short road fragments
over the whole crop, not streets: road share 0.19–0.26 against 0.06–0.13 real, pixel F1 0.10–0.18, about what
independent placement gives. The last checkpoint (epoch 10, diagnostic only) is sparser but no more street-like
(F1 0.10–0.13). The model-4 reproduction on Gu's own Chicago data, with the same code, draws clean straight streets.
Chicago's road rasters are also 1 px wide (median stroke 1 px), so line width is not the difference.
(`outputs/m22/h2h/gu_arm/sanity/`.)

**Reading:** B2 item 4 gives each learned arm "at least the GPU-hours of TNg pretraining + TNgL fine-tuning, *or more
if its published recipe needs more*". Gu's published recipe trains 50 epochs per city. The run stopped at 10 because
the patience rule was applied from the first epoch, so it did not give Gu its recipe. This amendment corrects that.
It can only help Gu, and it is fixed before any Gu tuning run.
* **Fine-tuning resumes** from the epoch-10 state (model, optimiser and random state in `last.pt`) and runs **at least
  50 epochs** (0–49). After that the §4.6 patience rule applies (5 epochs, at most 60).
* **Validation:** to save GPU time, fold-0 pixel F1 is computed every 5 epochs up to epoch 48 and every epoch from 49
  on. The checkpoint is still the best fold-0 pixel F1 over the validated epochs, including 0–10 (B2 item 4).
* Pretraining is not extended (it is our addition for equal data, not part of Gu's recipe).
* The first run's report and checkpoint are kept (`report_run1.json`, `best_run1.pt`). The sanity check is repeated on
  the same 3 crops after training. If it fails again, Gu is reported as failing §4.6 and does not enter the comparison
  (§4.6: "a failure is reported, not hidden").
* Code: `GU_MIN_EPOCHS` / `GU_VAL_EVERY` in `scripts/m22_gu_arm.py`; defaults leave the earlier behaviour unchanged.

## 18. Amendment G3: Gu's fine-tuning restarts with gradient clipping after diverging (29 Dec 2026; before any Gu tuning run)

**What happened:** under G2 the resumed fine-tuning ran normally for epochs 11–12 (mean loss 0.0079, 0.0075) and then
**diverged in epoch 13** (mean loss 595,712). By epoch 31 it had come back only to 3.4, about 450 times the loss
before the blow-up. Every validation after it was degenerate: generated road share 0.000 (epochs 15, 30) or 0.500
(epochs 20, 25), against 0.099 real. `best.pt` was never replaced (still the run-1 epoch-5 checkpoint, which failed
the sanity check). The run was stopped at epoch 31 (11:35 UTC). All files of runs 1–2 are kept in
`outputs/m22/h2h/gu_arm/finetune_runs1_2/` (log `finetune_runs1_2.log`).

**Reading:** Gu's released code trains with Adam at a constant learning rate of 1e-3, with no gradient clipping and
no weight averaging, and our runner follows it. The blow-up is an instability of that recipe on our 256 px
fine-tuning, not a resume error: the two epochs after the resume were normal. Continuing G2 could not give a usable
model, and a failure caused by an optimiser blow-up would say nothing about Gu's method. A second flaw was found in
the checkpoint rule: an all-road raster scores pixel F1 2p / (1 + p) = 0.18 at the real share p = 0.099. That is
above every real checkpoint so far (best 0.159), and a half-road checkpoint already scored 0.1588. As in G2, the
change can only help Gu and is fixed before any Gu tuning run.
* **Fine-tuning restarts** from the pretrained checkpoint (the same start as run 1), with a fresh optimiser and the
  same data, order, seed, learning rate (1e-3), batch (32) and Huber loss. **One change:** gradient-norm clipping at
  1.0, as in the original DDPM code (Ho et al. 2020). It is disclosed as a deviation from Gu's code.
* **Length and validation:** as G2. At least 50 epochs; fold-0 pixel F1 every 5 epochs up to epoch 48 and every epoch
  after; patience 5 after epoch 49; at most 60 epochs.
* **Checkpoint:** the best fold-0 pixel F1 among validated epochs whose generated road share lies between 0.5× and 2×
  the real share. The all-road reference F1 (0.18) is reported next to it. If no epoch qualifies, Gu fails §4.6.
* **Divergence guard:** if an epoch's mean loss exceeds 10× the lowest so far, training stops and Gu is reported as
  failing §4.6 (unstable under its recipe even with clipping).
* **Last attempt:** the sanity check is repeated on the same 3 crops after training. If it fails, Gu is reported as
  failing §4.6 and does not enter the comparison. No further retraining amendment for Gu will be made.
* **Budget:** about 10.8 h on the 4 V100s (≈ 43 GPU-hours), on top of the 32.4 GPU-hours of runs 1–2. All are reported.
* D8 is unchanged: the development run waits until Gu is either frozen or reported as failing.
* Code: `GU_CLIP`, `GU_SHARE_BAND` and `GU_DIVERGE` in `scripts/m22_gu_arm.py`. The defaults leave the earlier
  behaviour unchanged.

## 19. Amendment I: three extra secondary scores for Task A (30 Dec 2026; authorised by the user; committed before any development result was read)

**Why.** Two flaws of the §5 composite were found while looking at tuning-town pictures (post hoc, logged 29 Dec).
(1) It is the median of six |log ratios|, so a method's two worst measures never count. Galin P's jagged streets give
8–11× the real sharp bends per km, and that never enters its score. (2) `main_link_share` counts local streets that join
two different main-road segments. A class-less arm's betweenness rule can label scattered short pieces as mains, and
each piece counts as a separate main road, so fragmented mains score close to the real value. **The registered
composite stays the primary score**, and the registered secondary (measures closer, sign test) is unchanged. The three
scores below are reported next to them and do not replace them. They were decided when the development run had
finished (30 Dec 03:09 UTC), with only completion and failure counts looked at.

**S1, mean score:** the mean over the six §5 measures of |log((gen + f) / (real + f))| (same offsets f; measures that
are not finite are left out, as in the composite).

**S2, worst measure:** the largest of the same six |log ratios|.

**S3, corrected main-to-main links:** |log((gen + 0.01) / (real + 0.01))| of `main_link_share` after main-road
fragments are demoted to local streets. A fragment is a connected piece of main-road edges (classes 0–1, joined at
shared nodes) shorter than **400 m** in total. Its edges become class 2, and the measure is then computed by the
unchanged code (`m22_hier.added_measures`), on the generated graph and on the real graph alike. Cut-off check on the
6 tuning towns' real streets (training towns, not a result): 13 main pieces, 2 shorter than 500 m (57 m and 69 m,
0.4 % of main length), the next shortest 510 m. So the cut-off removes almost nothing from real towns. A knob where
S3 is undefined (no local street in the region) is left out of that town's S3 sweep, like a failed run. A town with
no defined knob is dropped from that arm's S3 contrast and reported.

**Matching and tests.** Each score is computed per run on the "+ shared pass" graph and interpolated at the town's
real junctions/km² exactly as the composite (D4b; failed runs left out, D6). For each score: Δ = score(baseline) −
score(ours tuned) per town, mean Δ, 95 % paired bootstrap CI (10,000 resamples of towns; seeds 1, 2 and 3 for S1, S2
and S3, so the primary analysis keeps seed 0), two-sided bootstrap p, and Holm at 0.05 within each score over the 8
Task A baselines. They are secondary results: no claim rests on them alone. They are reported however they come out,
including where they favour a baseline. The raw corrected main-link share (median over towns per arm, and real) is
reported too. The same three scores enter the confirmation run unchanged.
