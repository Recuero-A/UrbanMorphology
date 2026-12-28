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

