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

## Committee ruling on the E1 data rule and scope (3 Dec 2026)

Same committee as M22_PLAN §1 (ML, Stat, Urban, Games, Auditor; chair rules). Exploratory numbers computed today on the
E1 accepted list only (118 accepted result files; 112 in outputs/m22/e1_density.json), no threshold computed, rule not
applied:
* outline street density (km/km²): min 3.8, p10 6.3, median 10.4, p90 16.2;
* street km per km² of GHSL built-up surface (`vehicular_km` / `built_m2`): min 38, p10 50, median 75, p90 120;
* the two agree only moderately (Spearman 0.42); density is unrelated to median slope (Spearman −0.02);
* the town that triggered the rule, DUC_56870, is the sparsest by outline (3.8) but near the median per built-up km²
  (66): its outline holds much unbuilt land, not obviously missing streets. Of the 8 sparsest by outline, only 3 are
  among the 8 lowest per built-up km².

**ML.** A floor on outline density removes exactly the low-density examples that E3's density input must learn from;
the model would never see "stop early" targets and the control range would shrink. A completeness filter is
legitimate, but it must not be the same quantity as a control variable.

**Stat.** The current rule is a truncation on the response of E3, which biases any density-related estimate and makes
the sensitivity analysis the real result. Normalising by GHSL built-up area is closer to a completeness ratio
(expected vs observed roads; cf. Barrington-Leigh & Millard-Ball 2017) and is only moderately correlated with outline
density. Keep the train-H minimum as threshold (no tuning), and report the with/without sensitivity as already written.

**Urban.** Outline density mixes two things: mapping completeness and how much of the GHSL outline is fields, slopes or
water. Sparse-but-real towns exist (hill towns, Brazilian peripheries), and a floor would remove them. Streets per
built-up area is the standard proxy for "roads missing where buildings are". The scope to urban centres and dense
urban clusters is the right unit for the use case; hamlets are a different morphology, not a sparse town.

**Games.** Users paint a region and want a town; sparse towns are a legitimate request (density control), so the
training data must contain them. Hamlets can come later as a separate settlement type with its own model or rules; it
should not be squeezed into the town model.

**Auditor.** The rule was written after seeing 12 maps and the full density distribution of all 112; it is not blind
and must be reported so: "the exclusion criterion was specified after inspecting 12 of 112 training towns and the
distribution of street density; its threshold was fixed by an independent set (26 M20 train-H towns) before being
computed, and results are reported with and without it". Changing the measure now is acceptable only because it is
still before the threshold is computed or applied, because it is train-only (no held-out data touched), and because
this ruling records both the original and the revised text and the numbers seen. The revision must be committed before
the threshold is computed. Note the exploratory numbers above were seen too; say so.

**Chair's ruling.**
1. **Modify** the rule: replace the measure, keep the procedure.
   * Measure (primary, completeness): vehicular street km inside the outline divided by GHSL built-up surface inside
     the outline (km per km² built-up; `vehicular_km` / (`built_m2` / 10⁶) from the E1 result, the same quantity for
     train-H towns).
   * Threshold: minimum of that measure over the 26 M20 train-H towns, computed once, recorded here, not changed.
   * Rule: an E1 town below the threshold is excluded from M22 training; count and ids reported.
   * Outline density (km/km² of outline) is **not** a filter; it is reported descriptively and is the E3 control
     variable.
   * Sensitivity: E2/E3 main results with and without the excluded towns (unchanged), plus the count that the
     original outline-density rule would have excluded, for transparency.
   * Disclosure (paper text): as in the Auditor's view, including that the measure was changed from outline density to
     per-built-up density after the exploratory numbers above, before any threshold was computed.
   * Population-based completeness (km per 1,000 GHS-POP) is a future check if GHS-POP is added; not required now.
2. **Scope: accepted.** State in the paper: "The model targets towns and cities, defined as GHSL Degree-of-Urbanisation
   urban centres and dense urban clusters (≥ 1,500 inhabitants/km² on the 1 km grid, ≥ 5,000 inhabitants). Dispersed
   rural settlement (GHSL rural clusters, hamlets) is outside the training data and outside the claims." Defensible
   because the use case is a user selecting a town region and the sampling frame was defined this way from the start
   (it is not a post-hoc restriction). Later, cheap extension: GHSL semi-dense/rural clusters (≥ 300/km², ≥ 500
   inhabitants) as a separate settlement type with its own walk, data rule and evaluation; no claim from the town model.

Revised rule text replaces the "Measure" and "Threshold" bullets of the section above; the original text is kept for
the record.

## Committee ruling on scope, diversity and composition (3 Dec 2026)

Same committee (ML, Stat, Urban, Games, Auditor; chair rules). Exploratory, train list only (E1 accepted results,
M20 train-H and M20 train-flat towns); no hold-H, study-H, dev-H P2, M12 test, M15/M17 metros or sealed data read.
Numbers computed today on the Mac (script kept out of the repo; to be added as `scripts/m22_under_street.py` before any
number below is used in the paper).

**Exploratory numbers.** E1 now has **122** accepted (114 towns, 8 cities; 2,690 ineligible, 83 gate-failed, 23 no DEM,
0 refused oversize). Built-up area p10/50/90 = 0.20 / 0.36 / 1.48 km², none above 3 km²: the "cities" are small cities.
Countries: BRA 22 %, ITA 21 %, DZA 9 %, ESP 7 %, GTM 6 %. Under-street slope, on the 32 m FABDEM, vehicular streets
inside the outline (median over towns, p10–p90):

| set | n | outline median slope % | terrain slope under streets % (length-weighted median) | street grade % (length-weighted median, node to node) | share of street length > 8 % grade |
|---|---|---|---|---|---|
| E1 accepted | 122 | 19.9 (14.6–29.8) | 17.1 (13.1–23.1) | 5.8 (4.3–8.2) | 38 % (29–51) |
| M20 train-H | 26 | 19.6 (15.8–27.8) | 16.2 (13.4–22.1) | 5.8 (4.3–7.4) | 37 % (26–46) |
| M20 train-flat | 21 | 1.4 (0.3–3.3) | 1.5 (0.3–4.7) | 1.0 (0.2–2.2) | 1 % (0–10) |

* Spearman, eligibility slope vs terrain-under-streets: 0.70 (E1), 0.39 (train-H); vs street grade: 0.35 / 0.49.
  The two families of measure rank hill towns quite differently.
* The two towns that prompted the question do **not** behave as the maps suggested: DUC_7754 (outline 29 %) has
  terrain under streets 19 %, street grade 5.9 %, 40 % of street length > 8 %; DUC_18984 (outline 13.7 %) has 18 %,
  5.3 %, 35 %. On FABDEM both are hill towns with similar street grades. Either the visual reading was wrong or FABDEM
  is wrong there (Brazilian canopy/building residue); this is unresolved and is itself a finding.
* Under-street grade varies little between hill towns (E1 p10–p90 4.3–8.2 %); per-edge grade on a 32 m DEM with
  short edges is smoothed and biased low.
* 7 accepted E1 towns have an unweighted outline median < 12 % (eligibility uses the built-weighted median); all have
  terrain under streets ≥ 11 %.

**ML.** The under-street measure is attractive for conditioning, but it is a function of the streets, i.e. of the
model's output: using it to select training towns selects on the response, and using it as a user control requires
the generator to hit it, which is a different control from "the land is steep". At 30 m and with node-to-node grades
the measure has a narrow range and is partly DEM noise, so it cannot carry an eligibility boundary. Brazil + Italy
at 43 % is a real concern for the learned main-road cost (E2) and density default, which will absorb two national
street cultures; reweighting is cheap and should be tested, not argued. The 25 % flat share is a guess with no
experiment behind it; flat towns are cheap, mainly they teach the "no terrain" regime and that is a useful control.
Composition of big cities from several runs is an inference-time feature of a model that already has boundary
conditions; it adds no learning claim and should not be in this paper.

**Stat.** Changing the eligibility rule now, after seeing which towns look wrong, is the textbook garden of forking
paths; and it breaks the only property that makes the E1 sample defensible, namely that it is the same seeded walk as
M20 with a frozen rule. Two anecdotes (both of which the DEM contradicts) do not justify a rule change. The under-street
measure should be a **pre-declared reporting and stratification variable**, defined in code before it is computed for
held-out data, with bands fixed from train only. On country: a ≤ 20 % cap applied now is post hoc and would drop
accepted towns by an arbitrary order; better a pre-declared **inverse-frequency sample weight** (cap the effective
weight of any country at 20 %) as a sensitivity arm, and report leave-one-country-out results for BRA and ITA.
n = 8 cities means no statistical claim about cities whatsoever.

**Urban.** Slope under the streets is the urbanistically meaningful quantity ("how steep are the streets people
drive"), but a town on a hill whose streets follow the contours is a hill town exactly *because* of that adaptation;
selecting on low street grade would remove the most interesting cases and selecting on high grade would favour badly
adapted grids. So it belongs in description, not eligibility. Brazil and Italy dominate because hill towns are where
they are (Mediterranean, Andean, Brazilian highlands); a per-country cap trades a geography bias for a sampling
artefact, and two countries do not equal two morphologies (Brazilian hill peripheries and Italian medieval cores
differ more within each country than many cross-country pairs). The real gap is regional: almost no East/South Asian,
African (except Algeria) or North-European towns. Composite big cities: real multi-centre cities (conurbations of
merged towns) do exist, but planned cores, arterial hierarchies and density gradients over 10+ km are not the sum of
towns; seam realism is a weak evaluation.

**Games.** Small towns and villages are what most open-world and city-builder games need on hills; a stated
small-town scope is honest and useful. Composing a city from several surrounding-aware generations is exactly how
designers want to work (paint a district, keep neighbours fixed), and `connect_to` plus region masks are already in
the API sketch (§6.3); but making it work means boundary conditions (fixed incoming roads at the mask edge), a shared
main-road layer across runs, and density continuity, none of which exists yet. Show one qualitative demo if it is
free; do not claim it. 75/25 is fine for the product; the API should expose the flat case regardless.

**Auditor.** Facts the paper must state: the walk selects by built-weighted outline slope ≥ 12 % (M20 frozen rule),
the scope is small (all built-up < 3 km², 114/122 towns), 43 % of towns are from two countries, the East-Asian stratum
could not be filled because of OSM incompleteness (a coverage bias, not random), the data source changed from Overpass
to Geofabrik extracts mid-walk (snapshot dates differ; must be logged per town and reported), and this ruling and the
previous one were made after inspecting train maps and distributions. The under-street table above was computed on
train data only and is exploratory. The DUC_7754 disagreement between map and DEM must be checked (one elevation
profile against a second DEM, e.g. Copernicus GLO-30) before anyone writes "slope" in the paper as if FABDEM were
ground truth. No rule below may be applied before its text is committed.

**Chair's ruling.**
1. **Eligibility unchanged.** The walk keeps M20's frozen rule (built-weighted median outline slope ≥ 12 %, bands A/B
   at 20 %). Reasons: comparability with M20 and with the 122 accepted towns, no post-hoc selection, and the exploratory
   data do not show the outline measure misclassifying the cited towns. The paper says the rule describes *the land
   the town sits on*, not its streets.
2. **Under-street slope: reporting and stratification variable (rule U1 below)**, not a filter and not a control
   input in this paper.
3. **Country:** no cap and no removal. Pre-declared sensitivity arm with country-capped weights and leave-one-country-out
   for BRA and ITA (rule C1). The walk continues unchanged; new candidates do not change the selection rule.
   "More candidates" alone is not enough and the paper must say so (country table, region gaps).
4. **Scope:** accepted as **small hill towns and small cities** (GHSL dense urban clusters and small urban centres;
   built-up ≤ 3 km² in the data). Large cities are outside the claims. **Composition of big cities from several
   surrounding-aware generations is not in this paper**: at most one clearly labelled qualitative figure in the
   discussion, no metric, no claim. It is a follow-up paper with its own pre-registered evaluation (rule S1 lists what
   it needs).
5. **Flat towns:** included, ratio fixed before training (rule F1).
6. **Density coverage for E3:** report counts per band (rule D1); a band with < 15 towns is reported but not used for
   a band-level claim.
7. **Before anything above is applied:** commit this section and `scripts/m22_under_street.py`; log the
   Overpass→Geofabrik switch with per-town snapshot dates; check DUC_7754 against a second DEM (descriptive note only,
   no rule change whatever it shows).

### Rule texts (to be committed before they are applied)

**U1 – under-street slope (descriptive).**
* Streets: `real['vehicular']['unit_native']` (vehicular streets inside the outline), edges ≥ 1 m.
* Terrain: the town's `terrain32` (FABDEM, 32 m), bilinear sampling.
* Measures, per town: (a) **street grade** = length-weighted median over edges of |Δ elevation| / length × 100 between
  edge end nodes; (b) **terrain slope under streets** = length-weighted median of `slope_pct` sampled at 6 evenly
  spaced points per edge; (c) share of street length with grade > 8 %.
* Use: reported for every training, dev and confirmation town; E2/E3/E6 results additionally reported by terciles of
  (b), with tercile cut points computed once on the E1 + M20 train-H train towns, recorded in this log and not changed.
* Not used for eligibility, exclusion, weighting or as a model input in M22. Stated limitation: 32 m DEM, node-to-node
  grades underestimate steep short segments; FABDEM errors not quantified.

**C1 – country balance (sensitivity).**
* Primary training uses all accepted towns unweighted.
* Sensitivity arm for E2 and E3: per-town sample weights, equal within a country, chosen as the smallest change to
  uniform weights such that every country holds ≤ 20 % of total weight (iterative capping and renormalisation); plus leave-one-country-out for BRA and ITA. Reported whatever
  the result; if the primary and the weighted arm disagree in the sign of the main effect, the paper says the result
  is country-dependent.
* The country table (n and share per country, and per region stratum) is published with the data.

**F1 – flat towns in training.**
* Flat towns are the M20 train-flat accepted towns (built-weighted median slope < 12 % under the M20 rule; currently 21)
  plus any further flat towns drawn by the same walk.
* Training mix: hill : flat = 3 : 1 by town count (cap at the available flat count; no duplication).
* Every result is reported separately for the flat band and for hill bands A (12–20 %) and B (≥ 20 %), and for U1
  terciles; no pooled-only claims.

**D1 – density coverage for E3.**
* Bands of outline street density (km/km², the E3 control variable): terciles computed once on the train towns and
  recorded here. Count towns per band × slope band (A/B/flat) before E3 runs. A cell with < 15 towns is reported
  descriptively and excluded from cell-level claims; the E3 endpoint is pooled over towns.

**S1 – conditions for the later composition study (not this paper).**
The generator must support: a region mask; fixed boundary conditions (existing roads and their classes and grades at
the mask edge, `connect_to`); a main-road layer that can extend an existing network; density continuity across the
edge. Evaluation, pre-registered then: seam metrics (junction density, dead-ends, grade breaks and class
discontinuities in a band around each seam vs the same band in the interior and in real towns), and comparison of
composed cities against real multi-centre cities (conurbations formed from merged towns) at matched size, with real
large cities as a held-out set drawn by a seeded walk. Until then, no claim about cities above the data's size range.

## 2026-12-03 — E1 OSM source: Geofabrik extracts prepared (not yet switched)

Reason: the public Overpass instances were overloaded (overpass-api.de "at capacity", maps.mail.ru 504, kumi 500);
E1 paused at 2,918 / 5,000 candidates (122 accepted).
* `scripts/m22_e1_walk.py`: env `E1_OSM_SOURCE=geofabrik|overpass` (default overpass, behaviour unchanged). Geofabrik
  mode: smallest containing extract from index-v1.json (several merged at a border), one download at a time,
  resumable, md5-verified, kept at data/raw/geofabrik/<region>.osm.pbf + sidecar JSON (url, md5, bytes, replication
  timestamp). Per town: `osmium extract -b` of the same bounds as the Overpass queries + `tags-filter` with the same tags
  (gate: w/highway, complete ways; build clip: the m20_towns query tag set, `smart`), written in the formats the gate and
  m20_towns read; the cuts are kept. Results record osm_source, extract and extract timestamp. New subcommands
  `regions` / `fetch` / `cleanup` / `equiv`. Option `E1_GF_MERGE=1`: never a continent extract where country extracts
  can be merged.
* Data are current (extract timestamp 2026-12-01T20:58:13Z), not attic data at the pinned snapshot 2026-11-27.
* Equivalence check (data/processed/m22/walk/e1/equiv/equiv.json), 5 accepted + 3 gate-failed train towns
  (DUC_1622, DUC_21096, DUC_26616, DUC_20554, DUC_26972; DUC_1625, DUC_14384, DUC_26451): ways, vehicular km, built
  cells, coverage and the gate decision identical for all 8 (0 flips; largest difference DUC_1622 vehicular km 67.53
  vs 67.52). Domain vehicular-class km of the build clip: DUC_1622 164.46 vs 164.45, DUC_21096 43.78 vs 43.78.
* Not switched: the remaining 2,082 candidates need 101.4 GB of extracts under the smallest-containing rule (border
  towns pull europe 35.6 GB, north-america 19.6, asia 16.6, africa 8.0, south-america 4.2) — over the 60 GB limit.
  With `E1_GF_MERGE=1`: 18.8 GB (91 extracts). Awaiting a decision.

**Switch applied (3 Dec 2026, evening):** E1 now runs with `E1_OSM_SOURCE=geofabrik`, `E1_GF_MERGE=1` (border towns cut
from merged neighbouring country extracts; about 18.8 GB over 91 extracts), 6 jobs. Towns before the switch carry the
Overpass pin (2026-11-27); towns after carry the extract timestamp, recorded per result (`osm_source`,
`osm_extract_timestamp`). Big regional extracts are deleted after E1 (`m22_e1_walk.py cleanup`); per-town cuts are kept.

## Terrain description measures and street–terrain alignment check (protocol, 4 Dec 2026)

Written and committed before any number below is computed. Train data only (E1 accepted towns, M20 train-H, M20
train-flat); no hold-H, study-H, dev-H P2, M12 test, M15/M17 metros or sealed data. Script:
`scripts/m22_terrain_measures.py` (m22 stage contract: `list` / `run <id>` / `done <id>` / `summarize`; one town per
job, single-threaded, result written atomically to `outputs/m22/terrain/results/<id>.json`). The E1 set is the accepted
ids present when the run starts (E1 is still walking); the count is recorded in the summary.

Common inputs: streets = `real['vehicular']['unit_native']` (vehicular streets inside the GHSL outline), edges ≥ 1 m;
terrain = the town's `terrain32` (FABDEM, 32 m), bilinear sampling (as `scripts/m22_under_street.py`).

**(a) U1b – street grade, corrected.** Each edge is sampled every 10 m (n = ceil(L/10)+1 evenly spaced points,
endpoints included); edge grade = Σ|Δz| between consecutive samples / L × 100. Per town: length-weighted median edge
grade and share of street length with grade > 8 %. U1(a) took |z(end) − z(start)| / L, so an edge that climbs and then
descends (over a spur or across a gully) cancelled to a low grade (PI's observation); U1b replaces U1(a) for all
reporting. U1(b) (terrain slope under streets) and the rest of U1 are unchanged. Caveat: on a 32 m DEM, Σ|Δz| at 10 m
spacing mostly integrates the interpolated surface, so it still smooths sub-32 m relief; it is an upper-bound-ish
correction of the cancellation, not a field measurement.

**(b) E1 street-envelope slope.** Region = `shapely.concave_hull` of the vehicular street geometry inside the GHSL
outline (all vertices of the 10 m–densified unit_native edges), `ratio = 0.3`, buffered by 30 m. Ratio 0.3: 0 gives
the tightest hull (it follows individual streets and splits into slivers), 1 the convex hull (fills unbuilt valleys and
bays between arms of the town); 0.3 follows the large indentations of the network while staying one region at town
scale. It is fixed here and not tuned. 30 m ≈ one DEM cell plus a half block of frontage. Measure = median `slope_pct`
over `terrain32` land cells whose centre lies inside the region; also its area. **Reporting and stratification only:**
never a filter, never an eligibility or weighting rule, never used in generation or training. The envelope is a
measurement region; its boundary is **not** added to any network and creates no roads. Caveat: it is derived from the
streets, so it is partly a function of the model's output (same circularity as U1); it describes where the streets are,
not the land the town was given.

**(c) Alignment check.** For each town, shift the street network (not the DEM) by (dx, dy), dx, dy ∈ {−20, −15, …, +20} m
(81 shifts), and recompute the length-weighted median U1b grade on the same streets. Record the grade curve over all 81
shifts, the minimising shift (ties: smallest |shift|), its magnitude, and the grade reduction at the optimum (median at
0 minus minimum, absolute and relative). Pre-declared reading: if the minimum lies at |shift| ≤ 5 m for most (> 50 %)
hill towns, alignment between OSM streets and FABDEM is adequate at the DEM's resolution. Reported: the distribution of
the minimising |shift|, the share of towns with minimising |shift| > 10 m (listed and flagged), and the reduction at the
optimum. A minimum near 0 is expected only where streets follow contours; in flat towns the curve is flat and the
minimum is noise, so the M20 train-flat towns are reported separately and do not enter the reading. No correction is
applied to any data on the basis of this check unless the PI decides so later.

## PI decision on the flat share (4 Dec 2026)

Hill : flat = **5 : 1** by town count (about 100 hill + the 21 M20 flat train towns), replacing the committee's 3 : 1
(F1). Reason given by the PI: hill towns already contain flat streets (valley floors, ridge tops), so flat street
patterns are learned from them too; the flat towns cover fully flat settlements. Results are still reported per slope
band (flat, A, B, U1b terciles), never pooled only. Recorded before any training.

## E2 protocol: learned main-road cost vs hand cost (4 Dec 2026)

Written and committed before any training on the full set. Development experiment (M22_PLAN §7, ruling 4), train
data only: M20 train-H (26), E1 accepted (list read from `configs/m22_e2_e1_ids.txt`, a parameter; snapshot of 4 Dec,
128 towns; to be replaced by the final E1 list, and the list's sha256 is recorded in the outputs), M20 train-flat at
hill : flat = 5 : 1 (PI, 4 Dec; with 154 hill towns all 21 flat towns enter). Every id is refused if it is in the M20
dev / hold / study lists. No hold-H, study-H, dev-H P2, M12 test, M15/M17 metros or sealed data. Script:
`scripts/m22_e2_maincost.py` (stages `e2_prep`, `e2_train`, `e2_eval`; m22 runner contract).

**Hypothesis.** A cost learned by maximum-margin planning places main roads closer to the real ones than the hand cost
of M21 X7 / the hierarchical least-cost generator, on held-out towns, with the same router and the same grade cap.

**Problems.** Main roads = OSM classes 0–1 (major, mid) of `real['vehicular']['unit_native']`. Problems = links of the
main-only subgraph (chains between nodes of degree ≠ 2), ≥ 300 m, closed loops dropped (X7's rule). Real path = the link
polyline. Exploratory count (prep only, no routing results seen): 2,403 problems; E1 towns median 7 (35 of 128 have
< 5, 2 have none), train-H 17, flat 18.

**Router (identical for every arm).** terrain32 (FABDEM 32 m) cubic to 8 m, water nearest; 8-connected undirected grid;
edges with along-edge grade > **12 %** removed (hard cap; switchbacks only from the router); scipy Dijkstra; each
problem routed in a window = bbox of the real path + max(300 m, 0.5 × chord); endpoints snapped to the nearest cell.
Reachability depends only on the cap and the window, so it is identical across arms.

**Arms.** (1) **hand**: len × (1 + (g / 0.08)²) × (6 if water) (X7 / C-proc). (2) **learned** (primary): hand ×
exp(3 tanh(f / 3)), f from a CNN (40,529 parameters; 8 cell features at 8 m: slope, dz/dx, dz/dy, curvature at 16 m,
TPI 100 m and 300 m, water, GHS-BUILT-S 2020 share; dilated 3×3 convs 1-2-4-8-16, width 32, 16-d embedding) and a shared
edge head (mean embedding of the two cells + along grade, grade², cross slope). Head output initialised at 0, so the
model starts at the hand cost and learns a bounded multiplicative correction. The street network is never an input.
(3) reference: the straight segment. Secondary arms: **cw** (C1 country-capped town weights ≤ 20 %), **lowpass**
(leakage control: CNN inputs and learned edge features from z smoothed with a 48 m Gaussian; hand factor and cap
unchanged), **locoBRA / locoITA** (trained without that country, evaluated on its towns).

**Training.** Maximum-margin planning (Ratliff, Bagnell & Zinkevich 2006) with multiplicative loss augmentation:
per problem [c(real) − c_aug(P*)] / len(real), c_aug(e) = c(e)(1 − α min(1, d_e / 50 m)), P* = Dijkstra on c_aug
(capped graph), c(real) on the real path's 8-connected cell chain with the uncapped cost (real roads can exceed the cap
on the DEM); plus λ·mean(f²). α = 0.5, λ = 0.01, Adam lr 1e-3, one step per town (mean over its problems; towns weigh
equally, or C1 weights in cw), 12 epochs, no early stopping, no validation-based selection (last epoch kept).
**No pilot tuning:** every value above is fixed a priori. The only runs before this commit were a code smoke test on
train-H UC_3370 and DUC_28267 (2 epochs) and a 1-epoch timing run on 20 training towns; their numbers are not used to
choose anything. All are training towns and are excluded from nothing.

**Folds and seeds.** 5 town-level folds, round robin in sha256(id) order within each set (train-H, E1, flat); frozen
in `outputs/m22/e2/towns.json` at first use. Primary: 5 folds × seeds 0, 1, 2 (15 models); cw and lowpass: 5 folds ×
seed 0; locoBRA, locoITA: seed 0. 27 training jobs.

**Endpoint (pre-declared, M22_PLAN §7).** Per town: share of real main-road length (problems' real paths, 5 m samples)
within 50 m of the routed path, unreachable problems scored 0; learned = mean over the 3 seeds of the model whose
fold excludes the town. Unit = town; difference learned − hand; 95 % interval by town bootstrap (B = 10,000, seed 0,
percentile), two-sided sign-flip p (B = 10,000, seed 0). Towns with no problem are reported and dropped.
**Success:** mean difference > 0 and the interval's lower end > 0. **Failure:** upper end < 0. **Inconclusive:**
otherwise. On failure or inconclusive, ruling 4 applies: the hand cost is used and no learning claim is made.

**Secondary (reported whatever happens, no claim from them; subgroup verdicts only with n ≥ 10):** reachable-only
score; slope band flat / A / B; U1b terciles (u1b_grade_med, cuts on E1 + M20 train-H from
`outputs/m22/terrain/terrain_measures.csv`, recorded in the summary); per set; C1 (cw arm; primary arm reweighted;
LOCO BRA and ITA; primary without BRA / without ITA); lowpass (if the gain disappears under low-pass inputs, the gain is
read as possible street-bed leakage; the hand cost and cap still see the unsmoothed DEM in every arm); with / without
the map-completeness exclusions (hook `E2_EXCLUDE`; threshold not yet computed, so this row is empty until it is);
the straight-segment reference. Known limitation: per-town scores of small E1 towns rest on few problems.

**Stopping rule.** One look at the evaluation. Crashed jobs re-run with the same seed; a job that fails three times
counts as missing and is reported; no arm, parameter or town is changed after results are seen.

**Machine.** Lab server nlpgpu7, one V100 (GPU venv, torch 2.14.1+cu126) for `e2_train`, at most 4 concurrent jobs, one
CPU thread each (Dijkstra is CPU); `e2_prep` / `e2_eval` on the same server, CPU venv, one thread per job.

## E1 rule amendment B (post hoc, 4 Dec 2026)

**What happened.** E1 finished its 5,000 listed jobs (`E1_K=5000`; data/processed/m22/walk/e1/results: 168 accepted,
143 gate-failed, 4,644 ineligible, 45 no DEM). The frozen replay (`summarize`, strict rule) stopped at **51** accepted
(26 M20 train-H + 25 E1; target 100): stratum R3:town (East Asia) could not supply its next town (DUC_72159, rank
3684, not among the 5,000 listed candidates), and R1:city, R2:city, R3:city were exhausted. Under the frozen rule the
walk stops at the first stratum that cannot supply its next candidate.

**Change (amendment B).** A stratum that cannot supply its next town (next candidate without a result) **drops out of
the rotation**, as an exhausted stratum already does; the other strata continue in the same round-robin order. Every
other part of the rule is unchanged (list order, terrain eligibility ≥ 12 %, ≤ 2 accepted per 1° block counting
train-H, OSM gate, build success). Target raised to **200** (the "200 later" of the walk's docstring) so that the
amended walk runs until every stratum has dropped out or is exhausted. Implemented as `m22_e1_walk.py summarize
--amend-b` (or `E1_AMEND=B`); it writes `train_accepted_e1_amendB.csv`, `e1_walk_log_amendB.csv`,
`e1_status_amendB.json`; the strict replay (default) and its files are unchanged; no result file was touched.

**Post-hoc disclosure.** The PI chose B on 4 Dec **after** seeing the walk's outcome (the strict stop at 51 and the
168 accepted results). It is a deviation from the frozen rule and is reported as such in the paper. Logged before any
E2 training.

**Outcome of the amended replay.** 120 accepted (26 train-H + **94 E1**), not 168: the other 74 accepted results fall
in 1° blocks that already hold 2 accepted towns when the replay reaches them (the block cap is part of the frozen rule;
the job list only pre-filtered blocks capped by the 26 train-H towns, so these jobs ran but the replay does not take
them). Strata dropped under B: R3:town at 51 accepted (DUC_72159), R4:town at 81 (DUC_9916), R2:town at 120
(DUC_6273); all others exhausted. E1 by stratum: R1:town 27, R2:town 42, R2:city 3, R3:town 4, R4:town 14, R4:city 4
(R1:city, R3:city 0). East Asia (R3) contributes 4 E1 towns, all from the strict part of the walk.

**Map-completeness rule** (as revised 3 Dec; vehicular km inside the outline per km² of GHSL built-up). Threshold =
minimum over the 26 M20 train-H towns = **40.26** (UC_8956), computed today, not changed afterwards. Excluded: **0** of
94 (primary) and **0** of 25 (strict); E1 minimum 42.94. The with/without sensitivity row of E2 is therefore identical
to the primary row (`configs/m22_e2_completeness_excluded.txt` is empty). Script: `scripts/m22_e1_lists.py`
(outputs/m22/e1_lists/completeness.json).

**E2 reported under both lists.** Primary = amended walk, `configs/m22_e2_e1_ids.txt` (94 E1; with 26 train-H and
21 flat = 141 towns), outputs/m22/e2. Sensitivity = strict-rule list, `configs/m22_e2_e1_ids_strict.txt` (25 E1;
with 26 train-H and 51 // 5 = 10 flat = 61 towns), `E2_OUT=outputs/m22/e2_strict`. Same protocol, folds, seeds and
arms in both; each output directory freezes its own towns.json (and towns_source.json with the list's sha256) and
refuses a different list. Both verdicts are reported; if they disagree, the paper says so.

**D1 cells (primary training set, 141 towns).** Outline street density terciles on these towns: cuts **8.62** and
**11.91** km/km² (18 E1 towns not in the frozen terrain-measures set computed from real.pkl with the same formula).

| density \ slope | flat | A | B |
|---|---|---|---|
| low | 3 | 39 | 5 |
| mid | 3 | 36 | 8 |
| high | 15 | 29 | 3 |

Cells with ≥ 15 towns (cell-level claims allowed): low-A, mid-A, high-A, high-flat. All band-B cells and low/mid-flat
are descriptive only.


## E2 result (5 Dec 2026)

Verdicts by the pre-registered rule (95 % town-bootstrap interval of learned − hand, share of real main-road length within 50 m):

| List | Towns | Straight line | Hand | Learned (mean of 3 seeds) | Learned − hand [95 % CI] | Verdict |
|---|---|---|---|---|---|---|
| Primary (amendment B) | 140 | 0.606 | 0.590 | 0.586 | −0.004 [−0.009, +0.001], p = 0.12 | inconclusive |
| Strict (sensitivity) | 60 | 0.613 | 0.611 | — | −0.007 [−0.014, −0.001], p = 0.04 | failure |

Both lists agree in sign, so amendment B did not change the conclusion. The hand cost stays; no "learned main roads" claim.

Diagnosis (descriptive, after the verdict):
* the learned cost barely moved from the hand cost: on 6 held-out towns, learned-seed-0 routes overlap hand routes 99.8 % at 50 m; seed-to-seed overlap is 98-99 % (figure outputs/m22/e2/e2_seeds.jpg, numbers e2_seed_agreement.json, script scripts/m22_e2_seedlook.py);
* 18 % of real main-road length is steeper than the 12 % cap on the 30 m DEM, so no route exists and the problem scores 0 for every cost, but not for the straight line; on reachable problems hand 0.682 vs straight 0.614;
* problems are short (median 556 m) and the 50 m tolerance is generous, so straight lines already score 0.81 on problems under 800 m;
* flat towns: straight 0.85 vs hand 0.78.
* Failed eval: DUC_21096 (terrain patch too small for np.gradient); one town missing from the primary analysis.

Consequences: the main-road stage uses the hand cost. The cap-unreachable share says the 12 % cap is stricter than real main roads on a 30 m DEM; this is evidence for the user-set max-slope control (real towns break 12 %) and for reporting reachability separately.


## E2b (exploratory, post hoc, user request 5 Dec 2026): learned cost without the hand rule

**Status.** Exploratory ablation asked for by the user on 5 Dec, **after** the E2 result was seen. It does not change
E2's pre-registered verdict (inconclusive primary / failure strict; the hand cost stays) and no claim is made from it.
Written before any E2b training. Script `scripts/m22_e2b_nohand.py` (stages `e2b_train`, `e2b_eval`), config
`configs/m22_pipeline_e2b.json`, output `outputs/m22/e2b`. Re-uses the frozen primary town list and folds
(`outputs/m22/e2/towns.json`, 141 towns) and the E2 prep files read-only; nothing in outputs/m22/e2 is written.

**Arm "nohand".** cost(e) = step length × exp(f(e)), f = 3 tanh(h / 3) from the same CNN (same 8 cell features, same
widths and dilations) and an edge head whose inputs are the mean embedding of the two cells plus raw edge features:
along grade g / 0.1, (g / 0.1)² / 10, cross slope / 0.1 and the edge water flag. No factor (1 + (g/0.08)²), no water
× 6: any slope or water penalty must be learned from the data. The head's last layer starts at zero, so training starts
from cost = step length (plain shortest distance under the cap), not from the hand cost. Bound e^±3 (×0.05..×20; the
hand cost at the cap is ×3.25, water ×6, both inside the range). Regulariser λ·mean(f²) now pulls toward plain length.
Everything else as E2: the 12 % cap (a constraint of the router, kept), windows, snapping, max-margin loss (α = 0.5,
λ = 0.01, Adam 1e-3, 12 epochs, last epoch), 5 folds × seeds 0, 1, 2 (15 models), held-out-fold evaluation, endpoint
(share of real main-road length within 50 m, unreachable = 0), town bootstrap / sign-flip (B = 10,000, seed 0).

**Comparisons (all paired by town, exploratory).** nohand − hand; nohand − straight; nohand − E2 learned (main, mean
of 3 seeds, from outputs/m22/e2/eval); plus reachable-only. The hand and straight scores are recomputed in E2b and
checked against E2's. Also reported: the implied grade penalty, i.e. the median learned multiplier by along-grade bin on
dry edges of held-out towns, normalised to the 0–1 % bin, against the hand curve 1 + (g / 0.08)².

**Expected reading.** The nohand − hand gap says how much the hand rule contributes beyond what data alone gives: if
nohand ≈ hand (and its implied grade curve rises like the hand curve), the data recover the rule and the hand rule adds
little; if nohand < hand, the prior carries information that 141 towns and this loss do not recover; if nohand >
hand, the zero-initialised E2 correction was too close to the prior to move. nohand − straight says whether learning
anything beats the trivial reference under this endpoint (E2: straight > hand).

**E2 eval fix.** DUC_21096 failed E2 eval with "terrain patch too small for np.gradient": it has **no** main-road
problem (prep stores a 1×1 placeholder crop). `run_eval` now writes a 0-problem record without building the graph for
such towns. Towns with problems take the unchanged code path, so no other result changes; the protocol drops
0-problem towns anyway, so E2's 140 towns are the complete analysed set (not 140 of 141 by failure). E2 outputs are
not re-run or rewritten.

## Hierarchical generator (E3 prep), design and protocol (5 Dec 2026)

Written before any run of the new stages. PI's vision, approved by the user on 5 Dec: **main roads first** (hand-rule
least-cost router, E2 showed learning adds nothing), then **local streets** grown by the learned model around the fixed
main network, everything under the user controls. Development work on training towns only (M20 train-H, E1 primary
list, M20 train-flat as frozen in `outputs/m22/e2/towns.json`); no sealed or held-out data.

**Main-road stage** (`src/urbanmorph/graphs/main_roads.py`, CLI `scripts/m22_hier.py mains`).
* Grid: the domain terrain (4 m) taken every 2nd cell (8 m), water from the domain water layer; 8-connected; an edge
  whose along-edge grade exceeds the user's **max drive grade** (default 12 %, E2's cap) does not exist. Cost = the E2
  hand cost len × (1 + (g / 0.08)²) × 6 on water. Exact Dijkstra (scipy).
* Terminals (node pairs to connect): (1) the user's **start points** (default: the built-up-weighted centroid of the
  region); (2) the user's **connect_to** points (external roads to reach; snapped to the nearest routable cell);
  (3) **density peaks**: the density map (default GHS-BUILT-S 2020 share, smoothed over 150 m; or a user-painted map),
  greedy non-maximum suppression, peaks ≥ 0.15 built share, ≥ 400 m apart, at most max(2, round(3 × built-up km²)), ≤ 12.
* Connection: Steiner tree by the shortest-path heuristic (Takahashi & Matsuyama 1980): the network starts at the
  first start point; repeatedly a multi-source Dijkstra from every network cell finds the cheapest terminal and its
  path is added (so roads merge into a shared trunk instead of running in parallel). Then **loops**: terminal pairs
  whose cost along the network exceeds 1.6 × their direct least cost get the direct route, best ratio first, at most
  max(1, terminals // 3); a loop is re-checked after each addition. Terminals that no route reaches under the grade
  cap are dropped and reported (unreachable count is part of the output, never hidden).
* Output: polylines simplified at 6 m, a RoadGraph of class 1 (mid; connect_to routes class 0), crop metres.

**Local-street stage: is retraining needed? Not first.** The base generator (TNg_s0, M19 A0 sampler: NA-SMC 4
particles, J potentials) already supports a pre-drawn graph: `GenState.add_given` (M10 / M16 KAIST anchors) puts the
given edges on the canvas the model reads at every step (time −1), never opens their nodes, and a street that reaches a
given node queues it so growth continues from the backbone. The model was trained on whole vehicular networks drawn
step by step, so a drawn main network is a partial graph of the kind it sees in training. Conditioning therefore
starts **without training**: anchor = the main network; the class head is masked to class 2 (local) — classes 0–1 are
never generated (mains are given only: removes E0's class flicker and duplicate parallel mains) and class 3 is masked
(E0: the free pedestrian class is a collapse lever; the real local layer is vehicular OSM classes only, footway /
steps excluded, so class 3 has almost no support in the data, 0.3 %). Dead-end penalty kept (E0's "class masked" arm
was the closest to real; dropping both gave 41 junctions/km² vs real 67).
**Retraining is triggered only if** the no-training conditioning fails the E3 reading below on local streets
(junctions/km² or dead-end share outside the real towns' interquartile range on a majority of smoke towns, or
streets re-running along given mains). Then: data = train-H + E1 primary + flat towns of `outputs/m22/e2/towns.json`
(the frozen E2 set; same folds), input = real main roads (classes 0–1, drawn first, time −1) + terrain, target = real
local streets (class 2) step by step; fine-tune TNg_s0 with the main layer as the given prefix; folds as E2.

**Controls and the guarantee pass** (after the local stage): every local edge's grade is measured on the 4 m domain
terrain (8 m samples, max over the edge); an edge above **max drive grade** becomes a path (class 3) if **stairs
allowed** and its grade ≤ **max path grade**, else it is removed; with **guarantee drivable**, drivable components not
connected to the main network are removed. Region = the 2,048 m crop (E0's rule) or a user polygon.

**E3 evaluation (planned, fixed now).** Unit = town; towns = the 26 train-H towns' E0 crops and a fixed sample of E1
primary towns (first 24 in sha256 order), seeds 1–2; no sealed data.
* Control satisfaction, per control, share of runs (and of length) that satisfy it: drivable edges ≤ max drive grade
  (target 100 % after the pass), paths ≤ max path grade, no stairs when not allowed, every drivable edge connected to
  the mains when guaranteed, every start point and reachable connect_to on the network, unreachable terminals reported;
  density following: Spearman between the painted density and generated street km per 250 m cell.
  Tested at max drive grade 8 / 12 / 16 %.
* Realism vs the real towns on the same crop (E0 measures and code): junctions/km², dead-end link share, street
  km/km², block area median (polygons of the planar network ≥ 100 m²), street-grade distribution (8 m samples;
  share above 12 % and 20 %), main-road share of length; compared with E0's arms (full A0 187 junctions/km², 66 %
  pedestrian type; class masked 89; real 67).
* **Success** (fixed in advance): drive-grade and connectivity satisfaction 100 % of runs; median junctions/km² and
  dead-end share inside the real towns' interquartile range; median |generated − real| junctions/km² smaller than
  E0's class-masked arm. **Failure**: any guaranteed control below 100 %, or junctions/km² farther from real than E0's
  full A0. Otherwise inconclusive. Descriptive development numbers; no paper claim from training towns.

## Hierarchical generator (E3 prep), smoke test and design changes (5 Dec 2026)

(The design section above was committed inside 496354a, the E2b commit of the other agent, which picked up the file.)
Smoke test on train-H UC_3370 and UC_1376, seed 1, max drive grade 12 %, stairs allowed (max path grade 35 %),
guarantee drivable, connect_to = points where the real main roads cross the crop border. Code: `src/urbanmorph/graphs/
main_roads.py`, `scripts/m22_hier.py`; outputs `outputs/m22/hier/smoke_v5/` (results, hier_runs.csv, 3:2 figures).
Development smoke only, two towns, no reading of success or failure.

Design changes made during the smoke test, before any E3 run (reasons):
* terminals snap only into the **largest grade-capped component** of the grid (UC_1376: the start point fell on an
  isolated patch and the network reached 1 of 14 terminals; after the change 14 / 14);
* **grade-capped connectors** added to the guarantee pass (the learned local streets formed 20+ components that never
  touched the mains; with guarantee drivable, most were deleted): after the steep pass, each drivable component
  ≥ 80 m long is joined to the main network by its least-cost route under the cap if that route is ≤ 150 m; the rest
  are removed;
* the grade check uses the router's 8 m terrain (2 × 2 means of the 4 m GLO-30 crop), max over 8 m sub-steps per edge.

| Town | Mains km | Terminals reached | Connectors joined | Junctions/km² gen / real | Street km/km² gen / real | Dead-end share gen / real |
|---|---|---|---|---|---|---|
| UC_3370 | 10.6 | 12 / 12 (1 loop) | 50 of 131 components, 2.6 km | 87 / 232 | 13.3 / 25.0 | 0.29 / 0.13 |
| UC_1376 | 8.2 | 14 / 14 (0 loops) | 50 of 229 components, 2.4 km | 170 / 49 | 14.2 / 11.3 | 0.22 / 0.21 |

Problems seen (open):
* the grade measure is noisy: on it **41–42 % of the real street length** of these two hill towns is above 12 %, and
  routed mains (74 and 20 edges) and connectors (22 and 13 edges) exceed the cap after polyline simplification and
  bilinear sampling, so "drivable ≤ max grade" is not yet 100 %; the E3 control check needs a measure on which the
  router's own output passes by construction (e.g. cell-centre grades of the routed chain), fixed before E3;
* the steep pass turns 17–19 % of local length into paths (real data has almost none), which fragments the drivable
  streets (131 and 229 components before connectors);
* routed mains are wiggly (cell staircase + switchbacks on a noisy 30 m-derived DEM) and on UC_3370 climb into the
  hills from a start point at the built-up centroid; real mains follow the coast;
* junction density misses in both directions (under on dense UC_3370, over on UC_1376).
**Training:** not started. The no-training conditioning runs and the trigger in the design is read on E3, not on two
smoke towns.



## Hierarchical generator v2 fixes (19 Dec 2026, approved by the user; written before any code change)

Reason: the first smoke test (smoke_v5, UC_3370 and UC_1376, section above) is poor. Problems and the fix for each:
1. **Main roads go to the wrong places** (UC_3370: they climb into the hills instead of following the shore; targets
   were density peaks and a start point at the built-up centroid, both on noisy GHSL). Fix: targets from the
   **built-up area** only: GHS-BUILT-S clusters (smoothed share ≥ 0.15, connected cells), each cluster gives its
   densest cell and, if large, extra targets spread along the cluster (its **settlement spine**: k-means centres
   of the built cells, one per ~0.5 km²); the start is the densest cell of the largest cluster. The cost keeps E2's
   hand rule and multiplies it by a **terrain-position factor** that prefers valley floors and flat ground (cells above
   their 250 m neighbourhood mean cost more), a **coast factor** (land cells within 150 m of water cost less) and a
   **built-up factor** (built cells cost less). Inputs are terrain + water + built-up only; never real streets
   (connect_to stays the one flagged smoke-only use of real main roads at the crop border).
2. **Wiggly staircase routes; cap not guaranteed after simplification.** Fix: **16-neighbour** grid (knight moves
   added), routing on the declared terrain; then **grade-checked string pulling** (any-angle smoothing): a shortcut
   between two route vertices is accepted only if its grade stays ≤ cap on the declared terrain, else the vertices are
   kept; junction cells are kept as fixed vertices; no merge/resample step that moves vertices off the checked lines.
   **Declared terrain and measure** (one, used by the router, the smoothing, the pass and the validator): the 8 m
   grid (2 × 2 means of the 4 m GLO-30 crop), bilinear, grade of an edge = max |Δz|/Δs over 1 m sub-steps.
   A **hard final validator** measures every drivable edge (mains, connectors, local) on it; a failing local edge or
   connector is repaired (rerouted or removed, rule 3); a failing main edge fails the job. Compliance is reported.
3. **Local streets: tangled blobs, empty areas, many pieces, 17–19 % of local length turned into paths.** Fixes:
   (a) the learned local stage is **guided** without retraining: candidate continuations get a log-weight from the
   built-up density at their end point and a penalty if their grade (declared measure) exceeds the cap, and STOP gets
   more weight where there is no built-up area; (b) steep local edges: **reroute** under the cap between the edge's
   ends (detour ≤ 3 × length + 60 m) if possible; else **path only when stairs are allowed AND no reroute exists**;
   else removed; (c) **grade-capped connectors** reach up to 250 m; drivable pieces shorter than 150 m that cannot
   join are removed (minimum piece length).
4. **Density off both ways**: addressed through 3(a) (streets where the built-up is) and measured, not tuned to the
   real numbers of the smoke towns.
Smoke test v6: the two towns + 4 more train-H towns (no sealed or held-out data), figures and a table vs real in
`outputs/m22/hier/smoke_v6/`. Development numbers only.
**Unchanged:** the E3 readings, protocol, town lists, success / failure definitions and the retraining trigger fixed in
"Hierarchical generator (E3 prep), design and protocol" stay exactly as written; no success redefinition. The only
E3-relevant change is the one the earlier section asked to be fixed before E3: the drive-grade control is checked on
the declared measure above (the router's own output must pass it by construction).


## Hierarchical generator v2, smoke test v6 result (19 Dec 2026)

Code: `src/urbanmorph/graphs/main_roads.py`, `scripts/m22_hier.py`. Towns: UC_3370, UC_1376 + train-H DUC_18136,
UC_4729, UC_1478, UC_831 (m20 guard passes; nothing sealed or held out read), seeds 1–2, max drive grade 12 %, stairs
allowed (35 %), guarantee drivable, connect_to = real main roads crossing the crop border (flagged smoke default).
Outputs `outputs/m22/hier/smoke_v6/` (hier_runs.csv, results, 12 figures). Development smoke only, no E3 reading.

Settings reached while iterating on the smoke towns (each change made after looking at figures, disclosed here):
* guidance terms only **redistribute** weight among candidates (their log-sum is kept): without that, the steep
  penalty made STOP win and growth collapsed (UC_3370 local 10 km instead of ~40 km);
* final guide: k_dens 1.0 (ref 0.5, eps 0.1, never positive), k_steep 6, k_stop 1.5 (stop_ref 0.15), crowding
  1.0 per node beyond 2 within 35 m;
* steep pass: steep **dead-end tips** removed; reroute budget 4 × length + 100 m; a non-reroutable steep edge becomes a
  path only if it is needed for connectivity (its ends are otherwise disconnected), else removed; paths left without a
  drivable street are removed;
* router 32-neighbour (16 still gave staircases on hill sides); spine targets one per 0.3 km²;
* grade-capped connectors in passes (a joined piece extends the network); ≤ 250 m, or ≤ 600 m for pieces with
  ≥ 500 m of street (DUC_18136: its local streets grew 110–470 m away from the mains and none joined at 250 m).

Before (v5, seed 1) / after (v6, mean of seeds 1–2) vs real:

| Town | Junctions/km² v5 → v6 (real) | Street km/km² v5 → v6 (real) | Dead-end share v5 → v6 (real) | Drivable within cap | Path share of length | Drivable pieces |
|---|---|---|---|---|---|---|
| UC_3370 | 87 → 84 (232) | 13.3 → 15.9 (25.0) | 0.29 → 0.22 (0.13) | v5 mains 74 + connectors 22 edges over → v6 100 % | ~18 % → 2.8 % (real 1.4 %) | 131 before connectors → 1 (real 7) |
| UC_1376 | 170 → 75 (49) | 14.2 → 11.4 (11.3) | 0.22 → 0.21 (0.21) | v5 mains 20 + connectors 13 over → 100 % | ~17 % → 3.2 % (real 0 %) | 229 → 1 (real 10) |
| DUC_18136 | – → 12 (85) | – → 4.2 (14.7) | – → 0.48 (0.13) | 100 % | 2 % (real 0 %) | 1 (real 3) |
| UC_4729 | – → 90 (38) | – → 12.6 (10.3) | – → 0.22 (0.11) | 100 % | 3 % (real 0 %) | 1 (real 3) |
| UC_1478 | – → 265 (98) | – → 24.7 (16.0) | – → 0.12 (0.14) | 100 % | 1.5 % (real 0 %) | 1 (real 9) |
| UC_831 | – → 66 (25) | – → 10.3 (8.7) | – → 0.24 (0.30) | 100 % | 4 % (real 0 %) | 1 (real 10) |

Grade control: 12 / 12 runs, every drivable edge (mains, connectors, local) ≤ 12 % on the declared measure (max
0.11999); 0 main edges over the cap (the validator would fail the job). Unreachable terminals: 0 in all runs.
On the same measure **42–49 % of the real street length** of these towns is above 12 %: the 30 m-derived terrain
is too noisy for a 12 % cap to mean the same thing as on the ground, so the cap removes or reroutes much more than
real streets would need (steep local edges per run 93–294).

Honest reading (figures looked at one by one):
* **better**: main roads now go through the built-up area and follow the coast on UC_3370; the drive-grade control
  holds by construction and by measurement; path share fell from ~18 % to 1.5–6 %; one connected drivable network;
  fewer tangled blobs; UC_1376 and UC_831 (seed 1) are close to real in km/km² and dead-end share;
* **still poor**: junction density is off both ways (median |gen − real| 62 junctions/km²; UC_1478 2.7× over,
  UC_4729 2.4× over, UC_3370 2.8× under, DUC_18136 collapses on seed 1: 2 junctions/km²); seed-to-seed variance is
  large (UC_831 44 vs 87); mains still switch back on steep hill sides and are heavier than real in rural towns
  (UC_831: real has one through road, the built-up targets give a branching network); local streets sometimes run
  parallel to the given mains; real towns have 3–10 drivable pieces in the crop (the guarantee forces 1).
* The built-up density does not set street density (UC_1478 is fully built up but real density is low), so the
  no-training guidance cannot fix density by itself. **Training:** not launched. The pre-registered trigger for
  retraining the local model conditioned on fixed mains is read on E3, not on smoke towns; on these 6 towns 4 of 6
  have junctions/km² far outside the real range, so the trigger is likely to fire at E3.

## E2b result (exploratory; run 5 Dec, logged 19 Dec 2026)

Learned cost without the hand rule (cost = step length × exp(g(features)), starting from plain distance), same folds, seeds, cap and endpoint as E2, primary list (140 towns). Paired town bootstrap, 95 % CI:

| Comparison | Mean difference [95 % CI] | Reading |
|---|---|---|
| no-hand − hand | −0.056 [−0.071, −0.041] (worse in 99 of 140 towns) | failure |
| no-hand − straight line | −0.071 [−0.101, −0.041] | failure |
| no-hand − E2 learned (with hand) | −0.052 [−0.065, −0.038] | failure |
| no-hand − hand, reachable problems only | −0.064 [−0.081, −0.047] | failure |
| per seed (0/1/2) − hand | −0.047 / −0.057 / −0.063 | all failure |

Means: no-hand 0.535, hand 0.590, straight 0.606. Same direction in the flat and band-A groups; band B inconclusive (few towns).
What it learned: slope does raise cost, but far less than the hand rule. Its cost multiplier at 10 % grade is 1.35–1.49 (hand: 2.4); at 12 % it is 1.42–1.58 (hand: 3.1). Water is ×2.0–2.1 (hand: ×6). Routes overlap the hand routes 81 %. Figure: outputs/m22/e2b/e2b_grade_curve.png.
Reading: data alone does not recover the hand rule's slope penalty and scores clearly worse. With E2 this supports using the published, hand-made least-cost rule for main roads. Exploratory only; E2's pre-registered verdict is unchanged.
Housekeeping: the run finished on 5 Dec but its results were not copied back or logged until 19 Dec, because the helper's report was lost.

## Local-street retraining on fixed main roads (protocol, 19 Dec 2026; approved by the user; written before any training or code change)

Reason (smoke v6, figures `outputs/m22/hier/smoke_v6/`): the learned local streets are tree-like branches hanging off a
single main road, long parallel bundles along contours, few cross-links, so one rarely drives from one main road to
another through local streets (real towns have blocks and through-streets); junction density is off 2–3× both ways.
The base model (TNg_s0) was never trained to fill in between a fixed main network. The user approved retraining now,
ahead of the E3 trigger (the trigger and the E3 protocol stay as written; this is an added, earlier step).

**Data** (training towns only; nothing sealed or held out: no M12 test, no M15 held-out metros, no M17 holdout, no
hold-H / study-H / dev-H P2, no `sealed/` dir). The frozen E2 town set `outputs/m22/e2/towns.json` (141 towns: 26
train-H, 94 E1 primary of `configs/m22_e2_e1_ids.txt`, 21 flat), same folds. Units = the kept 512 m windows of each
town's build (`real.pkl` "windows": ≥ COVER_MIN inside the settlement polygon, GLO-30 valid; graph = the vehicular
OSM network cut to the window, classes 0–3 as everywhere in M22), terrain = the window's GLO-30 4 m tile with its
256 m margin (the same arrays the generator reads at run time).
**Split by town:** validation = fold 0 (30 towns: 19 E1, 6 train-H, 5 flat); training = folds 1–4 (111 towns). No town
has windows in both. The E3 evaluation is unchanged; validation readings here are development numbers.

**Input / target.** Input = the real main roads (classes 0–1) drawn on the canvas at time −1 before anything else
(`sequence.make_trace(given=...)`, M10 option, the same mechanism `GenState.add_given` uses at generation), terrain
(elev, slope, water, valid, as TNg) and a new **built-up channel** (GHS-BUILT-S 2020 share, bilinear on the 4 m tile
grid + margin; the same source as v2 guidance and main-road targets). Target = the real local streets (classes 2–3),
step by step in the turtle order; main-road edges are never targets (the model never generates classes 0–1; at run
time classes 0, 1 and 3 stay masked as in v6). Starts: local components touching the mains start on a main node
(arriving along the main, M10 rule), others from the start head.

**Training.** Fine-tune TNg_s0 (all weights; the built-up channel's first-layer weights start at 0, so step 0 equals
TNg_s0). m12_train recipe unchanged (8 symmetries, 2.5 m node jitter with clean targets, batch 512 / start batch 128,
cosine schedule, checkpoints, resume) except: lr 3e-4 → 2e-5 (fine-tune), warmup 200, at most 30 epochs, patience 6;
model selection = lowest validation NLL per window (fold 0 windows, 2 fixed symmetries). Seed 0. One GPU.
Name `TNgL_s0` (local streets on fixed mains), checkpoints `checkpoints/m22/TNgL_s0/`.

**Evaluation (fixed now).** Towns: the 30 validation towns, E0's 2,048 m crop, seeds 1–2, max drive grade 12 %,
stairs allowed (35 %), guarantee drivable, connect_to as in v6 (flagged). Three arms, identical except the stated part:
* **v6**: TNg_s0 + v2 guidance + v2 pass (as committed in 3970a42);
* **retrained**: TNgL_s0 instead of TNg_s0 (same guidance, same pass, same mains);
* **retrained + block closure**: the retrained arm's output followed by the block-closure post-processing below.
Measures (all on the crop ∩ settlement polygon, E0's code for the first three; real = OSM vehicular, same crop):
* junctions/km² (E0); dead-end share (E0's dead-end link share); street km/km² (E0);
* **block count per km²** = faces of the planar street graph (all drivable + path edges, lines noded at crossings,
  `shapely.polygonize`) with area ≥ 100 m² whose representative point is inside the region, per land km²;
* **main-to-main link share** = share of local-street length (class 2–3, inside the region) that belongs to a
  local-only connected component which is a *link*: the component touches the main network (classes 0–1) at ≥ 2
  attachment nodes ≥ 50 m apart that lie on ≥ 2 different main-road segments (main segments = chains of main edges
  between main junctions / ends; an attachment at a main junction counts for every segment there). Local streets
  hanging off one main road as a tree, or off one main segment, score 0.
These two are added to the E3 realism set now, before E3 (E3's other measures and readings are unchanged).
**Reading (fixed in advance, no redefinition later):** per town, the mean over seeds; relative error = |gen − real| /
max(real, floor) (floors: 5 junctions/km², 0.05 link share). **The retrained model counts as better than v6 if the
median (over the 30 validation towns) relative error on junctions/km² AND on main-to-main link share are both lower
than v6's.** Worse if both are higher; otherwise mixed. The same reading is applied to retrained + block closure vs
retrained (contribution of the post-processing). Block count, dead-end share, km/km² are reported with the same
relative error, descriptively. Drive-grade compliance must stay 100 % in every arm (otherwise that arm fails).
Figures: 3:2 generated vs real per arm in `outputs/m22/hier/smoke_v7/`, every one looked at.

**Block closure (post-processing option, reported as its own arm).** After the guarantee pass: for each dead-end node
of a local drivable street (degree 1, not at the crop border), candidates = nodes of other drivable edges within
150 m straight line whose network distance from the dead end is ≥ 3 × the straight distance (or unconnected), i.e.
the link closes a block rather than doubling a street; the shortest grade-capped connector (`capped_route`, same
declared measure, ≤ 200 m and ≤ 2 × straight + 40 m) that does not cross an existing edge is added (class 2);
at most one per dead end; nearest candidates first. The hard validator is re-run after it.

## Local-street retraining: launch (19 Dec 2026)

Code (written after the protocol commit b8703da): `scripts/m22_local_train.py` (data + training, m22 runner contract),
`configs/m22_local.toml`, `src/urbanmorph/graphs/terrain_sequence.py` (optional `built` channel; older models are
unaffected because their channel lists do not name it), `scripts/m22_hier.py` (E1 / flat town loading, `HIER_MODEL`,
built-up channel at run time, `HIER_BLOCK_CLOSURE`, the two added measures), `scripts/m22_v7_compare.py` (the
pre-stated reading), pipeline `configs/m22_pipeline_local.json` (runner dir `outputs/m22/run_local`).
Local smoke (Mac, a few steps only): data for 4 towns, a 1-epoch pilot on 49 / 16 tiles, one hierarchical run with a
debug round cap, both arms; all ran. Server: the E1 window tiles and site configs were missing there and were copied
from the Mac before the run. Data: 2,086 windows (1,601 train from 111 towns, 485 validation from 30 towns); 1,589
windows contain main roads; 60,053 main edges (given) and 188,097 local edges (targets).
Training: nlpgpu7 GPU 0, nice 10, ~16 min per epoch (sample building on CPU is the bottleneck); epoch 1 validation
NLL 48.0 per window. At most 30 epochs (patience 6). The v6 arm runs on the 30 validation towns in parallel; the
retrained and block-closure arms start when training ends. Results will be logged in a separate section.

## Machu Picchu demo with the hierarchical generator (19 Dec 2026; demo only, not evaluation)

User request: a Machu Picchu plan from the M22 hierarchical generator, to compare with the earlier M21 plan
(NA-SMC improved, seed 2, `UrbanismProject_m21/outputs/latin_caribbean/cities/machu_picchu/..._s2_latin`, city tiles).
Machu Picchu is not a training or evaluation town and not a sealed or held-out metro (M15 reserved Lima and Trujillo
for Peru). Nothing sealed was read.

Code: `scripts/m22_hier_site.py` (site mode; m22_hier.py itself is unchanged). Inputs:
- the site's 2,048 m GLO-30 domain and water;
- planned built-up = max(GHS-BUILT-S, 0.5 inside the limits);
- start = the citadel;
- **connect_to = where the real access road (OSM vehicular ways, Hiram Bingham road) crosses the domain border**. This uses the real network as an input. It is allowed for a demo site and is flagged in every record.

Max drive grade is 12 %, stairs are allowed (≤ 35 %), with the drivable guarantee. Local streets, connectors and closures outside the limits (+16 m) are removed. Main roads may leave the limits only to reach connect_to.

Regions:
- **Ridge limits** (user feedback, 19 Dec; the default and shown first; a demo choice made by eye, not an evaluation rule): cells above 2,300 m with slope < 55 % on the DSM low-passed over 32 m, no water, within 700 m of the citadel, connected to it, then lightly closed, opened and hole-filled. Area 0.21 km², including the Huayna Picchu lower saddle. The suggested 35 % slope rule gave only 0.04 km² on GLO-30 (the ridge is terraced and steep), so the threshold was loosened. This is below the suggested 0.3–0.6 km².
- **Old ellipse limits** (site config, 1.43 km²).

Arms, seeds 1–3, server nlpgpu7 CPU (6 processes, nice 19):
- (a) v6 (TNg_s0);
- (b) retrained TNgL, **preliminary checkpoint, epoch 1** of at most 30 (a copy of `checkpoints/m22/TNgL_s0/best.pt` frozen at 09:33 server time as `outputs/m22/hier/machu/TNgL_prelim.pt`);
- (c) (b) + block closure.

Mean of 3 seeds:

| region | arm | junctions/km² | km/km² | dead-end | blocks/km² | main-link | drive ≤ 12 % | path share | drivable pieces |
|---|---|---|---|---|---|---|---|---|---|
| ridge | (a) v6 | 16 | 7.3 | 0.50 | 0 | 0 | 100 % | 0.3 % | 1 |
| ridge | (b) TNgL e1 | 19 | 7.4 | 0.45 | 0 | 0 | 100 % | 0.1 % | 1 |
| ridge | (c) + closure | 21 | 7.5 | 0.42 | 0 | 0 | 100 % | 0.1 % | 1 |
| ridge | earlier M21 | 214 | 29.1 | 0.11 | 97 | 0.98 | 22 % | 45 % | 154 |
| ridge | real OSM | 97 | 16.9 | 0.30 | 44 | 0 | 49 % | 62 % | 2 |
| ellipse | (a) v6 | 6 | 8.2 | 0.53 | 0 | 0 | 100 % | 1.1 % | 1 |
| ellipse | (b) TNgL e1 | 6 | 8.2 | 0.50 | 0.5 | 0 | 100 % | 0.5 % | 1 |
| ellipse | (c) + closure | 6 | 8.2 | 0.50 | 0.5 | 0 | 100 % | 0.5 % | 1 |
| ellipse | earlier M21 | 93 | 19.0 | 0.27 | 32 | 0.59 | 22 % | 45 % | 154 |
| ellipse | real OSM | 26 | 8.9 | 0.24 | 16 | 0 | 49 % | 62 % | 2 |

The first five measures are inside the limits. Grade, path share and pieces are over the whole network: generated = after cropping to the limits; M21 = its whole town crop; real = the whole domain.

Verdict (looked at every figure): the hierarchical output is a main-road skeleton with almost no local streets. The grade-capped main roads (10–12 km) are 100 % within 12 % and form one drivable piece. They also show stepped staircase artefacts on the switchbacks down the east flank.

The local stage grows little on this terrain. Most local edges fall outside the limits or on > 12 % slopes and are removed by the crop, the guarantee pass or the disconnection rule. On the ridge, (b) and (c) add only a few local streets near the citadel. There are no blocks in any seed.

As a town, the earlier M21 plan is much richer: a dense network on the ridge with blocks. However, 78 % of its streets exceed 12 % and it has 154 drivable pieces. Its density is also well above the real site's.

So the new generator wins only on drivability and connectivity. It loses clearly on urban fabric. The preliminary checkpoint (epoch 1) makes no visible difference to v6. Judge the retrained model only with the final checkpoint.

Figures (3:2): `outputs/m22/hier/machu/machu_hier_{ridge,ellipse}_s{1,2,3}_prelim.png`. Numbers: `machu_hier_numbers_{ridge,ellipse}_prelim.csv`.

**Repeat with the final checkpoint** (server, repo root; it waits for `local_train finished` in
`outputs/m22/run_local/runner.log`, freezes best.pt, then runs both regions with tag `final`; v6 results are reused):

    nohup sh scripts/m22_hier_site_final.sh > outputs/m22/hier/machu/final.log 2>&1 &

This watcher was started on the server at the end of this session (pgrep -af m22_hier_site_final). Then copy `outputs/m22/hier/machu/*final*` back and log the result here.


## Local-street retraining result (training finished 19 Dec; read 22 Dec 2026)

TNgL_s0: 30 epochs, validation NLL 48.0 → 21.7 per tile (best epoch 29). 30 validation towns × 2 seeds, pre-registered reading (median relative error vs real; lower is better):

| Arm | junctions/km² error | main-to-main link share error | blocks/km² error | dead-end share error | km/km² error | drive ≤ 12 % |
|---|---|---|---|---|---|---|
| v6 (old street model) | 0.77 | 0.51 | 0.82 | 0.39 | 0.45 | 100 % |
| retrained | 0.58 | 0.60 | 0.76 | 1.25 | 0.33 | 100 % |
| retrained + block closure | 0.52 | 0.42 | 0.73 | 0.42 | 0.34 | 100 % |

Medians (real): junctions/km² v6 118, retrained 38, closure 48 (real 64); link share 0.45 / 0.28 / 0.35 (0.81); blocks/km² 44 / 9 / 14 (26); km/km² 16.7 / 8.5 / 8.9 (12.0).
Readings, by the rule fixed in advance: retrained vs v6 = **mixed** (junction error down, link-share error up); block closure vs retrained = **better** (both down).
Plain reading: v6 over-builds (twice the real junction density); the retrained model under-builds (about 60 % of real junctions, a third of real blocks) and links main roads less. Block closure helps on every measure but does not reach real values. Drive-grade compliance is 100 % in every arm.
Demos with the final checkpoint: Machu Picchu (ridge limits) unchanged, almost no streets: a walking town under a car-only rule (outputs/m22/hier/machu/*final*). KAIST + Gung-dong + Eoeun-dong: the preliminary checkpoint (epoch 2) gives a plausible town (junctions/km² 256 vs real 208, blocks 85 vs 165, drive ≤ 12 % 100 %); the final-checkpoint rerun was launched 22 Dec (scripts/m22_hier_kaist_final.sh; the script had not been synced to the server on 19 Dec).


## Walking-town setting (design, 22 Dec 2026; approved by the user; written before any code change)

Reason: Machu Picchu is a walking town (inside the ridge limits the real network is 100 % footpaths and stairs), but the
guarantee pass deletes every local street steeper than the 12 % drive cap, so almost nothing is generated there.
**Control** (user setting, API/CLI): `mode="walking"` (default `mode="car"`, unchanged). In walking mode:
* **cars are guaranteed only on the main roads** (and the access road to connect_to): mains keep the 12 % drive cap and
  the hard validator (a main edge over the cap still fails the job);
* **local streets** (learned stage) are kept as drivable streets only if ≤ the drive cap AND drivably connected to the
  mains; otherwise they are kept as **paths** when their grade is ≤ the max path grade (default 35 %), marked as
  **stairs** when above the stairs threshold (default 20 %; stairs are derived from the declared grade measure, so every
  panel, including real OSM, is marked by the same rule), rerouted under the path cap if steeper (detour ≤ 4 × length +
  100 m), and deleted only if neither works;
* the local stage's guide uses the path cap instead of the drive cap for its steep penalty (else it avoids the slopes the
  setting is meant to allow);
* **connectivity guarantee**: every piece is reachable **on foot** from the main network; pieces may join through
  walking connectors capped at the path grade (same router and declared measure, ≤ 250 m / ≤ 600 m for pieces with
  ≥ 500 m), pieces that cannot join are removed; block closure (when used) joins dead ends with walking-capped paths;
* **measures**: drivable-only measures (drive ≤ 12 %, drivable pieces) are reported on the drivable network (mains +
  kept streets); new pedestrian measures: path km/km² (inside the limits), stairs share of path length, share of pieces
  reachable on foot (before the removal step) and path grade compliance (path length ≤ max path grade).
Default (car) behaviour is not changed; a check runs one training town seed in car mode before and after the change and
requires bit-identical graphs. This is a **demo / control feature**, not a new evaluation result: E3 will test it like
the other controls (max drive grade, stairs allowed, density cap) and its readings are not changed by this entry.
First use: Machu Picchu ridge limits and ellipse, final TNgL checkpoint, arms retrained and retrained + block closure,
both in walking mode, seeds 1–3 (server, ≤ 6 cores, nice 19).


## Walking-town setting: implementation and Machu Picchu result (22–23 Dec 2026; demo only, not evaluation)

Code: `scripts/m22_hier.py` (`guarantee_walking`, `walk_measures`, `block_closure(..., walk=True)`, `STAIRS_GRADE` 0.20),
`scripts/m22_hier_site.py` (arm `walk`, commands `walk` and `figure_walk`; car arms unchanged). As designed above, plus
one addition: after cropping to the limits, pieces no longer reachable on foot from the mains are removed again.
**Default unchanged:** UC_1376 seed 1, 12 % cap, run with the committed m22_hier.py and with the new one on the server:
graph (1,555 edges), measures and pass report identical (bit-for-bit JSON equality).
Runs: server nlpgpu7, final TNgL checkpoint (`outputs/m22/hier/machu/TNgL_final.pt`, epoch 29), 3 processes, nice 19,
seeds 1–3, ~1–2 min per run. Panel (c) is the earlier car-mode final run of the same checkpoint (retrained + block closure).

Mean of 3 seeds (measures inside the limits; drive grade, path share and pieces over the whole network; stairs = path
grade > 20 % on the declared measure, the same rule for every column):

| region | arm | junctions/km² | km/km² | dead-end | blocks/km² | path km/km² | stairs share of paths | paths ≤ 35 % | drive ≤ 12 % | drivable pieces | pieces reachable on foot before removal |
|---|---|---|---|---|---|---|---|---|---|---|---|
| ridge | walking, retrained | 19 | 7.8 | 0.45 | 0 | 1.4 | 9 % | 100 % | 100 % | 1 | 18 % |
| ridge | walking + closure | 26 | 7.9 | 0.32 | 0 | 1.6 | 9 % | 100 % | 100 % | 1 | 18 % |
| ridge | car + closure (earlier) | 19 | 7.9 | 0.47 | 2 | 0.2 | 0 % | 100 % | 100 % | 1 | – |
| ridge | earlier M21 | 214 | 29.1 | 0.11 | 97 | 16.6 | 65 % | 58 % | 22 % | 154 | – |
| ridge | real OSM | 97 | 16.9 | 0.30 | 44 | 16.9 | 60 % | 64 % | 49 % | 2 | – |
| ellipse | walking, retrained | 34 | 16.3 | 0.48 | 3 | 8.4 | 14 % | 100 % | 100 % | 1 | 8 % |
| ellipse | walking + closure | 39 | 16.5 | 0.37 | 5 | 8.7 | 14 % | 100 % | 100 % | 1 | 8 % |
| ellipse | car + closure (earlier) | 16 | 10.5 | 0.48 | 1 | 0.2 | 35 % | 100 % | 100 % | 2 | – |
| ellipse | earlier M21 | 93 | 19.0 | 0.27 | 32 | 8.6 | 65 % | 58 % | 22 % | 154 | – |
| ellipse | real OSM | 26 | 8.9 | 0.24 | 16 | 5.1 | 60 % | 64 % | 49 % | 2 | – |

Verdict (all 6 figures looked at):
* **The setting works as a control**: mains stay 100 % ≤ 12 % and one drivable piece; every kept path is ≤ 35 %; every
  kept piece is reachable on foot. On the ellipse, path length goes from 0.2 to 8.4 km/km² (real 5.1), so the generator
  no longer deletes the slopes.
* **Ridge: still almost empty** (path 1.4 vs real 16.9 km/km², no blocks). The bottleneck is no longer the grade rule:
  the learned local stage grows only 0.9–2 km of streets in the domain and most of it lies outside the 0.21 km² ridge
  (175–380 edges cropped per run); of the pieces inside, only 18 % can reach the mains on foot (most are shorter than
  the 150 m minimum for a connector) and are removed. Walking mode cannot add streets the model does not propose.
* **Ellipse: more fabric, wrong shape.** Paths are long parallel lines along the contours (dead-end share 0.48, blocks
  3–5 vs real 16), with few climbing links; real Machu paths climb the ridge as stairs (60 % of real path length is
  > 20 %, ours 14 %). Denser than real (34 vs 26 junctions/km², 16 vs 9 km/km²). The earlier M21 plan still looks more
  like a town (blocks, climbing stairs) but is not drivable (22 % of drivable length within 12 %, 154 pieces).
* Block closure on foot adds a few links (dead-end share 0.45 → 0.32 ridge) but almost no blocks.
Next step suggestion (not done): growing locals from the citadel inside the limits (start points as seeds of the local
stage) and a stairs-friendly guide (prefer climbing links) would be needed for a convincing walking town.
Figures (3:2): `outputs/m22/hier/machu/machu_hier_{ridge,ellipse}_s{1,2,3}_walking.png`; numbers
`machu_hier_numbers_{ridge,ellipse}_walking.csv`.


## E3 amendment A (23 Dec 2026; written and committed before any E3 run)

E3 runs as fixed in "Hierarchical generator (E3 prep), design and protocol" (5 Dec), with the v2 declared grade measure
(19 Dec) and the two added realism measures (19 Dec). The success / failure / inconclusive definitions are **not
changed**. This entry resolves ambiguities and adds the PI's extra controls; every addition is reported as such.

1. **Generator.** v2 main roads + **retrained TNgL_s0, final checkpoint** (`checkpoints/m22/TNgL_s0/best.pt`, epoch 29,
   md5 4ed04118…) + v2 guarantee pass. **Primary arm = retrained + block closure** (the 22 Dec reading favoured it);
   retrained without closure is reported too. (The 5 Dec text was written for TNg_s0 without training; the retrained
   model replaced it by the 19 / 22 Dec decisions. The reading is the same.)
2. **Towns.** Protocol set = 26 M20 train-H towns + the first 24 E1 primary towns (`configs/m22_e2_e1_ids.txt`) in
   sha256(id, UTF-8) hex order (the E2 fold order): DUC_8491, DUC_1539, DUC_2524, DUC_2328, UC_4340, DUC_7569,
   DUC_1397, DUC_9691, DUC_28392, DUC_7744, UC_2356, DUC_3875, DUC_14598, DUC_26560, DUC_73623, DUC_20554, DUC_20018,
   DUC_10663, DUC_3796, DUC_3591, DUC_13124, DUC_8654, DUC_18937, DUC_3684. **Added:** the 21 M20 train-flat towns of
   the frozen E2 set, because rule F1 asks for a flat band and the protocol set has none; reported separately, **not**
   in the pooled reading. Seeds 1, 2. E0's 2,048 m crop. Nothing sealed or held out (no M12 test, M15 held-out metros,
   M17 holdout, hold-H, study-H, dev-H P2, hold-H2 or `sealed/`).
   **Disclosure:** TNgL was trained on E2 folds 1–4, so 39 of the 50 protocol towns (and 16 of 21 flat) are its
   training towns; only fold 0 (11 + 5 towns) is unseen. Realism here is partly in-sample; fold 0 is reported apart.
   The protocol already says: descriptive development numbers, no paper claim from training towns.
3. **Control settings** (one control changed at a time from the default; default = max drive grade 12 %, stairs allowed,
   max path grade 35 %, guarantee drivable, GHSL built-up density, default start, connect_to = real main roads crossing
   the crop border (flagged), region = crop):
   * `base` (default); pass variants on the same local stage: `stairs_off`, `path20` (max path grade 20 %), `guar_off`;
   * `g8`, `g16` (max drive grade 8 / 16 %; protocol);
   * density map: `dens_half` (0.5 × built share), `dens_double` (min(1, 2 × share)), `dens_split` (west half
     min(1, 2 × share), east half 0.5 × share); the painted map feeds every use of built-up (main-road targets and cost,
     local guide, TNgL built-up channel);
   * `start_moved`: the default start mirrored through the crop centre, clipped to [200, 1,848] m, then the nearest
     routable land cell (the smoke showed a mirrored start in the sea);
   * `region_hex`: a regular hexagon, circumradius 850 m, centred on the crop; density 0 outside; connect_to projected
     onto its border (24 m inside); all routers (mains, reroutes, connectors, block closure) restricted to it (new
     optional `allowed` grid in `main_roads.Router` / `route_mains`; default None = unchanged); local edges with an end
     outside are removed;
   * `connect_mid`: connect_to = the four crop-side midpoints (8 m inside);
   * `walking`: mode="walking" as designed on 22 Dec (that entry says E3 tests it): guide steep penalty at the path cap,
     `guarantee_walking`, block closure on foot;
   * `rep`: `base` seed 1 rerun on 10 towns (first 5 train-H, first 5 E1) for the same-seed identity check.
4. **Satisfaction (hard; expected 100 % of runs).** Drivable edges (mains, local, connectors, closures) ≤ max drive grade
   on the declared measure (all runs); paths ≤ max path grade (stairs allowed); no path edge when stairs are not allowed;
   guarantee on: every drivable component contains a main edge; start: the snapped start cell centre within 1 m of a
   network edge; every connect_to the router reached within 1 m of the network (unreachable ones are counted and
   reported, not failures, as in the protocol); region: 0 m of any edge more than 1 m outside the hexagon; walking:
   every piece reachable on foot from the mains; same seed → identical graph. Descriptive: one drivable piece, guarantee
   off gives > 1 piece, different seeds → different graphs.
5. **Density following (soft control).** Protocol measure: Spearman between the painted density and generated street km
   per cell, per run; cells of **256 m** (8 × 8; 250 m does not divide the 2,048 m crop), cells with < 50 % water (and,
   in `region_hex`, centre inside). Real reference: the same Spearman for GHSL vs real streets. Added paired test against
   `base` (same town, seed): `dens_half` lowers and `dens_double` raises generated km in the region; `dens_split` raises
   the west/east km ratio. Reading: **follows** if ≥ 80 % of pairs move in the commanded direction, **partial** 50–80 %,
   **does not follow** < 50 %.
6. **Realism** on the crop ∩ settlement polygon (`region_hex`: ∩ hexagon), real OSM vehicular on the same region:
   junctions/km², street km/km², dead-end link share, blocks/km², main-to-main link share (E0 code and the 19 Dec code),
   main-road share, street-grade distribution = 8 m pieces on the declared measure, length-weighted share > 12 % and
   > 20 %. Per town mean of seeds; relative error |gen − real| / max(real, floor) as in v7.
7. **Reading (unchanged, made concrete).** On `base` default, primary arm, the 50 protocol towns: success = drive-grade
   and connectivity (connected to mains, start, reachable connect_to) controls at 100 % over all runs of all settings AND
   median junctions/km² and median dead-end share inside the real towns' IQR (same 50 towns) AND median |gen − real|
   junctions/km² < E0 class-masked; failure = any of those controls < 100 % OR median |gen − real| > E0 full A0;
   otherwise inconclusive. E0 references (committed `outputs/m22/e0/e0_runs.csv` at 5274e6d, per-town mean of seeds,
   E0's 4 towns): class-masked **142.5**, full A0 **156.1** junctions/km². Same reading reported for the retrained arm.
8. **Robustness** (base default, both arms): sets train-H / E1 / flat; slope bands flat / A / B; protocol 50 without BRA
   and without ITA (towns dropped from the evaluation; TNgL is not retrained without them, and the C1 training arms are
   not run for E3: they would need a retraining); C1 country-capped weighted medians (≤ 20 % per country); D1 outline
   density terciles (cuts 8.62 / 11.91) and D1 cells. **D1 counts** (protocol 50): low-A 20, mid-A 16, high-A 9,
   low-B 3, mid-B 1, high-B 1; flat 21: low 3, mid 3, high 15. Cell-level claims only for low-A, mid-A and high-flat
   (n ≥ 15); band B (5 towns) is descriptive only. Fold 0 vs folds 1–4.
9. **Run.** Lab server nlpgpu7, CPU venv, `scripts/m22_runner.py` with its own pipeline (`configs/m22_pipeline_e3.json`,
   run dir `outputs/m22/run_e3`), nice 10, ≤ 18 cores. 1,430 jobs (71 towns × 2 seeds × 10 settings + 10 repeats);
   estimated 3–4 min each → about 5–6 h. One look; crashed jobs are retried by the runner with the same seed; a job
   failing three times is reported missing. Code: `scripts/m22_e3.py`, `scripts/m22_e3_summary.py`; `m22_hier.py`
   unchanged (md5 a0f09102…). Smoke (round cap 150, 2 towns, `outputs/m22/e3_smoke`, not results) checked the code
   only. Example-figure towns, fixed rule: per set (train-H, E1), the town with the median base junctions/km² error,
   seed 1.

## KAIST + Gung-dong + Eoeun-dong demo, final checkpoint (23 Dec 2026)

TNgL epoch 29, seed 1 (seeds 2–3 similar; outputs/m22/hier/kaist_gungdong/*final*). Junctions/km²: v6 669, retrained 473, + closure 489 (real 208). Street km/km² 31–32 (real 35.6). Blocks/km² 205 / 219 (real 165). Drive grade 100 % within 12 %; one drivable piece.
By eye: the final checkpoint is denser than the epoch-2 preview (256 junctions/km²). It fills the forested hills (behind CNU, the KAIST hill, the north ridge) with dense, tangled streets, where the real map is empty. In the training towns the same model under-builds (median 38 vs 64), so the density depends strongly on the site. The built-up guidance does not keep the street model off undeveloped hills. Demo only.

## E3 result: testing all developer controls (23 Dec 2026)

Run under amendment A, unchanged. 1,426 of 1,430 jobs; model TNgL_s0 epoch 29 (md5 4ed04118…). Outputs: outputs/m22/e3/.
Failed jobs (4): UC_1478 and DUC_18937 with density ×2, seeds 1–2. The final hard validator found one main-road edge at 12.1 % (cap 12 %) and refused the town. Reported as a failure, not hidden.

**Hard controls**
- Drive grade cap (8 / 12 / 16 %): 100 % of runs (3,704 / 3,704).
- Path grade cap, stairs off, guarantee: 100 % of runs.
- Every drivable edge connected to the mains: 100 % of runs.
- Every reachable connect_to on the network: 100 % of runs.
- Walking mode (on foot and by car): 100 % of runs.
- Same seed gives the identical graph: 10 / 10. Different seeds give different graphs: 708 / 708.
- **Start point on the network: 97.6 % (3,616 / 3,704). FAIL.** The failures come from 4 towns: DUC_28392 and DUC_9793 in most settings, and DUC_1449 and DUC_2524 with density ×0.5. With the guarantee on, these towns end up with 0 km of local streets, so the start is not on any street. With the guarantee off, the same town has 12–14 km of streets. So the guarantee pass removes the whole local network in these towns. This is a bug to fix; it was not fixed after the fact.
- **Nothing outside the region: 97.2 %. FAIL.** The failing runs are the same empty-town runs.
- Summary: not every hard control reaches 100 %, so the protocol reading for both arms is **failure**.

**Density control (soft)** — all three settings read "follows":
- ×0.5: 94 % of runs move in the commanded direction; median street-length ratio 0.50.
- ×2: 98 %; median ratio 1.56.
- West ×2 / east ×0.5 split: 85 %; median ratio 1.73.
- Spearman correlation of painted density vs street km per cell: median 0.59 (real towns 0.76). At ×0.5 it drops to 0.31.

**Realism** (protocol 50 towns, closure arm vs real median)

| Measure | Generated (closure) | Real median |
|---|---|---|
| Junctions/km² | 45 (inside the real IQR 37–84) | 57 |
| Street km/km² | 9.2 | 10.8 |
| Dead-end share | 0.16 (inside the IQR) | 0.15 |
| Blocks/km² | 12 | 21 |
| Main-to-main link share | 0.30 | 0.77 |
| Share of length over 12 % grade | 1.3 % | 29 % |

- Junction error beats the E0 baseline: 21 vs 142.
- Closure vs retrained: dead ends 0.16 vs 0.33, and closure has more blocks.

**Honest reading**
- The controls work in nearly all runs. There is one real bug: in 4 of 71 towns the guarantee pass empties the local network.
- The generator stays flatter than real towns because the cap removes steep streets.
- Links between main roads and blocks are still too few.
- Only 11 of the 50 towns were unseen in training.
