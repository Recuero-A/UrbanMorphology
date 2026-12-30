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

## Street-shape diagnosis: sharp bends and tiny blocks (25 Dec 2026; descriptive, not a pre-registered test)

User question after the KAIST demo: many streets bend very sharply and form tiny blocks, more visibly on hills; is this
caused by block closure? Script `scripts/m22_bend_diag.py`; outputs `outputs/m22/hier/kaist_gungdong/bends/`.
KAIST / Gung-dong final demo, seeds 1–3, retrained model with and without block closure, real OSM vehicular ways.
Thresholds chosen on the day (not from a protocol): a **sharp bend** is a point where a street (between junctions,
resampled every 5 m) turns more than 60° between the 10 m before and the 10 m after; a **tiny block** is a face of the
drivable network smaller than 2,500 m² (50 m × 50 m). Terrain-slope bands at the point: flat < 5 %, gentle 5–15 %, steep ≥ 15 %.

| | flat | gentle | steep |
|---|---|---|---|
| Sharp bends per km, retrained / + closure / real | 13.5 / 13.5 / 1.2 | 14.0 / 14.0 / 1.3 | 12.1 / 12.7 / 2.1 |
| Tiny blocks per km² of land, retrained / + closure / real | 280 / 300 / 35 | 230 / 251 / 26 | 26 / 31 / 1 |
| Tiny share of blocks, + closure / real | 0.81 / 0.41 | 0.89 / 0.56 | 0.96 / 0.20 |
| Source of the sharp bends (+ closure): model street / slope-rule detour or connector / closing link | 96 / 3 / 1 % | 87 / 10 / 3 % | 45 / 49 / 5 % |

- Block closure is **not** the main cause: it leaves sharp bends unchanged and adds 7–17 % tiny blocks.
- The learned street model makes about 10× more sharp bends and about 8× more tiny blocks than the real streets **on every
  slope band**, flat included; the flat area only looks city-like at the full-domain scale.
- On steep ground about half the sharp bends come from slope-rule detours (grade-capped router on 8 m cells, detour up to
  4 × length + 100 m), which zigzag between two fixed points.
- About 20 % of the sharp bends are hooks within 30 m of a dead-end tip (real: 43 % of its far fewer bends).
- Nothing in the generator limits bend sharpness or block size: the local stage samples each step (12–60 m) from the
  learned mixture in the frame of the incoming street, then the guide cuts steps over the drive cap (× e⁻⁶) and steps
  ending in crowded spots; the junction-angle potential (`lam_geom`) exists but is 0 and only scores junctions.

## Street-shape controls: max bend angle, switchbacks, minimum block size (design, 25 Dec 2026; approved by the user; written before any code change)

Reason: the diagnosis above. Three new **developer controls** (API / CLI), each **off by default in the code** so every
earlier result is unchanged (a check requires bit-identical graphs with the controls off on two E3 jobs before any run):

1. **`max_bend_deg`** (recommended setting 60°): the largest change of direction a street may make within about 20 m,
   except at junctions. Enforced in three places:
   * **in the local stage** (guide, no retraining): a candidate step that would turn by more than `max_bend_deg` at a
     node that becomes a bend (the node has only its incoming street; or a merge onto a dead-end tip, turn measured at
     the tip) gets its weight × e^(−k_bend), applied **after** the redistribution among candidates, so when every sampled
     continuation bends too sharply the street is more likely to stop or branch; k_bend is tuned on the dev site only;
   * **hook trimming** after the guarantee pass: a dead-end tip edge ≤ 30 m that turns more than the limit at its inner
     node is removed (repeated once);
   * **router output** (slope-rule detours, grade-capped connectors, closing links): see 2.
2. **`switchbacks`** (recommended on, `min_leg_m` = 40 m): a route from the grade-capped router is accepted only if
   every sharp turn (> `max_bend_deg`, at the vertices of the string-pulled route) is a proper switchback, i.e. the legs
   between consecutive sharp turns and from each end to the first / last sharp turn are ≥ `min_leg_m`; with
   `switchbacks` off, no sharp turn is accepted. A rejected detour falls back to the existing rules (stairs / path if
   allowed and needed for connectivity, else removed); a rejected connector or closing link is not built (its piece is
   then removed by the connectivity guarantee, as for an unreachable piece today).
3. **`min_block_m2`** (recommended 2,500 m²): after block closure, faces of the drivable network smaller than this are
   opened by removing one bounding chain of local streets (junction to junction; never a main road, path or stairs),
   the shortest removable chain first (ties: the larger neighbouring face); removals that would disconnect the drivable
   network are undone; up to 8 rounds. Faces with no removable chain stay and are counted.

**Dev site (tuning allowed, k_bend and min_leg_m only):** the KAIST / Gung-dong demo domain, seeds 1–3, final TNgL
checkpoint, block closure. No E3 town is looked at before the parameters are frozen in this log.

**Test (after freezing):** all 71 E3 towns (50 protocol + 21 flat, reported separately), seeds 1–2, the E3 base setting
(12 %, stairs allowed, guarantee on) with the three controls at the recommended settings, closure arm; compared with the
same jobs with the controls off (the committed E3 base results, valid only if the bit-identity check passes).
Measures (closure arm): sharp bends per km and tiny blocks per km² as in the diagnosis (with the thresholds set to the
control values), plus the E3 measures (junctions/km², street km/km², dead-end share, blocks/km², main-to-main link share,
length share over 12 %) and the E3 hard controls; the same measures on the real OSM vehicular network of each town.

**Readings (fixed now):**
* bend control **works** if the median over towns of the reduction in sharp bends per km is ≥ 70 %; **partial** 30–70 %;
  **fails** < 30 %;
* block control **works** if in the median town ≥ 95 % of blocks are ≥ `min_block_m2`; **partial** 80–95 %; else fails;
* **no harm** requires: every E3 hard control that passed in base (grade caps, connectivity, connect_to) still 100 % of
  runs; median street km/km² ratio (on / off) ≥ 0.75; for each realism measure the median absolute error to the real
  town is reported on vs off (closer / farther; no single pass rule);
* the start-point / region bug of E3 (4 towns emptied by the guarantee pass) is reported as it is, not fixed here.
These are **controls with defaults chosen by design** (60°, 40 m, 2,500 m²), not values learned from data; a sensitivity
run on the dev site (45° / 60° / 90°; 1,500 / 2,500 / 4,000 m²) is reported with the result.

**Dev-site change 1 (25 Dec, KAIST seed 2 saved plan, before any E3 town is looked at).** Block opening as written
above cut tiny blocks 1,982 → 272 but removed 1,609 chains (46.7 km, 17 % of drivable km) and **raised** sharp bends
14.4 → 19.2 per km: removing one arm of a T-junction leaves a corner. Changed: when the bend control is on, a chain is
removable only if neither end junction becomes a corner sharper than `max_bend_deg`, and each junction loses at most
one chain per round. Same plan after the change (hooks trimmed first: 79): tiny blocks 1,982 → 809, 36.3 km removed,
sharp bends 14.2 → 14.8 per km, blocks ≥ 2,500 m² 15 % → 34 %, still one drivable piece. Post-processing alone cannot
reach the block reading; the bend penalty in the local stage is the main lever and is tested next (server, KAIST
seeds 1–3, k_bend 6 and 20).

**Dev-site result 1 and change 2 (26 Dec, KAIST seeds 1–3, before any E3 town is looked at).** With the bend penalty
applied *after* the redistribution (as designed above), max bend 60°, min block 2,500 m², closure arm, mean of 3 seeds
(real KAIST inside the limits: 208 junctions/km², 165 blocks/km², dead-end share 0.36):

| arm | sharp bends / km | tiny blocks / km² | blocks ≥ 2,500 m² | street km | junctions / km² | blocks / km² | dead-end share |
|---|---|---|---|---|---|---|---|
| controls off | 13.7 | 228 | 15 % | 295 | 482 | 213 | 0.05 |
| k_bend 6 | 0.5 | 5.4 | 61 % | 81 | 41 | 14 | 0.19 |
| k_bend 6 + blocks opened | 0.5 | 0.8 | 92 % | 79 | 34 | 11 | 0.23 |
| k_bend 20 | 0.4 | 7.8 | 55 % | 86 | 46 | 17 | 0.17 |
| k_bend 20 + blocks opened | 0.4 | 1.2 | 89 % | 83 | 38 | 13 | 0.21 |
| real OSM | 1.3 | 25 | 55 % | 181 | 208 | 165 | 0.36 |

Bends and tiny blocks fall as intended, but the network **collapses**: street km 27–29 % of controls off (the no-harm
rule needs ≥ 75 %), junctions 5× below real. Cause: the local model expands a street end into several new streets in
turn; the first one of a T-junction leaves at ~90°, so every candidate counted as a sharp bend and the penalty, placed
after the redistribution, moved its weight to STOP; the street ended and the T and everything behind it were lost.
**Change 2:** the bend penalty is moved *inside* the redistribution (like the slope and crowding terms): it only moves
weight towards straighter candidates and never adds STOP mass (`SHAPE["bend_inside"] = True`; the first version stays
available as `False`). Controls off is unaffected (the code path runs only when max bend is set). Rerun on the dev site:
seeds 1–3, k_bend 3 and 6 (inside the redistribution a violating candidate keeps e^−k of its weight, so 20 ≈ 6).

**Dev-site minimum-block sweep (26 Dec, descriptive; 500 m² added at the user's request).** Block opening applied
offline to the saved controls-off closure plans (tag `final`, no bend limit, so no corner rule), mean of seeds 1–3,
`scripts/m22_shape_minblock.py`; real KAIST inside the limits for reference:

| minimum block | street km | sharp bends / km | junctions / km² | blocks / km² | median block | blocks < 500 m² | blocks < 2,500 m² |
|---|---|---|---|---|---|---|---|
| none | 295 | 13.7 | 482 | 213 | 298 m² | 62 % | 84 % |
| 500 m² | 260 | 17.0 | 288 | 126 | 1,558 m² | 16 % | 65 % |
| 1,500 m² | 246 | 18.3 | 230 | 90 | 2,777 m² | 22 % | 45 % |
| 2,500 m² | 238 | 19.1 | 201 | 73 | 3,859 m² | 27 % | 31 % |
| 4,000 m² | 229 | 19.7 | 176 | 59 | 5,137 m² | 32 % | 37 % |
| real OSM | 181 | 1.3 | 208 | 165 | 3,300 m² | 16 % | 43 % |

The minimum block size also acts as a cap on street-mesh density (1,500–2,500 m² bring junctions/km² and median block
to the real values). Without the bend limit, opening raises sharp bends (removing a T arm leaves a corner). Opening
misses some faces: seed 2 at 500 m², 241 of 1,471 sub-500 m² faces remain, 145 of them slivers < 5 m wide (two streets
side by side), 22 touching a main road. Median block area by built-up density (smoothed planned-built map) rises with
density in the real town (575 / 2,007 / 5,668 m² for < 15 % / 15–35 % / ≥ 35 %) and in the plan (227 / 286 / 556 m²),
so a fixed "denser → smaller minimum block" rule would not match KAIST.

**Dev-site result 2 (27 Dec, KAIST seeds 1–3, bend penalty inside the redistribution, before any E3 town is looked
at).** Mean of 3 seeds; "+ min block" = block opening at 2,500 m² with the corner rule; real KAIST for reference:

| arm | sharp bends / km | tiny blocks / km² | blocks ≥ 2,500 m² | street km | junctions / km² | blocks / km² | median block |
|---|---|---|---|---|---|---|---|
| controls off | 13.7 | 228 | 15 % | 295 | 482 | 213 | 298 m² |
| bend limit 60°, penalty 3 | 8.3 | 151 | 22 % | 248 | 361 | 161 | – |
| penalty 3 + min block | 8.3 | 44 | 53 % | 213 | 230 | 86 | – |
| bend limit 60°, penalty 6 | 6.5 | 104 | 26 % | 214 | 271 | 124 | 605 m² |
| penalty 6 + min block | 6.3 | 28 | 59 % | 185 | 176 | 66 | 3,241 m² |
| real OSM | 1.3 | 25 | 55 % | 181 | 208 | 165 | 3,300 m² |

The collapse is gone (street km 63–84 % of controls off instead of 27 %). With penalty 6 + minimum block 2,500 m²,
street km, tiny blocks, median block and the share of large blocks are close to the real town; junctions slightly
below. Against the readings fixed above (dev site, informative only): sharp bends −54 % (**partial**; still ~5× real);
blocks ≥ 2,500 m² 59 % (**fails** the 95 % compliance reading: opening leaves 269 of 1,013 tiny faces per seed,
blocked by the corner rule, main roads and slivers); street km ratio on/off 0.63 for penalty 6 + min block (**fails**
the ≥ 0.75 no-harm rule, although the length is now within 2 % of real, because controls off overshoots real by 63 %).
Remaining sharp bends: 97 % on the model's own streets (slope detours and connectors 1 %, closing links 1 %), 9 % on
dead-end streets, 28 % on streets with ≥ 3 bends. Likely causes (not yet tested): every candidate the model offers is a
sharp turn (the penalty only chooses among them), and junction arms later removed or turned into paths by the slope
pass leave corners. Nothing is frozen; the 71-town test has not been run.

**Sharp-bend audit (27 Dec, descriptive, dev site seeds 1–3; `scripts/m22_bend_angles.py`).** The PI asked whether
the bend angle is clockwise or anticlockwise and whether the marked ~90° bends are really intersections. The turn is
**unsigned** (left and right both count; 0° = straight on, 180° = U-turn). Bends are measured only on drivable streets
*between* junctions, so a real junction is never a bend; only 2–4 % of marked bends have a footpath joining there or
another street within 5 m without a shared node. By angle class:

| arm | bends / km | 60–100° corners | 100–135° | > 135° hairpins / spikes | straight-legged L corners | wiggly corners |
|---|---|---|---|---|---|---|
| real OSM | 1.32 | 1.11 | 0.18 | 0.03 | 1.04 | 0.06 |
| controls off | 14.1 | 11.7 | 1.52 | 0.91 | 6.29 | 5.39 |
| bend limit 60° (penalty 6) | 6.67 | 6.07 | 0.50 | 0.10 | 3.70 | 2.37 |
| + minimum block 2,500 m² | 6.48 | 5.94 | 0.47 | 0.07 | 3.55 | 2.39 |

(per km of drivable street between junctions inside the limits). Most marked bends are ~90° corners of a single street.
Real towns have them too, but about one per km and almost all with straight legs (clean L corners); the plans have
6–12 per km and about 40 % of them on wiggly streets. The bend limit removes ~90 % of hairpins and ~70 % of 100–135°
turns but only halves the corners. Sensitivity started (server, seeds 1–2, penalty 6, min block 2,500 m²): bend limit
45°, 90° (corners allowed), 135° (only hairpins limited).

## Committee review: street-shape decisions, publishability and the deadline (27 Dec 2026)

Asked by the user ("use your committee of agents to think about the decisions"). Three independent reviewers (read-only):
literature & venues (web-checked), methods & evaluation, paper strategy. Chair's summary; the reports' numbers were
spot-checked against this log.

**Deadlines (web-checked today):** GIScience 2027 full papers **29 Jan 2027 AoE** (confirmed; short papers 2 Apr);
IEEE CoG 2027 full papers 1 Mar 2027 (official site, "subject to confirmation"); Eurographics 2027 short papers 22 Jan;
FDG 2027 full papers 11 Jan; Pacific Graphics 2027 and SIGSPATIAL 2027 not announced.

**Novelty and "better than others" (literature reviewer).** Closest work: Galin 2010/2011, Emilien 2012, Nishida 2016,
Berwaldt 2020 (procedural, terrain); Neural Turtle Graphics 2019, Fang 2022, Gu 2024, RoadWeaver 2026 (learned). New in
M22, narrowly: a learned terrain-conditioned vector model filling local streets between *given* main roads with a
density input, and per-control verification of a permission API on 71 real towns. Not new: grade-capped least-cost main
roads, main-roads-first hierarchy, switchbacks under a cap, a turning-angle limit (RoadWeaver), connector repair,
minimum block size. **There is no evidence that M22 is better than any prior generator:** no external baseline or
held-out test was run in M22 (M18 ran citygen / leastcostpath on 2 sites only; M20's external runs and the Galin-style
baseline were never run), and 39 of the 50 E3 protocol towns were training towns.

**Street-shape decisions (methods reviewer; adopted):**
1. Main bend reading stays "> 60° bends per km" at the default 60° (fixed before the dev runs); the angle-class table
   (corners / 100–135° / hairpins; straight-legged vs wiggly) is added as a descriptive secondary; 90° and 135° only
   as sensitivity arms. An angle cap cannot fix how *often* corners occur; the paper says so.
2. The no-harm rule (km ratio ≥ 0.75) stays as written; the "closer to real" comparison is already pre-registered
   (readings above: absolute error to real, on vs off, for each realism measure). No amendment.
3. Block compliance: keep the 95 % reading and report it as written; an amendment before freezing adds compliance
   among faces with at least one removable chain, tiny blocks per km² against off and real, and the leftover faces by
   reason (written after dev result 2, labelled as such).
4. At most one more pre-declared, time-boxed dev round (freeze by 5 Jan), after a free check of where the remaining
   corners come from (raw local plan vs after the pass).
5. The E3 bug must be fixed before the shape test and before any paper claim on start / region; the pre-registered E3
   reading stays "failure"; the fix is a labelled post-hoc rerun.
6. One amendment before freezing must list every deviation from the design (changes 1–2, penalties 3 and 20 tried,
   sensitivity arms), disclose that 60° / 2,500 m² were set on 25 Dec after the KAIST diagnosis, fix the measure
   thresholds to the code (60°, 2,500 m²), the emptied-town rule, the bit-identity check and written predictions.

**Papers (literature and strategy reviewers; chair's recommendation, awaits the user's decision):**
* **GIScience, 29 Jan:** paper 1, a measurement-and-benchmark paper on hill towns. Safe core = the real-data
  slope signature (main vs ordinary streets, density and grade by slope band, DEM check of street grades, OSM tag
  consistency) on the frozen E2 towns; risky extension = a matched-density benchmark where generator families fail in
  opposite directions (learned growth over-builds and climbs; grade-capped generators flatten and under-link), with
  M22 as one arm and citygen / leastcostpath / a Galin-style arm. Results frozen 14 Jan; full draft 20 Jan; submit
  27–28 Jan. Odds (reviewer judgment, not data): < 10 % today, about 25–35 % after the plan. Must not claim held-out
  generalisation, a better generator, drivable / realistic / perceptual realism, or controllability as a result.
* **Paper 2 (the controllable generator):** IEEE CoG 2027 (1 Mar) as "controllable terrain-aware towns with verified
  permissions", not "more realistic"; needs the bug fix, the frozen shape controls and their 71-town test, an "is the
  learning needed?" ablation (rule-based infill on the same main roads), a Galin-style baseline, unseen towns only, and
  runtime in Godot. Stronger version (held-out hold-H2, a learned external baseline, a human study) for Pacific
  Graphics 2027 or CGF.
* **Flag:** the strategy reviewer's plan assumes dev-H P2 may be unsealed (per M20 D3). It stays sealed in M22 until
  the user explicitly authorises it; hold-H stays sealed (a one-look resource).

## E3 bug fix: towns emptied by the guarantee pass (design, 27 Dec 2026; written before the rerun)

**Cause (read from the E3 records, base setting seed 1).** The grade-capped connectors (`connect_components`) and the
guarantee's connectivity filter use only the main roads (classes 0–1) as "the network". In DUC_28392 and DUC_9793 the
main-road stage routes **0 km** (one terminal: the default start is the only built-up target and there is no connect_to
point). The local stage then produces 77 / 44 separate pieces (16.4 / 19.9 km); no connector can join them (no network
to join: "joined 0"), and the filter deletes all of them. With the guarantee off the same pieces stay (drivable pieces
77 / 44). A first patch (keep the piece nearest the start) kept only 0.1–0.2 km in DUC_28392 (the start's nearest street
is 196 m away), so it does not fix the town and is replaced.
**Fix.** When there are no main-road edges, the developer's start point seeds the network: `connect_components(...,
seed_xy=start)` adds the start as a one-point network, and pieces join it (and then each other's growing network) by the
same grade-capped connectors and length limits; the connectivity filter then keeps the network that contains the start
(`network_labels`, anchor = start). Walking mode the same. **Towns with main roads are unchanged** (code path runs only
when there is no main-road edge); checked bit-identical on UC_5077 (16 / 16 graphs) for the patch and to be repeated.
**Separate weakness, not changed:** towns with very short main roads keep few streets too (UC_5077: mains 0.45 km, 73
pieces, 0 joined, 0.45 km of 14.5 km kept), because the connectors' length limits (250 m, 600 m for pieces ≥ 500 m) are
not met. This is reported, not tuned.
**Rerun (labelled post-hoc):** all E3 jobs of the 4 towns in every setting, and every base job of the other 67 towns
checked bit-identical; the pre-registered E3 start / region readings stay "failure" (97.6 % / 97.2 %), the rerun is
reported beside them.

## Head-to-head comparison and control independence: decisions (28 Dec 2026)

The user asked for direct comparisons with other models on the same towns, whether the developer controls are
"orthogonal", and for the chair to decide how to make the study more rigorous against the closest frontier models.

**Decisions (chair).** A head-to-head protocol is drafted in `docs/M22_HEAD2HEAD_PROTOCOL.md` *before any comparison
model is run*: two tasks (A: town from scratch; B: local streets between given real main roads), the same towns (E2
fold 0, 30 towns unseen by TNgL training), the same inputs and limits, every arm in native mode and with the shared
guarantee pass, matched density by interpolation, an equal tuning budget frozen before evaluation, three primary
contrasts (realism vs procedural / L-system / tensor-field / learned baselines; learned vs rule infill on the same
mains; ours vs NTG and Fang 2022), Holm-corrected paired bootstrap CIs. Committee sign-off requested.
Code checked today: NTG (github nv-tlabs/NTG holds only the project page and paper, no code: the NTG arm is our reimplementation without terrain), Fang et al. 2022 (figshare 19606960,
Final_Code.zip, no licence listed) — downloaded to the server's `external/` folder for inspection, run for evaluation
only, not redistributed; RoadWeaver code not released (cited, not run).

**Control independence from E3 (descriptive; closure arm, protocol 50 towns; median change vs base when one control
changes).** Hard controls stay at 100 % under every other setting. Side effects on the realism measures:

| control changed | junctions/km² | street km/km² | dead-end share | blocks/km² | main-to-main links | length > 12 % |
|---|---|---|---|---|---|---|
| density × 0.5 | −63 % | −50 % | +31 % | −75 % | −99 % | −38 % |
| density × 2 | +122 % | +73 % | −10 % | +219 % | +88 % | +63 % |
| density split | +10 % | +7 % | +5 % | +31 % | +28 % | +28 % |
| max drive grade 8 % | −13 % | −18 % | +57 % | −12 % | −33 % | +118 % |
| max drive grade 16 % | +13 % | +9 % | −36 % | +19 % | +38 % | (cap moved) |
| stairs off | −4 % | −2 % | +6 % | −12 % | −30 % | −98 % |
| max path grade 20 % | −1 % | 0 % | +2 % | −1 % | −11 % | −20 % |
| start moved | +2 % | +4 % | +2 % | +13 % | +10 % | −9 % |
| connect_to at side midpoints | 0 % | +3 % | −1 % | +9 % | +15 % | −12 % |
| region hexagon | 0 % | +5 % | +16 % | −2 % | −46 % | +2 % |
| guarantee off | +16 % | +18 % | +15 % | +21 % | −2 % | +25 % |

(main-to-main link share has a small base median, 0.30, so its relative changes are noisy; walking mode changes the
steep share and dead ends by design and is not shown). Reading: the placement controls (start, connect_to, region)
and the path cap are nearly independent of density (≤ 5 % on junctions); the grade cap is **coupled** with density and
dead ends (a stricter cap gives fewer streets and more dead ends), density is coupled with blocks and main-to-main links,
and the dev site showed minimum block size caps mesh density. So the controls are not orthogonal; the couplings are
mostly physical. The protocol adds 2 × 2 interaction tests for the coupled pairs.

**Sign-off and venue (28 Dec 2026).** Both reviewers' blocking objections were addressed in the protocol (see its §9):
development-set labelling with a separate sealed confirmation set (needs the user's authorisation), equal training
effort for learned arms, unmatched towns kept, ours frozen (closure on, street-shape controls off) with closure shared
with every arm, a composite without density and grade-share terms (median |log(gen/real)| over six structure measures),
a named 12-contrast family with Holm on bootstrap p-values, and two added Task A arms (main roads first + rule infill;
Emilien-style hierarchy, our implementation). Gu et al. 2024 joins Task B (code released on figshare); an independent
NTG implementation checks ours. **Venue decision:** this is a graphics / procedural-modelling study, not machine
learning (the learned part is an NTG-style model, E2 was negative, and the Galin / Emilien / Nishida / Beneš line is
published in CGF, Eurographics and Pacific Graphics). The generator and its head-to-head go to **Pacific Graphics 2027**
(CGF journal track; dates not announced; PG 2026's paper deadline was 8 Jun), fallback Eurographics 2028 (≈ Oct 2027,
unverified) or CGF directly; not to CoG first (archival). GIScience (29 Jan) gets only the real-data measurement study
and the metric protocol, so no contribution is claimed twice.

**Bend-limit sensitivity (28 Dec, dev site seeds 1–2, penalty 6 inside the redistribution, minimum block 2,500 m²;
descriptive; `scripts/m22_shape_town.py sens`).** Junctions counted on drivable streets only (real 104 / km² by this
rule); bends per km of drivable street between junctions inside the limits:

| arm | sharp bends / km | 60–100° | 100–135° | > 135° | junctions / km² | street km | tiny blocks / km² | blocks ≥ 2,500 m² |
|---|---|---|---|---|---|---|---|---|
| controls off | 14.3 | 11.9 | 1.51 | 0.92 | 470 | 293 | 227 | 16 % |
| bend limit 45° | 7.1 | 6.4 | 0.57 | 0.12 | 182 | 185 | 38 | 51 % |
| bend limit 60° (default) | 6.5 | 6.0 | 0.43 | 0.06 | 171 | 185 | 29 | 59 % |
| bend limit 90° | 14.7 | 14.3 | 0.31 | 0.12 | 190 | 212 | 22 | 71 % |
| bend limit 135° | 19.1 | 16.8 | 2.15 | 0.15 | 184 | 231 | 20 | 73 % |
| real OSM | 1.3 | 1.1 | 0.18 | 0.03 | 104 | 181 | 24 | 57 % |

The 60° default gives the fewest bends; 45° is close (slightly more bends, more tiny blocks). With 90° or 135° the
streets become staircases of right-angle turns (corners allowed by the limit), and block opening, whose corner rule
follows the limit, adds corners (135°: more bends than controls off). All limits remove ≥ 84 % of hairpins. The
default 60° (set by design on 25 Dec) is kept; no value is chosen from this table.

**Where the remaining corners come from (28 Dec, free check asked for by the methods reviewer; KAIST seed 2, bend
limit 60°, penalty 6; the run with the opt-in raw-plan record reproduced the earlier seed-2 plan exactly).** Of 1,365
sharp bends after block closure, 96 % are the model's own (the node had degree 2 already in the raw local plan), 3 % were
junctions in the raw plan whose arm the pass removed or turned into a path, 1 % sit on nodes added by a pass (detours,
connectors, closing links); after block opening 96 / 3 / 1 % of 1,144. By the rule written before the check (smoothing
only if > 30 % come from removed arms), the one allowed dev round tries **resampling when every candidate is sharp**;
stopping rule fixed now: keep it only if sharp bends per km fall by ≥ 25 %, street km stays ≥ 0.9 × the current
value, and every hard control still passes (KAIST seeds 1–3); otherwise freeze bend limit 60°, penalty 6, minimum block
2,500 m².

**E3 bug fix: test result and rerun (28 Dec).** Server tests with the fixed code (start seeds the network when there is
no main-road edge): UC_5077 (has main roads) base, 16 / 16 graphs bit-identical with the committed E3 result. The four
formerly emptied towns now keep connected networks: DUC_28392 base 7.5 km (closure 9 junctions/km², real 17), DUC_9793
base 23 junctions/km² (real 51), DUC_1449 density × 0.5 8 (real 58), DUC_2524 density × 0.5 31 (real 146), DUC_28392
walking 34 (real 17); still sparse (the connectors' length limits). In these towns the "guarantee off" variant changes
too (the connectors also run with the guarantee off: DUC_28392 629 → 695 edges), as expected from the fix. Post-hoc
rerun launched (`outputs/m22/e3_fix/`, labelled post-hoc): all jobs of the 4 towns in every setting plus every base job
of the other 67 towns as the bit-identity check (215 jobs, 5 workers).

**Dev change 3 (28 Dec, the one allowed round; stopping rule above):** `SHAPE["resample"]` (default 0 = off): when
every live candidate of a step is sharper than the bend limit, up to resample × K extra continuations are drawn from
the model's own mixture for that step (own random stream, so runs where it never triggers are unchanged) and swapped
in for sharp ones (K fixed, so the continue-vs-STOP balance is unchanged). Run on KAIST seeds 1–3 with resample 2
(tag `shape60rs_k6`).

## Street-shape controls: freeze and pre-test amendment (28 Dec 2026; written before any of the 71 test towns is run)

**Dev round result (resample 2, KAIST seeds 1–3, mean):** with minimum block: sharp bends 6.31 → 2.52 per km (−60 %;
rule ≥ 25 % met), hard controls pass, street km 184.8 → 166.2 = **0.899 ×** (rule ≥ 0.90 × **not met**); without
minimum block 213.6 → 184.1 (0.86 ×). By the stopping rule written before the round, resampling is **not** part of
the frozen configuration; it stays available as an option (default off) and is run as a secondary, exploratory arm.

**Frozen (configs/m22_shape_frozen.json):** max bend 60°, penalty 6 inside the redistribution, switchbacks on with
legs ≥ 40 m, hook trimming ≤ 30 m, minimum block 2,500 m², resample off.

**Amendment (methods reviewer's six items, all before the test):**
1. *Deviations from the 25 Dec design:* dev change 1 (corner rule in block opening), dev change 2 (bend penalty inside
   the redistribution), penalties 3 and 20 tried, dev change 3 (resampling) tried and not kept; sensitivity arms 45°,
   90°, 135°; offline minimum-block sweep 500–4,000 m². The design allowed only k_bend and min_leg tuning; changes 1–3
   altered the algorithm and are disclosed as such.
2. *Disclosure:* 60° and 2,500 m² were set on 25 Dec after the KAIST diagnosis, on the same plans; "by design" means
   not tuned on test towns. Of the four limits tried, 60° gave the fewest sharp bends on the dev site.
3. *Measure thresholds* fixed at 60° and 2,500 m² (as in the code; the design's "set to the control values" is
   identical at the frozen values).
4. *Bend reading* unchanged (> 60° bends per km; works ≥ 70 % median reduction, partial 30–70 %); added descriptive
   secondary: the angle-class table (60–100°, 100–135°, > 135°; straight-legged vs wiggly corners) and, for robustness,
   the bend rate with 20 m arms (OSM corners are rounded with extra points, generated ones are sharp vertices).
5. *Block reading* kept and reported as written (≥ 95 % of blocks ≥ 2,500 m²); added (written after dev result 2, which
   read 59 %): compliance among faces with at least one removable chain (local streets only, not a bridge); tiny blocks
   per km² against controls off and real; leftover tiny faces by reason (bounded by main roads only, sliver < 5 m mean
   width, protected by the corner rule, removal undone for connectivity).
6. *No harm* unchanged (every hard control 100 %; median street km/km² ratio on / off ≥ 0.75; absolute error to real,
   on vs off, per realism measure).
7. *Base reference:* the post-hoc fixed E3 base (`outputs/m22/e3_fix`, no-main-roads fix); for the 67 unaffected towns
   it is valid only if bit-identical with the committed E3 base (check running); the 4 formerly emptied towns use the
   fixed base. *Emptied-town rule:* a town with 0 km of drivable street in either arm is excluded from the ratio readings
   and counted in the report.
8. *Predictions written now:* bend reduction **partial** (30–70 %); block compliance **below 95 %** (fails as written);
   the street-km ratio may fall below 0.75 in towns where controls off already under-builds; blocks/km² may move
   further from real on the test towns (controls off is already below real there: 12 vs 21 per km²).
9. *Secondary arm:* resample 2, labelled exploratory (it failed the dev stopping rule on street km by 0.001).

## Street-shape controls: 71-town test result (28 Dec 2026)

**Runs.** 142 / 142 (71 towns × seeds 1–2), frozen controls (max bend 60°, penalty 6, switchbacks ≥ 40 m legs, minimum
block 2,500 m²). One job (UC_4340 s1) crashed in dead-end closing on a one-point route (two nodes at the same spot);
guarded (`len(poly) < 2` → skip; only the crash case changes) and rerun.
**Base reference check (amendment item 7): passed.** The post-hoc fixed E3 base equals the committed E3 on every shared
field for all 185 result files of the 67 unaffected towns (only newly added measures differ); all 30 differing files
are in the 4 fixed towns. No town has 0 km in either arm, so the emptied-town rule excludes none.

**Pre-registered readings (median over towns; per town = mean of 2 seeds):**

| Rule | Value | Reading | Predicted |
|---|---|---|---|
| Sharp bends, reduction vs controls off (works ≥ 70 %, partial 30–70 %) | 68 % | **partial** | partial ✓ |
| Blocks ≥ 2,500 m² (works ≥ 95 %, partial 80–95 %) | 78.6 % | **fails** | below 95 % ✓ |
| No harm: street km/km² on / off ≥ 0.75 | 0.73 (quartiles 0.60 / 0.73 / 0.83; 40 of 71 towns < 0.75, 9 < 0.5) | **fails** | only in under-building towns ✗ |
| No harm: every hard control 100 % | grade caps, path caps, connect_to 100 %; connected to the mains 97.2 % | **fails as written** | — |

The connectivity misses are the 4 runs of the two towns with no main roads (DUC_28392, DUC_9793): one drivable piece
containing the start, but the rule asks for a connection to main roads, which do not exist there.

**Realism, absolute error to real (on vs off; median over towns):** closer with controls: sharp bends/km (1.05 vs 4.58;
on 1.54, off 5.14, real 0.44), tiny blocks/km² (5.2 vs 8.4; on 1.1, off 11.7, real 6.8: now too few), blocks/km² and
grade share (equal). Further: junctions/km² (36 vs 30; on 30, off 55, real 69), street km/km² (4.3 vs 4.1), dead-end
share (0.15 vs 0.05; on 0.31, off 0.14, real 0.12), main-link share (0.39 vs 0.36).
By set: bend reduction E1 65 %, flat 93 %, hill 48 %; blocks ≥ 2,500 m² E1 66 %, flat 94 %, hill 72 %.

**Added analyses (amendment items 4–5; descriptive):**
* *Angle classes (pooled per km; 10 m arms):* real 0.45 / 0.02 / 0.003 (60–100° / 100–135° / > 135°); off 5.26 / 0.97 /
  1.19; on 0.75 / 0.58 / 0.66. The controls remove most corner-like bends; hairpins fall only 45 % (allowed switchbacks
  are counted), still 200× real.
* *20 m arms (robustness):* median town per km real 0.69, off 3.85, on 1.28 (reduction 67 %, same as with 10 m arms).
* *Blocks among faces with a removable chain:* 94.2 % ≥ 2,500 m² (off 39.6 %, real 81.4 %).
* *Leftover tiny faces (714 in 142 runs):* bounded by main roads only 432 (97 % slivers < 5 m mean width), protected by
  the corner rule 192, removal undone for connectivity 70, other (still removable) 20.

**Where the street loss comes from (post hoc, descriptive).** Before closure / block opening the controls already give
0.75 × the street km of controls off; block opening removes only 0.15 km/km² (about 2 %). Dead-end closing joins 16
dead ends per run with controls vs 44 without (closing links with sharp turns are refused), so the dead-end share
doubles. Flat towns lose most (0.56 ×; E1 0.79 ×, hill 0.70 ×). On the KAIST dev site the ratio was about 1.0: the dev
site (dense city) did not show the loss that the sparser test towns show.

**Conclusion.** The street-shape controls do what they target (most sharp bends and tiny blocks gone; 94 % compliance
where a block can be opened), but by the rules written before the test they **fail "no harm"**: about a quarter of the
streets are lost and towns get more dead ends and fewer junctions. They stay an opt-in developer setting (default off,
as now), reported with this cost. No retuning on these 71 towns (now used); any revised version is exploratory until
tested on fresh towns. The head-to-head keeps them off (protocol §4). The exploratory resampling arm is running.

**E3 post-hoc reading after the no-main-roads fix (labelled post hoc; the pre-registered readings stay "failure").**
Start point on the network: 100 % in every setting (was 97.6 % in the worst setting), after also rerunning DUC_3796 at
density × 0.5 (2 jobs with the same emptying, missed by the first rerun list, found by scanning every job for 0 km of
main road); nothing outside the region: 100 % (was 97.2 %). Side effect: "every drivable edge connected to the mains"
100 → 97.7 % and walking "reachable from the mains" 100 → 97.2 %, because the towns that used to be empty (a vacuous
pass) now have streets joined to the start point but no main roads. Both readings are reported. Post-hoc summary:
`outputs/m22/e3_posthoc` (committed E3 results with the 32 rerun files of the 5 towns swapped in).

## All-pairs controls study: implementation (28 Dec 2026; written before any run)

Protocol: docs/M22_HEAD2HEAD_PROTOCOL.md §7. Script: `scripts/m22_factorial.py` (E3 generation per job; two hooks added
to `scripts/m22_e3.py`, `shape_cfg` and `variants`, inactive for every existing E3 setting).
* **Design.** 2^(10−3), 128 combinations: A max drive grade 8 / 16 %, B density × 0.5 / × 2, C start default / moved,
  D region whole / hexagon, E connect_to real border roads / side midpoints, F max bend off / 60° (frozen street-shape
  values), G max path grade 20 / 35 %, H stairs off / on, J guarantee off / on, K minimum block off / 2,500 m².
  A–G full 2^7; H = ABCG, J = BCDE, K = ACDF. Checked in code: all 10 main effects and 45 two-control interactions are
  mutually orthogonal (resolution V); every pair of controls fully crossed (32 runs per cell).
* **Runs.** A–F change the generation: 64 generations per town; J, K are fixed per generation, G and H take two values
  (two pass variants per generation). E2 fold 0 (30 development towns), seed 1: 1,920 jobs, 3,840 runs. Server, nice 19,
  ≤ 8 one-thread workers. Responses read on the closure arm (the final generator output; the minimum-block pass acts there).
* **Responses (fixed now).** Hard controls (share of runs satisfied): drivable grade ≤ cap, paths ≤ path cap, no stairs /
  paths when stairs are off, one drivable piece connected to the network (guarantee on), start on the network,
  connect_to reached on the network, nothing outside the region. Targets: junctions/km², sharp bends per km,
  share of blocks ≥ 2,500 m². Realism (§5, with its floors, log scale): dead-end link share, main-to-main link share,
  median link length, blocks per junction, street km/km², blocks/km², grade share over 12 %, |log(gen/real)| composite.
* **Analysis (as §7).** Per response: linear model with the 10 main effects, 45 two-control interactions and town
  fixed effects; 95 % CIs from a town-clustered bootstrap (2,000 resamples); Holm over the 45 pairs per response.
  Cross-talk threshold: twice the median seed-to-seed |log(seed 1 / seed 2)| of the measure in the E3 base setting
  (71 towns, closure arm; the factorial itself has one seed). A pair is **coupled** for a response if its interaction is
  Holm-significant and its size (half the difference of the effect of one control between the two levels of the other,
  log scale) exceeds that threshold; else **independent**. Hard controls: share satisfied per cell of every pair
  (4 cells); a pair is coupled if any cell is below 100 %.
* **Couplings expected by construction (stated now, so they are not read as findings):** G × H (with stairs off there
  are no paths, so the path cap does nothing); F × K (the corner rule of block opening is active only with a bend limit);
  D × E (in the hexagon both connect_to choices are projected onto its border); J × every connectivity response
  (guarantee off means connectivity is not enforced, which is what it does); B with every density-scaled measure.
* **Order.** Town by town (all 64 generations of a town before the next), so a partial run gives complete towns.
  Walking mode × each compatible control (2 × 2 from base) is a separate, later run.
* *Launch notes (28 Dec).* Pre-run sha256 of the log, protocol, `m22_factorial.py` and `m22_e3.py` stored in
  `outputs/m22/factorial/prereg_sha256.txt` (server; the files are not yet committed). Protocol §3 check run before any
  comparison: no fold-0 town lies within 50 km of a city used in M1–M19 (TNg_s0's training cities included: Spain, USA,
  Korea, Japan, Peru boundaries; M17 / M15 held-out metros; sites); the nearest is 326 km (DUC_2697 – Piura);
  `outputs/m22/factorial/fold0_overlap_check.csv`. The end-of-job print of `m22_e3.py` assumed a variant named
  "default"; factorial jobs failed at that print after writing their result (results valid); print fixed. The hooks
  changed `m22_e3.py`'s md5 while the exploratory resampling arm was running (records show two md5s; the hooks are
  inactive for its setting).

## All-pairs controls study: analysis details (28 Dec 2026; written before any result is read)

`scripts/m22_factorial_summary.py` (checked on synthetic data with known effects: recovered exactly, only the planted
pair Holm-significant). Log floors (both sides) for measures outside §5's composite: junctions/km² +1, street km/km²
+0.1, blocks/km² +1, grade share over 12 % +0.01; §5 floors otherwise; composite is analysed as is. Within-town
least squares (= the design contrasts for a complete town); only towns with all 128 runs enter. p-value: centred
bootstrap over towns (share of |β* − β| ≥ |β|, +1 smoothing), 2,000 resamples, seed 20261228. Main-effect size = 2β
(high vs low). Hard controls as written in E3 (connected = to the main roads); "one drivable piece" reported beside it
(towns without main roads). Runs with an undefined measure (e.g. no blocks) are dropped for that response only.

## Head-to-head: Fang 2022 code review (28 Dec 2026; read-only, nothing of theirs run)

Release: figshare Final_Code.zip (no licence), code and docs extracted alone to a fresh folder on the server; weights
read only with `torch.load(weights_only=True)`. Findings (file:line in the review notes):
* Method: image-inpainting GAN (gated convolutions, DeepFill-v2-like generator, spectral-norm patch discriminator,
  hinge loss), 256 × 256 px crops; output a street raster, not a graph. Inputs: road raster with a random rectangular
  hole (64–96 px), the mask, a "guidance" channel of Gaussian blobs at every junction **including inside the hole**
  (the real junction layout leaks into the area to fill), an undefined "ND" channel and 7 terrain channels. T1 / T2 are
  baselines (coarse; coarse + refine); T3 (the proposed model) adds an HRNet terrain-attention branch.
* **T3 cannot be built or trained from the release:** its model class (`InpaintSANet_ZF`) is not defined anywhere; its
  training module imports a missing `.evaluation` module and has no `train()`; T3 evaluation crashes (`log_dir=None`).
  The T3 checkpoint loads safely (1,805 tensors: encoder-decoder 682, HRNet branch 1,120, attention 3).
* No train / test split (every sample "train"; the test lists are not in the zip), only 40 sample crops shipped, no
  quality metrics (validation logs losses only), no vectorisation (raster → graph) code, the rasterisation and
  terrain-derivative steps are not included (resolution unstated), CUDA required, Python ≤ 3.11.
* Consequence for the protocol (§2, "reproduce one Fang result before retraining"): only the released T1 / T2 can be
  run, on the 40 shipped crops, and they give loss values, not a paper result. A decision on the Fang arm is needed
  before any comparison run (below, after the Gu 2024 check).

## Head-to-head: Gu 2024 code review and proposed amendment B (28 Dec 2026; proposed, not yet binding)

**Gu 2024 release** (figshare 10.6084/m9.figshare.24618942, "diffusion-road-dev", 367 MB, no licence set; code read in
full, nothing run): a conditional DDPM (U-Net with self-conditioning, 1,000 linear-schedule steps, Huber noise loss,
Adam 1e-3, batch 32, 50 epochs per city) that draws a 128 × 128 road raster from context rasters. Released config
"model 5" uses 9 land-use layers + DEM + slope + **"intersects"** (an image of the real intersections: the junction
layout of the target leaks into the input, as in Fang's guidance channel); its ablation "model 4" (land use + DEM +
slope) has no leak. Data: 10,000 tiles per layer for each of 5 US cities + road shapefiles; **no trained weights**
(the config names a Chicago weight file that is not in the archive). Evaluation: pixel F1, IoU and FID (FID downloads
Inception through torch.hub). No raster → graph step. It takes no roads as input, so it is a Task A (town from
context) method, not Task B as listed in the protocol.

**Proposed amendment B (both learned external arms are raster methods with a junction leak and no vectoriser):**
1. *One shared vectoriser* for every raster arm (threshold → skeleton → graph → spur pruning < 15 m → Douglas–Peucker
   2 m → main roads snapped where given), validated by a round trip on the real networks of the tuning towns
   (rasterise real OSM at the arm's resolution → vectorise → all §5 measures vs the real graph); the round-trip error
   is reported beside every raster arm, so the vectoriser's own effect is visible.
2. *No leak:* Gu runs with model-4 inputs (no intersections); Fang's guidance channel is blanked inside the area to
   fill. The leaking configurations may be reported as labelled oracle upper bounds, never as the comparison.
3. *Gu 2024* in Task A (native) with our inputs mapped: land use → built-up density (we have no 9-class land use;
   disclosed), DEM, slope; 8 m grid. In Task B only as a labelled adaptation (main-road raster as an extra context
   channel). *Reproduction first:* retrain model 4 on their Chicago data with their recipe and compare pixel F1 / IoU
   with the paper's model-4 numbers (to be read from the paper); a gap > 20 % relative is reported and the arm is
   still run, labelled.
4. *Fang 2022* in Task B: the released T2 architecture (coarse + refine; buildable); T3 only if its checkpoint loads
   strictly into the closest released class (else declared not reproducible from the release, stated in the paper).
   Our area mask with the main roads visible inside it; terrain channels recomputed on our DEM. *Reproduction first:*
   released T1 / T2 weights on the 40 shipped crops (masked L1; a sanity run, not a paper result).
5. *Training effort* (protocol §4): same folds 1–4, same epochs-or-GPU-hours budget for every learned arm, best fold-0
   validation score of each arm's own objective. GPU use: one V100 at a time, needs the user's approval.
Open until a methods review and the user's approval of GPU use; no comparison run before.

## Head-to-head: methods review of amendment B and revised amendment B2 (28 Dec 2026; before any comparison run)

**Review:** 8 blocking objections (arm names; contrast family; unequal training data, since TNg_s0 was pretrained on
the M12 cities and the baselines would see folds 1–4 only; item 5 weakened the signed §4.6 budget; Gu's 128 px covers
1,024 m at 8 m; no density knob in the raster arms; no road classes in Gu's output; Fang's training holes do not match
Task B). All accepted (two facts checked against the protocol text). **B2 replaces B:**
1. *Arms.* **"Gu 2024 architecture, model-4 inputs, retrained"**: full Task A arm. **"Fang 2022 T2 baseline,
   retrained for Task B"**: exploratory, outside the Holm family (its Task B adaptation is mostly our design). Fang's
   proposed model T3 is declared **not reproducible from the release** (no rebuilding from weight names).
2. *Family (re-declared, 11 contrasts, Holm over 11):* C1 ours vs each of 9 Task A baselines (the 8 of §6 + Gu);
   C2 Task B ours vs rule infill; C3 Task B ours vs NTG-style.
3. *Same training data for learned arms:* the raster arms are pretrained on the same corpus as TNg_s0 (the M12
   training tiles, rasterised at 8 m, same 8 symmetries) and fine-tuned on folds 1–4, mirroring TNg_s0 → TNgL; the
   built-up channel is zero in pretraining and switched on in fine-tuning, as for TNgL. Tiles without a DEM (212
   Japanese tiles) are left out of the raster arms' pretraining (disclosed).
4. *Training effort (signed §4.6 restored):* each learned arm gets at least the GPU-hours of TNg pretraining + TNgL
   fine-tuning, or more if its published recipe needs more, and the plateau is shown. Checkpoint choice: the arm's own
   paper measure on fold 0 (Gu: pixel F1 on fold-0 tiles; Fang: masked L1 on fold-0 Task B areas), never the §5
   composite. Training and sampling cost reported separately.
5. *Scale:* Gu's U-Net is fully convolutional; it is trained and sampled at 256 px = 2,048 m at 8 m (channel width
   unchanged at 128), no tiling.
6. *Density knob:* Gu: the built-up input channel scaled × 0.5 / 0.75 / 1 / 1.5 / 2 (the same five as ours); Fang: the
   output threshold before vectorising at five values. Both shown on the tuning towns to bracket the real junction
   densities before any evaluation town; if not, the gap is reported and §4.4's nearest-density rule applies.
7. *Classes for class-less output* (Gu; any arm without main roads): after vectorising, the drivable edges with the
   highest length-weighted betweenness are labelled main roads until their length share equals the median real main
   share of the tuning towns; the same rule for every class-less arm, fixed now.
8. *Fang for Task B:* trained on Task B masks (the area to fill = the crop minus the given main roads), guidance blobs
   built only from junctions of the given mains (training and testing), the undefined ND channel set to 0, the 7
   terrain channels defined on our DEM (elevation normalised per crop, slope, aspect, 4 hillshades) and disclosed.
**Adopted non-blocking items:** vectoriser settings (threshold, spur length, gap closing, simplification) chosen on a
small grid by round-trip error on the tuning towns' real networks, clean **and** degraded (breaks, blur, speckle);
ours also rasterised and vectorised the same way as a secondary; raster-space secondary measures (road-pixel share,
non-road components as blocks, orientation entropy, KID; tolerant pixel F1 in Task B only); Gu gets the water channel;
Gu's paper numbers (models 4 and 5) and its split committed before training; reproduction on Chicago of model 5 and
model 4 with the published recipe, and of model 4 with the 9 land-use classes collapsed to one channel (cost of our
input reduction); a reproduction more than 20 % relative below the paper's F1 keeps the arm in, labelled "below
published performance" in every table; the retrained Fang T2 must beat a trivial fill on fold-0 areas or it is
reported as failed; one labelled leak "oracle" run per raster arm, outside the family. GPU: needs the user's approval
(proposed: up to the 4 idle V100s). Binding once committed with the user's approval.
* *Tuning set drawn (28 Dec, before any tuning):* `configs/m22_h2h_tuning_towns.txt` = KAIST / Gung-dong + the 5
  folds 1–4 towns with the smallest sha256(id). Shared vectoriser written (`src/urbanmorph/graphs/vectorise.py`);
  synthetic check: a clean round trip of a 6 × 6 grid with a curved street gives 35 / 35 junctions, 1 / 1 dead end,
  20.09 / 20.07 km; 3-pixel breaks add dead ends that closing ≤ 2 px does not heal (the degraded round trip measures this).
* *Vectoriser round trip (launched 28 Dec, rule fixed in `scripts/m22_vectorise_check.py` before any output):* the 5
  folds 1–4 tuning towns, real vehicular OSM → 8 m raster → clean / breaks (one 3 × 3 px hole per 300 m) / blur
  (Gaussian 1 px) / speckle (0.2 %) → grid closing 0–2 px × spur 0 / 15 / 30 m × Douglas–Peucker 2 / 4 / 8 m → class rule
  → §5 composite error vs real; the setting with the lowest mean composite error over all degradations is chosen
  (ties: simpler). One factorial worker yielded its slot for this one-thread job.
  **Result (5 / 5 towns, 27 settings × 4 degradations; `outputs/m22/h2h/vectorise_check/`):** chosen by the rule
  **closing 2 px, no spur pruning, Douglas–Peucker 4 m** (exact tie with spur 15 m; the simpler one kept). Mean composite
  error 0.208 (clean 0.143, speckle 0.140, blur 0.204, breaks 0.346). Class-rule main share = 0.198 (median real share
  of the tuning towns). The clean round trip is **not neutral** — median signed log ratio, vectorised / real, clean
  (breaks): junctions −0.26 (−0.47), dead-end share **+0.49** (+1.17), street km −0.14 (−0.26), sharp bends −0.34
  (+0.51), median link +0.13, blocks per junction +0.12, main-link share 0.00 (−1.31), blocks per km² 0.00 (−0.97).
  At 8 m pixels, junctions closer than about two pixels merge and dual carriageways become one line, so even a perfect
  raster method would score about 0.14 on the composite. As fixed in B2, this floor is printed beside every raster arm,
  and our generator is also run through the same raster → vector round trip as a secondary, so the comparison can be
  read with the vectoriser's effect on both sides. Breaks are the worst case (each 3 × 3 hole adds two dead ends and
  can cut main roads, which is why main-link share collapses); a raster arm with broken lines will be judged with that
  handicap, and the degraded numbers show its size.
* *Exploratory resample arm (resample 2, same 71 towns × seeds 1–2, 142 / 142 jobs; `outputs/m22/shape/test_resample/`;
  outside the pre-registered readings):* essentially the same as the frozen arm — bend reduction 66.4 % (frozen 67.9 %),
  blocks ≥ 2,500 m² 80.3 % (78.6 %), street km on / off **0.734** (0.727; still fails the no-harm rule), hard controls
  identical (the same 4 no-main-road runs miss "connected to mains"), sharp bends 1.58 / km (1.54; real 0.44), junctions
  32 / km² (30; real 69). Added analyses: 20 m-arm bends 1.28 / km (1.28), tiny faces 720 (714), of which 462 bounded by
  main roads only. **Reading:** drawing extra candidates at sharp steps does not recover the lost streets or the
  junctions, so running out of non-sharp candidates is not the main cause; the earlier breakdown (retrained-stage km
  ratio 0.746, closures 16 vs 43.5 per run) points to the bend penalty shifting the learned model toward stopping and
  to fewer dead ends being closable under the bend limit (an inference, not tested separately). The frozen settings stay; the street-shape controls stay opt-in, default off.

### Head-to-head: Task A harness (28 Dec 2026; code only, no tuning or evaluation run)

`scripts/m22_h2h.py` puts every Task A arm on the same 2,048 m crop and inputs and scores it with E3's own code
(`m22_e3.arm_record`) plus the §5 composite (`m22_factorial_summary.composite`, one definition). Fixed here, before any
tuning:
* *Inputs:* 8 m terrain and water grids, GHSL built-up share, default start = the densest built cell (the main-road
  stage's own default, snapped to a routable cell), region = the crop, max drive grade 12 %. **No real streets** — our
  arm runs with connect_to = none (the E3 border crossings are switched off inside this process; `m22_e3.py` unchanged,
  so the running all-pairs study is untouched); our density knob multiplies the density paint (clipped to 1).
* *Shared pass:* given mains = the arm's class 0–1 edges under the cap (never changed, as for ours); steep class 0–1
  edges enter the pass as local streets; anchor = the start point (used only when an arm has no mains); then block
  closure. Our arm's "native" = after the guarantee pass, before block closure (our generator has no output without
  the pass); disclosed.
* *Classes:* arms with main-road classes keep them (ours, the learned A0 sampler, citygen); class-less arms (Galin-style
  P, tracer, least-cost paths, raster arms) get the B2 betweenness rule on the graph being measured. A procedural arm
  that does not model footpaths has its streets set to class 2 (in m22, class 3 = not drivable).
* *Arms implemented:* ours (E3 path), Galin-style P (M12 baseline, per 512 m window, knob = reference junction density
  multiplier), tensor-field tracer (M15, knob = 1 / street spacing; style chosen in tuning), unconstrained learned A0
  (the frozen M18/M19 sampler; **no density knob**, so it runs at one setting and is flagged wherever its density misses
  the real town, as §4.4 allows).
* *Harness smoke test (not tuning; outputs kept apart in `outputs/m22/h2h/smoke/` and never used for selection; one
  town, one seed, so no comparison is read from it):* DUC_1539, seed 1, default knobs. It found two harness faults,
  fixed before any tuning: (a) the composite was computed without blocks per junction (5 of 6 measures); it now uses
  the all-pairs study's derived measures (`m22_factorial_summary.measures`). (b) An arm with fragmented native mains
  (the A0 sampler) kept 49 separate pieces after the pass, because every piece touching a main counts as the network and
  main pieces are never joined to each other (ours has one routed main network by construction). Rule added: only the
  largest connected main network (under the cap) is fixed; detached or steep main pieces enter the pass as local
  streets, and after the pass every surviving edge that was a native main gets its class back (node ids are kept by
  the pass; rerouted pieces stay class 2). After the fixes: ours 179 s, composite native 0.558 / shared 0.268,
  junctions 32 / km² (real 50), mains 1.9 km (3 terminals; no connect_to in Task A). Galin-style P 23 s: 0.488 / 0.335,
  over cap 817 → 0, pieces 17 → 1, junctions 62. Tracer 47 s: over cap 2,596 → 0, pieces 16 → 1, junctions 122 (twice
  the real; density knob tuned later). A0 794 s: 0.425 / 0.664, pieces 132 → 1; about 80 % of its native km is the
  pedestrian class (E0's class collapse), which the pass treats as paths and removes where no drivable street touches
  them, leaving 3.4 km / km² (real 8.6); E0's "pedestrian class masked" variant can be one of its 12 tuning configs.
* *Pre-pass edge granularity (added during the smoke runs, before any tuning; history kept):* the pass judges grade
  and removal **per edge**, so its outcome depends on how finely an arm cuts its streets. The least-cost-path arm draws
  ~6 m pieces along 4 m raster cells: one steep hillside road became 1,144 stair pieces and the drivable remainder fell
  apart (composite native 0.406 → shared 0.906). *First rule tried and rejected:* Douglas–Peucker 4 m on every arm's
  non-given chains, ours included. It helped least-cost paths (0.477) but doubled our edge length (859 → 429 local
  edges, same 21.8 km) and, since each steep edge or steep dead-end tip the pass removes is then twice as long, cut our
  streets by 30 % (composite 0.268 → 0.950, junctions 32 → 18). That changes our frozen pipeline (§4.3), so it was
  dropped. *Rule adopted:* our arm enters the pass exactly as in E3 (frozen); every other arm's non-given street chains
  are re-cut into pieces of about **25 m** (the mean length of our local-stage edges entering the pass, 25.5 m; median
  after the pass 26.5 m) using only original vertices — runs of short pieces are merged, pieces longer than 25 m are left
  as drawn; junctions, ends, nodes touching a given main and class changes are kept. Native scores stay on the raw
  output. **Secondary analysis (`H2H_RAW=1`):** every arm enters the pass as drawn; reported beside the primary.
  Smoke effect on DUC_1539 (seed 1, default knobs; no comparison read): Galin-style P shared 0.295, tracer 0.325,
  citygen 0.573, least-cost paths 0.383 (ours 0.268, unchanged) — every baseline at least as good as under either
  earlier rule.
* *External arms adapted to the crop* (`CropSite`: the interface of `scripts/m18_external.py`; city limits = the crop):
  least-cost paths (knob = number of anchors, 12 × knob) 95 s, native 0.406 / shared 0.383, junctions 43; citygen P&M
  (knob = target km / km² = knob × the tuning towns' median real density, 9.77 km / km²) 10 s, native 0.528 / shared
  0.573, junctions 122 (real 50).
* *Open, needs a decision before the arms can run:* (1) least-cost paths (R) and citygen (Node) run only where R and
  Node exist — the Mac, not the lab server; either a user-space install on the server or a slow low-priority local run.
  (2) The protocol names the M21 structure generator (branch m21-structure) for the Emilien-style arm and M21 X3 for
  the rule-infill arm, but that code is KAIST-only (KAIST-fitted density gate, M20 whole-town sampler); it must be
  ported to any crop, or both arms re-implemented directly on the crop (rule infill = our routed mains + right-angle
  grid or random-walk local streets with parameters fitted on the tuning towns only). Either choice is logged as an
  amendment before any tuning run. (3) Tuning waits for the sealed confirmation list (§3: drawn before any comparison
  run).

## User approvals (28 Dec 2026)

The user answered "yes" to the four pending questions:
1. **Commit and push** the head-to-head protocol, amendment B2, the E3 bug fix, the street-shape controls code, the
   all-pairs study code, the Task A runner, the log entries and the README.
2. **Draw the sealed confirmation list** (about 30 towns; the list only, no town data opened until the final run). The
   exact draw rule is written into protocol §3 and committed **before** the draw is run; the list and its sha256 are
   committed after.
3. **GPU use approved** (up to the 4 idle V100s of the lab server) for the Gu 2024 and Fang 2022 retraining under
   amendment B2. **B2 is binding from the commit that carries this entry.**
4. **R and Node** for the least-cost-path and citygen arms: the question offered a user-space install on the lab server
   or a slow low-priority run on the Mac; "yes" was read as the first option (user-space install on the server,
   nothing system-wide, nice 19), consistent with "heavy compute on the server".

## Confirmation set: draw rule (28 Dec 2026; written and committed before the draw)

Facts, from list membership and result outcomes only: 168 accepted E1 results; 94 taken by the amendment-B walk; the
other **74** were refused only by the 2-per-block cap (their blocks already held 2 training towns); 73 pass map
completeness; strata R1:town 17, R2:town 36, R2:city 1, R4:town 20; 20 one-degree blocks (up to 9 per block). Exposure:
52 had terrain-description measures computed on 4 Dec (reporting / stratification only, pooled into E2's reporting
terciles), 47 were in the pooled 3 Dec density summary that informed the map-completeness rule (threshold set from the
26 train-H towns); 22 were never read by any analysis; none was used in training, E2, E3, the controls studies, tuning
or any method choice, and no generator has run on any of them. hold-H2 (M22_PLAN ruling 6) was never drawn: it needs
M20's hold-H walk, which has not run.

**Methods review (independent agent, given these facts and both readings, not a preferred option):** use the 74
cap-refused towns with the cap applied within the new set; keep exposed towns in the primary analysis (the exposure
touched no method or arm choice; dropping them leaves at most 22); add a 4 km separation from every training / tuning
town and the 50 km separation from used cities of the fold-0 check; N = all survivors, refuse below 25. Critical
points it raised, adopted as stated limits: two training towns share each confirmation town's block (fold-0 towns at
most one), which can favour learned arms; the claim is "fresh, unselected hill towns from the training regions", not
spatial generalisation; N is availability-limited (Holm over 11 at n ≈ 32 confirms only large effects). Rule text:
protocol §11 (amendment C); script `scripts/m22_confirm_draw.py` (refuses to redraw; reads no town folder, OSM,
terrain or outputs measure of a candidate). The earlier fold-0 overlap check skipped the KAIST site config (its
coordinate key is `centre_lonlat`); the draw includes it.


## Confirmation set: drawn (28 Dec 2026, after commit 7408cca)

`scripts/m22_confirm_draw.py`, run once: 168 accepted → 94 taken by the walk → 74 cap-refused candidates → 73 after
completeness → 72 after the 4 km separation → 72 after the 50 km separation (41 used places) → **33** after ≤ 2 per
block. 19 blocks; R2:town 18, R4:town 8, R1:town 7. 8 of the 33 are in the never-read subset (sensitivity (i) is small
and descriptive only). List sha256 (id text) **6b3cfc91c9d3eb1c144c6d19891f0952f08c0da5f129c705911fc0b3d7f90197**;
`configs/m22_confirmation_list.json`, `configs/m22_confirmation_ids.txt`. Nothing of these towns was opened.

## Gu 2024 reproduction: protocol (28 Dec 2026; written and committed before any training)

B2 requires reproducing Gu et al. 2024 on its own data before the retrained arm is built. **Paper numbers** (IJGI
13(6):203, Table 3, p. 15, Chicago; read from the published PDF today): model 5 (land use + DEM + slope + intersections)
FID 34.79, F1 74.62 %, IoU 61.53 %; model 4 (land use + DEM + slope) FID 146.67, F1 **16.73 %**, IoU **9.22 %**;
unconditional baseline FID 199.82, F1 18.00 %, IoU 9.98 % (in Chicago the leak-free model 4 is below the baseline on
pixel F1, so pixel F1 says little about leak-free generation). **Split:** the released Chicago folders (spatially
separated 80 / 20 by the paper's §4.1 procedure, p. 9). **Recipe** (paper §3–4 and released main.py): conditional DDPM,
their U-Net (dim 128, mults 1-2-4, context concatenated at the input), T = 1000 linear betas, ε prediction with Huber
loss (the paper's Eq. 9 says L2; the code uses Huber; the code is followed), Adam 1e-3, batch 32, 50 epochs; checkpoint
= the epoch with the lowest mean training loss (§4.2); test = full 1,000-step ancestral sampling of every test tile;
metrics as their assess.py (binarise at > 127, pixel F1 and IoU per tile, averaged). FID is not computed (their script
is non-standard; it is not part of the reproduction reading). **Runner:** `scripts/m22_gu_repro.py` imports their U-Net
and schedule from the extracted release at run time (nothing of theirs copied into the repository); declared
differences: layers paired by sorted file name with an equality check (their loader pairs by index), in-process data
loading, seed 0.
**Configurations:** model5 (oracle, leaks the target's junctions; reported, never compared), model4, and
**model4_ours** = built area + water + DEM + slope. B2 wrote "the 9 land-use classes collapsed to one channel"; the
purpose is the cost of our input reduction, and our Task A arm gets built-up share **and** water (B2: "Gu gets the
water channel"), so the reduced reproduction uses exactly those two land-use layers (clarified now, before training).
**Reading** (B2): a reproduction more than 20 % relative below the paper's F1 (model 4 < 13.4 %, model 5 < 59.7 %)
keeps the arm in, labelled "below published performance" in every table. **Compute:** lab server GPUs 0–2, one process
each at nice 19; the all-pairs study's workers are lowered from 8 to 5 while they run, so the thread count stays ≤ 8.

## Head-to-head amendment D: baseline inputs, grids, knobs, tuning (28 Dec 2026; written and committed before any tuning run)

**Why.** A code reading of the five Task A baselines (helper agent, read-only) found: the least-cost-path anchors sat on
gentle land and citygen used its own noise population, so neither got the built-up input §2 names; the tracer had no
terrain-aligned field; the tracer's 6 km budget flattens the top of its knob sweep; A0 had no density knob. A first
draft (12 configurations per arm, selection at ×1) went to an independent methods review.

**Review (blocking):** (1) every §2 input, not only built-up: the 12 % cap natively in every configuration (Galin's
"gmax 0.12" was not a 12 % cap: steps are impassable only above 1.5 · gmax) and the start point; (2) one built-up rule
for all arms, and the false sentence "built-up reaches them through the shared pass" corrected (the pass takes no
built-up input); (3) selection at ×1 rewards configurations that only lower density (tracer and citygen made ~2.4× the
real junctions at ×1): two stages with matched-density selection; (4) the junction-graph class rule is a definition
change: specify it and re-run the vectoriser check; (5) failure rules in advance; (6) runner fixes (configuration id in
the result key, file checksums, frozen environment); (7) no development-town run before every Task A arm is frozen.
Approved: citygen population = GHSL, the tracer's terrain field, dropping KAIST (its connect_highways feed real
arterials, against Task A's rule).
**Answers:** all adopted (protocol §12), with two deliberate differences, both stated as one rule ("an arm uses an input
natively only where its published design has a mechanism for it"):
* *Built-up:* given to citygen and least-cost paths only (their designs have a population map / built-up anchors); the
  reviewer's alternative (density modulation for every arm with a local density parameter) would have meant designing
  new variants of Galin P, the tracer and A0.
* *Cap:* the tracer keeps its frozen M15 default (cap off); Chen 2008 has no slope limit. Functional observation (smoke
  run, DUC_1539, seed 1, ×1, not a score comparison): with the M15 tracer's optional 12 % ceiling every streamline
  stops at its first steep step and the arm produces almost no street (0 junctions after the pass), i.e. the arm would
  be a straw man rather than a weaker method.
* Least-cost anchors: the review's top-quarter rule (the median of built-up share is 0 in mostly unbuilt crops) and
  the start point as the first anchor, both adopted.
**D9 (found in the same smoke runs, before any tuning):** class-less arms used to enter the pass with no mains; the pass
then anchors the network on the piece nearest the start point (the E3 rule for a town without mains). Once the tracer's
first streamline started at the start point (D1), its hillside piece was cut back by the steep-edge rule and every
other piece was removed for not reaching it: 58 km → 0.24 km. Class-less output now gets the class rule right after
generation (B2's wording) and enters the pass like every other arm. Smoke after the fix (DUC_1539, seed 1, ×1, C1;
harness check only): tracer shared composite 0.440 (124 junctions / km²), Galin P 0.415 (33), least-cost paths 0.504
(49), citygen 0.390 (48; native 0.175 with the GHSL population), real 50.
**Class rule (D5):** the Mac / server difference in the least-cost-path arm (mains 8.74 vs 8.70 km) was traced to the
raw R output itself (383 vs 382 junction segments; Mac R 4.3.1 / terra 1.8.54 vs server R 4.6.2 / terra 1.9.50 — correction: an earlier note here said 1.8.42; adding leastcostpath's dependencies with micromamba upgraded the server's R from 4.3.3 to 4.6.2 and Node from 22 to 26, as the environment record of the first tuning step shows), not to float ties, so that reason was
dropped; all comparison runs happen on the server, with package versions recorded per result. The junction-graph rule
takes 0.15 s on the least-cost-path smoke graph (7,678 edges → 382 segments; the per-edge rule took minutes).
**Code:** `procedural_terrain.py` (optional α, gmax, hard cap, RNG layout, detour, Chaikin passes, forced seeds; defaults
reproduce M12), `field_tracer.py` (optional start point), `m22_vectorise_check.py` (exact junction-graph class rule;
`VEC_EXACT` / `VEC_OUT` for the re-run on its first 5 towns), `m18_ext_leastcostpath.R` (optional ordered pair list,
`max_slope` "none"), `m18_external.py` (pair-list and extra-parameter hooks, R versions in the stats; defaults
unchanged), `m18_citygen/runner.ts` (optional GHSL population file and config overrides, angle limits re-created from
upstream's function), `m22_h2h.py` (configuration ids, D1–D3 arms, D9, versions and checksums per record),
`m22_h2h_tune.py` (two-stage tuning, pool with a worker file, time limits and one retry, failure records, selection,
environment manifest), `configs/m22_h2h_grids.json`, `configs/m22_h2h_tuning_towns.txt` (KAIST → DUC_1397).
* *Environment frozen (28 Dec, `outputs/m22/h2h/tuning/environment.json`, server):* R 4.6.2, leastcostpath 2.0.13, terra 1.9.50, sf 1.1.3, Node 26.10.0, the main Python venv's 47 packages and the md5 of every arm file. The tuning pool (stage 1 of the 4 procedural arms, 288 runs; then C1 seed 2, 24 runs) starts only when fewer than 8 of this user's CPU-bound jobs are running (`H2H_TOTAL_CAP`), at most 3 at a time; A0's 72 runs wait for an A0 plumbing smoke run.
* *Tuning start incident (28 Dec, ~04:15–04:35 UTC; no tuning result produced):* the pool started before the GPU
  jobs ended and ran up to 10 of this user's CPU-bound jobs (rule: 8). Its global check could not prevent this: the
  all-pairs runner refills its own slots independently, so the pool took slots in the gaps between all-pairs jobs. All 8
  runs it started failed because `data/processed/m12/graphs3d.pkl` (the M12 development graphs: train 685, val 19,
  val_t 40; no test split) was missing on the server; the Galin arm reads its reference junction density from it. These
  are setup failures, not method failures: the records and logs were moved to `outputs/m22/h2h/tuning_setup_failures/`
  (kept), the file was copied, and the pool's user lookup fixed. Thread use is now set by fixed budgets: tuning gets 0
  workers until the GPU jobs end, then 2 while the vectoriser re-run uses 1, then 3 (all-pairs keeps 5). Server smoke
  of the four procedural arms after the fix (DUC_1539, seed 1, ×1, C1; harness check only): Galin P 54 s, tracer 153 s,
  citygen 32 s, least-cost paths 126 s; Galin P and citygen identical to the Mac, tracer and least-cost paths differ
  slightly (package builds), so all comparison runs stay on the server.
* *Thread limit raised (user approval, 28 Dec 2026):* up to 16 of this user's CPU-bound threads on the lab server, nice
  19 (server: 40 cores, 359 GB free, no other user busy). Budgets: during the GPU reproduction 8 all-pairs + 3 GPU jobs
  + 1 vectoriser re-run (started now) + 4 tuning; after it, tuning 7 while the vectoriser re-run lasts, then 8 (pool
  global cap `H2H_TOTAL_CAP=16`). Tuning run times are not §4.8 costs (evaluation run times are measured separately).

## Gu 2024 reproduction: result (28 Dec 2026; read by the rule committed before training)

Chicago test tiles (2,107), lowest-training-loss epoch, full 1,000-step sampling, their metric (binarise > 127, per-tile
pixel F1 / IoU, averaged). (The score step first failed on a bug in our runner — `load([])` with no context layers;
fixed, the saved samples re-scored; nothing re-trained or re-sampled.)

| Configuration | Epoch | F1 | IoU | Paper F1 / IoU | Reading (B2: > 20 % relative below the paper's F1 = "below published performance") |
|---|---|---|---|---|---|
| model 5 (with the target's junctions; oracle only) | 31 | 0.727 | 0.590 | 0.746 / 0.615 | reproduced (−2.6 %) |
| model 4 (9 land-use layers + DEM + slope) | 38 | 0.094 | 0.050 | 0.167 / 0.092 | **below published performance** (−44 %); the arm stays in, labelled |
| model4_ours (built area + water + DEM + slope) | 35 | 0.147 | 0.080 | — | (cost of our input reduction: none visible; it scores higher than our model 4) |

Road-pixel share, generated / real: model 5 0.122 / 0.140, model 4 **0.069** / 0.140, model4_ours 0.146 / 0.140.
*Exploratory, post hoc (no claim):* without the junction input, pixel F1 is about what independent placement at the
same road share gives (2pq / (p + q): model 4 0.092 vs 0.094 observed; model4_ours 0.143 vs 0.147); our model 4 drew
half the real road share, which by itself explains most of its gap to the paper. The paper's own Chicago numbers (model
4 0.167 below its unconditional baseline 0.180) point the same way: pixel F1 does not measure leak-free generation, which
is why the comparison uses the §5 graph measures. The model-5 reproduction shows the architecture, schedule and metric
are reproduced faithfully. Compute: 3 V100s, ~3.6 h training + ~6 h sampling each.

## Vectoriser check re-run with the junction-graph class rule (D5; 28 Dec 2026)

Same 5 towns, settings and degradations; chosen setting unchanged (closing 2 px, no spur pruning, Douglas–Peucker 4 m);
`outputs/m22/h2h/vectorise_check_D/`. The raster arms use this setting.

## Baseline tuning, stage 1 (28 Dec 2026; amendment D4)

All 390 runs done (12 configurations × 6 tuning towns × 5 arms, + C1 seed 2), no crash or time-out. Mean "+ shared pass"
composite at ×1 (lower is better); top 3 go to stage 2:

| Arm | Top 3 (mean) | C1 (default) | Worst | C1 seed 1 vs 2, mean abs. difference per town |
|---|---|---|---|---|
| Galin P | C9 0.374, C11 0.377, C1 0.391 | 0.391 | 1.169 | 0.167 |
| tracer | C8 0.533, C6 0.538, C11 0.549 | 0.575 (ineligible) | 0.662 | — (C1 seed 1 failed on one town) |
| least-cost paths | C12 0.462, C3 0.475, C7 0.484 | 0.519 | 1.021 | 0.000 (deterministic: anchors start at the start point) |
| citygen | C2 0.382, C8 0.397, C3 0.413 | 0.422 | 0.825 | 0.104 |
| A0 | C3 0.500, C2 0.559, C12 0.602 | 0.889 | 0.902 | 0.465 |

* **Seed noise is larger than most selection margins** (Galin P, citygen, A0): the choice among the top 3 is partly
  chance; this is reported with the selection, as D4 intended.
* **Two tracer runs failed by the D6 rule** (C1 on DUC_1397, C7 on DUC_2328): the pass output was empty although the
  native output had 43 / 64 km of streets. The class rule's mains were fragmented and mostly steep, so the largest
  connected main network under the cap had only 4 / 11 edges, and every other piece was removed for not reaching it.
  By the declared rule C1 and C7 are ineligible (neither was in the top 3). This is a weakness of the shared pass for
  arms whose main roads are fragmented; it is left unchanged during tuning, and how often it happens is reported per
  arm in the evaluation.
* Stage 2 (top 3 × 4 knob settings × 6 towns = 360 runs) started 28 Dec ~13:10 UTC (8 tuning workers + 8 all-pairs).

## All-pairs controls study: result (29 Dec 2026)

* **Runs.** 1,900 of the 1,920 generations wrote a result. 20 generations in 4 towns (DUC_4202 8, UC_9013 8, DUC_20554
  2, DUC_56870 2) wrote nothing: the final main-road check found one main-road edge over the drive cap (8.02 % and
  8.26 % at the 8 % cap; 16.98 % and 16.14 % at 16 %) and stopped the run, as designed (no output exceeds the cap).
  Analysis as fixed ("only towns with all 128 runs enter"): 26 towns, 3,328 runs. The script's guard defaulted to 30
  complete towns and was run with `--min-towns 26`; the written rule has no minimum. The refusals are a generator bug
  (below) and are named in both figure notes.
* **Soft responses: one coupled pair.** Only drive grade × stairs passes both tests, for 3 of the 11 responses: street
  share steeper than 12 % (size 0.57, threshold 0.19), blocks per junction (0.26 vs 0.23) and main-to-main link share
  (0.320 vs 0.314, just above). The other 44 pairs are independent for every response, the realism composite included
  (largest there: drive grade × stairs 0.135 vs 0.21). Reading: with the 8 % drive cap, turning stairs on adds many
  more of the steep connections than with 16 %, which also changes link and block counts. This pair was not in the
  list of couplings expected by construction. The expected ones all stay below threshold: path grade × stairs 0.03 on
  the steep share, bend limit × min block 0.22 vs 0.26 on blocks ≥ 2,500 m², region × connect_to ≤ 0.07.
* **Main effects (high vs low level, log scale; reference).** Density ×0.5 → ×2 changes junctions/km² by 1.34 (×3.8
  for a ×4 knob) and street km/km² by 0.83 (×2.3). The bend limit cuts sharp bends by 0.82 (×0.44). The min block
  raises the share of blocks ≥ 2,500 m² by 0.57. Drive grade 16 % vs 8 % raises the steep street share by 1.64. Start,
  connect_to and path grade change every realism measure by ≤ 0.13. Realism composite: better at drive grade 16 %
  (−0.44) and at density ×2 (−0.56); at ×0.5 the towns are too sparse.
* **Hard controls (26 towns).** Six controls hold in 100 % of runs in every cell of every pair: drive grade cap, path
  grade cap, no stairs when off, nothing outside the region, connect_to reached, one drivable piece.
  - Every street joined to the mains: 99.0 % (16 runs). Start on the network: 99.6 % (14 runs). All of these misses
    are in 2 towns (DUC_2697, DUC_4852), at density ×0.5 with the default start and real border roads, where the
    main-road stage builds no main road.
  - As written, any cell below 100 % marks the pair coupled, so both controls are marked coupled in all 45 pairs.
    The rule cannot tell a pair effect from a small fault spread over many cells; these misses follow one setting
    combination, not a pair.
  - "Joined to the mains" has no meaning without main roads (one piece is 100 %, as in E3).
  - "Start on the network" failing is a real fault. In 6 of the 14 runs the town has 0.02–0.11 km of street
    (practically empty). In the other 8 (hexagon region, guarantee off) it has about 6 km, but the start is not on it.
* **Figures** (`outputs/m22/factorial/summary/`). `factorial_coupling.png` shows all 11 measures; the script first drew
  6 and left out the 3 coupled ones, and was changed before the figure was shown. `factorial_hard.png` rounds numbers
  down so a miss never prints as 100.
* **Follow-up (generator bugs; does not change this result):**
  1. Main-road edges end slightly over the cap after construction (some step does not keep the 0.003 margin).
  2. Towns without main roads at density ×0.5 can end with an almost empty network or a start off the network.

  Any fix is a labelled post-hoc change. The affected jobs are rerun and reported separately; the reading above stays
  the pre-registered one.

## Baseline tuning, stage 2 and selection (29 Dec 2026; D4, D6)

All 360 stage-2 runs done. Interpolated per-town composites: `outputs/m22/h2h/tuning/selection_*.json`.

| Arm | Selected | Other finalists (mean at matched density) |
|---|---|---|
| Galin P | C9 (0.340) | C1 0.364, C11 0.368 |
| tracer | C11 (0.539) | C8 0.585; C6 ineligible (empty pass output at ×0.5 on DUC_2328) |
| least-cost paths | C7 (0.429) | C12 0.467, C3 0.476 |
| citygen | C8 (0.400) | C2 0.412, C3 0.432 |
| A0 | **C1, flagged** (D6: none eligible) | C3 and C2: empty pass output at ×0.75 on DUC_2328; C12: at ×0.5 on DUC_2524 |

* Matching density changed the stage-1 order for three arms: tracer, least-cost paths and citygen.
* A0 therefore enters with its default setting, whose ×1 mean composite (0.889) was its second worst. D6 is stricter
  in tuning (one empty run disqualifies) than in evaluation (a failed run is replaced by the nearest successful
  setting), and here it works against A0. This is reported with the result.

## Bracketing check: operational reading (29 Dec 2026; fixed before the folds 1–4 real densities are computed)

D3 says the winner's sweep "must span the real junctions/km² range of the folds 1–4 towns (P10–P90)" but not how to
read a sweep over 6 towns. Reading fixed now:
* **Range.** P10 and P90 are the percentiles of real junctions/km² over the 111 folds 1–4 towns, measured with the
  comparison code's own real measures (`m22_h2h.inputs(sid)["rm"]`, 2,048 m crop). Script: `scripts/m22_h2h_bracket.py`.
* **Test.** An arm spans the range if, on the 6 tuning towns, the median over towns of its "+ shared pass"
  junctions/km² is ≤ P10 at ×0.5 and ≥ P90 at ×2. Failed runs are left out of the median.
* **If it fails.** The mapping is widened once (knob² in place of knob: ×0.25 / 0.5625 / 1 / 2.25 / 4) and the
  winner's 4 non-×1 settings are rerun on the tuning towns. The check is reported again and the arm is frozen
  whatever the result; the selection is not redone.
* **Already seen before this was written.** The selection printout shows, per tuning town, whether that town's own
  real density lies inside the sweep (e.g. citygen C8 0 of 6 towns, least-cost paths C7 6 of 6). P10 and P90 have not
  been computed.
* **Runs still needed.** A0's C1 has no sweep: its 4 non-×1 settings run now on the 6 tuning towns (24 runs). Ours
  runs 5 settings × 6 tuning towns (30 runs) for the bracketing report only. The tuning towns are TNgL training
  towns, so nothing of ours is compared there.

## Generator fixes after the all-pairs study (29 Dec 2026; amendment E)

Diagnosis (server, DUC_4202 fx02 and UC_9013 fx48):
* **Over-cap main roads.** The offending edges were pieces of string-pulled shortcuts of 60.9 m and 122.1 m. Parent
  declared grade 0.0764 (cap − margin 0.0770) → piece 0.0802. Parent 0.1506 (cap − margin 0.157) → piece 0.1698. With
  finer steps both converge to the true slope on the bilinear surface (0.0819, 0.1717). The 1 m-step measure misses
  short steep stretches at 8 m cell borders, and the 0.003 margin cannot cover that.
* **Start off the network.** Seen only in towns where the main-road stage built nothing. In 6 runs (guarantee on) the
  connectors joined nothing to the start, so only the piece nearest it was kept: 0.02–0.11 km. In 8 runs (guarantee
  off, hexagon region) the town kept ~6 km of street, but none of it reached the start.

Fixes: protocol §13 (E1, E2); `src/urbanmorph/graphs/main_roads.py` (`string_pull(piece_m=)`, `PIECE_M`,
`connect_components` start access road). Post-hoc rerun: `scripts/m22_factorial_posthoc.py` → 20 refused + 28
no-main-road generations, plus 16 identity checks (generations with main roads, whose results must not change);
`outputs/m22/factorial_posthoc/`.

**Folds 1–4 real junctions/km² (bracketing reference, computed after the reading above was fixed):** 111 towns,
P10 26.3, median 71.0, P90 148.4 (`outputs/m22/h2h/tuning/folds1to4_real.csv`).

**Bracketing sweep runs.** The pool of A0 C1 + ours was stopped (parent only) before any ours job started. The 8 A0
runs in flight finished on the pre-fix code; the rest ran on the fixed code. A0's path is the same in both (code md5
differs in the records).

**Bracketing check, 4 arms (29 Dec; reading above; A0 waits for its C1 sweep).** Range to span: P10 26.3 – P90 148.4.

| Arm (selected) | Median junctions/km² at ×0.5 → ×2 | Spans? | Folds 1–4 towns inside |
|---|---|---|---|
| Galin P (C9) | 21.5 → 69.4 | no (top short) | 41 % |
| tracer (C11) | 132.2 → 337.5 | no (bottom short) | 14 % |
| least-cost paths (C7) | 8.9 → 94.6 | no (top short) | 68 % |
| citygen (C8) | 49.0 → 97.6 | no (both) | 46 % |

* citygen does not respond to its knob in 4 of the 6 towns: the same output at every setting (48.4, 11.3 and 5.7
  junctions/km² in three of them). Its growth stops before the target length, so widening cannot help there; the
  stop reasons are in the records.
* **Widened once (D3), all four.** knob² in place of knob, i.e. settings ×0.25 / 0.5625 / 1 / 2.25 / 4 through the
  same mappings: Galin density × knob²; tracer d_sep 78 / knob, budget 6 km × max(1, knob²); least-cost paths
  round(12 × knob²) anchors (3 … 48); citygen target knob² × 9.77 km/km², segment limit 2000 × max(1, knob²). The
  winners' 4 non-×1 settings run now on the 6 tuning towns (96 runs). The check is then reported again and the arms are
  frozen whatever it shows. The selection is not redone.

**Post-hoc rerun, first pass (29 Dec).**
* Identity check: 16 of 16 generations with main roads are unchanged. The first comparison flagged all 16; the cause
  was the comparison itself, which counted NaN ≠ NaN (`link_med_m_minor`, also on the real side) and run timings
  (`mains_s`, `locals_s`). It was fixed and rerun.
* The 20 refused generations now give towns. Of the 28 no-main-road generations, 11 changed.
* Post-hoc analysis on all 30 towns (3,840 runs; `outputs/m22/factorial_posthoc/summary/`, labelled post hoc): the
  same single coupled pair (drive grade × stairs, same 3 measures). Start on the network 99.74 %, so 10 runs still
  miss. All 10 have the bend limit on and show `start_access_road: False` with `shape_rejected` 2–7: the bend check
  rejected every access route. Fixed by the addition to amendment E2 (protocol §13). The 28 no-main-road generations
  are rerun again; the first rerun's files are kept in `outputs/m22/factorial_posthoc/results_v1/`.
* `m22_factorial_summary.py` gained `--out` (output folder) so that post-hoc analyses do not overwrite the
  pre-registered summary. The analysis code is unchanged, but the file's checksum differs from the one stored before
  the run.
* The bracketing pool's later records carry the new `main_roads.py` checksum. The change cannot act there (bend limit
  off in the head-to-head).

**Post-hoc rerun, final (29 Dec; labelled post hoc).**
* Second rerun of the 28 no-main-road generations: the start access road was built in 22 variant runs, 10 of them
  with the bend limit relaxed; 34 needed none. Identity 16 / 16 unchanged.
* 30 towns, 3,840 runs (`outputs/m22/factorial_posthoc/summary/`): the same single coupled pair (drive grade × stairs;
  sizes 0.572 / 0.324 / 0.261 vs 0.569 / 0.320 / 0.256 before). The largest change of any effect size is 0.06.
* Every hard control is at 100 % in every pair, including start on the network. The one exception is "every street
  joined to the mains", 98.75 %: it misses only in towns with no main road, where it is undefined; one piece is 100 %.
* Figures redrawn with the "joined to mains" panel titled accordingly (pre-registered and post-hoc versions).

**Bracketing check, A0 (C1, 29 Dec).** Median junctions/km² at ×0.5 → ×2: 15.7 → 351.6, so it spans the range (96 % of
folds 1–4 towns inside); no widening. The sweep is erratic:
* one failed run (DUC_1539 ×0.75, empty pass output);
* DUC_1397 at ×1 has 0 junctions;
* DUC_1539 gets sparser as the knob rises (68 → 33 → 27).

Matched-density interpolation will be noisy for A0. In evaluation, a failed run is replaced by the nearest successful
setting (D6).

**Bracketing runs, setup incident (29 Dec).** The queued pool (`bracket_wait.sh`) started without the server's R / Node
folder on PATH. All 48 widened least-cost-path and citygen runs therefore failed before running: "no such file
/usr/local/bin/Rscript" or ".../node", the Mac fallback paths in `m18_external.py`. As in the first tuning-start
incident, these are setup failures, not arm failures. Their records and logs moved to
`outputs/m22/h2h/tuning_setup_failures/bracket_no_path_29dec/`, and the 48 runs restarted with the R / Node PATH
(`bracket_rnode.sh`). No other arm calls R or Node.

**Bracketing check after widening (29 Dec), arms done so far** (median junctions/km² at the lowest → highest setting;
range to span 26.3 – 148.4):

| Arm | Settings | Lowest → highest | Spans? | Folds 1–4 towns inside |
|---|---|---|---|---|
| Galin P (C9) | widened ×0.25 … ×4 | 5.3 → 124.7 | no (top short) | 83 % (was 41 %) |
| tracer (C11) | widened ×0.25 … ×4 | 72.8 → 677.3 | no (bottom short) | 47 % (was 14 %) |
| A0 (C1) | ×0.5 … ×2 | 15.7 → 351.6 | yes | 96 % |
| **ours** (frozen; never widened; report only) | ×0.5 … ×2 | 9.1 → 103.3 | **no (top short)** | 73 % |

* Galin P and tracer are frozen with the widened settings (D3: one widening, then frozen whatever the result). Towns
  outside an arm's sweep stay in the evaluation with the nearest-density run, flagged, and the share is reported.
* **Ours fails the same check.** At ×2 our median town has 103 junctions/km², below the training towns' P90 of 148, so
  the densest towns can only be compared at our ×2 setting (flagged, as for the baselines). The protocol does not let
  ours be widened; this is reported as a limitation of our density control.

**Bracketing, last two arms, and freeze (29 Dec).** The restarted runs: 48 / 48 done, no failure.
* Least-cost paths (C7, widened): 1.5 → 218.7, spans (97 % of folds 1–4 towns inside).
* citygen (C8, widened): 26.3 → 97.6, does not span (62 % inside). In the denser towns its growth queue empties at a
  fixed size whatever the target: DUC_1539 stops at 435 segments, 17.0 km, "queue empty", from ×0.5625 to ×4. So
  citygen cannot make dense towns there; this is a property of its growth rule under the 12 % cap, reported per town.
* **Task A baselines frozen** in `configs/m22_h2h_frozen_taskA.json`: configuration, parameters, knob settings, the
  bracketing numbers, and the sha256 of every arm file (server copy identical to the Mac):

  | Arm | Configuration | Settings |
  |---|---|---|
  | Galin P | C9 | ×0.25 … ×4 |
  | tracer | C11 | ×0.25 … ×4 |
  | least-cost paths | C7 | ×0.25 … ×4 |
  | citygen | C8 | ×0.25 … ×4 |
  | A0 | C1 (flagged, D6) | ×0.5 … ×2 |
  | ours (frozen by §4.3 + amendment E) | — | ×0.5 … ×2 |

* D8 still holds: no development-town run until the remaining Task A arms (rule infill, Emilien-style hierarchy, Gu
  2024 retrained under B2, NTG-style) are declared, tuned the same way and frozen.

## Pictures of the frozen Task A arms on the tuning towns, and what they show (29 Dec 2026; descriptive, post hoc)

`scripts/m22_h2h_gallery.py` → `outputs/m22/h2h/gallery/`: one figure per tuning town (terrain, real streets, ours and
the five frozen baselines at the setting nearest the real junction density, "+ shared pass" output) and
`tuning_summary.png` (per arm: D4b matched-density composite on the 6 tuning towns, and the bracketing range). Only
existing tuning records are read; nothing was re-run. These are the towns the baselines were tuned on and ours was not,
so this is **not a test result**; it is written down because it bears on the paper.

**Matched-density composite on the tuning towns** (lower is closer to real; median over 6 towns; † = towns where the
arm's sweep does not reach the real density):

| Arm | Median | Per town (DUC_1539, DUC_2524, DUC_2328, UC_4340, DUC_7831, DUC_1397) |
|---|---|---|
| Galin P (C9) | **0.25** | 0.42, 0.20†, 0.30, 0.15, 0.19, 0.54 |
| citygen (C8) | 0.43 | 0.31†, 0.45, 0.67†, 0.43†, 0.15, 0.43 |
| least-cost paths (C7) | 0.44 | 0.44, 0.60, 0.66, 0.30, 0.43, 0.37 |
| tracer (C11) | 0.50 | 0.44†, 0.74, 0.56, 0.40, 0.40, 0.62† |
| **ours** | **0.52** | 0.24†, 0.52†, 0.95, 0.47, 0.56, 0.51 |
| A0 (C1, flagged) | 0.73 | 0.45, 0.88, 0.71, 0.42, 0.75, 0.82 |

* **Ours ranks 5th of 6 on these towns.** If the development towns show the same, contrast C1 reads "ours worse" against
  Galin P at least.
* **Where ours loses** (median signed log ratio gen / real at the nearest-density run, over the 6 towns): main-to-main
  link share **−0.99** (ours has about a third of the real share; every baseline is between +0.17 and +0.30), share of
  blocks ≥ 2,500 m² −0.76 (all arms −0.76 to −1.32), sharp bends +1.47 (all arms +1.15 to +2.30). The other three
  measures are within ±0.17. So most of ours' gap is one measure: too few links between main roads. For the class-less
  baselines (Galin P, tracer, least-cost paths) the B2 class rule sets the main share to the real median (0.198), so they
  match it by construction; citygen and A0 make their own classes and still land near it.
* Ours improves with density in almost every town (composite at ×2 below ×1 in all 6), so matching density at a lower
  setting costs it. In DUC_2328 the ×0.5 run built no junctions (composite 1.36), and interpolating against it gives
  0.95. That follows the D4b rule as written.
* Seed noise is large (C1 seed 1 vs 2, mean absolute difference per town: Galin P 0.17, A0 0.47); with 6 towns and 1
  seed, the order of the middle four arms is not reliable. The gap between Galin P and ours (0.27) is larger than that.
* The composite measures statistics, not appearance: Galin P's networks look like branching paths with jagged ends, and
  it still scores best. The registered composite has no appearance-based measure.

**Decision needed (not taken):** protocol §4.3 froze ours before the baselines were tuned on these towns. Options:
(a) keep ours frozen, as registered; (b) an amendment that gives ours the same budget as each baseline (≤ 12
configurations × 1 seed on the 6 tuning towns, selected by the same composite), declared and committed before any
development-town run. Because the tuning towns are training towns, (b) uses no test data. It is still a change made
after seeing this result, and it would be logged as such. Asked of the user.

## Remaining Task A arms: implementation, smoke runs and amendment F (29 Dec 2026; before any tuning of these arms)

Rule infill, the Emilien-style hierarchy and NTG-style are implemented (`scripts/m22_h2h_arms2.py`,
`scripts/m22_h2h_m21port.py`) and declared in protocol §14 (amendment F). Smoke runs used two folds 1–4 towns that are
not tuning towns: DUC_1207 (very steep: 73 % of land over 30 % slope) and DUC_10663 (moderate). Seed 1:

| Arm, configuration, town, knob | Time | Junctions/km²: native / + pass (real) | Composite: native / + pass |
|---|---|---|---|
| rule infill C1, DUC_10663, ×1 | 117 s | 42 / 44 (92) | 0.71 / 0.82 |
| rule infill C1, DUC_10663, ×2 | 160 s | — / 74 (92) | 0.62 / 0.91 |
| Emilien-style C1, DUC_10663, ×1 | 130 s | 45 / 44 (92) | 0.50 / 0.77 |
| Emilien-style C1, DUC_10663, ×2 | 184 s | — / 58 (92) | 0.60 / 0.73 |
| rule infill C1 / Emilien-style C1, DUC_1207, ×1 | ~30 s | 1 / 1 (33) | — |
| rule infill C10 / Emilien-style C11 (no slope limit on branch points), DUC_1207, ×1 | ~200 s | 7 / 3 after the pass (33) | — |
| NTG plumbing only (pretrained N0_s0, not the arm), DUC_1207, ×1 | 442 s, hit the 6,000-round cap | 826 / 932 (33) | 1.62 / 0.13 |
| *ours (frozen), DUC_10663, ×1, for the main-road check* | 156 s | 45 (92) | 0.57 / 0.67 |

* **Rule infill builds ours' main roads:** on DUC_10663 at ×1 both have 1.6008 km of main road reaching 3 of 3 targets.
* The learned model was never called in any rule-infill or Emilien-style run.
* On very steep towns both M21-based arms build almost nothing at C1. M21's best rules branch only up to 10 % slope,
  and on DUC_1207 the Emilien arterials found no exit under 12 %. Both arms will probably miss the dense end of the
  bracketing range.
* Pretrained N0 without terrain over-builds heavily; NTG-style will probably need the widened knob even after
  fine-tuning.
* ρ_c from folds 1–4 (14.98 / 16.23 / 14.18 / 11.28 / 6.87 km/km²) is close to M21's train-H values (15.26 / 14.31 /
  12.12 / 9.91 / 5.45), which are not used because 6 of those units are fold-0 towns.
* NTG fine-tune: a CPU pilot (1 epoch, 64 / 16 tiles) took 96 s. The full fine-tune needs one V100 for up to about
  16 h (60 epochs) at TNgL's epoch time. *Corrected 29 Dec:* TNgL ran on the server CPU (28,380 s), not a V100, so NTG
  fine-tunes on the server CPU as well. Open before it starts: whether N0_s0's tile list
  equals TNg_s0's 525 tiles.
* Design choice: "rule infill" uses M21's whole rule-based local stage on ours' main roads, the strongest rule baseline
  we have and the protocol's wording (§2: "grid / random walk, M21 X3"). A narrower variant that swaps only the step
  proposer inside ours' local stage would still use the learned start head, so it is not a "no learning" arm. It is
  not run.
* Stage 1 of rule infill and Emilien-style (144 runs + C1 seed 2) starts after this commit.

## Gu 2024 Task A arm: data, training set-up and launch (29 Dec 2026; before any tuning run)

**Training budget (protocol §4.6, B2 item 4).** These are the training times of the two models behind ours:

| Model | Training time | Device | Source |
|---|---|---|---|
| TNg_s0 (pretraining) | 3,312.5 s, 60 epochs, best epoch 55 | Apple MPS (the Mac) | `outputs/m18/glo30/training/TNg_s0/summary.json` |
| TNgL_s0 (fine-tuning on folds 1–4) | 28,380 s, 30 epochs, best epoch 29 | CPU (lab server) | `outputs/m22/local_train/TNgL_s0/summary.json` (server) |
| **Sum** | **31,692.5 s = 8.80 h** | | |

Neither model was trained on a V100, so an allowance of 8.80 V100-GPU-hours is generous to Gu. Gu's GPU-hours are
logged as wall-clock time × number of GPUs.

Gu's stopping rule is the §4.6 patience rule: it stops after 5 epochs without improvement, and after 60 epochs at
most. The 8.80 h is the least Gu is allowed; the patience rule decides when it stops, and a stop before 8.80
GPU-hours is reported as such (protocol §15).

The maximum possible run (60 + 60 epochs) exceeds the allowance many times over (see the time per epoch below).

**Data** (`scripts/m22_gu_arm.py prep`, `data/processed/m22/gu_arm/`).

*Pretraining: the TNg_s0 corpus* (`data/processed/m12/graphs3d.pkl`, md5 d2519d50…; the GLO-30 tiles of
`data/processed/m18/terrain_glo30`).
- 473 training tiles and 52 validation tiles (val + val_t, TNg_s0's own validation split).
- 219 Japanese tiles have no DEM and are left out: 212 training and 7 validation (B2 item 3).
- The M12 test split is not in this file and is never read.
- Streets: the 512 m street tile rasterised at 8 m, giving **64 px**. Drivable classes only: 4.1 % of the training
  edges are class 3 and are not drawn. Road-pixel share is 0.123.
- Context: built-up share (all zeros, as in TNg_s0's pretraining), water, elevation (min–max within the tile), and
  slope (|gradient| on the 8 m grid, clipped at 100 %).

*Fine-tuning: the folds 1–4 towns of the frozen E2 set* (`outputs/m22/e2/towns.json`).
- Training: in each of the 111 training towns, 2,048 m crops (256 px) at origins on a 512 m grid inside the town
  domain, keeping crops with a complete DEM. That gives 25 crops for a 4,096 m domain and 169 for an 8,192 m one:
  5,295 crops in all.
  - `select` then keeps a crop only when its centre lies inside the town polygon. The kept crop is like the
    evaluation crop (the town plus its surroundings) and mirrors TNgL's windows, which had ≥ 70 % of their area
    inside the polygon.
  - A town with no such crop keeps the one nearest its polygon centroid.
  - Result: **1,616 training crops**, 1 / 11 / 51 per town (min / median / max). TNgL had 1,601 training windows.
  - The rule was fixed after seeing only the crop counts per town, before any fine-tuning.
  - `data/processed/m22/gu_arm/finetune_select.json`
- Streets: all drivable OSM streets of the domain ("native" vehicular graph, class 3 not drawn), as TNgL's windows
  used every vehicular street of the window.
- Built-up channel: switched on (GHS-BUILT-S share on the 8 m grid, `m22_hier.density_grid`, the same call as the
  comparison inputs).
- Validation (checkpoint choice): the E0 crop of each of the 30 fold-0 towns. This is the same fold-0 rule TNgL
  used; fold 0 is the development set, labelled as such.

*Orientation check* (fixed before training). Roads avoid water, and sit on gentler slopes, only in the stored
orientation:

| Data | Share of road pixels on water (stored / N–S flipped) | Slope at road pixels (stored / flipped) |
|---|---|---|
| Pretraining tiles | 0.006 / 0.068 | 0.100 / 0.112 |
| UC_1478 crops | 0.0008 / 0.019 | 0.203 / 0.225 |

*Guards.* Every town must pass all of the following, or it is refused:
- it must be an E2 town and pass `m22_hier.guard_train`;
- it must not be in the dev / hold / study lists;
- it must not be one of the 33 confirmation towns (`configs/m22_confirmation_ids.txt`).

M12 tiles must come from the train / val / val_t splits of the M12 cities.

**Model and training** (`scripts/m22_gu_arm.py train pretrain|finetune`).
- Their code (U-Net `models.Unet` and schedule `utils.linear_beta_schedule`) is imported at run time from the release.
  It is not copied into the repository. Release md5: models.py 803d2a28…, utils.py 0b9a38b8….
- Recipe, as the reproduction (whose model-5 result matched the paper within 2.6 %):
  - T = 1,000 linear betas, epsilon prediction, Huber loss;
  - Adam with learning rate 1e-3, batch 32;
  - width 128, dim_mults (1, 2, 4);
  - context concatenated at the input, 4 context channels.
- The U-Net is fully convolutional (B2 item 5). It is pretrained at 64 px, the size of the corpus tiles, then
  fine-tuned and sampled at 256 px. Fine-tuning starts from the best pretraining checkpoint.
- One epoch = every training sample under each of the 8 symmetries once, as in m12_train ("8 random symmetries per
  tile and epoch"):
  - pretraining: 3,784 samples per epoch;
  - fine-tuning: 12,928 samples per epoch.
- After each epoch: pixel F1, measured as in their assess.py (binarise > 127, per tile, averaged).
  - Sampling: full 1,000-step ancestral sampling, with a fixed noise seed per validation tile.
  - Validation sets: M12 validation tiles in pretraining; fold-0 E0 crops in fine-tuning.
  - Checkpoint rule: best F1 (B2 item 4).
- Implementation details (no change to the model):
  - **Hardware:** pretraining runs on 1 V100, batch 32. Fine-tuning runs data-parallel on 4 V100s with gradient
    accumulation 2: 4 GPUs × 2 micro-batches of 4 = batch 32, the same gradient. With 8 per GPU at 256 px, training
    ran out of memory (32 GB). The accumulation version peaks at about 19 GB per GPU.
  - **Attention:** a fused-attention version of their bottleneck attention was tested. It gives the same mathematics
    (maximum output difference 2.2e-8 at scale 0.12; maximum gradient difference 5.2e-8 at scale 0.13), but it saved
    no memory (peak 13.99 vs 14.00 GB) and no time. It is **off**, so their exact code path runs.

**Smoke test** (training towns only; no tuning town):
- prep pretrain: 473 / 52 tiles. prep finetune: UC_1478 (fold 1, 25 crops) and DUC_8690 (fold 0, 1 crop).
- 2 epochs × 5 steps per phase.
- One end-to-end sample through `m22_h2h.run`, using the 10-step smoke checkpoint: UC_1478, seed 1, ×1, saved under
  `outputs/m22/h2h/gu_arm/smoke_h2h/`.
  - Sampling took 135 s on one V100 (1,000 steps, 256 px); the whole run took 170 s.
  - It produced 6.1 km native and 8.2 km after the shared pass.
  - With an untrained model the output is meaningless (raster road share 0.73), so the run tests the pipeline only.
- Time per epoch, measured: pretraining about 32 s training + 165–175 s validation (52 tiles × 1,000 steps).
- Fine-tuning, estimated from the smoke test: 1.6 s per step × 404 steps ≈ 11 min of training, plus validation on
  30 crops (not yet measured; about 135 s for one crop on one GPU).
  - Estimate: about 15–20 min per epoch, about 1–1.3 GPU-h per epoch.

**Launch** (29 Dec 2026, server nlpgpu7, nice 19):
- `scripts/m22_gu_arm_launch.sh` (PID 4091683): pretraining on GPU 0 started 02:05 UTC (11:05 KST), PID 4091694.
- When pretraining stops, the launcher checks that the fine-tuning data is complete and the 4 GPUs are free, then
  fine-tunes on GPUs 0–3.
- The fine-tuning data prep finished at 02:13 UTC: 141 towns, 5,295 + 30 crops.
- Expected end (the patience rule decides):
  - pretraining at most 60 × 3.3 min ≈ 3.3 h, so by about 05:25 UTC (14:25 KST);
  - fine-tuning at least 6 epochs (about 2 h) and at most 60 epochs (about 15–20 h);
  - so done between about 07:30 UTC 29 Dec (16:30 KST) and about 01:00 UTC 30 Dec (10:00 KST) at the latest.
- Logs: `outputs/m22/h2h/gu_arm/{run.log, pretrain.log, finetune.log}`.

**Deviations from B2, declared:**
0. (Smoke model only) The end-to-end smoke ran on UC_1478, a fold 1–4 town that is not a tuning town. No tuning,
   development or sealed town has been sampled.
1. Pretraining runs at 64 px, the M12 corpus tile size (512 m at 8 m), not at 256 px. Fine-tuning and sampling run
   at 256 px.
2. The pretraining checkpoint is chosen on the M12 validation tiles, TNg_s0's own split, because fold 0 is not part
   of the pretraining corpus. The final checkpoint is chosen on fold 0, as B2 says.
3. Fine-tuning uses 1,616 overlapping 2,048 m crops (centre inside the town polygon), not one crop per town. TNgL
   likewise used every kept window of each town.
4. The streets drawn are all drivable OSM streets of the crop, not only those inside the town outline. The
   comparison still measures inside the outline, as for every arm.

**Concern, not a change.** The reproduction showed that, without the junction input, pixel F1 is close to what
independent placement at the same road share would give. So choosing the checkpoint by pixel F1 mostly rewards
matching the road share. The rule stays as B2 fixed it, and the validation road share is logged beside F1 every
epoch.

Grid, knob and runner: protocol §15 (amendment G), committed before any Gu tuning run.

## How the composite treats the baselines' noise, and the main-to-main measure (29 Dec 2026; post hoc reading)

Prompted by the user's question (the Galin-style networks look noisy; was that counted?). `scripts/m22_h2h_gallery.py`
gained `ranked` (methods ordered by score per tuning town, with a generated / real table per measure) and `sweep`
(ours at its five settings): `outputs/m22/h2h/gallery/ranked_*.png`, `ours_sweep_*.png`.
* **The noise is measured but drops out of the median.** Galin P's jagged streets show up as sharp bends of 7.8–11×
  real on the tuning towns, its worst measure everywhere. The composite is the median of 6 |log ratios|, i.e. the mean
  of the 3rd and 4th, so a method's two worst measures never count. Galin P is far off on 2 measures (sharp bends, big
  blocks) and close on 4. Ours is far off on 3 (main-to-main links, sharp bends, big blocks).
* **The main-to-main measure rewards fragmented main roads.** It is the share of local street length in local-only
  pieces touching ≥ 2 different main *segments*, where a segment is a chain of main edges between main junctions
  (`m22_hier.added_measures`, `main_segments`). Our main stage builds one or two long, continuous main roads that seldom
  meet, so all side streets hang off one segment and the measure is near 0. For class-less arms the B2 class rule
  labels scattered high-betweenness pieces as main roads (many short segments, visible in the pictures), and they reach
  1.1–1.7× real. This favours fragmented main roads over coherent ones, which is not what it was meant to capture.
* **Standing:** the individual measures follow the street-network literature (dead-end share, link length, block sizes,
  bends). The aggregation (median |log ratio| over these 6) and the main-to-main definition are our own, pre-registered
  on 28 Dec. No change to the primary is made here. Whether to add secondary scores, or to amend the primary before the
  development run, is put to the user.
* Runs of rule infill / Emilien-style stage 1 started after 29 Dec ~02:30 UTC record a different md5 for
  `m22_h2h.py` / `m22_e3.py` (amendment H plumbing, synced to the server). Their code paths are unchanged.

## NTG-style fine-tune launched (29 Dec 2026)

* **Same pretraining data as ours:** N0_s0 and TNg_s0 read the same `data/processed/m12/graphs3d.pkl` (sha256
  13d70943…, unchanged since 4 Nov). Both trained on 685 training and 59 validation street tiles. The "525 GLO-30 tiles"
  are only TNg_s0's terrain inputs; the other 219 are Japanese tiles with no DEM. N0 uses no terrain, so the open item
  of amendment F (F4) is closed and no retraining is needed.
* **Run:** server CPU (no GPU, as TNgL), 4 threads (the default of `m22_local_train.py`; TNgL's own thread count is not
  recorded), nice 19, started 02:20 UTC. Logs and summary are in `outputs/m22/h2h/ntg_train/`; checkpoints in
  `checkpoints/m22/NTG_s0/` (the `runs` path in `configs/m22_ntg.toml` was moved there; it is not in the checkpoint
  config hash).
* **Epoch 1:** 1,083 s (TNgL: 957 s, on a less busy machine), fold-0 validation NLL 112.8 per tile.
* **Timing:** TNgL's 28,380 s budget is reached around epoch 26 (about 10:14 UTC); 60 epochs would end about 20:24 UTC,
  unless the patience rule stops it sooner.

## Tuning stage 1: ours (amendment H), rule infill and Emilien-style (amendment F) (29 Dec 2026)

All runs done (ours 72 incl. the existing C1; rule infill and Emilien-style 72 + C1 seed 2 each), no failed run. Mean
"+ shared pass" composite at ×1 over the 6 tuning towns (lower is closer to real); the top 3 go to stage 2:

| Arm | Top 3 (mean) | C1 | Worst |
|---|---|---|---|
| ours | C6 more main-road spines 0.442, C4 minimum block 2,500 m² 0.462, C7 C5 + C6 0.517 | 0.647 | C8 0.681 |
| rule infill | C9 no radial falloff 0.349, C10 no slope limit on branch points 0.373, C12 branch points up to 20 % 0.406 | 0.431 | C4 1.003 |
| Emilien-style | C7 minimum face 2,500 m² 0.277, C4 35 m steps 0.317, C8 no falloff 0.363 | 0.395 | C2 0.648 |

* At ×1 both rule-based arms are closer to real on this composite than ours' best setting. This is the "is the
  learning needed?" question of contrast C1, and so far the answer on the registered composite is not in ours' favour.
  It is read only after stage 2 and the matched-density selection.
* The selection margins are similar to the seed noise seen before (0.10–0.17 per town), so the order within each
  top 3 is partly chance, as for the baselines.
* Stage 2 (top 3 × 4 settings × 6 towns): ours started 03:23 UTC (72 runs); rule infill and Emilien-style started
  04:02 UTC (144 runs).

## Ours' equal tuning: stage 2, selection and widening (29 Dec 2026)

Stage 2 done (04:17 UTC, 72 runs, no failure). Matched-density selection (D4b, mean over the 6 tuning towns):

| Configuration | Mean | Per town (DUC_1539, DUC_2524, DUC_2328, UC_4340, DUC_7831, DUC_1397) | Real density not reached |
|---|---|---|---|
| **C4 (minimum block 2,500 m²)** | **0.346** | 0.14, 0.33, 0.76, 0.33, 0.32, 0.19 | DUC_1539, DUC_2524 |
| C6 (more main-road spines) | 0.493 | 0.47, 0.54, 0.81, 0.25, 0.50, 0.39 | — |
| C7 (C5 + C6) | 0.522 | 0.59, 0.50, 0.71, 0.41, 0.36, 0.55 | DUC_2524 |

For comparison, frozen C1 had a mean of 0.54 (median 0.52). **Winner: C4**, the minimum-block street-shape control
alone; the main-road settings did not win.

**Bracketing (D3), C4:** the median over towns runs from 8.6 junctions/km² at ×0.5 to 77.5 at ×2, so it does not span
26.3–148.4 (54 % of folds 1–4 towns inside; C1 reached 103.3). As amendment H allows, ours is **widened once** (knob²:
×0.25 / 0.5625 / 1 / 2.25 / 4). The 24 runs of C4 at the four new settings start now; the result is frozen whatever it
is (`outputs/m22/h2h/tuning/bracketing_H.json`).

**Widening result and freeze (29 Dec, 04:55 UTC).** All 24 widened runs done, no failure. Ours C4 runs from 4.4 to 95.8
junctions/km² (median over towns, ×0.25 → ×4), so it still does not span: the top is short of 148.4, with 69 % of
folds 1–4 towns inside (54 % before widening). Our density control saturates: the knob multiplies the built-up paint,
which is capped at 1. **Ours is frozen** as C4 with the widened settings (`configs/m22_h2h_frozen_taskA.json`,
"ours_tuned"; server and Mac sha256 identical). Per amendment H, "ours (frozen 28 Dec + E)" stays as a secondary arm.
Densest towns are compared at our ×4 setting, flagged, as for the other arms that miss an end.

## Rule infill and Emilien-style: stage 2 and selection (29 Dec 2026)

Stage 2 done (05:18 UTC, 144 runs). Matched-density selection (D4b; mean over the 6 tuning towns):

| Arm | Finalist | Eligible (D6) | Mean | Real density not reached |
|---|---|---|---|---|
| rule infill | C9 no radial falloff | no: empty pass output on DUC_1539 ×0.5 | 0.440 | all 6 towns |
| rule infill | C10 no slope limit on branch points | no: same run | 0.351 | DUC_2524 |
| rule infill | C12 branch points up to 20 % | no: same run | 0.357 | 3 towns |
| Emilien-style | **C7 minimum face 2,500 m²** | yes | **0.338** | 4 towns |
| Emilien-style | C4 35 m steps | yes | 0.459 | 5 towns |
| Emilien-style | C8 no falloff | yes | 0.361 | 5 towns |

* **Rule infill: no eligible configuration, so C1 is used, flagged (D6),** as for A0. All three finalists failed only on
  DUC_1539 at ×0.5: at half the built-up paint our main-road stage builds no main road there, and the rule local stage
  then grows from nothing. Ours handles that case with the start-point access road (amendment E2), which rule infill
  does not get. The rule is applied as written. C1's stage-1 mean (0.431) is worse than C10's (0.351), which is
  reported beside the flag. C1's sweep at ×0.5 / 0.75 / 1.5 / 2 (24 runs) is needed for its bracketing check and runs
  now.
* **Emilien-style: C7.** Bracketing: 11.9 → 36.3 junctions/km² (median over towns, ×0.5 → ×2), so it does not span
  26.3–148.4; 12 % of folds 1–4 towns are inside. It is **widened once** (knob²; 24 runs of C7 at ×0.25 / 0.5625 / 2.25 /
  4), then frozen whatever the result.

**Bracketing results (29 Dec, 05:56 UTC; `outputs/m22/h2h/tuning/bracketing_F.json`).**
* **Emilien-style C7, widened (×0.25 … ×4):** 7.3 → 40.8 junctions/km² (median over towns); does not span (15 % of
  folds 1–4 towns inside). It saturates at ×2.25 (×4 gives the same towns), because the slope rules bind, not the
  density gate. **Frozen** as C7, widened.
* **Rule infill C1 (×0.5 … ×2):** 8.0 → 20.0; does not span (3 % inside); not monotone (×2 is below ×1.5 in 4 of 6
  towns). It has one failed run (DUC_1539 ×0.5, empty pass output). It is **widened once** now (24 runs of C1 at ×0.25 /
  0.5625 / 2.25 / 4) and frozen whatever the result.

**Rule infill widened, and freeze (29 Dec, 06:29 UTC).** C1 at ×0.25 … ×4: 0.5 → 32.4 junctions/km² (median over
towns); does not span (12 % of folds 1–4 towns inside). It has 5 more empty runs at the low settings (4 towns at ×0.25,
DUC_1539 at ×0.5625; in evaluation these are replaced by the nearest successful setting, D6). **Frozen** as C1 (flagged
by D6), widened. Both rule-based arms are recorded in `configs/m22_h2h_frozen_taskA.json` ("arms_F"; server and Mac
sha256 identical).

**Task A arms frozen so far** (bracketing range 26.3–148.4 junctions/km²):

| Arm | Configuration | Lowest → highest (median) | Spans? | Training towns inside |
|---|---|---|---|---|
| ours (tuned, amendment H) | C4, widened | 4.4 → 95.8 | no (top short) | 69 % |
| least-cost paths | C7, widened | 1.5 → 218.7 | yes | 97 % |
| A0 | C1 (flagged) | 15.7 → 351.6 | yes | 96 % |
| Galin P | C9, widened | 5.3 → 124.7 | no (top short) | 83 % |
| citygen | C8, widened | 26.3 → 97.6 | no (top short) | 62 % |
| tracer | C11, widened | 72.8 → 677.3 | no (bottom short) | 47 % |
| Emilien-style | C7, widened | 7.3 → 40.8 | no (top short) | 15 % |
| rule infill | C1 (flagged), widened | 0.5 → 32.4 | no (top short) | 12 % |

Still to freeze before the development run (D8): Gu 2024 and NTG-style (both training), each then tuned the same way.

## Gu 2024: training result, failed sanity check, amendment G2 (29 Dec 2026)

* **Training:** pretraining (64 px, M12 corpus) stopped by patience at 02:52 UTC. Fine-tuning (4 V100) stopped by
  patience after epoch 10 at 06:30 UTC; best fold-0 pixel F1 0.159 at epoch 5, where the generated road share was 0.22
  against 0.10 real. 14.46 GPU-hours in all.
* **§4.6 sanity check failed:** see protocol §17 for the numbers and the Chicago comparison. Figures:
  `outputs/m22/h2h/gu_arm/sanity/gu_sanity.png` (the check) and `gu_sanity_diag.png` (diagnostic: last checkpoint and
  Chicago reproduction samples). Script `scripts/m22_gu_sanity.py`.
* **Amendment G2** (protocol §17): fine-tuning resumes to Gu's published 50 epochs, as B2 item 4 requires. Expected
  about 8.5–9 h on the 4 GPUs.
* Fine-tuning resumed 29 Dec ~07:00 UTC (PID 17098, GPUs 0–3). The first attempt failed at once on a resume bug: the
  saved random state was loaded onto the GPU. The fix moves it to the CPU before restoring; it is the same state.

## NTG-style: training result and §4.6 sanity check (29 Dec 2026)

* **Training** (amendment F4; server CPU, 4 threads, nice 19): fine-tuned from N0_s0 on the TNgL folds 1–4 windows
  (1,601 train / 485 fold-0 validation windows). Stopped by the declared rule (patience 5 on fold-0 validation NLL)
  after 26 epochs. Best epoch 21: validation NLL 89.85 per tile (epoch 1: 112.76). 27,700 s = 7.69 h, so 1.11 h of
  the 8.80 h budget is unused (reported, as F4 requires). The training NLL was still falling slowly over the last 5
  epochs (0.42 → 0.40 per node) while validation NLL stopped improving: the start of overfitting, not undertraining.
  Checkpoint `checkpoints/m22/NTG_s0/best.pt`, md5 `4b7a257179b80890dc8e9a34a98c926d`.
* **Sanity check** (`scripts/m22_ntg_sanity.py`; same 3 folds 1–4 towns as the Gu check, fixed before any NTG sample):
  * NLL per tile on these towns' windows (the trainer's fixed evaluation: symmetries 0 and 4, seed 999), NTG vs the
    pretrained N0_s0: DUC_10663 148.0 vs 209.5; UC_1478 227.5 vs 249.5; DUC_1207 32.2 vs 65.7; pooled (52 windows)
    185.4 vs 215.1. No worse on every town: **passes**.
  * Samples (Task A crop, C1, ×1, seed 1): connected street grids with junctions and blocks: **passes**. Figure
    `outputs/m22/h2h/ntg_sanity/ntg_sanity.png`.
  * Disclosed property, expected from the declared design: NTG-style gets no terrain, no water, no start point and no
    built-up input (F4, D1), so with the same seed it draws **the same graph in every town**, crossing rivers and steep
    slopes. Only the shared pass sees the town. As generated it has 828–1,164 edges over the 12 % cap and 66 separate
    pieces. After the shared pass the composite is 0.33 / 0.46 / 1.37 and junctions/km² 50 / 32 / 1 (real 92 / 98 /
    33). On the steep town DUC_1207 almost nothing survives the pass.
* NTG-style therefore enters tuning: stage 1 (12 configurations, grids2) on the 6 tuning towns, then stage 2,
  selection, bracketing and freeze, as F5.
* **NTG-style stage 1** (72 runs, ×1, seed 1, no failures; finished 10:38 UTC). Mean "+ shared pass" composite: C1
  0.496, C11 0.537, C7 0.593, C9 0.649, C2 0.711, C8 0.740, C3 0.953, C10 1.050, C4 1.102, C6 1.586, C5 1.593, C12
  2.175. Every lower-temperature or top-k setting collapses the network (median 0.5–9 junctions/km² after the pass), and
  so does switching the structure head off (C12). Finalists C1, C11 and C7; stage 2 (72 runs) launched.
* **NTG-style stage 2 and freeze** (144 runs in all, no crashes; 11:29 UTC). C1 and C7 are ineligible by D6: their
  shared-pass output was empty in 4 and 3 runs (C1: DUC_1539, DUC_2328, DUC_2524 at ×0.5 and DUC_2524 at ×2; C7:
  DUC_2328 ×2, DUC_2524 ×0.5 and ×2). Winner **C11** (SMC, 4 particles, network potentials only, temperature 0.5):
  matched-density mean 0.512 (C1 0.568, C7 0.620, both reported). Bracketing check passes without widening: median
  7.8 → 159.1 junctions/km² (range 26.3–148.4), 88 % of folds 1–4 towns inside. **Frozen** (`configs/m22_h2h_frozen_taskA.json`,
  "arms_F" → "ntg"; checkpoint sha256 f63b75da…; server and Mac code identical).
* Task A arms frozen: 9 (ours, least-cost paths, A0, Galin P, citygen, tracer, Emilien-style, rule infill, NTG-style).
  Still open before the development run (D8): Gu 2024 (amendment G2 training, then the repeated sanity check).

## Gu 2024: G2 run diverged; amendment G3 (29 Dec 2026)

* The resumed fine-tuning (G2) diverged in epoch 13 (mean loss 0.0075 → 595,712). It recovered only to 3.4 by epoch
  31, and its validations were degenerate (road share 0.000 or 0.500). Stopped at epoch 31, 11:35 UTC; files kept
  (`finetune_runs1_2/`).
* Amendment G3 (protocol §18), committed before the restart: fine-tuning restarts from the pretrained checkpoint with
  gradient clipping at 1.0. The checkpoint must have a road share within 0.5–2× real. A divergence guard stops
  training at 10× the lowest loss. This is the last attempt: if the sanity check fails, Gu is reported as failing.
* **G3 result: Gu 2024 fails §4.6 and does not enter the comparison.** The restart with gradient clipping 1.0 trained
  normally for 3 epochs (mean loss 0.627, 0.0135, 0.0105) and **diverged in epoch 3** (mean loss 550.2). The
  pre-registered guard (10× the lowest loss) stopped it at 12:19 UTC. By G3 this is the last attempt. Gu is reported as
  failing: unstable under its own recipe (constant learning rate 1e-3) on our 256 px fine-tuning, even with clipping.
  GPU time in all: 36.2 GPU-hours (pretraining 0.78; fine-tuning runs 1–2: 32.44; G3: 3.01). Recorded in
  `configs/m22_h2h_frozen_taskA.json` ("gu"). Clipping does not limit Adam's step size (Adam normalises the
  gradient), so it could not fix a step-size instability. This reading is post hoc and labelled so. A lower learning
  rate would be a different recipe; if it is ever run, it is exploratory and outside the registered comparison.
* **Every Task A arm is now settled** (9 frozen, Gu failing), so D8 allows the development-town run.

## Task A development-town run: plan, fixed before launch (29 Dec 2026)

* Towns: the 30 E2 fold-0 towns (protocol §3; development results, labelled so everywhere). Seed 1.
* Arms and settings, from `configs/m22_h2h_frozen_taskA.json`, each at its 5 frozen knob settings:
  * ours (tuned, amendment H): C4, ×0.25–×4;
  * ours (frozen 28 Dec + E), secondary: C1, ×0.5–×2;
  * Galin P C9, tracer C11, least-cost paths C7, citygen C8, rule infill C1 (flagged), Emilien-style C7: ×0.25–×4;
  * A0 C1 (flagged) and NTG-style C11: ×0.5–×2.
  * Gu 2024 is not run (failed §4.6).
* 1,500 runs (`scripts/m22_h2h_dev.py jobs`), on the existing pool (`H2H_TUNE_OUT=outputs/m22/h2h/dev`): 8 workers,
  1 thread each, nice 19, the same time limits and retry rule (D6). Estimated about 97 CPU-hours, about 12 h of wall
  time.
* Analysis as registered: §5 composite at matched density (D4b interpolation at each town's real junctions/km²; a failed
  run is replaced by the arm's nearest successful knob, D6), §6 contrasts C1 (ours vs each of the 8 Task A baselines)
  with a paired bootstrap and Holm, plus the registered secondary (the number of the six measures on which ours is
  closer to real, sign test over towns).
* **No development result is read before the analysis is fixed.** Whether to add further secondary scores (the mean
  and the worst of the six log ratios, and a corrected main-to-main measure) is open with the user. Until it is
  decided, only completion and failure counts are looked at, never composites or measures.
* **Analysis code fixed before any development result was read** (`scripts/m22_h2h_dev.py analyse`; the rules are in
  its docstring). Choices made now: per-measure |log ratios| are matched to the real density the same way as the
  composite (for the registered secondary count). Holm keeps amendment B2's 11-contrast family, with contrasts not
  available counted as p = 1: Gu 2024 (failed §4.6) and the 2 Task B contrasts until they run. That is conservative,
  because later Task B p-values can only loosen the Task A thresholds. The plumbing was tested on the 6 tuning towns'
  tuning records. These are training towns that every arm was tuned on, so that test is not a result.
* **Run complete** (launched 29 Dec 12:20 UTC, `DONE_jobs_dev` 30 Dec 03:09 UTC, 14.8 h wall time; longer than the
  12 h estimate). 1,484 of 1,500 runs succeeded; 16 failed, all least-cost paths (C7). Every failure is the same kind:
  with the 12 % grade cap, no anchor pair in the crop could be joined, and the R package stops on the empty result
  ("invalid 'row.names' length" in `create_FETE_lcps`; retried once, same result). 12 of the 16 are at the sparsest
  setting (×0.25), 3 at ×0.5625 and 1 at ×1. They fall on 12 towns; the most on one town is 3 of 5 (DUC_4852), so
  **no town loses every setting and none is dropped** from any contrast. D6 applies: each failed setting is left out of
  that town's density sweep (nearest successful knob). The PROJ "no database context" warning in the R log is present
  in every successful run too and is not the cause. Only completion and failure counts were looked at; no composite or
  measure has been read.

## Amendment I: three extra secondary scores, fixed before any development result is read (30 Dec 2026)

* The user authorised adding three secondary scores, with the registered composite kept as the primary score. Protocol
  §19 holds the rule: S1 the mean and S2 the largest of the six |log ratios|; S3 the corrected main-to-main measure
  (main pieces shorter than 400 m demoted to local streets, generated and real alike). Each is interpolated at the
  real junction density like the composite. Ours tuned vs each of the 8 baselines: paired bootstrap (seeds 1–3), Holm
  within each score. Secondary only; reported however they come out.
* The 400 m cut-off was set from the 6 tuning towns' real main roads (training towns): 13 pieces, 2 under 500 m
  (57 m, 69 m; 0.4 % of main length), the next shortest 510 m.
* Code: `scripts/m22_h2h_dev.py` (`demote_fragments`, `town_ctx`, `corrected_link`; the analysis now runs in 8
  processes). Checks before any development result was read:
  * synthetic graph: an isolated 100 m main piece is demoted, a 600 m one is kept, and a 100 m piece joined to a long
    main is kept;
  * on the 6 tuning towns' tuning records (training towns, not a result), recomputing the unchanged main-link
    measure from each stored graph reproduces the stored value. The first test used a 1e-9 tolerance and failed by
    1e-6, because stored graphs keep nodes to 1 mm. It is now 1e-4;
  * on the same records, the primary analysis and the registered secondary are identical, contrast for contrast and
    town for town, to the committed version (c3efc25).

## Task A development results (30 Dec 2026; 30 fold-0 towns, seed 1; development results, no "better" claim)

Analysis run once with the committed code (ede1e9b): `outputs/m22/h2h/dev/analysis.json`, `analyse.log`.

* **Primary (registered composite at matched density; Δ = baseline − ours, positive = ours closer to real):** no
  contrast passes Holm. Ours is not better than any of the 8 baselines.

  | Baseline | towns | mean Δ | 95 % CI | p | measures closer (ours / baseline towns, sign p) |
  |---|---|---|---|---|---|
  | Galin P | 30 | −0.106 | [−0.217, +0.004] | 0.057 | 7 / 14 (0.19) |
  | tracer | 30 | +0.012 | [−0.058, +0.087] | 0.76 | 16 / 7 (0.09) |
  | least-cost paths | 30 | −0.064 | [−0.153, +0.020] | 0.13 | 1 / 18 (< 0.001) |
  | citygen | 29 | −0.012 | [−0.130, +0.115] | 0.82 | 3 / 17 (0.003) |
  | A0 (flagged) | 30 | +0.080 | [−0.003, +0.165] | 0.058 | 10 / 11 (1.0) |
  | rule infill (flagged) | 30 | −0.098 | [−0.210, +0.017] | 0.095 | 4 / 18 (0.004) |
  | Emilien-style | 27 | −0.066 | [−0.186, +0.054] | 0.28 | 6 / 15 (0.08) |
  | NTG-style | 30 | +0.092 | [−0.020, +0.221] | 0.12 | 13 / 7 (0.26) |

* **Median composite per arm:** rule infill 0.281, Galin P 0.334, least-cost paths 0.375, Emilien-style 0.385, citygen
  0.405, tracer 0.458, **ours 0.477**, NTG-style 0.480, A0 0.511; ours frozen 28 Dec + E (secondary) 0.559.
* **Not bracketed** (the arm can't reach the real density; scored at its nearest setting, flagged): rule infill 22
  of 30 towns, Emilien-style 18, citygen 15, NTG-style 12, tracer 10, Galin P 9, A0 8, ours 7, least-cost paths 3.
* **Dropped towns** (every knob gave an empty pass output; D6): Emilien-style DUC_28489, UC_157, UC_831; citygen UC_157.
* **Amendment I secondary scores** (Holm within each score):
  * S1 mean: ours worse than least-cost paths (Δ −0.161, CI [−0.250, −0.062], Holm); no other difference.
  * S2 worst measure: ours worse than least-cost paths (Δ −0.701, CI [−1.053, −0.327], Holm); citygen p 0.014 does
    not pass Holm.
  * S3 corrected main-to-main links: ours better than A0 (+2.34) and NTG-style (+2.74), which have no main roads;
    no difference against the others. Raw corrected share, median over towns: real 0.81, ours 0.36; the baselines
    with main roads 0.62–0.96.
* **Reading.** Ours' largest error is main-to-main links (median |log ratio| 0.80, about 2.2× too few), then blocks
  per junction (0.45). The corrected measure confirms the main-link deficit is real and not only the fragment flaw:
  ours' local streets rarely join two different main roads. Ours is best or second best on link length (0.21) and
  big-block share (0.17). Every arm overshoots sharp bends (median |log ratio| 0.9–2.2). Equal tuning (amendment H)
  improved ours from 0.559 to 0.477 median composite.
