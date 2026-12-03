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
