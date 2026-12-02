# M22 plan: a controllable, terrain-aware town generator (committee decision, 2 Dec 2026)

**Status.** Plan for the PI's go. Nothing here is confirmatory. Every number comes from **train-H** (the 26 training
hill towns) or from the 22-pair survey of today; nothing sealed was read (no M12 test split, no M15 or M17 held-out
metros, no dev-H P2, no hold-H, no study-H, no `sealed/` directory). Machine for every number: the PI's Mac
(`MacBook-Pro-63.local`), except the server check in §8.

**Names used here** (internal codes only in brackets):
* **base neural generator**: the learned turtle with its whole-town sampler (TNg_s0 + NA-SMC + J, "A0");
* **grade-capped connectors** (H1) and **stairs & switchbacks** (H2); together "connectors & stairs";
* **density cap** (H3, failed its acceptance test in M20 and is switched off);
* **hierarchical least-cost generator** (M21 C-proc: main roads first by least-cost routing, then growth).

**New files.**
* `scripts/m22_road_classes.py`: the analyses of Q1–Q4 (stages `real`, `gen`, `density`, `report`, `figs`).
  Outputs in `outputs/m22/road_classes/` (`summary.json`, `town_level_real.csv`, `q3_tag_vs_functional.csv`, two
  figures).
* `scripts/m22_tile_class_check.py`: a 4-second check of the class mix of the base network without the whole-town
  sampler (`outputs/m22/tile_class_check.json`).
* `scripts/m22_image_c2st_feasibility.py`: how far a one-number image statistic gets on the survey pairs
  (`outputs/m22/image_c2st_feasibility.json`).
* Figures: `outputs/m22/road_classes/fig1_classes_real_vs_generated.png`,
  `outputs/m22/road_classes/fig2_density_slope_and_window.png` (both 3:2).

---

## 0. The short version

1. **The tangles have a cause we can see.** In whole-town mode the base neural generator labels **93.5 %** of its
   street length with its fourth class, "minor" (the pedestrian-street class of the training cities). In real train-H
   towns that class is **1.25 %**, and in the training tiles 2.6 %. These "minor" steps are short (median 14 m against
   26 m for the other classes) and meet at a junction every **15 m** (real: 49 m). The generator builds **718**
   three- and four-way junctions per km² against a real **47** (median over 22 towns, ratio 13.9×). Main roads, which
   are 29 % of real street length, are **1.2 %** of generated length.
2. **The network itself does not do this.** Sampled plainly in 512 m tiles (no whole-town sampler, no potentials), the
   same network gives class shares 11 / 16 / 70 / 2.8 % (major / mid / local / minor), close to real windows
   (12 / 24 / 63 / 0.7 %). So the "pedestrian-mode" collapse comes from the whole-town sampling machinery, not from
   the trained weights. Which part causes it is the first experiment (E0).
3. **Real main roads are a distinct kind of street** (all 26 towns): gentler (median grade 4.4 % vs 6.8 %), more
   along the contours, much more continuous (a main road runs straight through junctions for a median 850 m, an
   ordinary street 270 m; main longer in 26/26 towns), almost never dead-ended (0.1 % vs 20 % of links), with
   main-road crossings at sharper angles. **Steep land carries less main road**: 5.3 km/km² on 0–5 % land, 1.1 on
   > 30 % land; the main share of street length falls in 21 of 26 towns (median −0.12). Whole steep towns are not
   detectably different from less steep ones (no robust town-level correlation, n = 26).
4. **OSM tags are a usable but noisy label for "main road".** A tag-free continuity measure (stroke length) picks
   out tagged main roads with a median AUC of 0.83; betweenness, 0.70. The share of length tagged main ranges from
   8 % to 79 % between towns, and differs by country (Kruskal p = 0.018); the two Chinese towns (49 %, 79 %) look like
   incomplete mapping of ordinary streets. Ruling: **train on tags, filtered by a consistency gate; evaluate with
   both tags and the functional measures.**
5. **Density window.** Real street density is correlated over about **400 m** (variogram range, median 392 m,
   IQR 272–536 m). How much of it terrain and position can predict rises from 10 % (64 m windows) to a plateau of
   about 20–22 % at 256–768 m. The turtle's 192 m view sees about half of one "density patch". Ruling: control
   density on a **384 m** window, with the choice tested by experiment E3 before anything is frozen. Terrain alone
   predicts only about a fifth of where streets are dense, so the density field must be **user-paintable**, with a
   learned default.
6. **The PI's 22/22 in the survey is reproduced by "more ink = generated"** (22/22 pairs; median 2.8× the ink of the
   real map). An automatic realism test must therefore be run **at matched density**, or it only measures density.
7. **Direction (ruled).** A new generator in three layers, each with a job the data says it must do:
   1. a **learned main-road model**: a learned routing cost (from terrain) plus a learned choice of what to connect,
      routed under the user's maximum drivable grade, so drivability holds by construction;
   2. **ordinary streets** grown from the main roads by the base network with its class mix repaired and a density
      field enforced;
   3. **connectors & stairs** last, with a final pass that either guarantees drivability or reports exactly where it
      cannot.

   All of it behind one "permission" API (§6.3).

---

## 1. Who sat, and how the committee worked

Five reviewers, each wrote an opening view, then answered the others in rounds until no blocking objection remained:

| Role | Short name |
|---|---|
| Machine learning | ML |
| Statistics | Stat |
| Urban planning / GIS | Urban |
| Games / graphics | Games |
| Methods auditor (rigour, leakage, pre-registration) | Auditor |

The chair writes the rulings. The disclosure: every number in §2 was computed today on train-H, after reading M20,
M21 and the survey result; it is exploratory and guides design only.

---

## 2. What we measured (Q1–Q4, Q7 feasibility)

### 2.1 Data and definitions

* **Real towns:** the 26 train-H towns (`train_accepted.csv`, refused if not in the train list or if in
  dev / hold / study). Network: OSM vehicular streets with the training tags, clipped to the town polygon
  (`real.pkl` → `vehicular.unit_native`). 12 countries: BRA 6, ITA 3, TUR 3, PRT, GRC, CHN, YEM, DZA 2 each, SRB, VEN,
  MEX, PSX 1 each.
* **Generated towns:** the 22 train-H towns of the variance pilot × 4 seeds = 88 whole-town graphs of the base neural
  generator (`trainh/look/J_delta-none/<town>/a0/sNN.json.gz`), clipped to the same polygon.
* **Classes:** the coding the network was trained with (`road_graph.highway_class`): 0 **major**
  (motorway / trunk / primary), 1 **mid** (secondary / tertiary), 2 **local** (residential / unclassified /
  living_street), 3 **minor** (pedestrian). **Main road** = major or mid, as the PI defined (trunk to tertiary);
  **ordinary street** = local.
* **Link** = the street between two consecutive junctions (or a junction and an end). **Stroke** = links joined
  straight through junctions (deflection < 45°, best pair first; Thomson & Richardson 1999). Grades from FABDEM
  bare-earth DEM at 32 m. **Fall-line index** = how much the street points uphill on land above 10 %: 0 along the
  contours, 1 straight up the slope, 0.64 for a random direction.
* **Statistics:** the unit is the town (links in one town are not independent). Town-level paired differences use the
  Wilcoxon signed-rank test; pooled effect sizes are Cliff's delta (−1 to +1; |δ| ≈ 0.15 small, 0.33 medium,
  0.47 large). All p-values are exploratory and uncorrected.

### 2.2 Q1: are main roads different, and are there fewer on steep land? (real towns only)

**Amount of main road by land slope** (km of street per km² of land in that slope class, median over 26 towns):

| Land slope | 0–5 % | 5–10 % | 10–20 % | 20–30 % | > 30 % |
|---|---|---|---|---|---|
| Main roads | 5.3 | 4.9 | 3.3 | 2.1 | 1.1 |
| Ordinary streets | 8.5 | 9.7 | 8.8 | 7.1 | 4.0 |
| Main share of length | 0.33 | 0.33 | 0.29 | 0.24 | 0.22 |

* Within towns, the main share on steep land (20 % and up) minus flat land (below 10 %): median **−0.12**, lower in
  21 of 26 towns (p = 0.006). **Yes: steep land has fewer main roads, absolutely and as a share.**
* Between towns, there is no robust relation. Spearman ρ of main-road density against town slope is −0.02 with the
  unit-land median slope (p = 0.93), +0.15 with the pool's built-up-weighted slope (p = 0.47), and −0.46 with the
  pool's `median_slope` column (p = 0.02). The answer depends on the definition, so it is not a finding. Train-H
  towns span only 15–37 % median land slope.

**Main roads vs ordinary streets** (medians over links; paired = per-town medians, main minus ordinary, 26 towns):

| Feature | Main | Ordinary | Towns with main higher | Cliff's δ (pooled) |
|---|---|---|---|---|
| Median grade of a link | 4.4 % | 6.8 % | 1 / 26 (p < 0.001) | −0.27 (small–medium) |
| 90th-percentile grade of a link | 7.0 % | 11.1 % | 1 / 26 (p < 0.001) | −0.32 (medium) |
| Fall-line index (land > 10 %) | 0.41 | 0.53 | 1 / 26 (p < 0.001) | −0.18 (small) |
| Continuous length (stroke) | 851 m | 269 m | **26 / 26** (p < 0.001) | **+0.45 (large)** |
| Length between junctions | 52 m | 69 m | 7 / 26 (p = 0.002) | −0.14 (small) |
| Turning per 100 m | 4.5° | 11.9° | 6 / 26 (p = 0.001) | −0.15 (small) |
| Sinuosity (links ≥ 60 m) | 1.006 | 1.020 | 5 / 26 (p = 0.003) | −0.17 (small) |
| Mean terrain slope under the link | 11.3 % | 15.1 % | 6 / 26 (p = 0.006) | −0.26 |
| Dead-end links | 0.1 % | 20 % | — | — |

* **Grades, length-weighted:** main p50 / p90 **4.5 / 13.8 %**, 8.0 % of length above 15 %; ordinary
  **6.6 / 18.3 %**, 17.1 % above 15 %. This reproduces M21 X7 (main 4.4 / 13.4 %, ordinary 6.7 / 18.7 %) with a
  different pipeline.
* **By slope class of the link:** main roads are gentler and more contour-following in every slope class (Cliff's δ
  on median grade −0.10 to −0.23; fall-line index on 20–30 % land 0.35 vs 0.46, on > 30 % land 0.24 vs 0.32). Strokes
  stay long on steep land (main 828 m on 20–30 %, 1,182 m above 30 %).
* **Junctions** (smallest angle between incident links, median): ordinary-only junctions 78°; an ordinary street
  meeting a main road 78°; main-road crossings 61° (51 % at 60° or more). A main road continues through a junction
  with a median deflection of 5°.
* **Spacing:** a typical point of town land is 213 m from the nearest main road and 80 m from the nearest ordinary
  street (median over towns).
* **What this means for a generator.** A main road is not a "wide ordinary street". It is a long, continuous,
  rarely ending line that keeps a gentle grade by running along the slope, spaced a few hundred metres apart, and it
  thins out on steep land. Those are the properties a main-road model has to produce, and the evaluation must check.

### 2.3 Q2: does the base neural generator reproduce each class? (22 towns × 4 seeds)

**Share of street length by class:**

| | Major | Mid | Local | Minor (pedestrian-type) |
|---|---|---|---|---|
| Real train-H (22 towns) | 9.5 % | 19.4 % | 69.8 % | 1.25 % |
| Training tiles (9 cities, train split only) | 12.3 % | 18.6 % | 66.5 % | 2.6 % |
| **Generated, whole town** | **0.9 %** | **0.4 %** | **5.3 %** | **93.5 %** |
| Generated, plain 512 m tiles, 24 train-H windows (`m22_tile_class_check.py`) | 11.0 % | 16.1 % | 70.2 % | 2.8 % |
| Real, the same 24 windows | 12.2 % | 23.8 % | 63.3 % | 0.7 % |

* **Density:** all streets 29.6 km/km² generated vs 9.3 real (3.2×); main roads **0.31 vs 2.33** (0.13×);
  pedestrian-type 26.9 vs 0. By land slope, all streets: real 13.0 / 14.2 / 12.7 / 9.7 / 5.0, generated
  49.6 / 49.6 / 37.9 / 20.6 / 9.0 km/km².
* **Junctions:** 718 vs 47 three- and four-way junctions per km² of land (median over towns; 13.9× per town). Smallest
  junction angle: generated 41° on ordinary-only junctions vs real 78°.
* **Per class, where the generator does produce the class** (town-paired, generated minus real):
  * *Main roads:* grade matches (median 4.4 vs 4.5 %; 15 of 22 towns higher, p = 0.50); fall-line index matches
    (0.43 vs 0.41); sinuosity matches. **Continuity does not:** stroke 328 m vs 866 m, shorter in **22 / 22** towns
    (median −907 m, δ −0.47, large). 8.7 % of generated main links are dead ends vs 0.1 %. Mean distance to the nearest
    main road 538 m vs 223 m.
  * *Ordinary streets:* gentler than real (link p90 grade 8.4 vs 11.7 %, lower in 21 / 22 towns, δ −0.29), shorter
    between junctions (38 vs 71 m, 22 / 22 towns).
  * *Pedestrian-type:* links of 15.5 m (real 49 m, δ −0.80), strokes of 44 m (real 108 m).
  * The generator barely separates its own classes: Cliff's δ main vs ordinary on stroke length is +0.01 generated
    against +0.51 real; on grade p90, −0.18 against −0.35.
* **Answer to Q2: no.** The per-step class head carries the training-city mix in tile mode, but in whole-town mode it
  collapses into the pedestrian-type class, which explains the tangles, the 3.5× density and the missing main roads
  in the survey images. Where main roads are produced, their grade and contour behaviour is right but they are not
  continuous. Turning per 100 m is not comparable for the pedestrian-type links (most are shorter than the 20 m
  resample); junction density and link length carry that signal instead.
* **A plausible mechanism (not tested).** The sampler's fitted terrain weights reward street length on flat land and
  penalise steep or across-contour length per metre (`tm_len` −0.39 … −3.0, `tm_steep` 15.2 per 100 m, `tm_ci` up to
  −8.2; `m14_sampler.terrain_moment_lw`). Once one short-step "minor" step wins, the class head conditions on the
  previous class, so the mode may be sticky. The dead-end penalty (0.64) and 15 m junction reuse may then close the
  short meanders into meshes. E0 tests this.

### 2.4 Q3: are OSM road tags consistent across countries?

**Literature (checked today).**
* Barrington-Leigh & Millard-Ball (PLoS ONE 2017, e0180698) estimate OSM roads at about 83 % complete globally, with
  completeness varying by country (higher in well-governed countries with good internet access). Their measure is
  completeness, not tag consistency.
* The OSM wiki's *Highway:International equivalence* page maps each country's road system onto the same tags. The
  `highway=trunk` page notes that countries use either performance or importance as the criterion, and the
  equivalence tables are incomplete for the lower classes.
* Functional (tag-free) hierarchies: strokes by good continuation (Thomson & Richardson, ICC 1999) and "natural roads"
  ranked by connectivity, which predict traffic flow (Jiang, Zhao & Yin, J. Stat. Mech. 2008, P07008).

**Our check** (per town: how well a tag-free measure picks out tagged main roads; AUC 0.5 = no better than chance):

| | Median over 26 towns | Range |
|---|---|---|
| Share of street length tagged main | 0.28 | 0.08 (DUC_8064, BRA) – 0.79 (UC_9013, CHN) |
| AUC, stroke length → tagged main | **0.83** | 0.55 – 0.94 |
| AUC, betweenness → tagged main | 0.70 | 0.36 (UC_5077, YEM) – 0.84 |
| Of the top-betweenness length (same share as main), share tagged main | 0.47 | 0.00 – 0.78 |
| Of the longest-stroke length (same share), share tagged main | 0.69 | 0.00 – 1.00 |

* Among the 8 countries with at least two towns, the main share differs by country (Kruskal p = 0.018); the AUC does
  not (p = 0.63). The tags rank streets about equally well everywhere, but **how much** is tagged main is country- and
  mapper-dependent.
* Visible cases: China's two towns tag 49 % and 79 % of length as main, likely because ordinary streets are under-mapped
  (only the main grid is present). One Brazilian village has a single tertiary road (8 %, AUC 0.50).
* **Recommendation (adopted as ruling 3):** use **both**. Tags are the training label: they are what users mean by
  "main road", and they are the only label with a name. A town enters main-road training only if it passes a
  consistency gate fixed now: main share between 0.10 and 0.55 and stroke-AUC ≥ 0.70 (on train-H this keeps 20 of 26
  towns; it drops DUC_8064, UC_9013 (main share), UC_5101, DUC_18180, DUC_18136 and UC_1478 (stroke-AUC below 0.70);
  per-town values in `q3_tag_vs_functional.csv`). Evaluation reports both the tag-based class match and the functional
  match (stroke length, continuity through junctions, betweenness rank) so that a model cannot win by copying one
  country's tagging habit.

### 2.5 Q4: density, and how to choose the control window

**Standard measures** (all used here or available):
* street length density (km/km²; Q1–Q2 above);
* intersection density (three- and four-way junctions per km²);
* built-up surface fraction: GHSL GHS-BUILT-S (R2023A, 100 m, built-up m² per cell; Pesaresi & Politis 2023) and
  population (GHS-POP). Neither is in the local data yet; the pool frame already uses GHSL polygons.

**Multi-scale analysis of real density** (26 towns, all vehicular streets, 32 m cells; windows tiled over town land,
two grid offsets):

| Window side | 64 m | 128 m | 192 m | 256 m | 384 m | 512 m | 768 m | 1,024 m |
|---|---|---|---|---|---|---|---|---|
| Within-town variation (CV) | 1.22 | 0.91 | 0.76 | 0.69 | 0.57 | 0.48 | 0.39 | 0.32 |
| Share of windows with no street | 45 % | 26 % | 16 % | 11 % | 5 % | 2 % | 0 % | 0 % |
| Within-town variation predictable from terrain + position (held-out towns, R²) | 0.10 | 0.15 | 0.18 | 0.19 | **0.22** | 0.20 | 0.20 | 0.14 |
| Towns with ≥ 4 windows | 26 | 26 | 26 | 26 | 26 | 26 | 21 | 16 |

* **Variogram** of the 32 m density field: practical range median **392 m** (IQR 272–536 m). The nugget, the part that
  does not correlate even at the next cell, is 51 % at 32 m: half of the fine-scale variation is "where exactly the
  line falls", which no density control should try to fix.
* The predictor is a ridge regression (degree 2) on mean slope, slope spread, distance from the population centroid,
  relative elevation and the water share, trained on 25 towns and tested on the 26th.

**Reading.**
* Below about 128 m, density is mostly placement noise (a quarter to half of the windows are empty). Above about
  768 m, a window averages over most of a small town and loses control resolution.
* The predictable part peaks at 384 m, which is also about the correlation range. **384 m is the natural scale for a
  density control**; 256 m and 512 m are the sensible neighbours.
* **The turtle's 192 m view** (48 px at 4 m) is half the correlation range. When it decides to continue or stop, it
  sees only part of the local density pattern. That may be one reason the base generator over-builds: its context
  cannot tell whether the surrounding 400 m are already full. It was inherited, never tested; E3 tests a density
  input at 384 m and E5 tests a wider view.
* **Terrain explains only about a fifth of where real towns are dense.** The rest is history, centres, land use. A
  learned density field from terrain alone will be a weak default. Hence: user-painted density first-class, learned
  default from terrain + GHSL built-up + distance to centre, and the user's painting overrides it.

**How density should be enforced in a learned sampler** (committee view; E3 decides):
1. **As an input the network sees** (conditioning): add the target density at 384 m around the turtle, and the
   current built density in the same window, as two extra input channels; train on real towns where target = real.
   The model then learns to stop when the window is full. This is the cleanest, and it costs one retrain.
2. **As a potential** at sampling time: multiply each extension by exp(−β · max(0, built/target − 1)) within the
   window. This is what the density cap (H3) did with a hard ceiling. It failed acceptance by fragmenting the network
   (M20 F14). A soft, window-scale version must be tested against fragmentation explicitly.
3. **As a stopping rule at the level of the growth front** (stop all growth from a front whose window is full).
   Cheapest, and safe for connectivity if applied only to new branches, never to connectors.
4. **Rejection** of whole samples: unusable at this cost (a run takes about 25 min).

Option 1 is preferred for the method; 3 is the fallback; 2 only with the fragmentation guard.

### 2.6 Q7 feasibility: how hard is the survey for a machine?

* "The image with more ink is the generated one": **22 / 22** pairs. One threshold on ink share, chosen on the other
  21 pairs: 34 / 44 single images (77 %).
* Generated maps carry a median **2.8×** the ink of the real map.
* So today's survey measures density first. Survey 2 (running in a parallel session, not duplicated here) will show
  whether tile mode or hand-picked seeds look more real. The automatic test (§5.7) must include a density-matched arm.

---

## 3. Round 1: opening views

**ML.**
* The 93.5 % pedestrian-type share is the most important number in M20–M22. The network is fine in tile mode; the
  whole-town sampler pushes it into a mode it learned from Barcelona's old-town alleys. Before designing anything new,
  find which sampler part does it (E0). If masking one class or one potential removes the tangles, the base network may
  be far better than the survey suggests.
* A "neural main-road model" trained only on 26 towns (485 km of main road, X7) is small data. A full autoregressive
  generator on that is risky. The better first model is a **learned routing cost**: a small CNN maps terrain to a cost
  per cell, trained so that least-cost paths reproduce real main roads (maximum-margin planning, Ratliff, Bagnell &
  Zinkevich, ICML 2006). It has few parameters, it uses every pixel of every route as data, and the grade cap stays a
  hard constraint in the router. X7 shows a hand-made cost already places 72 % of real main-road length within 50 m;
  the learned cost has a clear baseline to beat.
* Data, not size, is the lever: the M20 learning curve was still falling at 26 towns (F7b), and the train list has
  11,110 eligible candidates of which only 26 were walked. Walking further down the same seeded list is the cheapest
  improvement.

**Stat.**
* Q1's town-level slope correlation flips with the slope definition; only the within-town result stands. Report it
  that way.
* Every generated-vs-real comparison must use the town as the unit and seeds averaged within town; the paired tables
  in §2 do.
* For the density window, a validation of control error vs window size is the real test, not the R² curve alone.
  Pre-register E3's primary endpoint before running it.
* A model-size choice must use a sampler-level metric with an uncertainty band, and the one-standard-error rule, not
  the minimum NLL.

**Urban.**
* Main roads behave like a separate network: long, continuous, gentle, contour-following, sparse on steep land. That
  matches planning practice: main roads are laid between destinations (centre, exits, valley floor, ridge), local
  streets fill blocks. Generating main roads first is right; the hierarchical least-cost generator was right in
  structure and wrong in amount and placement.
* Tags: OSM's own equivalence table shows the criterion differs by country. The gate in ruling 3 is the minimum; the
  functional measures must be in every evaluation table.
* Density: GHSL built-up is the standard proxy for "where the town is". It must be in the learned default.

**Games.**
* A designer needs: (1) a drivable network guaranteed when asked; (2) a stairs-and-footpath layer for walkable steep
  land; (3) controls that do what they say (a slope cap, a density brush, start points, a road sketch); (4) speed:
  under 60 s for a 4 km town for iteration, determinism given a seed.
* The current base generator takes about 25 min per town and is not drivable (11 / 504 runs in M20). A main-road
  layer routed under a grade cap gives drivability by construction for the main network, which is what a game needs
  first.
* The automatic realism test must use the same renders the human saw, or it will drift from what players perceive.

**Auditor.**
* Every number in §2 is train-H and exploratory. The main-road model and the density field will be trained on
  train-H, and their design was informed by train-H statistics, so **train-H can never be used to claim they work**.
* Hold-H is reserved for M20's single confirmation (D4b, D6). M22 must not touch it. A new method claim needs its own
  sealed towns. **Blocking:** where do M22's confirmation towns come from?
* Survey 1 was not blinded to the PI's hypotheses and used one rater; it is a pilot of the instrument, not data.
* The tile-mode class check uses 24 windows and one seed: it shows the network can produce the right mix, not that it
  always does.

---

## 4. Round 2: objections and answers

| # | Objection | By | Blocking? | Answer | Resolved by |
|---|---|---|---|---|---|
| 1 | M22 confirmation towns: hold-H is M20's | Auditor | **Yes** | The train list is far from exhausted (11,110 candidates), and dev / hold / study are drawn by the same seeded rule. A new sealed set "hold-H2" is drawn from **hold.csv.gz entries beyond those M20's hold-H walk uses**, by the same walk rule and completeness gate, committed (list hash, seed, size from a power analysis on the E2 / E4 pilots) **before** any M22 confirmatory run. If the hold list cannot supply it without overlapping M20's walk, the study list's unused tail is the fallback. The PI decides (§9). | Ruling 6 |
| 2 | "Learned routing cost" may just be Galin 2010 with fitted weights | ML (self), Games | No | Partly true, and stated: the novelty is (a) learning the cost from real main roads with a grade cap as a hard constraint, (b) learning **which** places to connect, (c) the evaluation against real towns with continuity and functional measures. §6.4 gives the comparison. If the learned cost does not beat X7's hand cost on held-out towns, the claim is dropped and the hand cost is used. | Ruling 4, E2 |
| 3 | A density-input retrain changes the base generator; the M20 hybrid results stop applying to it | Stat | No | Yes; M20's confirmation stays on the frozen A0 (paper 1). M22's generator is a new method with its own confirmation. | Ruling 1 |
| 4 | E0 could be read as "tuning the sampler on train-H until it looks good" | Auditor | No, if constrained | E0 is a diagnosis with a fixed arm list (§5.1), two seeds, four towns; no arm is selected by a realism score on train-H for a claim. Its outcome only decides whether the base network is usable as the ordinary-street layer. | Ruling 2 |
| 5 | The 384 m window is chosen from the same towns the density field is trained on | Stat | No | It is a design choice for the control, validated in E3 on a held-out set of train-H towns (town-level folds) and re-checked on dev-H's open M1 density only, never P2. | Ruling 5 |
| 6 | Guaranteed drivability may be impossible on some terrain (two points with no route under the cap) | Games, Urban | No | The API must say so: it returns the unreachable places and the minimum cap that would connect them, instead of silently breaking the promise. "Guaranteed" means: every street typed drivable is drivable and connected to the main network; places that cannot be reached are reported. | Ruling 4 |
| 7 | Image C2ST can be gamed by rendering differences | Auditor | No | Same renderer, window and style as the survey; real and generated drawn from the same town list; town-grouped cross-validation; a density-matched arm; and a "shuffled-label" null run. The test never replaces the human study; it tracks progress between studies. | Ruling 7 |
| 8 | Model size: no evidence 1.4 M is wrong | ML | No | Agreed; the size study (E5) runs only after E0 and E1 show the data and sampler are fixed, because size is not the binding problem today. | Ruling 8 |
| 9 | Paper 1's benchmark deadline (GIScience, 29 Jan) competes for time | Stat, Auditor | No | M20's D6 and hold-H run as planned on the Mac; M22's runs go to the lab server (one machine per study). | §8 |

**Round 3.** Objection 1 was the only blocking one. With ruling 6 it is resolved: Auditor signs off on condition that
hold-H2's list hash and size are committed before E6, and that nothing in M22 reads hold-H, study-H or dev-H P2.

---

## 5. Answers to the PI's eight questions

### 5.1 Q1. Fewer main roads on steep towns? Are main roads different?
On **steep land**, yes: main-road density falls from 5.3 to 1.1 km/km² between flat and > 30 % land, and the main
share falls in 21 / 26 towns. Between **whole towns**, there is no robust difference (n = 26, narrow slope range).
Main roads are a distinct street type: gentler (median link grade 4.4 vs 6.8 %, 25 / 26 towns), more along the
contours (fall-line index 0.41 vs 0.53, 25 / 26), much longer as continuous lines (851 vs 269 m, 26 / 26, large
effect), straighter (turning 4.5 vs 11.9° per 100 m), almost never dead-ended (0.1 vs 20 %), spaced about 200 m from
any point. Details in §2.2.

### 5.2 Q2. Does the base neural generator reproduce each class?
No. In whole-town mode 93.5 % of its length is the pedestrian-type class (real 1.25 %); main roads are 1.2 % (real
29 %). The main roads it does make have real-like grades and contour behaviour but are not continuous (22 / 22 towns
shorter). In plain tile mode the class mix is close to real, so the collapse comes from the whole-town sampler (§2.3).

### 5.3 Q3. Are OSM tags consistent?
Ranking is consistent (stroke-length AUC 0.83, betweenness 0.70, no country effect), amount is not (8–79 % of length
tagged main; country effect p = 0.018; under-mapping in two Chinese towns). Use tags as labels behind a consistency
gate, and evaluate with both tags and functional measures (§2.4, ruling 3).

### 5.4 Q4. Density: measures, target field, enforcement, window
* **Measures:** street km/km², intersections/km², GHSL built-up fraction, population; report the first two always.
* **Target field:** user-painted, with a learned default from terrain + GHSL built-up + distance to centre (terrain
  alone predicts about 20 % of the within-town pattern).
* **Enforcement:** preferred: conditioning (target and current density at 384 m as inputs, one retrain); fallback: a
  stopping rule on growth fronts; a potential only with a fragmentation guard; no rejection sampling.
* **Window:** 384 m from the variogram range (392 m) and the predictability peak; validated by E3. The 192 m crop is
  half that range.

### 5.5 Q5. How to choose the parameter count
* Sizes by width: hidden 128 / 181 / 256 / 362 / 512 (about 0.35 / 0.7 / 1.4 / 2.8 / 5.6 M parameters; today 1.40 M,
  half of it the terrain CNN).
* Two seeds each, the same data and training budget, early stopping on a **town-level** validation fold of train-H
  (never dev-H P2).
* Choose by a **sampler-level** score (E5's composite: class mix error, junction density error, stroke-length W1,
  grade p90 error, all per town), not by NLL. M20 F7–F8 showed a better NLL giving worse samples.
* Rule: the smallest model whose sampler score is within one standard error (over towns) of the best.
* Do it only after E0 (sampler) and E1 (more towns), because the data and the sampler bind first.
* Also report a data-scaling curve (26 / 50 / 100 / 200 towns at the chosen size): it will matter more than size.

### 5.6 Q6. Main-road model, router, permission API, novelty
See §6.

### 5.7 Q7. Automatic realism test
* **Stimuli:** exactly the survey renderer (`m21_survey_stimuli.py` style: same window rule, hillshade, line style),
  cut into 512 m crops, from towns of one split (train-H for development; dev-H open renders for the frozen check).
* **Classifier:** a frozen image encoder (DINOv2 ViT, recommended over Inception by Stein et al., NeurIPS 2023) plus
  logistic regression; and a small CNN trained from scratch as the second opinion. Classifier two-sample test
  (Lopez-Paz & Oquab 2017): accuracy or AUC under **town-grouped** cross-validation; 0.5 = indistinguishable.
* **Arms reported every time:** raw; **density-matched** (the generated map thinned or the comparison restricted to
  crops whose ink share falls in the real range); the ink-only baseline; a label-shuffled null.
* **Daily use:** one command, about 10 min on one V100 for 22 towns × 4 seeds × ~20 crops. Progress = the
  density-matched AUC falling towards 0.5.
* **Validation:** before it guides anything, its per-pair scores must agree with the human survey (survey 2 and the
  planned 2AFC study): the rank correlation between per-pair C2ST confidence and human detection rate is reported.

### 5.8 Q8. Order of work, compute, pre-registration
See §7 and §8.

---

## 6. The new generator (Q6)

### 6.1 Layers

1. **Anchors (learned).** Where main roads must go: town centre, exits at the edge of the domain, valley floors,
   bridges, user start points. A small model scores candidate anchors from terrain, water, GHSL built-up and distance
   to the user's start points; the top ones, plus every user point, are kept. (The hierarchical least-cost generator
   misplaced its centre at Petra and UC_5077; this replaces the hand rule.)
2. **Main roads (learned cost, exact router).**
   * A small CNN maps terrain features (slope, aspect relative to the route direction, curvature, water, built-up) to
     a cost per 8 m cell and direction.
   * Trained by maximum-margin planning on real main roads of gated train-H towns: the real route between two
     junctions must be cheaper than any other route the router finds, by a margin.
   * Routed by Dijkstra or A* with the **user's maximum drivable grade as a hard edge filter** (edges steeper than the
     cap do not exist), a reuse discount so routes merge into a tree-plus-loops network (as in Galin 2011 and the
     hierarchical least-cost generator), and switchbacks allowed where the cap forces them.
   * Which pairs to connect: a minimum spanning network plus extra loops, the number of loops learned from real
     towns' main-road loop counts (cycle rank per km²).
   * Output: a continuous, gentle, contour-following main network by construction, the three properties §2.2 found.
3. **Ordinary streets (learned, the base network).** Grown only from the main roads (as in the hierarchical
   least-cost generator), with the class mix repaired (E0's outcome) and the density field enforced at 384 m
   (E3's outcome).
4. **Connectors & stairs, then the guarantee pass.**
   * Grade-capped connectors join dead ends and pieces (+0.034 grade-limited access in 22 / 22 train-H towns in the
     M20 variance pilot; +0.025 in 21 / 21 dev-H towns).
   * Stairs & switchbacks type the steep runs.
   * **Guarantee pass (when `guarantee_drivable=True`):** every street typed drivable is checked: grade ≤ the cap and
     connected to the main network by drivable streets. Any that fail are joined by a connector, or retyped as a
     footpath / stairs (if `stairs_allowed`), or removed. The result lists anything that could not be connected and
     the smallest cap that would connect it.

### 6.2 Why this split
* The data says main roads and ordinary streets differ in kind (§2.2); one per-step class head mixing both did not
  keep them apart (§2.3).
* Drivability is a property of routes, so it belongs in a router, where it is exact, not in a learned sampler, where
  M12–M20 showed hard constraints delete streets.
* Learning stays where data and rules cannot replace it: the routing cost, the anchors, the texture of ordinary
  streets, and the default density.

### 6.3 The permission API (sketch)

```python
town = generate(
    terrain,                         # DEM (bare earth), water mask; optional GHSL built-up
    seed=0,
    start_points=[(x, y), ...],      # turtle start points / places that must be reached
    arterial_sketch=None,            # optional polylines: routed through, grade-capped
    max_drivable_grade=0.12,         # hard cap for streets typed drivable
    max_path_grade=0.35,             # footpaths and ramps; steeper becomes stairs or nothing
    stairs_allowed=True,
    guarantee_drivable=True,         # run the guarantee pass; report what cannot be reached
    density="learned",               # or a scalar km/km2, or a painted raster (resampled to the 384 m control)
    main_road_spacing=None,          # optional override of the learned spacing
)
town.graph            # typed: main / ordinary / footpath / stairs; grades per edge
town.report           # unreachable places, minimum cap needed, density control error per window, runtime
```

Each control maps to one mechanism: grade caps → router edge filters and the guarantee pass; density → the 384 m
control; start points and sketch → anchors; stairs → the typing step.

### 6.4 What is new compared with prior work

| Work | What it does | What we add |
|---|---|---|
| Galin et al. 2010 / 2011 (CGF) | Hand-designed anisotropic cost, grade limits, hierarchy between user-placed settlements | A cost **learned from real main roads**, learned anchors, and a quantitative check against real towns |
| Nishida, Garcia-Dorado & Aliaga 2016 (CGF) | Arterials then locals from example patches; slope bending | Learned (not example-copied) layers, grade guarantees, stairs, evaluation on real hill towns |
| RoadWeaver (arXiv 2608.11580, 2026) | Learned skeleton, procedural local roads, A* repair; no terrain | The reverse on terrain: learned routing cost under a hard grade cap, learned local streets, typed stairs |
| HDMapGen (CVPR 2021) | Hierarchical graph generation of HD maps; no terrain | Terrain-conditioned hierarchy with grade-feasibility guarantees |
| DRoLaS (ICMR 2025) | Coarse-to-fine hierarchical road-layout diffusion; terrain not confirmed | Vector, typed, drivability-guaranteed output with user permissions |
| Ratliff et al. 2006 (ICML) | Learning costs from demonstrated robot paths | Applied to urban main roads with grade caps and evaluated against real towns (not claimed as a new learning method) |

The defensible claim is the combination: **a learned, terrain-conditioned hierarchy whose user permissions (grade
caps, stairs, density, start points) hold by construction, evaluated against real hill towns on class-wise and
functional measures.** The literature search is to be repeated (Scopus / WoS, owed since M21) before any paper claim.

---

## 7. Experiments, in order

Every experiment below is **development** work on train-H (town-level folds) unless marked. Each has its protocol
committed before it runs. Only E6 is confirmatory.

| # | What | Question it answers | Data | Compute | Work | Decision it feeds |
|---|---|---|---|---|---|---|
| **E0** | **Sampler diagnosis of the pedestrian-type collapse.** Arms: full A0; minus terrain weights (`tm_*` = 0); minus dead-end penalty; minus junction reuse; plain anchored sampler (no SMC); full A0 with class 3 masked. Fixed seeds 1–2, four train-H towns (UC_1376, UC_3370, DUC_18136, UC_4729), 2,048 m core crops | Which part drives the class collapse and the tangles? | train-H | ≈ 48 runs × ≈ 0.2 h ≈ 10 CPU-h; server, 8 cores, ≈ 2 h wall | 0.5 day | Whether the base network can be the ordinary-street layer, and how |
| **E1** | **More training towns.** Continue the seeded train-list walk (same rule, completeness gate) to 100 towns, then 200 | Data scaling for the main-road cost and the density field | train list only | Overpass + FABDEM downloads and the `m20_towns` real stage; per-town time to be measured on the first 10 (planning guess ≈ 10 h for 200) | 1 day (mostly unattended) | E2, E3, E5 data |
| **E2** | **Learned main-road cost vs hand cost.** Max-margin cost CNN (≈ 50 k parameters) vs X7's hand cost, cap 12 % | Does learning the cost place main roads better? | gated train-H (+E1), 5 town-level folds | < 2 GPU-h (one V100) | 4 days | Main-road layer |
| **E3** | **Density control and the window.** Conditioning retrain (target + current density channels) at windows 192 / 256 / 384 / 512 m, and the front-stopping fallback; target = real density (oracle) | Control error vs window size; fragmentation | train-H folds; dev-H open M1 only for a final check | Retrains ≈ 1 GPU-h each × 4; sampling on server CPU ≈ 40 CPU-h | 4 days | Window and mechanism |
| **E4** | **Image realism test (C2ST)** built and validated against survey 2 and the planned human study | A daily realism number | train-H renders | ≈ 1 GPU-h to build; 10 min per daily run | 2 days | Progress tracking |
| **E5** | **Model size and data size** (§5.5) | Parameter count | train-H (+E1) folds | 5 sizes × 2 seeds ≈ 10 GPU-h; sampler scoring ≈ 30 CPU-h | 2 days | Final size |
| **E6** | **Confirmation** of the integrated generator on hold-H2 (ruling 6), against A0, A0 + connectors & stairs, the hierarchical least-cost generator, and the tuned externals, at matched density | Is the new generator more realistic and does it keep its permissions? | hold-H2 (sealed until then) | Integrated generator target < 2 min per town; ≈ 50 CPU-h | 1 week incl. analysis | Paper 2 |

**Integration and API** (between E3 and E6): about 1 week of engineering.

**Pre-registration items** (committed in the repo before each run; for E6 also on OSF):
1. the hypothesis and the single primary endpoint, with its direction and margin;
2. the unit (town), the towns (list hash), seeds, and N from a power analysis on the matching pilot;
3. every arm and every parameter, with code commit, checkpoint hashes and config hashes;
4. the analysis script and its hash (town-level paired tests, Holm for secondaries, sign-flip inference as in M20);
5. what counts as success, as failure and as "inconclusive"; reporting whatever happens;
6. the stopping rule (one look; crashes re-run with the same seed; failed runs count as empty);
7. the machine and thread counts (one study, one machine type);
8. for E6: the realism endpoint (density-matched image C2ST AUC, plus the M20 suite's realism composite), the
   permission endpoints (share of drivable-typed street that is drivable and connected: must be 100 % or reported
   unreachable; density control error at 384 m), and the human 2AFC study's equivalence margin (TOST,
   P(real chosen) ≤ 0.60, as M20 §6).

**Pre-declared endpoints for the development experiments** (fixed now, so they cannot be chosen after the fact):
* E0: pedestrian-type length share and junctions per km², median over the 8 town × seed runs per arm; descriptive.
* E2: share of real main-road length within 50 m of the routed path, held-out folds; success = learned > hand cost
  with the town-level paired 95 % interval above 0.
* E3: median over towns of |log(achieved / target)| street density at the control window, plus components per km and
  largest-piece share (fragmentation guard: no worse than without control).
* E4: town-grouped AUC (raw and density-matched) and its rank correlation with human per-pair detection.
* E5: the sampler composite of §5.5 with the one-standard-error rule.

---

## 8. Compute plan

* **Mac (PI's laptop):** stays on M20 (D6 freeze by 10 Dec, hold-H about 1,430 CPU-h from 11 Dec on 6 workers).
  Nothing in M22 competes for it after today.
* **Lab server (nlpgpu7), checked today 05:44 KST:** load 0.02, all four V100s idle (5 MiB used), the GPU venv imports
  torch 2.14.1+cu126 with CUDA available, 2.3 TB free on `/media/sdd6`. Rules kept: ≤ 8 cores, `nice -n 19`, one GPU,
  check `nvidia-smi` and `uptime` first, everything under `/media/sdd6/antonio_urbanmorph`.
* **M22 budget:** about 25 GPU-h (one V100) and about 140 CPU-h (8 cores ≈ 18 h wall) for E0–E5; E6 about 50 CPU-h.
  Each study runs on one machine type, recorded in its outputs.

**Calendar** (today 2 Dec; the dates assume the PI's go today or tomorrow):

| When | M22 | M20 (unchanged) |
|---|---|---|
| 3 Dec | E0 (server); E1 walk starts | D6 work |
| 4–7 Dec | E2 learned cost; E4 realism test | D6 work |
| 8–11 Dec | E3 density window and mechanism | D6 freeze (10 Dec), hold-H starts (11 Dec) |
| 12–13 Dec | E5 size and data scaling | hold-H running |
| 14–20 Dec | Integration, permission API, Godot street-level review | hold-H running |
| 21 Dec | Freeze M22; commit hold-H2 list and E6 protocol | hold-H analysis |
| 22–31 Dec | E6 confirmation | paper 1 writing |
| Jan 2027 | Human 2AFC study (IRB question still open) | GIScience 29 Jan |

---

## 9. Rulings (chair)

1. **M20 is not changed.** D6 and the single hold-H look proceed as planned on the frozen A0 + connectors & stairs;
   paper 1 keeps its benchmark. M22 is a new method line with its own confirmation.
2. **E0 runs first** (diagnosis, fixed arm list, train-H, no claim). If one arm removes the pedestrian-type collapse
   without other losses, that arm becomes the ordinary-street layer's sampler; otherwise the ordinary-street layer is
   retrained with the density input (E3) and the class head restricted to three street classes plus a separate
   footpath / stairs type.
3. **Road classes:** OSM tags are the training label behind the consistency gate (main share 0.10–0.55,
   stroke-AUC ≥ 0.70); every evaluation reports both tag-based and functional measures (stroke length, continuity,
   betweenness rank).
4. **Main roads:** a learned routing cost (maximum-margin planning) plus learned anchors, routed exactly under the
   user's grade cap. The PI's "neural main-road model" is this, not an autoregressive turtle, unless E2 fails; if the
   learned cost does not beat the hand cost on held-out towns, the hand cost is used and no learning claim is made for
   that layer. "Guaranteed drivable" means: every drivable-typed street is within the cap and connected, and anything
   unreachable is reported with the cap that would reach it.
5. **Density:** control window 384 m (variogram range 392 m; predictability peak), confirmed or replaced by E3 before
   any freeze; conditioning preferred, front-stopping fallback, potentials only with the fragmentation guard. The
   density field is user-paintable, with a learned default (terrain + GHSL built-up + distance to centre).
6. **New sealed towns, hold-H2,** drawn by the same seeded walk from the unused part of the hold list (fallback: the
   study list), list hash and N committed before E6. Nothing in M22 reads hold-H, study-H, dev-H P2 or any sealed
   record. **Needs the PI's go** (it spends part of the reserve).
7. **Automatic realism test:** built as in §5.7, always reported raw and density-matched with its ink-only baseline and
   shuffled null; used for daily tracking, never as the confirmatory realism claim on its own.
8. **Model size:** chosen in E5 by sampler-level score and the one-standard-error rule, after E0 and E1.
9. **Stop list:** no new potentials or inference machinery on the base generator beyond E0's fixed arms; no density
   cap with a hard ceiling; no claim from the survey pilot; no "drivable" claim until the guarantee pass exists and E6
   tests it.

---

## 10. Sign-off

| Reviewer | Verdict | Condition or note |
|---|---|---|
| ML | **Approve** | E0 before any retrain; E1 data walk in parallel |
| Stat | **Approve** | Q1 reported as within-town only; E-series endpoints as pre-declared in §7 |
| Urban | **Approve** | The consistency gate and the functional measures in every table; GHSL in the density default |
| Games | **Approve** | Runtime target < 2 min per 4 km town and determinism tested before E6; street-level review in Godot before anything is shown |
| Auditor | **Approve** | hold-H2 committed before E6 (ruling 6); all §2 numbers labelled exploratory, train-H; survey 1 is a pilot |

No blocking objection remains.

## 11. What needs the PI's go

1. The direction (§6) and the order of work (§7), including E0 on the lab server tomorrow.
2. Ruling 6: drawing hold-H2 from the unused part of the hold list.
3. Walking the train list to 100–200 towns (E1): downloads from Overpass and FABDEM tiles, about 10 h unattended.
4. GPU use on nlpgpu7 (one V100, about 25 GPU-h over two weeks), under the lab's rules.
5. The KAIST IRB question for the human study (open since M20).

## References added in M22 (checked on the web, 2 Dec 2026)

* Barrington-Leigh, C. & Millard-Ball, A. (2017). The world's user-generated road map is more than 80 % complete.
  PLoS ONE 12(8): e0180698.
* OpenStreetMap wiki, *Highway:International equivalence*; *Tag:highway=trunk* (consulted 2 Dec 2026).
* Thomson, R. C. & Richardson, D. E. (1999). The "good continuation" principle of perceptual organization applied to the
  generalization of road networks. Proc. 19th International Cartographic Conference, 1215–1223.
* Jiang, B., Zhao, S. & Yin, J. (2008). Self-organized natural roads for predicting traffic flow: a sensitivity study.
  J. Stat. Mech. P07008.
* Ratliff, N., Bagnell, J. A. & Zinkevich, M. (2006). Maximum margin planning. ICML 2006, 729–736.
* Stein, G. et al. (2023). Exposing flaws of generative model evaluation metrics and their unfair treatment of
  diffusion models. NeurIPS 2023.
* Pesaresi, M. & Politis, P. (2023). GHS-BUILT-S R2023A, GHSL Data Package 2023, European Commission JRC.
* Lopez-Paz, D. & Oquab, M. (2017). Revisiting classifier two-sample tests. ICLR 2017 (as cited in M20).
* Earlier references (Galin 2010 / 2011, Nishida 2016, RoadWeaver 2026, HDMapGen 2021, DRoLaS 2025): see
  `docs/M21_LITERATURE.md` and `docs/M21_ASSESSMENT.md`.
