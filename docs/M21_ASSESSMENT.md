# M21 assessment: every model, the literature to 2026, and a ranked research roadmap

* **Date and status.** 1 Dec 2026. This is a review document. No new experiment was run for it, and no sealed or
  held-out data was read: not the M12 test split, the M15 held-out metros, hold-H or study-H.
* **Sources.**
  * Every number comes from a stored result. The source is named next to it: a log entry (e.g. M20 F13) or a file.
  * Development-only results are labelled *dev*. Results that are not pre-registered are labelled *exploratory*.
* **Literature.** The sources are:
  * the project's own reviews: `LITERATURE_REVIEW.md`, `M1x_LITERATURE*`, `HYBRID_GENERATION_LITERATURE.md`,
    `docs/literature/`, `M18_BASELINES.md` and `M21_LITERATURE.md`;
  * a web check on 1 Dec 2026 of each paper's existence, venue and year.

  Papers with no peer-reviewed venue are cited as arXiv preprints. Anything not verified is marked so. No citation
  was added from memory alone.
* **Scope.** It covers the street-network model families, and the building and 3D layers only where they bear on
  game use.

---

## 0. Summary

1. **The project's strongest asset is its evaluation, not a generator.** Four pieces of evaluation work have no
   precedent we could find in street-network generation:
   * the hill-town benchmark: a seeded global pool, a rule-based split, and slope-stratified real reference curves;
   * the pre-registered, adversarially audited metric suite;
   * the street-bed leakage controls for terrain-conditioned models;
   * a set of carefully controlled negative findings.
2. **No generator in the project is both realistic and terrain-adaptive on real hill towns.**
   * **The best learned whole-town generator** is TNg + J: the GLO-30 turtle with NA-SMC and joint potentials. On
     dev-H it builds about 3.5× the real street density on flat land (median 41.9 km/km² against 11.5 on 0–5 % land;
     M20 F13). It under-covers steep land (coverage 0.37 against 0.59 above 30 %). It fragments, and only 11 of 504
     runs are drivable inside the unit.
   * **Its steep-land grades are not too gentle in whole-town mode.** After the F13 correction, the share of street
     length steeper than 15 % on land above 30 % is 0.39 against a real 0.30. The "generators are too gentle" finding
     holds only in window (tile) mode and for M21 C-proc.
3. **The grade-aware hybrid (H1 + H2) gives a small, consistent gain.**
   * Grade-limited served share (m6_15) rises by a median of +0.025, positive in 21 of 21 dev-H towns. Almost all of
     the gain comes from H1, the connectors.
   * H2 brings the steep-land grade and contour statistics close to real: share above 15 % on land above 30 % goes
     from 0.39 to 0.27, against a real 0.30.
   * It does not make the network drivable.
   * The earlier A5 connectors gain access by **adding street**, not by being terrain-aware. A terrain-blind router
     at matched length does as well on ungraded access (M20 F1).
4. **M21 C-proc is connected and fast, but its neural part is not needed.**
   * C-proc means procedural grade-capped main roads plus rules for growing only from the network. It produces one
     connected piece in about 15–30 s on steep towns.
   * The neural local proposer is about equal to a 6-parameter random walk fitted per town (M20 X3). A plain grid
     proposer matches or beats it on density and grade.
   * C-proc under-builds steep towns (0.24–0.56× real km) and keeps 1–2 % of length above 15 % grade against 19–20 %
     real. It places the town centre badly at Petra and in UC_5077.
5. **External procedural baselines win on the project's own terrain scores but do not look like towns** (M18 F19,
   F26; M19 F6). That fact is a paper in itself.
6. **Recommended direction.**
   * Publish the benchmark and analysis first (GIScience / CEUS / EPB-B / IJGIS).
   * Then make the learned part earn its place with a learned **siting and density field** plus a **hierarchical**
     generator.
   * Treat a DEM-conditioned vector-graph diffusion or flow-matching model as the high-risk, high-novelty bet. No
     peer-reviewed example was found as of Dec 2026.

---

## 1. The models

| Id | Model | Milestone | What it is |
|---|---|---|---|
| E1 | Convolutional VAE (raster) | M3, M3b | Roads, buildings and green as 128² masks. Global latent first (M3), then a spatial latent 16×8×8 (M3b) |
| E2 | VAE + learned autoregressive latent prior | M4 | Frozen M3b autoencoder; learned prior over the 8×8×16 latent grid |
| E3 | NTG-inspired graph generator v1 / v2 | M5, M6 | First vector road-graph model: absolute steps (v1), then turtle-frame steps (v2) |
| E4 | Buildings, parcels, blocks | M6–M10 | Frontage model (M7); parcels (M8); BlockNets and templates (M9); BlockGen, a 4.2M-parameter conditional DDPM (M10) |
| E5 | Hierarchical / denoising street models N, C_w | M10 | Street models with context noise and hierarchy |
| E6 | Procedural 3D pipeline | M11 onward | Split-grammar buildings → Blender → GLB → Godot |
| T1 | TerrainGraphTurtle TN; N0 (terrain-blind); TNlp / TNse (leakage controls) | M12 | GRU path encoder, CNN terrain encoder (elevation, slope, water), 10-component MDN step head, stop / class / bridge heads; hidden 256 |
| T2 | M12-HR | M12 / M16 | TN with hard per-class grade limits and replanning |
| T3 | M\*, M13-SMC | M13 | K = 8 candidates, hard rules, soft terrain potentials; SMC with 4 particles |
| T4 | NA-myopic / fixed / adaptive / random / SMC | M14 | Telescoping network potentials (dead ends, islands), look-ahead, SMC |
| T5 | Style guidance; TRACER | M15–M16 | Grid / organic / radial headings; a Chen-inspired cross-field tracer as baseline |
| T6 | F1 + F4 | M17 | Online junction reuse (15 m) + junction-degree prior |
| P | Procedural terrain baseline P | M12 | Rule-based, density drawn from training tiles |
| G1 | **TNg_s0 + NA-SMC + J** ("A0") | M18 | GLO-30-input turtle (no readable street beds); J = jointly fitted terrain-moment potentials + network weights + F1 + F4; whole-town mode = windowed anchored global sampler |
| G2 | TNg-H (dropped); TNg-R (flat control); TNg-32 | M20 | Retrains on hill towns (train-H), on random flat towns, and on the old data with a 32 m slope channel |
| R1 | A5 connectors; A5b terrain-blind control | M19, M20 | Post-hoc grade-capped router from steep dead ends to the network; A5b has the same router without grade |
| H1 | Grade-aware connectors | M20 | A5 with a 15 % cap, a reuse discount (×0.2), an anti-braid buffer, Douglas–Peucker + Chaikin geometry |
| H2 | Steep-run typing | M20 | Runs steeper than 15 % (30 m window) become stairs, a switchback route, or are kept. Above 30 % they are always stairs; short ramps (≤ 60 m, ≤ 25 %) stay vehicular |
| H3 | Density gate | M20 | Extension infeasible if street length within 128 m > κ × real per-slope-class density (κ = 1.25 fitted on train-H) |
| C | **M21 C-proc** (± H1/H2) | M21 (X1–X6) | Procedural grade-capped (12 %) least-cost main roads from a terrain-chosen centre. Growth only from branch points on the network. Spacing / face / junction rules, straightening, clean-up, H3 with radial falloff. The neural turtle proposes local steps |
| C-rw / C-grid | M21 ablation arms | M21 X3 | The same as C, with the local proposer replaced by a fitted random walk (rw: KAIST-fitted; rwlocal: fitted per town) or a right-angle grid |
| X1 | `leastcostpath` (Lewis, R, GPL-3) | M18 | Galin-family slope-cost routing between anchors |
| X2 | `t-mw/citygen` (Parish & Müller-style, MIT) | M18 | L-system-style growth; water and slope constraints added by us |

---

## 2. (a) Rating table: four axes, with the evidence

**Scale.** 0 = absent or failing, 5 = strong.
* **Realism** means distribution match to real towns: density, degree, block size, grades.
* **Terrain** means terrain adaptiveness: m6_15 served share, steep share by slope class, switchbacks.
* **Novelty** is against the literature in §4.

All numbers are from development data unless marked.

| Model | Performance / compute | Realism | Terrain adaptiveness | Novelty |
|---|---|---|---|---|
| E1 VAE (M3/M3b) | **4**: minutes to train; instant to sample | **1**: road IoU 0.11 → 0.72 (reconstruction); samples 2.5–3.5× real junction density, no long streets (M3b) | **0**: no terrain input | **0**: textbook baseline |
| E2 VAE + learned prior (M4) | **4** | **1–2**: fragments 7 → 4 (real 0), pieces 17 → 9–10 (real 2); pre-registered criterion not met | **0** | **0** |
| E3 NTG-inspired v1/v2 (M5–M6) | **4** | **1–2**: connected by construction (0 fragments), but junctions 3.8× real, loops 6×, orientation φ 0.15 vs 0.59; v2 junction deviation 13–16° vs 3.4° (exposure bias) | **0** | **0–1**: reimplements NTG (Chu et al. 2019) |
| E4 buildings / parcels / BlockGen (M6–M10) | **3–4**: MLPs and procedural; DDPM 4.2M parameters | **2**: M7 0 overlaps / 0 on roads, 9 M6 metrics within 1 IQR. But country differences are lost (B4 fails), M9 has about 65 % too few buildings, BlockGen 97 vs 382 buildings per tile | **0–1**: not terrain-conditioned | **1**: established hybrid procedural / learned practice |
| E5 street models N / C_w (M10) | **4** | **2–3**: N at T = 0.5, S10 0.30–0.33, junction deviation 5.1–5.5° (real 4.2°), better than the procedural grid E (0.64–0.67). All candidates failed P3 | **0** | **1** |
| E6 3D pipeline (M11+) | **4**: Blender + Godot. Every building watertight, Godot collision rays 63–64/64 (M12) | n/a: no perceptual study (M11) | partial: terrain mesh, bridges / viaducts as decks with piers | **1**: engineering |
| T1 TN / N0 / TNlp / TNse (M12) | **4**: about 37–49 min per training run on MPS (M12 table); sampling < 1 s per tile | **3**: S10 TN 0.312 vs N0 0.328, realism kept (H2) | **2**: S_T −69 % vs N0, but leakage. TNlp keeps −50 %; probe AUC on raw DEM 0.78 vs 0.51 landform-only (M18 F17); contour following near random on natural terrain (M18 F20) | **2**: a learned, terrain-conditioned vector generator is narrowly new against Fang 2022 / Gu 2024 (raster) and Zhou 2024 (rural); the leakage controls are new |
| T2 M12-HR | **4** | **2**: OD unreachable 0.112 (deletion); KAIST village realism 1.35 vs real 1.40 | **4 (grades) / 1 (access)**: share above 15 % 0.050 vs 0.19–0.22 for every later sampler (M16) | **1**: grade caps are standard (Galin 2010) |
| T3 M\*, M13-SMC (M13) | **4**: M\* 0.64 s/tile; SMC 2.19 s | **3**: M13-SMC best S10 0.309 but premature in 12 % of tiles | **1–2**: removes unbridged water crossings. Soft terrain potentials have no measurable effect: M\* − A = +0.006 [−0.020, +0.040] (M16). After Holm correction no confirmatory hypothesis holds (M13) | **1**: SMC for procedural models exists (Ritchie et al. 2015) |
| T4 NA-family (M14) | **2–3**: NA-SMC 2.74 s/tile; NA-fixed 9.75; adaptive 5.35 | **3–4**: NA-SMC OD unreachability −70 % (Δ −0.026, p < 10⁻⁴, GEN2) with no density, junction or block cost (M18 F2); adaptive = random (p 0.49–0.81) | **2**: no terrain gain of its own (NA-fixed − M\* −0.006 on demos, M16) | **2–3**: the strongest method claim of the project (telescoping network potentials on a learned vector generator). The gain is backbone-dependent: TNg Δ −0.009 n.s. (M18 F21) |
| T5 style; TRACER (M15–16) | **3** | **2**: under M\*, grid guidance moves only headings, not network outcomes (M15 post-hoc) | **1**: retention on terrain not shown for any style (O2) | **1** |
| T6 F1 + F4 (M17) | **4**: same cost | **3–4**: 5+-way junctions 3.0 % → 0.6 % (real 0.7 %); close-junction excess −35 to −70 % (holdout; F4 exploratory) | **0**: neutral | **1**: junction reuse is old (P&M, NTG); the attribution analysis is the contribution |
| P procedural (M12) | **5**: 0.02 s/tile | **1**: S10 0.865 on GEN2, the worst | **3**: natural-window terrain realism 1.36, better than TN samplers (1.82–2.02) (M18 F22); share above 15 % 0.061 on demos | **0** |
| **G1 TNg + NA-SMC + J** (M18) | **2**: tile ≈ 3 s; whole town (4096 m) about 0.33 CPU-h per run (1,374 s generate + 551 s hybrid; F13 projection); train about 1 h per seed (MPS) | **1–2** whole town (dev-H, 504 runs): density 0–5 / 5–10 / 10–20 % = 41.9 / 41.9 / 32.5 vs real 11.5 / 13.2 / 12.2 (**≈ 3.5×**); unit km 114 vs 55; 54–115 components (train-H). **3** in tile mode on GEN2 (F22 realism 2.22 → 1.12; real 0.47) | **2**: m6_15 0.192 vs real 0.278; coverage on > 30 % land 0.37 vs 0.59. Steep share on > 30 % land 0.39 vs 0.30, **too steep, not too gentle** in whole-town mode (F13 correction); contour index 0.42 vs 0.31. In tile mode TNg is too gentle (0.20 vs 0.305, M20 F8). Terrain potentials buy gentleness by deleting streets (Machu Picchu connectivity 0.76 → 0.27, M18 F25) | **2**: GLO-30 retraining as a leakage control is new; the potentials are moment matching (known) |
| G2 TNg-H (dropped), TNg-R, TNg-32 (M20) | **3**: about 9 MPS-h for 3 seeds | **1**: all 9 backbones build 55–65 % of real density in tile mode (F8) | **1**: TNg-H has the best NLL on steep land (0.75–0.82 vs 1.51–1.77) but is *worse* in the sampler: share above 15 % on > 30 % land 0.14–0.16 vs real 0.305; 12 of 12 comparisons lost → dropped. TNg-R is the flat control | **1**: the likelihood-vs-sampler disagreement is a useful negative finding |
| R1 A5 / A5b connectors (M19–20) | **5**: about 2 s for 906 router calls | **3**: +2.6 % street | **2**: steep access +0.012 [+0.005, +0.023] (tiles). A5b, the terrain-blind control, matches it at equal length (−0.0015 [−0.0035, −0.0001]) but its connectors are 0.61 vs 0.28 steeper than 15 %. Petra access about doubles; nothing at Machu Picchu | **1**: post-hoc A\* repair is in RoadWeaver 2026; grade-capped routing is in Galin 2010 |
| H1 grade-aware connectors (M20) | **4**: hybrid about 550 CPU-s per 4096 m town (H1 + H2) | **2**: does not change density (42 km/km²) | **3**: m6_15 +0.032 (median over towns, H1 − A0), 21/21 towns positive; g1_15 0.111 → 0.129 (real 0.139) | **1–2**: reuse discount (Emilien 2012), anti-braid and geometry rules are engineering |
| H2 switchbacks / stairs (M20) | **4** | **2** | **3** (grades) / **1** (drivability): share above 15 % on > 30 % land 0.391 → 0.274 (real 0.304); contour index 0.42 → 0.33 (real 0.31). m6_15 adds about 0 over H1 (H12 − H1 −0.001). Of 57.5k steep runs: 53 % stairs, 15 % switchbacks, 32 % kept, almost all for lack of room. **Drivable in the unit: 11/504** | **2**: stair typing with a drivable-layer guarantee was not found in the literature, but it is engineering-level; Berwaldt 2020 does zigzags under a slope cap |
| H3 density gate (M20) | **5**: makes runs 5× faster (271 vs 1,353 s) | **1–2**: one κ shrinks every class instead of matching each: per-class ratio 1.85 / 1.77 / 1.16 / 0.49 / 0.22 (flat → steep). Components 54 → 115, largest piece 0.41 → 0.20 (train-H, F11) | **1**: under-builds steep land further | **1**: a density map as input is old (P&M, Zhou 2024) |
| **C M21 C-proc** (± H1/H2) | **4–5**: 15–30 s on steep towns; 3.7 min (KAIST), 6 min (Orcasitas) | **2–3**: 1 piece (100 %) everywhere. KAIST 2 km square 46 km vs 16.1 real vehicular (2.9×), median block 0.50 vs 0.41 ha. Steep towns under-built: UC_1376 26 vs 106 km, UC_5077 17 vs 31. Orcasitas km 25.7 vs 25.9, blocks 0.55 vs 0.26 ha | **1**: share above 15 % grade 1–2 % vs real 19–20 %; share of length on > 30 % land 0.2–0.6 % vs 25–43 %. No branching above 10–20 % slope. Centre misplaced at Petra and UC_5077. H1/H2 change almost nothing (UC_1376 +0.8 km, no stairs) | **1–2**: procedural skeleton + learned infill; the halves exist (Galin 2011, Nishida 2016, RoadWeaver 2026) |
| C-rw / C-grid (M21 ablation) | **5** | about equal to C: neural vs rw tie on KAIST (4 vs 3 metrics with disjoint seed ranges); vs rwlocal on UC_5077 0 vs 0. The grid matches or beats neural on density and grade | about equal to C | n/a (controls) |
| X1 leastcostpath (M18) | **4** | **2**: Petra typicality 1.15. Braided bundles, 0.03–0.05 dead ends per km (real 2.2); zigzags | **4 on its own task**: routing grade p90 13.5 % (real 11.6 %, NA-SMC 22.7 %); TAS 71.8–72.8; Petra F22 1.25 | n/a (baseline; Galin family) |
| X2 citygen (M18) | **5** | **2**: Petra typicality 1.37; straight segments; growth dies on ridges | **3**: Petra F22 0.99, the best of all; sparse at Machu Picchu | n/a (P&M 2001) |
| TRACER (M15) | **4** | **1–2** | **1**: terrain-blind at Petra (C, S at random levels, TAS 45–46) | n/a (Chen 2008 style) |

**How to read the table.**
* The project's methods improve the *network* properties of a learned generator: fragmentation, junction placement,
  connectors.
* They have not produced a generator that matches real hill towns jointly on density, coverage, grade and structure.
* The two strongest single results are:
  * M14 NA-SMC connectivity, which is confirmatory on GEN2 but backbone-dependent;
  * the H1 served-share gain: small, dev only, 21/21 towns.

---

## 3. (b) What each model does well and badly

**E1–E3 (M3–M6), raster and first graph models.**
* *Good:*
  * they established the data pipeline and the evaluation habit (pre-registered criteria, both seeds);
  * the switch to graphs fixed connectivity by construction (M5).
* *Bad:*
  * raster priors factorised over positions give street texture without long streets (M3b);
  * the graph model had wrong junction geometry and exposure bias (M6: angle errors compound when the model continues
    from its own output);
  * no terrain.

**E4 (M6–M10), buildings, parcels and blocks.**
* *Good:* valid geometry (0 overlaps, 0 buildings on roads), the frontage rows (M7), and BlockGen inpainting (I1
  passed).
* *Bad:*
  * country differences are lost (median footprint about 67 m² everywhere);
  * neighbour alignment 0.54 vs 0.90 real;
  * too few buildings (M9 about −65 %; BlockGen 97 vs 382 per tile).
* The street-to-building coupling was never made terrain-aware.

**E5 (M10), N and C_w.**
* *Good:* the best flat street realism of the early line (S10 0.30–0.33 at T = 0.5). It also found and fixed the
  dying-ReLU stop-head collapse (5 of 8 runs).
* *Bad:* no candidate passed the pre-registered junction criterion (P3). Flat only.

**E6 (M11+), the 3D pipeline.**
* *Good:* robust, validated geometry and a walkable Godot scene. This is the project's main game-use asset.
* *Bad:* no perceptual or designer evaluation. Realism of the renders is not claimed (M11).

**T1 (M12), TN.**
* *Good:*
  * a vector, terrain-conditioned generator with learned bridge decisions (AUC 0.967);
  * the discovery and control of DEM street-bed leakage (TNlp, TNse; later the probe and GLO-30).
* *Bad:*
  * about three quarters of the likelihood gain came from street imprints;
  * contour following on leakage-free terrain is near random;
  * training data are flat-biased: steep streets come almost entirely from Los Angeles (M20 plan §1).

**T2 (M12-HR).**
* *Good:* the gentlest streets of any learned configuration (0.050 share above 15 %; 0.7 % in the KAIST village).
* *Bad:* it gets them by deleting streets: OD unreachable 0.112, and 60 % of tiles under half the real length
  with rules alone (M12 R).

**T3 (M13).**
* *Good:* removes infeasible infrastructure (unbridged crossings, spurious bridges).
* *Bad:* terrain potentials have no measurable effect (M16), and the realism gains vanish under leakage and density
  controls.

**T4 (M14).**
* *Good:*
  * NA-SMC removes fragmentation without measurable morphology cost (M18 F2);
  * confirmatory, on 4 fresh cities, 9/9 set × seed cells.
* *Bad:*
  * adaptive look-ahead = random allocation;
  * single-chain variants inflate density by 1.3×;
  * on TNg the gain shrinks to n.s.;
  * the OD metric samples node pairs, not points (M18 audit §3).

**T5 (M15–16).**
* *Good:* controllable headings on flat terrain.
* *Bad:*
  * the effect is not retained on terrain;
  * under M\* it changes no network outcome;
  * the descriptors partly measure the rule itself (M15 post-hoc);
  * organic and radial styles are 4–5× real density (M17 §9).

**T6 (M17), F1 + F4.**
* *Good:* reaches the real 5+-way share (about 0.7 %) and cuts close-junction excess, at no extra cost.
* *Bad:*
  * u-branch births remain;
  * F4 was confirmed on a reused holdout, so it is exploratory;
  * with K = 1 it makes things worse (A: 2.0 → 4.2 % 5+-way).

**P (the internal procedural baseline).**
* *Good:* fast and terrain-respecting. On natural windows its terrain realism beats every TN sampler.
* *Bad:* the worst S10 (0.865). It is a weak morphology baseline, so reviewers will discount any comparison against it.

**G1 (TNg + NA-SMC + J), the current main generator.**
* *Good:*
  * leakage-free terrain input (probe AUC 0.59 vs 0.78 raw);
  * in tile mode the calibration transfers (F22 2.22 → 1.12 GEN2; 1.58 → 0.89 natural);
  * 5+-way junctions about 0.1 %;
  * whole-town generation works end to end.
* *Bad:*
  * whole-town density is about 3.5× real on flat land (F13);
  * steep land is under-covered (0.37 vs 0.59) and too steep where it is built (0.39 vs 0.30 share above 15 %);
  * it fragments (train-H: 54 components, largest 0.41);
  * the round cap is hit on large domains;
  * tile mode and whole-town mode give opposite density errors (55–65 % vs 3.5×), so calibration in one mode does not
    transfer to the other (M18 F27);
  * it is the slowest generator (about 0.33 CPU-h per 4 km town).

**G2 (TNg-H, TNg-R).**
* *Good:* the hill data lowers steep-land NLL by about half, and the learning curve is still falling at 26 towns
  (F7b).
* *Bad:* better likelihood did not give better samples. TNg-H is gentler and more contour-bound than real towns
  under the frozen sampler, so it was dropped (F8). This points at the sampler and potentials, not the data, as the
  binding constraint, but that is untested.

**R1 (A5 / A5b).**
* *Good:* the only route-based arm that qualified in M19. It is cheap and paired, so its variance is low.
* *Bad:* its access gain is explained by adding connectors, not by terrain awareness (A5b equal). Partial commits
  chord the switchbacks.

**H1.**
* *Good:* carries the hybrid's served-share gain (+0.03, 21/21 towns). Its gentle connectors fix A5's chord problem
  through the geometry pass.
* *Bad:* it cannot fix the base density or the fragmentation. It runs after growth, so it inherits every base error.

**H2.**
* *Good:*
  * brings steep-land grade and contour statistics to about real levels (0.27 vs 0.30; 0.33 vs 0.31);
  * produces typed stairs and ramps, which are valuable for games and pedestrian analysis.
* *Bad:*
  * a third of the runs are kept for lack of room;
  * the network stays non-drivable (11/504);
  * stairs are not yet validated against real `highway=steps` shares.

**H3.**
* *Good:* removes the ridge mazes and makes runs 5× faster.
* *Bad:* one scalar κ cannot match five slope classes. Flat land stays over-built (1.8×) while steep land becomes
  under-built (0.2–0.5×), and fragmentation doubles.

**C (M21 C-proc).**
* *Good:*
  * connected by construction, with a visible arterial hierarchy;
  * the right total amount on flat Orcasitas;
  * an order of magnitude faster than G1;
  * game-friendly (one drivable piece).
* *Bad:*
  * thresholds were tuned by eye on KAIST and do not transfer: steep towns are 0.24–0.56× real km, and there is
    almost no street on land above 30 %;
  * the centre is misplaced;
  * blocks are about 2× real at Orcasitas;
  * the learned component is replaceable by a random walk (X3), so no "learned fabric" claim is supported.

**External baselines (X1, X2, TRACER).**
* *Good:*
  * they win the terrain scores the project defined (TAS, F22 at Petra);
  * leastcostpath wins the routing task.
* *Bad:*
  * none of them looks like a town (braids, zigzags, sparse growth);
  * they were run untuned against tuned internal methods;
  * there is no Galin / Emilien-faithful reimplementation.

---

## 4. Literature update (verified 1 Dec 2026)

Flags are **T**errain, **V**ector graph output, **E**valuated quantitatively on real cities, **G**ame / 3D use.
Y = yes, P = partial, N = no, ? = not confirmed.

### 4.1 Closest published methods compared with UrbanMorph — deliverable (c)

| Method (venue, year) | T | V | E | G | What it handles / does not |
|---|---|---|---|---|---|
| Parish & Müller, *Procedural Modeling of Cities* (SIGGRAPH 2001) | P | Y | N | Y | L-system growth with density and water / elevation maps; no real-data evaluation |
| Chen et al., *Interactive Procedural Street Modeling* (ACM TOG / SIGGRAPH 2008) | P | Y | N | Y | Tensor fields that can follow terrain and sketches; strong controllability |
| Galin et al., *Procedural Generation of Roads* (CGF / Eurographics 2010) | Y | Y | N | Y | Anisotropic least-cost roads with slope, curvature, bridges, tunnels; inter-town roads, not urban fabric |
| Galin et al., *Authoring Hierarchical Road Networks* (CGF / Pacific Graphics 2011) | Y | Y | N | Y | Hierarchy (highway → primary → secondary) on terrain; precedent for C-proc's skeleton |
| Emilien et al., *Procedural Generation of Villages on Arbitrary Terrains* (Visual Computer 2012) | Y | Y | N | Y | Slope-adaptive village roads and parcels; precedent for H1's reuse discount; no quantitative realism |
| Emilien et al., *WorldBrush* (ACM TOG / SIGGRAPH 2015) | Y | P | N | Y | Example-based painting of object and road distributions on terrain |
| Génevaux et al., *Terrain Modelling from Feature Primitives* (CGF 2015) | Y | P | N | Y | Roads as terrain primitives (terrain-side, not network-side) |
| Beneš J., Wilkie, Křivánek, *Procedural Modelling of Urban Road Networks* (CGF 2014) | N | Y | N | Y | Traffic-driven growth |
| Nishida, Garcia-Dorado, Aliaga, *Example-Driven Procedural Urban Roads* (CGF 2016) | P | Y | P | Y | Arterials then locals from real example patches, slope bending; no quantitative real comparison (M18 F16) |
| Berwaldt, Bettker, Pozzer, *Favela layouts on arbitrary terrains* (SBGames 2020) | Y | Y | N | Y | Zigzag streets under a slope cap: nearest switchback precedent; visual evaluation only |
| Chu et al., *Neural Turtle Graphics* (ICCV 2019) | N | Y | Y | P | Our model family; no terrain, no grade |
| Fang et al., *A topography-aware approach to the automatic generation of urban road networks* (IJGIS 2022) | Y | N (raster) | Y | N | DEM-conditioned GAN infill on Italian hill towns, given surrounding streets and junctions; pixel-error evaluation; **closest learned work** |
| Gu et al., *Generating Urban Road Networks with Conditional Diffusion Models* (IJGI 2024) | Y | P (vectorised raster) | Y | N | DDPM rasters conditioned on DEM, slope, land use; one model per city; **best learned baseline candidate** (code CC BY 4.0, no weights; M18 F11) |
| Zhou et al., *A novel transformer-based graph generation model for vectorized road design* (CAVW 2024) | Y | Y | P | Y | Terrain → density map → vector graph, non-urban roads; full text not read (blocked) |
| Feng et al., *CaRoLS* (Computers & Graphics 2025) | ? | N | Y | N | Latent-diffusion road rasters; DEM input not confirmed |
| Dong et al., *DRoLaS* (ICMR 2025) | ? | N? | Y | N | Coarse-to-fine hierarchical road-layout diffusion; terrain not confirmed |
| Li T. et al., *RoBus* (Computers (MDPI) 2026; arXiv 2407.07835) | N | Y | Y | N | Dataset + controllable road and building layouts |
| Li Y. et al., *RoadWeaver* (arXiv 2608.11580, 2026) | N | Y | Y | Y (simulator) | Lane-level HD maps; post-hoc A\* connectivity repair: closest hybrid, with the reverse split |
| Dobbie & Johansson, CitySprout (EPJ Data Science 2026) | N | Y | Y | P | Grammar generator plus a metric framework against real cities; **closest evaluation framework**, no terrain |
| Post, Ledoux, Patil, CityStack (ISPRS Annals 2026) | N | Y | Y | Y | Roads → blocks → building typologies; terrain stated as future work |
| He & Aliaga, *GlobalMapper* (ICCV 2023) | N | N (buildings) | Y | P | Building layouts for given blocks; joint street-building precedent |
| Lin et al., *InfiniCity* (ICCV 2023); Xie et al., *CityDreamer* (CVPR 2024), *CityDreamer4D* (TPAMI 2025); Deng et al., *CityGen* (CVPR 2025 Workshops) | P (height field) | N | Y (image metrics) | Y | Unbounded 3D cities from raster layouts; roads are semantic pixels, not graphs; no grade |
| Shang et al., *UrbanWorld* (arXiv 2024); Zhang et al., *CityX* (arXiv 2024); Deng et al., *CityCraft* (arXiv 2024); Liu et al., *CityGenAgent* (arXiv 2602.05362, 2026) | P / ? | P / ? | N–P | Y | LLM- or diffusion-driven 3D city creation; terrain handling unclear or shallow |
| Zheng et al., *Spatial planning of urban communities via deep reinforcement learning* (Nature Computational Science 2023) | N | Y | Y | N | RL road and land-use planning; flat; precedent for direction 5 |
| Lewis & Crema, Roman roads generative inference (Humanities & Social Sciences Communications 2026) | Y | Y | Y | N | Least-cost path inference with 9 % / 15 % critical slopes, validated on real roads |
| Esri CityEngine (product); Epic *City Sample* / *Matrix Awakens* with SideFX Houdini (2021–22) | P (align to terrain) | Y | N | Y | Industry practice: grammars, street-grow tools, Houdini procedural networks. Terrain mostly handled by fitting roads *to* terrain or terrain *to* roads |
| WaveFunctionCollapse (Gumin 2016; Karth & Smith, FDG 2017) | N–P | N (tiles) | N | Y | Tile constraint solving; good for local detail, not network topology |
| **UrbanMorph TNg + J + H1/H2** | Y | Y | Y (dev-H, pre-registered suite) | Y (Godot / Blender) | Learned vector + grade typing + stairs; fails on density and drivability |
| **UrbanMorph M21 C-proc** | Y | Y | Exploratory only | Y | Connected and fast; under-builds steep land; learned part not needed |

**Generative graph models relevant to future work** (no terrain, no streets):
* You et al., *GraphRNN* (ICML 2018);
* Vignac et al., *DiGress* (ICLR 2023);
* Qin et al., *DeFoG: Discrete Flow Matching for Graph Generation* (ICML 2025);
* Shabani et al., *HouseDiffusion* (CVPR 2023): vector floorplans, the closest "vector layout by diffusion" analogue;
* Inoue et al., *LayoutDM* (CVPR 2023);
* Mi et al., *HDMapGen* (CVPR 2021): hierarchical vector maps.

**Road extraction** (graph decoders that could be reused):
* Belli & Kipf 2019 (NeurIPS GRL workshop; StreetMover distance);
* RNGDet++ (IEEE RA-L 2023);
* SAM-Road (CVPR 2024 Workshops);
* GraphWalker, Wang et al. (IJCAI 2025): diffusion from GPS trajectories, extraction not design.

**Measurement and standards:**
* Boeing, OSMnx (CEUS 2017; Geographical Analysis 2025);
* Boeing 2019 (orientation entropy);
* Boeing 2022 (indicators and grades for every urban area);
* Barrington-Leigh & Millard-Ball (PLoS ONE 2019; PNAS 2020, SNDi);
* Louf & Barthelemy (J. R. Soc. Interface 2014);
* Gu et al., topography and road networks (Cities 2025);
* AASHTO Green Book, 7th ed. 2018;
* NACTO *Urban Street Design Guide* 2013;
* the grade references in `docs/literature/street_grades_real_world.md`.

**Surveys and PCG:**
* Smelik et al. (CGF 2014);
* Shaker, Togelius & Nelson, *Procedural Content Generation in Games* (Springer 2016).

**Gap check (Dec 2026).**
* No peer-reviewed paper was found that generates a **vector** street graph with diffusion or flow matching
  **conditioned on a DEM**. The nearest are raster (Fang 2022, Gu 2024) or non-urban (Zhou 2024), plus the
  unpublished `Groundwork` repository (CaRoLS-style, terrain-conditioned, for a Cities: Skylines mod).
* No generator that types stairs was found.
* No study comparing generator grade distributions with real ones was found.
* Kelly & McCabe's 2006 survey venue could not be verified, so it is not cited.
* A Scopus / Web of Science search is still owed before any submission (M21_LITERATURE §5).

---

## 5. (d) Where the real contribution and novelty lie, and what reviewers will attack

### 5.1 Ranked by defensibility

1. **The hill-town benchmark and the pre-registered, audited evaluation protocol.** Strongest.
   * What it includes:
     * a seeded global pool split by rule (beacon / commit-hash salt, M20 F2);
     * slope-stratified real reference curves;
     * the frozen metric suite M1–M7, G1–G3 and C2ST (M20 D3);
     * an adversarial validation gate with fake networks (M20 F5);
     * paired designs, block bootstrap, and logged amendments.
   * No street-network or urban-generation work with pre-registration or an adversarial metric audit was found.
     CitySprout 2026 is the closest framework, with no terrain; O'Bray et al. (ICLR 2022) audit generic graph
     metrics.
2. **Street-bed leakage in urban DEMs, and its controls.** A methodological finding of its own:
   * a probe recovers carriageways from raw LiDAR (AUC 0.78);
   * about half of the TNse drop is leakage and half is lost terrain (random-strip control);
   * GLO-30 hides most of it (AUC 0.59);
   * the TN backbone's lead on city tiles reverses on natural terrain (M18 F17, F20, F22).

   Any terrain-conditioned learned generator trained on urban DEMs is exposed to it, including Fang 2022 and Gu 2024.
   None of them reports a control.
3. **Analysis findings**, controlled and mostly negative:
   * (i) terrain potentials and grade caps adapt *by deleting streets* (M12 R, M16, M18 F24–F25, M19 F1);
   * (ii) target-preserving online routing cannot add probability the model lacks, and horizon look-ahead makes STOP
     more attractive (M19 F4–F5);
   * (iii) post-hoc connectors gain access by adding street, not by being terrain-aware (M20 F1);
   * (iv) a better likelihood on steep land does not give better samples (M20 F7 vs F8);
   * (v) tile mode and whole-town mode err in opposite directions on density (55–65 % vs about 3.5×);
   * (vi) the external procedural baselines win terrain scores without looking like towns, and TAS rewards building
     less (ρ −0.77 / −0.83).
4. **The served-share metric (M6 / m6_15) and G1 drivable access.**
   * The metric is a grade-limited accessibility measure on fixed land points: lexicographic least-steep route,
     at most 10 % steep share, detour at most 4.
   * It fixes the defect that made the ungraded access endpoint reward straight-up-the-slope streets (M19 F5, M20 F1).
   * It is useful, but it is only one metric in the suite. It is new in this precise form but close to existing
     accessibility and grade-limited routing measures.
5. **The grade-aware hybrid (H1 + H2 + H3).** Weakest as a novelty claim:
   * grade-capped routing and switchbacks are established (Galin 2010; Berwaldt 2020; Nishida 2016);
   * stair typing with a drivable-layer guarantee is new, but engineering-level (M21_LITERATURE §3 ii);
   * the guarantee does not hold in practice yet (11/504).
6. **M14 network-aware inference.** A real, confirmatory result (−70 % fragmentation on 4 fresh cities, no
   morphology cost). It is narrow: established SMC machinery applied, and backbone-dependent (n.s. on TNg).

### 5.2 What reviewers will attack, and the honest answer today

| Attack | Applies to | Status |
|---|---|---|
| "No held-out confirmation." Everything about the hybrid and G1 is dev-H; hold-H is sealed and not yet run | 1, 4, 5 | True. The look gave N = 44 hold-H towns for the P1a contrast (F13). It must be run once, frozen, before any claim |
| "Forking paths": the headline endpoint changed five times (od_unreach → geo_connected → TAS → F22 → steep access → M6) | 1, 4 | Recorded honestly in M19 F5. Answer: M6 was frozen in D3 before scoring, and only hold-H counts |
| "The metric suite does not detect known-bad networks." Gate 2 failed for the fall-line grid (M2 group 13/21) and the raster zigzag (composite 6/21); the contour-index sign was inverted in the case table (D3d); leastcostpath passes the composite | 1, 4 | Must be in the paper as a limitation, with the composite and the dedicated groups (M7, P2) reported side by side |
| "Pre-registration by commit is not public pre-registration" | 1 | Time-stamped pushes help. An OSF (or similar) registration of the hold-H protocol before unsealing would remove the doubt |
| "The baselines are weak or untuned": P has S10 0.865; leastcostpath / citygen were untuned; no Galin / Emilien / Nishida reimplementation; no learned external baseline (Gu 2024 not retrained) | all | True. M20 plan item 3 (Emilien / Galin-style procedural baseline) and Gu 2024 retraining are owed |
| "Your generator is 3.5× too dense and fragmented, so who cares about grade?" | 5 | True. Every grade or access result must be shown at matched density, or alongside the density error |
| "Served share rewards over-building": more streets → more pairs served; real towns score only 0.278 | 4 | Report m6_15 with M1 density and coverage, at matched km, and against the real-town value; never as "higher is better" without the real reference |
| "The thresholds are arbitrary": 15 % drivable, 10 % steep share, detour 4, 60 m join | 4 | Sourced in M18 F12 (AASHTO / NYSDOT 15 %, IFC 10 %). Sensitivity at 10 % and 12 % is already in the suite (m6_10, m6_12). Show rank stability |
| "DEM error": FABDEM / GLO-30 are 30 m-class models; GLO-30 is a surface model and makes flat cities 2–3× steeper | 1, 2 | Partly controlled: FABDEM 32 m for metrics, GLO-30 RMSE 2.0–6.1 m vs LiDAR (M18 F18). Add a LiDAR subset sensitivity |
| "OSM completeness and tagging bias in the Global South" | 1 | The OSM completeness gate exists (M20 D1 / F4). Report its pass rates per region |
| "'Generators are too gentle' is not robust" | 3 | **Correct, after F13.** It holds for tile mode (TNg 0.20 vs 0.305 on > 30 % land) and M21 (1–2 % vs 19–20 %), but in whole-town mode J is *steeper* than real (0.39 vs 0.30). Reframe: "generators miss the joint grade × density × coverage distribution in mode-dependent directions" |
| "The hybrid is Galin + post-processing" | 5 | Mostly fair. The defensible part is the typed network with a drivability check, evaluated against real step shares. That evaluation is not done yet |
| "Where is the learning?" (M21 ablation: neural ≈ random walk) | C, 5 | Fair for M21. G1's learned part matters in tile mode and on natural windows (N0 vs TN siting, M18 F20), but whole-town structure comes from the rules |

### 5.3 The honest one-paragraph positioning

The project contributes:
* a **benchmark and evaluation methodology** for terrain-aware street-network generation;
* a **leakage control** that any terrain-conditioned model needs;
* a **set of controlled findings** about why learned and procedural generators fail on hill towns.

Its generators are strong baselines with known failure modes, not a state-of-the-art method. A method paper needs a
generator that matches real towns on density, coverage *and* grade together, confirmed on hold-H. None does today.

---

## 6. (e) Ranked research directions

**Costs.**
* The cost assumes one Apple-silicon Mac, CPU plus MPS, no paid services and no CUDA.
* Reference costs measured in this project:
  * a turtle backbone trains in about 1 h per seed on MPS;
  * a 4096 m TNg whole-town run takes about 0.33 CPU-h including the hybrid;
  * C-proc takes 15 s to 6 min per town;
  * the dev-H look (504 runs plus hybrids) took about 2.5 days on 2–4 workers (28–30 Nov).

### 1. The benchmark-and-analysis paper (finish hold-H once)

* **Rationale.** This is the strongest, already-built contribution (§5.1 items 1–3). Literature support: the gap
  against CitySprout 2026, Fang 2022 (pixel error only), Boeing 2022 (real grades, no generators) and O'Bray et al.
  2022 (metric audits).
* **Impact.**
  * Realism: defines it.
  * Terrain: defines it.
  * Games: indirect, through the game-readiness metrics G1–G3.
* **Cost.** Low compute, but not trivial. The F13 projection is 0.33 CPU-h per 4096 m run: 254 CPU-h (about 42 h
  wall on 6 workers) for 32 towns × 24 seeds. At N = 44 towns that scales to about 350 CPU-h, about 2.5 days. The
  real cost is writing and running the owed baselines.
* **Minimal first experiment.** Two steps, both on dev-H:
  1. Re-score all generators at **matched density** (the H3 density, or by pruning to real km) on dev-H, with C2ST
     and the gate's fake networks included. This checks that the rankings survive density matching.
  2. Run Gu 2024 retrained on a train-H subset (20–30 h of setup), plus a labelled Galin 2010 reimplementation
     (`skimage.graph.MCP_Flexible`, 20–35 h; M18 F15).
* **Publication angle.** "A pre-registered, slope-stratified benchmark of street-network generators on real hill
  towns." Venues: GIScience 2027 (full papers due 29 Jan 2027, as recorded in M18; re-check), then CEUS, EPB-B or
  IJGIS. Include the leakage finding as a section, or a short companion paper.

### 2. A learned siting and density field (where streets go, and how many)

* **Rationale.** The largest realism errors are about *amount and placement*, not local shape:
  * 3.5× flat density;
  * steep land under-covered;
  * C-proc's misplaced centre;
  * H3's single κ, which cannot match five classes.

  Zhou 2024 learns a density map from terrain (rural). Parish & Müller and Birsak 2022 use density as input. GHSL
  built-up masks exist for every town but nothing in the generator uses them (M20 D5 fact 5).
* **Model.** A small U-Net predicts per-pixel street density (km/km²) and a settlement mask from FABDEM (plus water,
  plus optionally a coarse "town size"). It is trained on train-H real networks. Its output replaces H3's per-class
  scalar ρ_c and C-proc's hand-tuned centre and falloff.
* **Impact.**
  * Realism: high (M1 density and coverage are the worst cells).
  * Terrain: medium, since it would fix steep under-coverage.
  * Games: medium, as a designer-editable density map.
* **Cost.** Low: about 1–3 MPS-hours to train. Data are already built.
* **Minimal first experiment.**
  1. Train the U-Net on train-H.
  2. On dev-H, compare the M1 per-class density error of C-proc with (a) the H3 scalar gate and (b) the learned
     field. The KAIST and Petra placement check comes for free.
  3. Success = the M1 mean |log ratio| falls below the real between-town spread.
* **Publication angle.** It is a component, so it belongs inside directions 3 or 7 (Zhou 2024 must be cited as
  prior). It has a clear ablation story: learned field vs scalar gate vs none.

### 3. Hierarchical generation: arterials → locals → parcels, with the learned model given a real job

* **Rationale.** C-proc showed that structure (hierarchy, growth from the network) fixes connectivity, but the
  learned local proposer adds nothing a random walk cannot (X3). Supporting work:
  * Galin 2011 and Nishida 2016 (hierarchy);
  * HDMapGen 2021 and DRoLaS 2025 (hierarchical learned layouts);
  * CityStack 2026 (roads → blocks → typologies).

  The learned part should predict what rules cannot: branch placement, block size and shape given slope, and when
  to use a stair or a switchback. Trained per level, conditioned on the level above.
* **Impact.**
  * Realism: high (blocks, junction mix).
  * Terrain: high, if levels are slope-conditioned.
  * Games: high, because hierarchy gives drivable arterials plus walkable locals.
* **Cost.** Medium: 1–2 weeks of engineering; training under 10 MPS-hours.
* **Minimal first experiment.** Inside C-proc, replace the per-step turtle with a learned *branch-point and spacing*
  model: a classifier over candidate branch nodes plus a regressor of street spacing given slope. Repeat the X3
  ablation (neural vs rwlocal vs grid) on dev-H with ≥ 10 seeds. The learned model must win with CIs that exclude 0.
* **Publication angle.** A graphics or PCG method paper (Pacific Graphics, CGF, IEEE CoG), with the benchmark of
  direction 1 as the evaluation.

### 4. Typed networks: drivable layer plus stairs and ramps, validated against real step streets

* **Rationale.** H2 is the most game-relevant piece and the only one judged new (M21_LITERATURE §3 ii), but:
  * drivability holds in only 11/504 runs;
  * a third of the runs are kept for lack of room;
  * stairs are unvalidated.

  Real hill towns carry `highway=steps` and footways, which the training excluded (`config.py:110–116`).
* **Impact.**
  * Realism: medium.
  * Terrain: high, since this is how real steep towns work.
  * Games: high, with a guaranteed drivable plus walkable navmesh.
* **Cost.** Low to medium: an OSM steps layer for train-H / dev-H, and a repair-to-drivable step. Possibly a fourth
  street class in the turtle (one retrain, about 1 h per seed).
* **Minimal first experiment.**
  1. Measure the real stair share and stair-run length per slope class on dev-H (real data only).
  2. Add a "make drivable" pass: H1 routes plus a minimal set of switchbacks chosen by a Steiner-style greedy rule
     until G1 holds. Report how many of the 504 dev-H runs become drivable, and at what km cost.
* **Publication angle.** IEEE CoG, FDG or SBGames short paper: "drivable-and-walkable hill towns", with the
  real stair-share comparison as the evidence the favela paper (Berwaldt 2020) lacks.

### 5. Optimisation or RL with an access-rewarding target

* **Rationale.** M19 F5 established that target-preserving proposals cannot help, and that "a target that rewards
  access was never tested". Network design under a grade cap is a constrained optimisation:
  * least-cost and Steiner-type routing (Galin 2010; Lewis & Crema 2026);
  * RL planning (Zheng et al. 2023 in *Nature Computational Science*);
  * reward fine-tuning of generative models.
* **Model.** Tilt the turtle's target by exp(β · Δ m6_15 − γ · Δ km), estimated by a cheap router. Alternatively,
  fine-tune the stop and step heads with a policy gradient on that reward.
* **Impact.**
  * Realism: risky (reward hacking by over-building, so a km penalty is mandatory).
  * Terrain: high.
  * Games: medium.
* **Cost.** Medium: CPU-bound roll-outs; days for a tile-scale pilot.
* **Minimal first experiment.** On the 30 M19 tile blocks, compare A0 against A0 with the access-tilted target at
  matched km. The bar to beat is A5 + A5b at matched length.
* **Publication angle.** "Access-aware inference for terrain-adaptive street generation." It is publishable as an
  ML / graphics short paper *only if* it beats post-hoc connectors at matched length.

### 6. A DEM-conditioned diffusion or flow-matching vector graph generator

* **Rationale.** This is the open gap: no peer-reviewed vector-graph diffusion or flow-matching model conditioned on
  a DEM was found as of Dec 2026.
  * Ingredients exist: DiGress (ICLR 2023), DeFoG (ICML 2025), HouseDiffusion (CVPR 2023, vector polygons),
    HDMapGen (hierarchy).
  * Raster versions exist with DEMs (Fang 2022, Gu 2024).
  * Non-autoregressive generation would avoid the exposure bias seen since M6, and the "stop is cheapest" pathology
    of the turtle under potentials (M18–M19).
* **Impact.**
  * Realism: potentially high, since global structure is modelled jointly.
  * Terrain: high, with conditioning plus guidance from the grade cost.
  * Games: medium (slower; chunking is needed).
* **Cost.** High for this Mac:
  * 512 m tiles have about 50–300 nodes, which DeFoG-scale models can handle on MPS;
  * expect 1–2 weeks to get a working unconditional model and several days of training;
  * the PI is new to DL, so the learning curve adds weeks.
* **Minimal first experiment.**
  1. Train an unconditional DeFoG / DiGress-style model on flat training tiles.
  2. Compare it with the turtle (N0) on S10 and junction metrics.
  3. Only then add a CNN DEM encoder and classifier-free guidance, and compare with TNg on natural windows
     (leakage-free).
* **Publication angle.** High-novelty ML or graphics paper (NeurIPS / ICLR workshop first, then CGF / TOG) if it
  beats the turtle on the benchmark. **High risk.** Keep it behind directions 1–3.

### 7. Real-time, streaming generation for games, plus controllability

* **Rationale.** C-proc already runs in 15–30 s per steep town; G1 needs about 20 min. Industry practice is chunked
  procedural generation with designer control:
  * Houdini / City Sample;
  * CityEngine street-grow and "align to terrain";
  * WFC for local detail (Karth & Smith 2017).

  Chen 2008 gives sketch-driven control. M15 showed style control is not retained on terrain.
* **Impact.**
  * Realism: neutral.
  * Terrain: neutral to positive.
  * Games: very high.
* **Cost.** Low to medium. Godot already loads the GLB and the walker works.
* **Minimal first experiment.**
  1. Port C-proc's local growth to chunked generation (512 m chunks), with border conditions taken from neighbouring
     chunks.
  2. Measure ms per chunk, seam defects (dead ends at chunk borders, duplicated junctions) and memory.
  3. Add two controls: painted arterials (C-real already accepts a given network) and a density mask (from
     direction 2).
* **Publication angle.** IEEE CoG / FDG demo or short paper, or an open-source Godot plugin with a technical report.
  Controllability results must be shown *on terrain*, which is M15's failure.

### 8. Human evaluation: perceptual studies and game designers

* **Rationale.** No perceptual or designer study exists (M11; M20 plan "human study" pre-declared but not run). Two
  existing references:
  * Fang 2022 and CityDreamer report only automatic metrics;
  * M20 pre-declared that a procedural hybrid winning the human study at matched density would become the method
    paper.
* **Impact.**
  * Realism: high, as validation of the metrics.
  * Games: high.
* **Cost.** Near zero compute. Needs KAIST IRB or ethics approval and volunteers: planners, students, game
  designers.
* **Minimal first experiment.** A blinded 2AFC "which is the real town?" test.
  * Pairs: real vs generated, at matched density, 2D maps and street-level Godot stills.
  * About 20 participants × 40 pairs.
  * Analysis: correlate the per-pair detection rate with the M1–M7 composite and C2ST. This validates (or not) the
    suite.
* **Publication angle.** It strengthens directions 1 and 3. Its correlation with the metrics can stand alone as a
  short paper on metric validity.

### 9. Joint street-and-building generation on terrain

* **Rationale.** Buildings exist (M6–M11) but are not terrain-aware. Blocks on slopes need terraces and stepped
  footprints. Joint generation precedents:
  * GlobalMapper (ICCV 2023);
  * CityStack 2026;
  * RoBus 2026.
* **Impact.**
  * Realism: high for 3D and games.
  * Terrain: medium.
* **Cost.** Medium to high.
* **Minimal first experiment.** Condition the M7 frontage model on block slope and contour direction. Compare
  building orientation vs contour (M5's |cos| block metric) with real dev-H towns.
* **Publication angle.** Later work, once the street level is solid. Do not start before directions 1–3.

### Ranking rationale

* Directions 1, 2 and 4 are cheap and close to publishable, and they directly fix the largest measured errors.
* Direction 3 is the method contribution, with direction 2 inside it. 5 and 6 are higher-risk method bets. 7 and 8
  turn the work into game use and validated realism. 9 waits.
* **Suggested sequence.** 1 (Dec–Jan, GIScience deadline) ∥ 8 (start the ethics approval now) → 2 → 3 + 4 → 7, with
  6 as an exploratory side project.

---

## 7. Corrections and caveats carried into this assessment

* **F13 correction.** On dev-H, J in whole-town mode is *not* too gentle (share above 15 % on > 30 % land 0.39 vs
  real 0.30). The "too gentle" finding holds only for window mode (M20 F8) and for M21 (X2–X3). M21_LITERATURE's
  finding (v) must be reworded accordingly.
* **Drivability.** 11 of 504 dev-H runs are drivable inside the unit. No "drivable network" claim is made (D4
  wording rule).
* **Density.** About 3.5× real on flat land in whole-town mode, but 55–65 % of real in tile mode. The error depends
  on the mode.
* **M21.** All M21 results are exploratory, with thresholds set by eye on KAIST. The neural proposer ≈ a fitted
  random walk (X3, 3 seeds, a weak test).
* **External comparisons** are exploratory: untuned baselines, two sites (M19 F6).
* **Not verified:**
  * Zhou 2024 full text;
  * whether CaRoLS and DRoLaS use a DEM;
  * terrain handling in CityGenAgent and MajutsuCity;
  * Kelly & McCabe 2006 venue.

  A Scopus / WoS search is outstanding.
