# M20 log: terrain-adaptive, realistic hill towns

One ordered log of decisions (D) and findings (F), as `docs/M19_LOG.md`. The plan is `docs/M20_PLAN.md`, the
committee decision of 2026-11-27.

Standing rules:
* development data only;
* the sealed M12 test split, the declared M15 held-out metros and every hold-H and study-H settlement stay unopened
  until D6 is committed;
* every design is written here and reviewed by the committee before its runs;
* commits by Recuero-A without AI attribution.

The committee is five reviewers: procedural graphics, ML generative modelling, urban morphology / GIScience,
methodology and statistics, and games technical direction.

## 2026-11-27

* **D1. The hill-town pool, its split, and the training data for TNg-H.** The first draft was revised after one
  committee round; the changes and rulings follow the decision.
  * **Why this is a design decision.**
    * The model's terrain gap is mainly a data problem (M20 plan §1).
    * Training street length on land steeper than 20 % totals 66 km, 80–86 % of it from Los Angeles.
    * So the terrain of the training data, the number of towns, the selection method and the quantity are fixed
      here, before any town data is downloaded.
  * **Frame.** Downloaded 2026-11-27; it contains no streets.
    * GHSL Degree of Urbanisation, GHS-SMOD E2020 R2023A V2.0, 1 km grid, Mollweide, CC BY 4.0:
      * **towns:** dense urban clusters (DUC), 77,386 polygons, 5,000–50,000 inhabitants, median area 3 km².
        Zip sha256 `cdcb3181b351c2813e2711f097010be10ec77961edda3ca3490e5e8cc7d5f3ad`.
      * **cities:** urban centres (UC), 11,534 polygons, at least 50,000 inhabitants, median area 22 km². Zip sha256
        `2afe3ffc6f2e759036ede137c485f0fa90240b3d895e4e47ab5442981617fd9f`.
      * **villages:** rural clusters, class 13 of the 1 km raster (500–5,000 inhabitants, at least 300 per km²,
        8-connected; definition checked in `GHSL_Data_Package_2023.pdf`). The raster zip is 36 MB.
    * **Country:** Natural Earth admin-0 (50 m, public domain), from the population-weighted centroid. Zip sha256
      `5fed433373581fa648920435f937d95f2d3c0200e067409c6478dcdf1b853139`.
  * **DEM (one recipe for everything).**
    * FABDEM V1-2, the bare-earth GLO-30 with buildings and forest removed (Hawker et al. 2022, ERL 17:024016),
      CC BY-NC-SA 4.0, for research use.
    * 1° tiles come from the per-tile mirror of the official Bristol release. A sample of tiles is checked
      byte-for-byte against the official zips.
    * Slope is computed on the DEM smoothed to 32 m.
    * The same DEM sets eligibility, the metric slope classes, and the inputs of every retrained backbone.
    * The bias is checked against PNOA LiDAR in the Spanish towns.
    * The licence is non-commercial: a model trained on it is for research only. This is stated in the paper.
  * **Exclusions.**
    * Every settlement within 50 km of a place already used:
      * the training cities, including the Japan tiles;
      * the GEN2, M15, M16 and M17 cities;
      * the declared M15 held-out metros;
      * the Petra and Machu Picchu sites.
    * Every settlement intersecting an M18 natural window.
    * The list is built in the script from the configs, with sources.
    * **Declared anchors outside the split:** Wadi Musa and Aguas Calientes, the real towns next to the two demo
      sites. They are development references only.
  * **Strata.**
    * Regions are fixed by country lists in the script:
      * R1 Mediterranean and southern Europe, including the Balkans;
      * R2 Latin America;
      * R3 East Asia;
      * R4 the Middle East, North Africa and the Caucasus;
      * R5 the rest of the world, including Alpine and Central Europe. R5 is used in hold-H and study-H only, as a
        declared secondary test of transfer to unseen regions.
    * Size: town (DUC) or city (UC). Villages form their own stratum, for evaluation only.
    * Slope band: A for 12–20 %, B for 20 % or more. At least a third of dev-H and hold-H must be band B.
  * **Split by spatial block, never by tile or polygon.**
    * Each settlement goes to the 1° × 1° WGS84 block that holds its population centroid.
      * Single-linkage clustering was tested and rejected: at 25 km it chains 23 % of all 88,920 settlements into
        one cluster, and at 10 km it still makes a cluster of 6,716.
    * u = sha256(salt + block id) / 2²⁵⁶:
      * train-H: u < 0.30;
      * dev-H: 0.30 ≤ u < 0.55;
      * hold-H: 0.55 ≤ u < 0.92;
      * study-H: u ≥ 0.92, the perceptual-study stimuli, never tuned on.
    * **Buffer:** a dev-H, hold-H or study-H settlement within 10 km of a settlement of another split is dropped.
    * **Salt:** the outputValue of the NIST randomness beacon pulse at the first full hour at least 30 minutes after
      this decision is pushed. If the beacon cannot be reached, the commit hash is the fallback. The rule, the
      script and the full frame hashes are pushed before that time.
    * Within each split, candidates are ordered by sha256(salt + "order" + settlement id).
    * The ordered lists (id, block, u, order, stratum) and their sha256 are published before any town data is
      downloaded.
  * **The walk.** Candidates are taken in order, round robin over strata. Each must pass two checks.
    * **Eligibility (terrain only).** The median slope inside the polygon, weighted by GHS-BUILT-S E2020 (100 m),
      is at least 12 %.
      * Eligible counts per stratum are published before the walk.
      * A stratum with fewer than 3 × its quota merges its two bands.
      * A quota a stratum cannot fill passes to the next stratum of the same region and size; failing that, the same
        region; failing that, it is reported unfilled.
    * **OSM completeness, independent of street density.** Density is the outcome being measured, so it is not used
      as a gate.
      * At least 90 % of the built-up cells (GHS-BUILT-S built share ≥ 0.2) inside the polygon lie within 100 m of
        any OSM highway way, including steps, footways and paths. Vehicular coverage is an outcome, never a gate:
        real vehicular coverage on land steeper than 30 % is only 0.62, and hill-town homes are often reached by
        stairs.
      * At least 15 km of vehicular ways in total (villages: 4 km).
      * One OSM snapshot for all splits: Overpass `[date:"2026-11-27T00:00:00Z"]`, raw JSON pinned with its sha256.
      * The steps and footway layer is stored for every settlement, with its own completeness score.
    * **At most 2 settlements per 1° block per split.** Further candidates in a full block are skipped and logged.
      Towns in one block share terrain and mapping. D6 clusters inference on the 1° block, by sign-flip or
      wild-cluster bootstrap.
    * A gate failure is final.
    * A CONSORT-style flow per split and stratum and a balance table (slope, area, population, pass rates) are
      reported.
  * **Quotas.**
    * **dev-H:** 24 settlements, pooled across strata (a leave-one-out envelope covers 0.92), plus 6 villages and the
      2 anchors.
    * **hold-H:** at least 40 settlements plus 6 villages, walked only after D6. The final number comes from a
      committed rule on the dev-H pilot variance. The settlement is the analysis unit (unweighted means), with at
      most 8 windows per settlement chosen by hash.
      * Why 40: a 3 km² town gives about one cluster of windows. Twenty towns detect only δ ≥ 0.013–0.016; δ 0.008
        needs 40 towns at 80 % power or 53 at 90 %, at 24 runs per town.
    * **study-H:** 8 settlements plus 4 villages, walked after D6.
    * **train-H:** walk to a cap of 30 settlements. Report the street-km obtained per slope class (below).
  * **Windows.**
    * 512 m windows on a grid aligned to the population centroid.
    * A window is kept if at least 70 % of it lies inside the polygon and its DEM is valid. There is no street
      minimum: "at least 3 km" means 11.4 km/km² and would drop the sparse steep land being studied.
    * Training drops windows with no vehicular edge and reports how many.
  * **Training data and recipes (TNg-H and its controls).**
    * **Three backbones,** all trained from scratch with the unchanged `m12_train.py` TNg configuration, seeds 0–2,
      all with the same input recipe (FABDEM, 32 m slope channel):
      * **TNg-32:** the existing 525 training tiles only. This control separates the input change from the data.
      * **TNg-R:** the existing tiles plus train-H settlements with weighted median slope under 6 %, from the same
        region × size strata, matched to TNg-H on added street-km. This control separates "more data" from "hilly
        data".
      * **TNg-H:** the existing tiles plus the eligible train-H settlements.
    * **Loss weighting, not sampling by outcome.** Training tiles are not resampled by their street content; that
      would be choice-based sampling (Manski & Lerman 1977) and would teach the model to over-build steep land.
      * Each decision's loss is weighted by the slope class of its current node, tempered as the square root of
        the inverse class frequency.
      * Tile repeats are capped.
    * **Region cap:** no region supplies more than 40 % of the steep street-km.
    * **Learning curve:** TNg-H on nested 25 / 50 / 100 % of the added settlements, one seed each, scored by dev-H
      NLL per slope class. NLL still falling at 100 % means more data would help; flat by 50 % means the data are
      enough. The curve is reported.
    * **Vehicular streets only.** Stairs come from the post-hoc hybrid, whose stairs rule is fitted to the real
      steps layer of dev-H settlements that pass the footway completeness check.
    * **Compute:** about 33 MPS-hours.
    * **Freeze rule, by 8 Dec.** TNg-H is frozen only if both conditions hold; otherwise it is dropped.
      1. Its dev-H NLL on 20–30 % and > 30 % land is below that of both TNg-32 and TNg-R, in at least 2 of 3 seeds.
      2. With one identical sampler for all three backbones (NA-SMC with F1 + F4, no terrain potentials), on dev-H:
         * TNg-H is closer than TNg-32 to the real dev-H distribution of the share of length above 15 % grade, and
           of the contour index, on 10–30 % and > 30 % land;
         * its flat-land density (0–5 % and 5–10 %) stays within 1 between-city SD of real.
  * **Sign-off round.**
    * Games and graphics approved. Statistics, urban morphology and ML each raised one blocking objection with an
      exact fix, and all three are adopted above:
      * at most 2 settlements per block;
      * the completeness gate counts any highway way;
      * the TNg-H freeze rule.
    * Notes for D6:
      * Declare the DEM the frozen TNg receives at confirmation: FABDEM as primary, GLO-30 as the sensitivity run.
      * FABDEM is non-commercial, so the game-usable path is the TNg hybrid, not TNg-H. A studio would need to retrain
        on a permissively licensed bare-earth DEM.
  * **Committee changes to the draft, with rulings.**
    * **Statistics.**
      * The density gate selected on the outcome; it is replaced.
      * The salt now comes from a public beacon.
      * Hold-H went from 20 to at least 40, with the settlement as the unit and a CONSORT flow.
      * One OSM snapshot for every split.
    * **Urban morphology.**
      * Eligibility is built-up-weighted on a bare-earth DEM, as the plan already said; the draft had contradicted
        it.
      * The window rule is by land, not streets.
      * Anchors were added, and R5 is for transfer only.
      * Single linkage was rejected (evidence above); spatial blocks plus a buffer replace it.
    * **ML.**
      * Choice-based sampling is replaced by loss weighting.
      * TNg-32 was added as a control.
      * The learning curve and the region cap were added.
      * The fixed km targets were dropped as arbitrary.
    * **Graphics.**
      * Bare-earth inputs (FABDEM instead of a home-made fill).
      * Band B gets at least a third.
      * A study-H split was added.
      * The gate counts vehicular ways only.
      * Not adopted for now: random low-pass augmentation of the inputs. It would be a second input change for every
        backbone, so it is a candidate for a later ablation.
    * **Games.**
      * A village stratum for evaluation.
      * The steps layer is stored now for a later pedestrian class (M21).
      * Vehicular and pedestrian reach are reported separately.
* **D1 pushed 2026-11-26T18:44:00Z (commit 8598f99).** By the rule, the salt is the NIST beacon pulse of
  2026-11-26T20:00:00Z. The draw and the split run automatically at that time (`scripts/m20_pool.py beacon / split`).
* **D2. Terrain-blind repair control on development data (exploratory; the statistics reviewer's H3, M19 F5).
  Design fixed before any run.**
  * **Arm A5b.** Identical to M19 A5 except the router:
    * the cost is step length only, with no grade cap;
    * water and the domain bounds still block.
    * Everything else is unchanged: dead-end eligibility (≥ 15 % landform slope), D2 destinations, the
      route-length limit, connectors ordered by route length, and the commit rules of the sampler.
  * **Units.** The M19 D5 units:
    * 330 tile unit-runs: GEN2 and the natural windows × TNg_s0–s2 × seeds 1–2;
    * Machu Picchu and Petra × TNg_s0 × seeds 1–3.
    * A0 is replayed at its stored thread counts. Every replayed graph must equal the stored A0 graph bit for bit,
      or the run aborts.
  * **Outcomes.**
    1. D5 steep-land access at matched added street length. Both connector curves are read at
       L* = min(A5 total, A5b total), giving A5 − A5b.
    2. The share of connector length steeper than 15 % grade, sampled every ≤ 4 m on the terrain.
    3. Connectors completed.
  * **Reading, declared before the runs.**
    * "Terrain-aware" is supported if both hold:
      * A5 access ≥ A5b access − 0.005 at matched length (non-inferiority);
      * A5's connector share above 15 % is lower.
    * If A5b gives clearly higher access, then the access gain of A5 does not come from terrain awareness. That is
      reported as such.
  * **Statistics.** A block bootstrap over the 30 tile blocks, as in D5. Towns are descriptive. This is development
    data, so the result is exploratory.
* **D2 amendment (statistics review, before any result was computed).**
  * **Measurement bug fixed.** A connector ending in a T-junction or a crossing splits an old street, and the two
    halves got new keys. An edge whose midpoint lies within 0.5 m of an A0 edge is now old street, not connector.
  * **A5b-nocap added as a declared secondary arm.** A5b still commits through the sampler's grade cap (reason
    `grade_cap`), so its steepest steps stop as infeasible. A5b-nocap ignores that cap at commit.
    * Step failures are reported per arm and reason.
    * Unweighted block means are reported as the declared sensitivity; pair-weighted stays primary.
  * **Approved as declared:** L* = min(totals), the −0.005 margin, 2,000 block draws.
  * **The first run was stopped to add the secondary arm** before any measurement. Its 11 partial files are kept in
    `outputs/m20/blind_repair/aborted_run_no_nocap/`, never analysed.
* **F1. Terrain-blind repair control (D2; development data, exploratory)** (`outputs/m20/blind_repair/report.json`;
  330 tile unit-runs, 30 blocks).
  * All 17 A0 replays reproduced the stored M19 graphs bit for bit.
  * **Tiles.**

    | Measure | A5 (terrain-aware) | A5b (terrain-blind) | A5 − A5b [95 % CI] |
    |---|---|---|---|
    | Steep-land access at matched length | | | −0.0015 [−0.0035, −0.0001] |
    | Same, unweighted block means | | | −0.0021 [−0.0043, +0.0000] |
    | Connector length steeper than 15 % | 0.28 [0.25, 0.31] | 0.61 [0.55, 0.69] | −0.34 [−0.39, −0.29] |
    | Street added (km) | 24.7 | 29.5 | |
    | Access at the end (A0 0.480) | 0.492 | 0.497 | |
    | Connectors complete / partial | 311 / 82 | 448 / 2 | |

  * **Verdict by the D2 rule: "terrain-aware" is supported.** At matched length A5 is non-inferior (lower bound
    −0.0035 > −0.005), and its connectors are far gentler.
  * **The honest reading is narrower.**
    * On the D5 access endpoint, which has no grade limit, the blind router does as well or slightly better: the
      point estimate favours it, and it adds more street.
    * So M19's access gain comes from adding connectors, not from terrain awareness.
    * Terrain awareness buys gentle connectors (0.28 against 0.61 of their length steeper than 15 %) at a negligible
      cost in ungraded access.
    * This confirms the committee's point that the endpoint must be grade-limited (M20 plan §4, M6).
  * **A5b-nocap equals A5b exactly.** The sampler's grade cap never stopped a blind step (only 2 steps failed, both
    `ground_in_water`). In this configuration the commit rules do not block steep connectors.
  * **Whole towns (descriptive).**
    * Petra: the blind router reaches more pairs at the end in all 3 seeds (11,564 / 7,961 / 10,316 against
      8,532 / 7,340 / 8,777 of 16,912). Its connectors are 44–62 % steeper than 15 %, against 23–25 % for A5.
    * Machu Picchu: the blind connectors are 89–93 % steeper than 15 %, with almost no access change.
  * **A lead for the hybrid (not yet tested).** A5's router forbids grades above 21.8 % and penalises above 8 %. Yet
    28 % of its committed connector length is steeper than 15 %, and 82 connectors stop partway.
    * A likely cause: commits are 25 m chords along the route, which cut the corners of switchbacks.
    * The hybrid should commit the route's own geometry. This is to be checked when the hybrid is designed.
* **F2. The split is drawn, with the declared fallback salt** (`configs/m20_pool/`).
  * **The NIST beacon stalled before the push.** Its last pulse was 2026-11-26T18:08:00Z (index 2044989), 36 minutes
    before the D1 push at 18:44:00Z. The declared 20:00:00Z pulse returned "Pulse Not Available" (HTTP 404, checked
    20:43Z).
  * **The salt follows D1's fallback rule:** the full hash of the D1 commit,
    `8598f9942c0f891fcd84af034a286d8a08c91eff`. Its content was fixed and pushed before any split was computed, and no
    split was computed with any other salt. `salt.json` records the outage.
  * **Lists, ordered by sha256(salt + "order" + id).**

    | Split | Settlements | 1° blocks |
    |---|---|---|
    | train-H | 11,110 | 947 |
    | dev-H | 32,923 | 961 |
    | hold-H | 158,032 | 3,956 |
    | study-H | 28,590 | 845 |

    * The sha256 of each list is in `split_manifest.json`.
    * 13,687 settlements were dropped by the 10 km buffer. 188,433 are unused: R5 settlements in train or dev, and
      villages in train.
    * No excluded settlement is in any list.
    * Every split has every region R1–R4, in both size classes (and villages outside train).
  * **No town data has been downloaded.** The walk (FABDEM eligibility, then the OSM gate) is next.
    * The pinned OSM snapshot, 2026-11-27T00:00:00Z, is still in the future at the time of the split. OSM queries
      therefore wait until it has passed. The terrain checks can run before.
* **D3. The metric suite, frozen before any generator is scored.** The draft was revised after review by all five
  members. The chair's rulings are marked "ruling".
  * **Common ground.**
    * **Networks:**
      * real: OSM vehicular ways in the training classes (plus links), with steps, footways and paths as a separate
        pedestrian layer;
      * generated: vehicular only.
    * **Geometry:** native geometry and the common convention (resample ≤ 30 m, merge 8 m). The convention is
      primary, except where a metric says native.
    * **Terrain:** FABDEM averaged to 32 m. Slope classes 0–5 / 5–10 / 10–20 / 20–30 / > 30 %.
    * **Units:**
      * whole settlements (the polygon), the primary unit for hold-H;
      * 512 m windows (tile mode).
    * **Cells:**
      * a (unit, slope class) cell exists if it has at least 0.05 km² of land;
      * a street metric is defined for a cell if the real median street length there is at least 1 km.
      * If real towns have streets in a cell and a generator has under 1 km, the cell gets the worst score (|z| = 5,
        declared). Deleting streets is never skipped.
  * **Metrics, per slope class.**
    * **M1 Siting:**
      * density, km/km² of class land;
      * coverage, the share of class land within 60 m of a street.
    * **M2 Orientation and grade:**
      * contour index, only for classes of 5 % and steeper;
      * grade p90;
      * share of length steeper than 15 %.
    * **M3 Steep structure:**
      * **Runs:** continuous grade above 15 % along strokes (M16 pairing, deflection < 30°, continuing through
        junctions), median and p90.
      * **Hairpins:** a cumulative heading change above 120° within ≤ 40 m of path along a chain of degree-2
        nodes, per km of street on land steeper than 15 %.
      * Before freezing, native and convention hairpin counts are compared on dev-H real switchbacks.
    * **M4 Topology:**
      * dead ends per km;
      * 3-way and 4-way shares;
      * close15 after consolidation at τ 10 m;
      * largest-component share;
      * loops per km², from the cyclomatic number;
      * lens-face share (ruling): the street length on faces whose boundary has exactly two nodes of degree 3 or
        more, with elongation of at least 4. Faces with 2A/P < 20 m and elongation above 6 are a sensitivity.
    * **M5 Blocks:**
      * face area, median and p90;
      * Louf Φ, median;
      * on land steeper than 10 %, the |cos| between each block's long axis and the contour direction.
    * **M7 Tortuosity:** native length ÷ convention length. This catches raster zigzags and chorded switchbacks.
    * **M6 Grade-limited access** (the D5 pairs):
      * the route is the path with the least steep length, ties broken by length (lexicographic Dijkstra);
      * a pair is served if both endpoints join within 60 m, the route's steep share (above 15 %) is at most 10 %,
        and the detour is at most 4.
    * **Game readiness** (secondary, with real towns as reference):
      * **G1 drivable access:** the M6 pairs on the subgraph of pieces whose grade over a 30 m window is at most
        15 %, with a detour of at most 4; a 12 % cap as a sensitivity;
      * **G2:** the share of hairpins tighter than a 12 m centreline radius;
      * **G3:** vertical curvature, the p95 of grade change per 10 m;
      * **pedestrian:** reach with stairs, and reach on ramps of at most 8 % without stairs.
    * **C2ST (secondary diagnostic):**
      * Cells: (window, slope class) with at least 0.02 km² of land. Cells with no streets are kept (density 0,
        other features missing, plus an indicator).
      * Generated cells: the same windows, one seed per window by hash, so real and generated are 1:1.
      * Classifier: L2 logistic regression (C = 1) on standardised M1–M5 features, no tuning; boosted trees as a
        sensitivity.
      * Validation: leave one town out, with each town's real and generated cells in the same fold.
      * Reported: AUC with a CI bootstrapped over towns, and a permutation p from shuffling labels within towns.
      * The 20–30 % and > 30 % classes are pooled if either has fewer than 40 real cells.
      * Also run without M1 (fabric at a given density).
  * **Scoring (ruling: the statistics reviewer's robust z).**
    * z = (t(x) − median of t(real dev-H)) / scale, bootstrapped over towns. The distance is |z|, capped at 5; the
      sign is reported.
      * t(x) = log(x + c_k) for positive metrics, with c_k = 0.1 × the median of the positive real values, declared
        per metric (zero-inflated metrics such as the lens share and the hairpin rate stay defined).
      * scale = max(1.4826 × MAD, (q90 − q10) / 2.563, a declared resolution floor per metric).
    * The real towns' leave-one-out |z| distribution is published as the null, and margins are set relative to it.
    * Composites are equal-weight means of |z| over the declared cells.
  * **Validation gate, passed before freezing.**
    1. **Real towns fit the envelope.**
       * Pooled leave-one-out coverage (|z| ≤ 2) is at least (n − 1)/(n + 1) − 0.05.
       * The leave-one-out composite percentiles are roughly uniform (KS p > 0.05).
       * A town below 0.75 coverage is flagged for a mapping check.
    2. **Adversarial networks fail.** Each one's composite is above the 95th percentile of the real leave-one-out
       composites, and it fails the metric aimed at it:

       | Adversarial network | Must fail |
       |---|---|
       | Single switchback road | M1 or the hairpin rate |
       | leastcostpath bundle | Lens share |
       | Grid running straight up the slope | M2 |
       | Raster zigzag with 4–9 m legs | M7 |
       | Parallel contour streets that never join | Largest-component share or loops |

    3. **Later:** the metrics agree with the human pilot.
    * The suite's code is then hashed and committed. This must happen before any TNg-H generation on dev-H.
  * **Primary endpoints** (hold-H; the unit is the settlement; the contrast is hybrid − A0).
    * **P1a, superiority on M6 steep-land access: hybrid − A0, unconditional.**
      * Density guard: in every slope class, the median across settlements of the hybrid's M1 density z lies within
        ±2. Requiring it of every settlement would fail by chance, since real towns miss about 8 % of cells.
    * **P1b, superiority on M6: hybrid − (A0 + terrain-blind A5b connectors).** Read at matched added street length,
      L* = min(hybrid added km, A5b added km), as in D2. This is the "not just more road" test; against A0 alone a
      matched length would be L* = 0.
    * **P2, non-inferiority on the untargeted realism composite.** Equal weights over these cells:
      * M3 run p90 (10–20 / 20–30 / > 30 %) and the hairpin rate;
      * M4 lens share, dead ends per km and largest-component share;
      * M5 Louf Φ and block–contour alignment;
      * M7.
      * "Untargeted" means no J-based arm was fitted to these. M1 and M2 are reported as targeted secondaries,
        because J was fitted to the F22 density, contour and > 15 % curves (M18 D12/D13).
    * P1a, P1b and P2 form an intersection–union test: the claim holds only if all three reject, each one-sided at
      α = 0.025. The P2 margin is set from the real leave-one-out null before hold-H opens.
    * **Untargeted means untargeted for every method** (ML sign-off):
      * After the D3 freeze, no method is refitted on dev-H M1 or M2.
      * No parameter of any method (the hybrid, the externals, the baselines) may be fitted to a P2 metric on dev-H.
      * Each method's design entry declares the statistics it is fitted to. Any P2 metric used in fitting moves out of
        P2 to "targeted" for every method, declared before hold-H opens.
      * The hybrid's stairs and run rules are therefore fitted to M2-type grade statistics only, never to M3 or M4.
  * **Multiplicity.**
    * Holm correction over a declared family of at most 10 key secondaries: G1, M2 share above 15 %, M1 density,
      tortuosity, the C2ST AUC, and pedestrian reach.
    * Every other cell is descriptive, with CIs and no p-values.
  * **Review record** (all five asked for changes; every change is adopted above):
    * **Statistics:** robust z, the missing-cell rule, gates 1 and 2, the intersection–union test, Holm limited to
      key secondaries, C2ST as secondary. F2's fallback was accepted.
    * **Urban morphology:** the lexicographic M6 route, lens faces, stroke runs, hairpin chains, contour index from
      5 %, the cell minimums.
    * **Graphics:** tortuosity, largest component and loops, M6 at matched length and inside the density envelope,
      targeted adversarial failures, two more adversarial cases.
    * **ML:** the full C2ST specification, freezing before TNg-H generation, the untargeted composite.
    * **Games:** G1–G3 and pedestrian ramps.
    * **Where reviewers proposed different fixes:**
      * Scoring: the robust z replaces the percentile-plus-IQR version, because it stays continuous beyond the real
        range.
      * Bundles: lens faces are primary and the 2A/P version is a sensitivity, because they are defined by topology,
        not by a width threshold.
  * **Sign-off round.**
    * Games and graphics approved. Urban morphology, statistics and ML each raised one blocking objection, and all
      three are adopted above:
      * the zero-inflation-safe robust z;
      * P1 split into P1a (unconditional, with a density guard on the median) and P1b (against terrain-blind repair
        at matched length);
      * untargeted for every method.
    * **Ruling on P1:** statistics proposed the matched contrast against A5b; ML proposed an unconditional contrast
      against A0. Both are kept, inside the intersection–union test.
    * **Notes adopted.**
      * G2 (radius) and G3 (vertical curvature) are computed on native geometry. G3 is flagged as limited by the
        32 m DEM and checked against PNOA LiDAR on the Spanish dev-H towns (games).
      * The leastcostpath adversarial case is the actual M18 Petra seed-1 network (graphics). If it passes gate 2 on
        lens share, the 2A/P < 20 m sensitivity becomes primary. This is decided before the freeze, before any
        generator is scored.
  * **Status:** D3 is approved as a specification. It is frozen (code hashed and committed) only after it is
    implemented and passes the validation gate on the dev-H real towns. That needs the dev-H OSM data, after the
    pinned snapshot.
* **D4. The grade hybrid (the method).** The draft was revised after all five members reviewed it; the chair's
  rulings are marked.
  * **Inputs (ruling: ML).**
    * The frozen TNg receives GLO-30 as trained. J and δ were fitted with GLO-30 (M18 D10/D13), and feeding FABDEM to
      a GLO-30 model would be an untested input shift.
    * FABDEM as model input is a declared sensitivity run. Native FABDEM inputs belong to TNg-32 and TNg-H (D1).
    * Rules, the router and the metrics use FABDEM at 32 m.
  * **Generator and pairing (statistics).** The baseline generator is **A0 + H3**, the frozen J with whole-town
    density calibration. Every arm post-processes the same A0 + H3 sample path, so all contrasts stay paired.
  * **Router used by H1 and H2 (graphics; supersedes urban morphology's ×0.5).**
    * The A5 cost on the 4 m, 16-neighbour grid, with the grade cap at **15 %** (the short-ramp rule below allows
      more on short pieces).
    * Existing vehicular edges cost ×0.2: the Emilien-style reuse discount, so switchbacks reuse contour streets.
    * Cells within 10 m of an existing edge but not on it cost ×10, so the router cannot make braids or lens faces.
    * New routes cross existing streets only at nodes, or at 60° or more.
    * Only the new pieces are committed.
  * **Route geometry before commit (graphics, urban morphology).**
    1. Douglas–Peucker at 8 m, rejecting any simplification that would push a piece over the cap.
    2. Chaikin smoothing to a centreline radius of at least 12 m (the G2 constant).
    3. Grade re-checked. Then the commit, under the sampler's rules (water, crossings, structures).
  * **H1 Connectors.** A5's eligibility, destinations and order, with the router and geometry above.
  * **H2 Steep runs.**
    * A steep run is a stretch along a stroke whose grade over a 30 m window exceeds 15 %.
    * Runs are processed longest first, ties broken by hash, and the condition is re-checked after each change.
    * **A piece above 30 % becomes stairs regardless.** 30 % is the "implausible" line of M18 F12 (urban morphology).
    * **A short ramp (≤ 60 m, at most 25 %) stays vehicular** (games).
    * Every other run, in this order:
      1. **Stairs**, if its ends stay joined within the drivable subgraph (G1: pieces at most 15 %, plus allowed
         short ramps) with a detour of at most 4 (games: the G1 criterion, not M6's 10 % share).
      2. **Switchback**, if the router finds a route between its ends with a detour of at most 4. That route is
         committed and the run becomes stairs.
      3. **Kept**, otherwise: the run stays vehicular and is logged.
    * **Stair placement (graphics).** Run ends are snapped to a junction within 30 m. Vehicular stubs shorter than
      30 m are absorbed. Pieces of 15–25 % are typed as stepped ramps, and pieces above 25 % as stairs with landings.
  * **H3 Whole-town density calibration.**
    * It may be fitted to M1 only.
    * Post-hoc pruning or a change inside growth are both allowed, because every arm shares its output.
    * Its design is written as D4b after the one dev-H look.
  * **Arms.**
    * **Primary:** the hybrid, A0 + H3 + H1 + H2, in whole-town mode, on settlements.
      * P1a is the hybrid − (A0 + H3).
      * P1b is the hybrid − (A0 + H3 + A5b), at matched added length.
    * **Secondary:**
      * H1 + H2 without H3;
      * H1 alone;
      * A5 and A5b;
      * FABDEM-input and GLO-30 sensitivity runs;
      * the 60 m constant at 40 m and 100 m, reported and never selected.
  * **Learned contribution (ML).**
    * The identical H1 + H2 (+ H3) is applied to citygen, leastcostpath, the Emilien-style baseline and the
      terrain-blind N0.
    * The learned contribution is the hybrid on TNg minus the hybrid on each baseline, on P2 and the C2ST at matched
      density.
    * The share of the final vehicular length that comes from the learned model is reported.
  * **Constants, fixed now and fitted to no data:**

    | Constant | Value | Source |
    |---|---|---|
    | Drivable grade | 15 % | M6 / G1 |
    | Stairs regardless | 30 % | M18 F12 |
    | Short ramp | 60 m and 25 % | 60 m is a reviewer's judgement, with sensitivities |
    | Steep share, detour | 10 %, 4 | M6 |
    | Reuse discount, proximity penalty | ×0.2, ×10 within 10 m | Emilien-style |
    | Crossing angle | 60° | |
    | Douglas–Peucker, radius | 8 m, 12 m | G2 |
    | Snap and stub | 30 m | |

    * If the hybrid's M2 z falls below −2 (over-adaptation: real steep land keeps about 15 % of its length above
      15 %, F9), it is reported with its sign and not tuned.
  * **Fitting statistics.**
    * H1 and H2 are fitted to nothing. H3 is fitted to M1.
    * The real steps layer is used only to evaluate: stair density per class, and pedestrian reach. This replaces
      D1's "stairs rule fitted to the real steps layer".
  * **Consequences for D3, declared before any look.**
    * H2 shapes M3 directly (runs and hairpins), so M3 leaves P2 and becomes targeted (ML).
    * **P2 is now:**
      * the M4 lens share, dead ends per km and largest-component share;
      * the M5 Louf Φ and block–contour alignment;
      * M7.
    * **Holm key secondaries (9):**
      * G1;
      * M6 at 12 % and at 10 %;
      * M2 share above 15 %;
      * M1 density;
      * M3 runs (targeted);
      * the C2ST AUC;
      * pedestrian reach;
      * the learned contribution on P2.
  * **Development looks (statistics).**
    * One dev-H look for D4, with 24 runs per settlement (the hold-H count). Its variance is the internal pilot that
      sets hold-H's N.
    * Then at most one amendment, D4b (H3's design, logged bug fixes), then the freeze.
    * Everything else above is frozen now.
    * **P2 stays sealed during development.** P2 cells on dev-H are computed by script and sealed unread until the
      hybrid is frozen. The look reports only M1, M2, M6, G1, the run logs and maps.
  * **Logged per town:** runs turned into stairs, switchbacks, runs kept and switchbacks that failed for lack of
    room; the kept km. "Drivable" is never claimed for a town that keeps any run.
  * **3D (games), for the walkable towns and the study stimuli:**
    * stairs are built as narrow stepped alleys, 2–4 m wide, with landings (MP v2's full-width steps were rejected
      by the owner);
    * bollards at stair ends;
    * a smooth collision ramp for the walker;
    * separate Godot navigation layers for cars and pedestrians;
    * the class-tagged graph exported for traffic AI.
  * **Novelty, as the graphics reviewer framed it.** The claim is the combination:
    * learned fabric;
    * grade typing into a two-class network with a drivability guarantee;
    * a human study against the Emilien-style baseline.
    H1 and H2 alone are Galin-2010-style post-processing.
  * **Sign-off round.** Graphics, games, ML and urban morphology approved. Statistics raised one blocking objection,
    adopted below with the non-blocking notes.
    * **Added length for P1b (statistics, blocking).**
      * Added km = the gross new vehicular km committed by H1 and the H2 switchbacks. Km turned into stairs is not
        subtracted.
      * The hybrid saves a snapshot after each connector or switchback, in its declared order.
      * Both curves are read at L* = min(gross hybrid km, A5b km).
    * **When the grade re-check after smoothing fails** (graphics, urban morphology), in order:
      1. retry with one fewer Chaikin iteration;
      2. re-route with the hairpin vertex pushed 12 m outward;
      3. otherwise reject the route. In H2 the run falls to "kept", logged as a smoothing failure.
    * **Reuse set** (urban morphology): the ×0.2 reuse set excludes the run being replaced and every edge already
      typed as stairs.
    * **Logging** (games): also log the vehicular pieces cut off by stairs forced above 30 %, so any drop in G1 can be
      traced.
    * **Externals at matched density** (ML).
      * citygen, leastcostpath, the Emilien-style baseline and N0 run as declared density sweeps. Each is
        interpolated at the hybrid's own M1 density; H3 is not applied to them.
      * The sweep grids are declared in D4b, before any external is scored on dev-H.
    * **Wording rule, declared now** (ML). "Learned fabric" is dropped from the paper's claim if either:
      * the hybrid on TNg does not beat the hybrid on the Emilien-style baseline on P2 or the C2ST; or
      * under half of the final vehicular length comes from the learned model.
  * **Status:** D4 is approved; the constants and the primary input are frozen. Next:
    * the dev-H data build (after the pinned OSM snapshot);
    * D3's validation gate;
    * the one dev-H look;
    * then D4b (H3 and the sweep grids).
* **D3a. Implementation rulings before the freeze.** The implementer (47bf4b5) reported 10 ambiguities. The rulings
  are by urban morphology (U), statistics (S) and graphics (G), with the chair's ruling where they differed.
  * **Cells (U).**
    * Definedness uses the unit's own real network.
    * The reference median and MAD use only real towns with at least 1 km in the cell, and need at least 8 of them.
      With fewer, 20–30 % and > 30 % are pooled; otherwise the cell is descriptive only.
  * **Transforms (S).**
    * log(x + c) for unbounded positive metrics: density, grade, runs, rates, face areas, dead ends, loops.
    * logit((x + c)/(1 + 2c)) for proportions: coverage, share above 15 %, 3-way and 4-way shares, close15, the
      largest-component and lens shares, G2, the access shares.
    * Identity for cosines, Φ and tortuosity.
    * c is per metric × cell, frozen from the real dev-H towns. Floors come from measurement resolution only.
    * The max(MAD, quantile range, floor) scale is logged as a declared deviation.
  * **Native geometry (G, U).**
    * Native geometry is densified to ≤ 5 m and simplified by Douglas–Peucker at 1 m, identically for real and
      generated networks.
    * It is primary for M3 hairpins, G2 and G3; the convention is the sensitivity.
    * The hairpin window widens to 60 m (U).
  * **M3 runs (chair's ruling).** U asked to align M3 with H2, S asked not to.
    * Runs are measured on a 32 m grade window (the DEM resolution, a measurement floor), at least 32 m long, sign
      kept, along strokes through junctions.
    * M3 is declared targeted and is never used as realism evidence for the hybrid.
  * **M6 (U, S).**
    * The share check applies to the lexicographic route only. M6 is stated as conservative.
    * Also reported, descriptively: served share by the steep endpoint's class.
  * **Loops (U):** bounded faces whose representative point lies on class land, per km² of class land.
  * **Block–contour alignment (U):** only on faces with elongation ≥ 1.5.
  * **Gate 1, leave-one-out (S).** Each pair of towns is scored against a reference that excludes both. The KS p is
    approximate, and is stated as such.
  * **Gate 2 (S, G).**
    * Each adversarial network is run on every dev-H town, and must fail in at least 90 % of them.
    * The leastcostpath bundle, contour-parallel and zigzag cases must also exceed the 95th percentile of the real
      leave-one-out P2 composites.
    * The zigzag's M7 |z| must exceed the maximum of the real leave-one-out values. The composite margin is reported.
    * Nothing is changed to make a case pass; a failure is recorded as a limitation.
  * **C2ST (S).**
    * Checked against a reference solver.
    * At least 1,999 permutations, so it can reject under Holm.
    * The boosted-trees sensitivity is dropped (no scikit-learn in the venv), declared before any generated data is
      scored.
  * **Structures (S):** the bridge and tunnel share per class is reported, and a generator above the real 95th
    percentile is flagged.
* **D3b. Last implementation confirmations (statistics, urban morphology), before any real town is scored.**
  * **Confirmed:**
    * 20–30 % and > 30 % pool into 20 %+ when either has fewer than 8 reference towns;
    * logit metrics use the same c;
    * the zigzag gate compares its M7 |z| with the maximum real leave-one-out value.
    * The synthetic 6/9 zigzag result is a unit test. The gate is decided on real dev-H towns and recorded either way.
  * **Corrected:** the ≥ 1 km reference rule applies to street-shape metrics only.
    * M1 (density, coverage) needs only ≥ 0.05 km² of class land in at least 8 towns.
    * A density of 0 is scored through log(x + c), so deletion on the steepest land is always scored.
  * **Scale floors (both reviewers).** floor = the span on the t scale of one measurement unit at the reference-median
    cell, divided by √12 (the SD of a uniform quantisation error).
    * The units are computed from the real dev-H towns and frozen with c:

      | Metric | One measurement unit |
      |---|---|
      | Density | 0.03 km ÷ median class land |
      | Coverage | 0.001 km² ÷ median class land |
      | Share above 15 %, lens share, largest-component share | 10 m ÷ median cell street length |
      | 3-way share, 4-way share, close15 | 1 ÷ median junction count |
      | Dead ends, hairpin rate | 1 ÷ median street km |
      | Loops | 1 ÷ median land km² |
      | G2 | 1 ÷ median hairpin count |
      | Run p50 / p90 | 10 m |
      | Contour index, Φ | 0.01 |
      | Grade p90, grade change | 0.5 pp |
      | Face area | 64 m² |
      | Block–contour cosine | 0.03 |
      | Tortuosity | 0.003 |
      | Access | 0.001 |

    * The number of floor-bound cells on real dev-H is reported, and the floors are not revised after seeing it.
* **F3. dev-H terrain walk (terrain only, no streets).** `data/processed/m20/walk/dev_terrain.csv`:
  * 1,659 evaluated, 82 eligible, 4 without DEM.

    | Stratum | Evaluated | Eligible | Band B |
    |---|---|---|---|
    | R1 cities | 90 (list exhausted) | 2 | 1 |
    | R1 towns | 162 | 9 | 0 |
    | R2 cities | 215 (exhausted) | 8 | 0 |
    | R2 towns | 150 | 10 | 1 |
    | R3 cities | 488 (exhausted) | 8 | 0 |
    | R3 towns | 90 | 10 | 2 |
    | R4 cities | 224 (exhausted) | 8 | 0 |
    | R4 towns | 96 | 9 | 2 |
    | Villages | 144 | 18 | 2 |

  * Weighted by built-up area, 12 % or more is rare: about 5 % of towns and 1–4 % of cities. Band B (20 % or more)
    is rarer still.
* **D1 implementation note (before any OSM is seen): meeting "at least a third band B" on dev-H.**
  * The terrain walk stopped at 3 × quota eligible per stratum, which found only 6 band-B settlements. The quota is
    8 of 24.
  * **Fix:**
    * Each town stratum's walk continues, in list order, until it holds 6 band-B eligible settlements (3 × its 2
      band-B slots) or its list ends.
    * In the OSM round robin, a town stratum accepts at most 1 band-A settlement of its 3. City strata are band-merged
      (fewer than 3 × quota eligible, D1), so they have no band constraint.
    * The towns alone then give 8 band-B settlements; any band-B city adds to that.
  * If a town stratum runs out, the D1 fallback applies, and the shortfall is reported.
  * Train-H has no band rule.
* **D4a. Implementation rulings before any dev-H run** (graphics G, urban morphology U, games T; code a6155fb).
  * **Smoke run** (M19 natural / TNg_s0 / seed 1; bit-identical A0 replay).
    * H1: 16 connectors complete. Their share of length steeper than 15 % is 0.22, against the stored A5's 0.33.
    * H2: 9 pieces forced to stairs (above 30 %); 1 run turned into stairs and 2 into switchbacks; 5 kept, all
      "failed for room".
    * "Drivable" claimed in 12 of 16 tiles.
  * **Confirmed:**
    * a. A turn cost of 1 m per radian, a fixed constant added to the D4 table (a Galin-2010-style curvature cost;
      G).
    * b. Short ramps searched in two passes: first ≤ 15 %, then ≤ 25 % (T).
    * c. The ×10 band is also charged at step midpoints (G).
    * d. "At nodes" means within 8 m of a junction or dead end (G).
    * e. The 12 m radius is checked on G2 hairpins, with Chaikin at 2–4 iterations; the minimum radius of other
      bends is logged (G).
    * f. Switchbacks are all-or-nothing. Stair snapping goes outward and stops at the first junction, else the stub
      is absorbed. Pedestrian pieces of at most 25 % are stepped ramps (U).
  * **Ruled:**
    1. **Pieces are at most 15 %, except declared short ramps (≤ 60 m, ≤ 25 %).**
       * Back-to-back ramps need at least 30 m at or below 15 % between them; otherwise they merge into one run (T).
       * **A hairpin apex counts as a short ramp only if it is at most 20 % and at most 40 m** (T, chair's ruling;
         stricter than G's 25 %). A vehicle cannot climb 25 % while turning at a 12 m radius.
       * The 3D builder grades apices to at most 12 % by cut and fill (T, G).
    2. **The radius check is binding** (G). A G2 hairpin under 12 m is re-routed once, with the apex pushed 12 m
       outward; if it still fails, it is rejected and logged as `smoothing_fail`. Tight radii are never accepted.
    3. **No loop on a stick** (U). The dead end's own degree-2 chain is excluded from both the reuse set and the
       ×10 band, and every H1 route starts at the dead-end node itself.
    4. **Search box** (U, G). The H2 router pad is max(60 m, 2 × the straight distance), clipped to the town. This
       contains the detour ≤ 4 ellipse; the 60 m box was the binding limit, so this is a bug fix, not tuning. The
       runtime is logged.
* **D4c. Two-pass router (graphics, urban morphology; before any dev-H run).**
  * **The problem.** The D4a smoke run showed that the ×0.2 reuse discount pulls cost-minimising routes onto long
    detours along existing streets. They then violate detour ≤ 4, so the run is kept. One 129 m run reached a detour
    of 5.69.
  * **The rule, for H1 and H2 alike:**
    * Pass 1 uses reuse ×0.2.
    * Pass 2 runs only if pass 1 breaks detour ≤ 4. It uses reuse ×1, with the ×10 band, crossing rules, pad and
      tie-breaks unchanged.
    * If both fail, the run is kept. Nothing further is added.
  * **Measurement:**
    * The detour is measured on the full route length (new pieces plus reused streets) in both passes.
    * The D4a problem-3 rules still hold in pass 2: start at the dead-end node, with its own chain outside the reuse
      set and the band.
  * **Logged per town:**
    * which pass succeeded, and the pass-2 share of switchbacks and connectors;
    * the lens-face share of pass-2 pieces. These lens faces count in P2 as declared and are never filtered.
    * If pass 2 dominates, it is reported that ×0.2 mostly fails the detour rule. ×0.2 is not tuned.
  * **Smoke run after D4c** (M19 natural / TNg_s0 / seed 1; bit-identical replay):
    * H1: 17 connectors complete, 1 of them by pass 2.
    * H2: 4 switchbacks (2 by pass 2); kept runs fell from 5 to 3; no lens face from pass-2 pieces.
    * "Drivable" holds in 13 of 16 tiles, against 12 before.
  * **Two readings, both as declared, with nothing tuned:**
    * For H1, detour ≤ 4 and A5's route-length limit both bind.
    * In some contour-street scenes even reuse ×1 cannot meet detour ≤ 4, because the ×10 band makes leaving a flat
      street costly. Those runs are kept, per D4c.
* **D3c. Scoring the leastcostpath case, and the lens switch (statistics, graphics, urban morphology; before any
  dev-H town is scored).**
  * **The problem.** The leastcostpath case is the actual M18 Petra seed-1 network (D3 sign-off). It exists on one
    site only, so D3a's "fail on ≥ 90 % of dev-H towns" cannot apply.
  * **Measured on Petra only** (FABDEM 32 m on the 2048 m site box; unit = the city limits, 1.47 km²; no dev-H data):

    | | Real Petra (vehicular) | lcp Petra s1 |
    |---|---|---|
    | Street in the limits | 4.49 km | 24.9 km |
    | Lens share (D3 choice 9), every class | 0 | 0 |
    | 2A/P lens share, 10–20 % / 20 %+ | 0 / 0 | 0.019 / 0.001 |
    | Loops per km², 10–20 % | 5.3 | 162 |
    | Faces in the unit | 4 | 115 |
    | Faces with 2 / ≥ 3 junctions | 2 / 2 | 0 / 115 |
    | Faces with 2A/P < 20 m | 25 % | 59 % (2.6 % also elongated > 6) |

  * **Reading (graphics, urban morphology; confirmed by the per-face table).** The convention's 8 m merge puts a
    junction wherever independently laid least-cost paths come close. A braid of three or more strands becomes a mesh
    of faces with at least 3 junctions, never a two-junction lens.
    * Real redundancy, such as a bypass beside an old road or a street split around an island, does make two-junction
      lenses. Lens share is a valid measure of redundancy, but it cannot detect braiding.
    * Terraced contour streets make 4-junction blocks. That is real morphology, rightly not a lens.
  * **Rulings.**
    1. **Signed targeted checks, for all five cases (statistics, graphics; blocking).**
       * The declared direction of each adversarial flaw:

         | Case | Targeted cells and direction |
         |---|---|
         | Switchback | density −, coverage −; hairpin rate + |
         | leastcostpath | 2A/P lens share + |
         | Fall-line grid | contour index −, grade p90 +, share above 15 % + |
         | Raster zigzag | tortuosity + |
         | Contour-parallel | largest-component share −, loops − |

       * A targeted group fails only when its mean sign-oriented z is above the 95th percentile of the real
         leave-one-out sign-oriented group means. The zigzag's M7 must exceed the largest real leave-one-out
         sign-oriented M7.
       * Cells scored by rule (the generator has < 1 km of street, or the value is undefined) are left out of the
         signed means. They are not evidence of the declared flaw, and a group with no scored cell cannot fail. They
         still score |z| = 5 in the composites.
       * The suite and P2 composites stay two-sided (mean |z|). This only tightens the gate.
    2. **The 2A/P switch is triggered now (statistics, graphics).** lcp's lens share is 0, so its signed lens z is
       ≤ 0 against any reference: it cannot fail the topological lens check. That follows from lcp's own values, not
       from dev-H.
       * By the D3 sign-off rule, lens_share_2ap (2A/P < 20 m, elongation > 6) becomes the primary lens metric in
         the lens group, M4, P2 and the C2ST features, before gate 1 runs. c and the floor are frozen with the plan.
       * The topological lens share is the sensitivity, in P2 and in the lens group.
       * The P2 margin comes from the switched null. 2A/P falls under "untargeted for every method" (D3).
    3. **lcp is gated once, as a single-site check (chair's ruling).**
       * The two reviews differed. Statistics would report lcp's 2A/P descriptively only; graphics would gate lcp once
         on the signed 2A/P group. The frozen suite is what must be validated, so lcp is gated on the switched suite.
       * The topological-lens result is reported alongside.
       * No outcome changes anything further: there is no second switch and no third detector. If lcp is not caught,
         that is recorded as a limitation.
       * It is reported as a single-site check (n = 1), a declared deviation from D3a's 90 % rule, never as passing
         gate 2.
    4. **Real Petra as the site control (statistics, graphics; blocking).**
       * Real Petra is scored exactly as lcp: the same field, the same dev-H reference (Petra is not a dev-H unit, so
         no town is left out), and the dev-H plan's cells. There is no Petra-specific pooling.
       * Definedness comes from Petra's real network.
       * A check counts as catching lcp only if real Petra passes it. If real Petra also fails it, the check is
         indeterminate, recorded as a limitation.
       * Reported: the defined cells, every cell's z for both networks, and lcp minus real Petra per group, including
         whether P2 fails lcp through tortuosity or dead ends rather than bundling.
    5. **Mesh diagnostics, descriptive only (urban morphology).**
       * Per class, for every method, with hybrid − A0 CIs. They are outside P2, Holm and the gate.
       * The diagnostics:
         * face area p10 (the median and p90 exist);
         * the share of faces under 0.1 ha;
         * the share of acute junctions (two angularly adjacent incident edges under 30°);
         * the median junction-to-junction length.
       * Their c and floors are frozen with a separate plan at the D3 freeze. The units are 64 m², 1 ÷ median face
         count, 1 ÷ median junction count, and 10 m.
       * Loops and face area are also reported as mesh diagnostics. No P2 change beyond ruling 2.
    6. **Reporting (urban morphology).** Per cell: the number of dev-H towns with lens share > 0 and with 2A/P > 0. 20 m
       is about the depth of a terraced block (a 25 × 150 m block has 2A/P ≈ 21 m).
    7. **Disclosure.** leastcostpath is an M20 external (D4). Its Petra seed-1 output (M18) and the values above were
       seen before the freeze. No external parameter is fitted to them; its dev-H sweep grid is declared in D4b.
  * **The P2 limitation, drafted now:**
    > P2's redundancy component (2A/P < 20 m faces; topological lens faces as a sensitivity) detects divided streets
    > and two-junction bypasses. It does not detect braids of independently laid paths, which the 8 m merge turns into
    > meshes of multi-junction faces. Against such failures P2 has reduced assay sensitivity, so non-inferiority on P2
    > does not exclude braiding. Mesh diagnostics (face-size distribution, acute junctions, junction spacing, loops)
    > are reported descriptively for every method.
* **D3c addendum: the reference set (statistics; before any dev-H town is scored).**
  * **Reading of D1, confirmed.** The D3 reference (the plan, gate 1's n and threshold, gate 2, the leave-one-out
    nulls and the P2 margin) is the accepted dev-H towns and cities only.
    * The 6 dev-H villages ("evaluation only", and gated at 4 km rather than 15, which would widen the envelope) and
      the 2 declared anchors are scored against it descriptively. That means defined-cell counts, z per cell, the
      composite and the share of cells with |z| ≤ 2, with no p-values. They decide nothing.
    * Wadi Musa adjoins the Petra site, so having it in the reference would partly score the D3c Petra control
      against itself.
  * **The anchors** (`scripts/m20_walk.py anchors`): the frame polygon that contains each declared coordinate.
    Terrain and completeness are reported, never used to admit or drop an anchor.
    * Wadi Musa is DUC_27099 (town). Slope 19.1 % (band A); completeness passes, with 70 km of vehicular ways.
    * Aguas Calientes is RC_326905 (village). Slope 20.1 %, with 0 km of vehicular ways but 100 % of its built-up
      cells near a mapped way. It is a car-free town (no road access), so its vehicular cells are undefined and it is
      reported as a pedestrian-only anchor.
  * **Conditions (statistics).**
    1. The unit lists are hash-frozen after the OSM gate, before any metric (`scripts/m20_gate.py townlist` →
       `configs/m20_pool/dev_units.json`), and n is that count. If fewer than 24 towns and cities pass, gate 1 uses
       the actual n. **A town flagged in gate 1 (coverage < 0.75) is never removed** (the declared criterion); its
       mapping check is descriptive, with maps.
    2. A leave-one-block-out sensitivity (the 1° block, at most 2 towns per block) is reported for gate 1 and the
       nulls. It decides nothing.
* **D1 implementation note 2: the quota fallback (statistics; before dev_accepted is final).** In the OSM round robin,
  all 27 eligible dev R3 towns are Chinese, and the first 14 failed the gate, mostly on < 15 km of vehicular ways.
  * **Reading, confirmed.** D1's fallback ("passes to the next stratum of the same region and size; failing that, the
    same region; failing that, it is reported unfilled") refers to the plan's region × size × band strata. After the
    round robin:
    1. **The other band.** An unfilled dev town stratum lifts its band-A limit and revisits, in list order, its
       candidates never tested at the gate.
    2. **The same region, the other size.** Candidates are taken after that stratum has filled its own quota, in list
       order, and never one its own walk took.
    3. Anything still unfilled is reported.
  * **Conditions.**
    * The block cap holds throughout.
    * **On dev-H a band-A fallback is taken only while band B stays at least a third of the towns and cities** (the
      hard D1 constraint). A refusal is logged as `band_B_third`.
    * An accepted fallback keeps its own stratum label and is credited to the unfilled stratum.
    * Cached OSM responses make the re-run reproduce every earlier outcome. Train-H uses the same rule, under its cap
      of 30.
  * **Selection on mapping quality.** The Chinese towns failing on vehicular length are selection on mapping quality.
    This is shown in the CONSORT flow and the balance table. The 15 km threshold is unchanged.
* **D4d. The whole-town round cap and city cores (all five members; before the dev-H look, before dev_units is
  hashed).**
  * **The problem** (dev-look runner, scratch test; no dev-H output exists). The frozen whole-town sampler stops at
    max_rounds = 6000.
    * On an 8192 m domain (Perugia scratch city, 256 start windows) both seeds used all 6000 rounds, and only 1 of
      256 windows ever got a start. A0 was one truncated network: 24 km inside the limits, out of about 140 km in the
      domain, at 26 min per run.
    * Petra (2048 m) needed 1570 rounds, so no M18/M19 site run hit the cap.
    * Most eligible towns need 4096 m (64 windows), which is borderline. Cities need 8192 m, and 3 eligible cities in
      each of R2–R4 exceed 8192 m, which the builder refused.
  * **Rulings.**
    1. **The cap (blocking, ML; declared before the look, so the look and hold-H run the same generator).**
       * max_rounds = 6000 × max(1, n_windows / 16). It is identical for every M18/M19 run.
       * Rounds used and windows started are logged per run.
       * A run that hits the cap is flagged, never dropped: dropping it would select on the outcome.
       * The cap is not revised after the look.
       * One M19 run is replayed bit for bit under the new code.
    2. **City cores (option B; rejected: the cap alone, about 960 CPU-h for hold-H cities, and 512 m tiles, which
       cannot test whole-settlement connectivity or drivability).**
       * Every GHSL urban centre (city) is scored on a 4096 m domain centred on its population-weighted centroid.
       * **The unit is the city core: the polygon ∩ the 3496 m square centred on the population-weighted
         centroid.** It is not the historic centre.
       * The crop is geometry, fixed before any outcome. It applies identically to the real network, the generated
         networks and the reference.
       * Towns (GHSL DUC) and villages stay whole, at their own domain size, under the scaled cap.
       * The claim says "town" and "city core", never "city".
    3. **Size is never a gate (statistics, urban morphology).** The builder's size refusal was an undeclared exclusion
       of the largest cities (often merged or linear-valley ones), so it is removed, and every city takes the core
       rule.
       * The walk never applied a size rule; the OSM gate is on the whole polygon. The accepted lists are therefore
         unchanged, and no re-walk is needed.
    4. **Reported for each core (urban morphology):** its built-up-weighted slope and land km² per slope class, next
       to the polygon's.
       * The polygon's band label is kept, and the core is never re-gated on slope.
       * Town–city contrasts mix size with cropping, so they are never read as morphology. If R3 ends mostly as city
         cores (the D1 fallback), that is stated.
    5. **Fallback units** keep their own stratum label. A descriptive sensitivity without them is reported.
    6. **The runner's choices** (`scripts/m20_devlook.py`):

       | Choice | Ruling |
       |---|---|
       | 1. A0 = J with δ = 0 | Approved. Only that setting runs on dev-H, labelled "A0 (J, δ = 0)", not M19's A0 |
       | 2. grad_at = FABDEM 32 m | Approved; A5 and A5b use the same |
       | 3. The hybrid runs domain-wide | Changed: every log is attributed to the unit and the per-unit counts are primary. P1b's added km is counted inside the unit. "Drivable" is claimed per unit only |
       | 6. What is open (blocking) | Changed: the look opens M1, M2, M6, G1, the run logs and the maps (D4's list). Pedestrian reach and the mesh diagnostics are sealed with P2 |
       | 7. The pilot (blocking, statistics) | Changed; see below |

    7. **The pilot's N formula, committed now (statistics).**
       * The variance of a settlement's mean paired difference is v = σ²_b + σ²_w / R. Here σ²_b is the
         between-settlement variance of town-mean differences, σ²_w the run-to-run variance, and R = 24 runs.
       * N = (1.96 + 1.2816)² × v⁺ / δ², with δ = 0.008 on m6_15 (one-sided α = 0.025, power 0.9).
       * v⁺ is the one-sided 80 % upper confidence limit of v (chi-square on the settlement count), never the observed
         value.
       * The between-block variance (1° blocks) is reported, and N is recomputed from block means as a sensitivity.
         The larger N is used, and N ≥ 40 (D1).
       * If compute binds, R is cut uniformly before N.
       * The look's contrast is H1 + H2 − A0. H3 is designed only after it (D4b), so the pilot is a proxy for P1a.
         The look has no A5b arm, so **P1b goes unpiloted**; this is stated.
  * **Compute under B:** about 190 CPU-h for hold-H (40 × 24 × about 12 min), and less for the look.
* **F4. The walk is complete: who got in, and why (D1; terrain and the OSM completeness gate only, no street metric).**
  Records are in `configs/m20_pool/walk/`: accepted lists, flow and balance tables, and the gzipped terrain and OSM
  logs.
  * **dev-H: 21 towns and cities (target 24), 6 villages, 2 anchors.**
    * Hash-frozen in `configs/m20_pool/dev_units.json`: reference sha256 4e50b7b5…; gate 1 uses n = 21.
    * Band B is 7 of 21, exactly the D1 third.
    * **Unfilled:**
      * R2 towns: 1. The other-band and same-region fallbacks would have taken band A, and were refused 26 times by the
        third-band-B constraint.
      * R3 towns: 2.
    * **Composition:**

      | Region | Cities | Towns |
      |---|---|---|
      | R1 | 2 (the whole eligible list) | 4 (1 credited to R1 cities by the fallback) |
      | R2 | 3 | 2 |
      | R3 | 3 (all Chinese) | 1 (Chinese) |
      | R4 | 3 | 3 |

    * Countries: Italy 6 (towns, cities, villages), Mexico 3, Brazil 2, China 4, and one each from Monaco, Serbia,
      Albania, Guatemala, Turkey, Israel, Syria, Tunisia, Jordan, Lebanon, France and Colombia.
  * **train-H: 26 settlements (cap 30).** Unfilled: R3 cities 2, R3 towns 4.
  * **Selection on mapping quality, as the committee required (statistics).**
    * The OSM gate passed:
      * 4 of 41 Chinese candidates on dev (10 %), and 2 of 19 on train (11 %);
      * against 86 % for Italy, 75 % for Mexico, and 100 % for Brazil, Turkey and most single-candidate countries.
    * Chinese failures are mostly under 15 km of vehicular ways, not coverage. Built-up coverage by any way is usually
      ≥ 0.9.
    * R3 (East Asia) in M20 is therefore mostly Chinese city cores, and the claim must say so. The 15 km threshold
      was not changed.
  * **Balance** (terrain-eligible settlements, medians; "not accepted" includes those never gate-tested):

    | Split | Group | n | Slope | Band B share | Area km² | Population | Vehicular km |
    |---|---|---|---|---|---|---|---|
    | dev | accepted | 28 | 16.8 % | 0.29 | 3.5 | 38,127 | 35.4 |
    | dev | eligible, not accepted | 137 | 15.0 % | 0.13 | 3.0 | 8,615 | 7.5 |
    | train | accepted | 26 | 15.0 % | 0.15 | 7.0 | 41,790 | 54.7 |
    | train | eligible, not accepted | 53 | 15.6 % | 0.25 | 2.0 | 15,151 | 3.6 |

    * The accepted settlements are more populous (and on train larger), as a vehicular-length gate implies.
    * The dev band-B share is higher by design (the band rule).
  * **Anchors.** Wadi Musa passes the gate. Aguas Calientes is car-free (0 km of vehicular ways), so it is a
    pedestrian-only anchor.
  * **Two code fixes during the walk; outcomes unaffected.**
    * Downloads now time out after 120 s with retries (a read had hung for 4.5 h).
    * The skip log is now written after the last gate query. The replay from cache reproduced every earlier outcome
      and both accepted lists byte for byte.
* **F4b. Protocol deviation found and corrected: stale-mirror OSM in the walk (before any street metric).**
  * **The deviation.** The town builder refused a response because the fallback Overpass mirror (overpass.kumi.systems)
    reported a database older than the pinned snapshot: osm_base 2026-05-31 to 2026-07-28. A `[date:]` query to such
    a server returns its own older state, not the snapshot. The check found the same problem in the walk:
    * 31 of the 124 cached gate responses came from the stale mirror;
    * the walk never checked osm_base.
    * D1's "one OSM snapshot for all splits" was therefore violated for those 31 gate outcomes, F4 included.
  * **The correction, declared before re-running.**
    * Every response, in the walk and the builder, must carry osm_base ≥ 2026-11-27T00:00:00Z. Otherwise it is a
      failure and is retried.
    * The 31 stale responses are archived in `data/processed/m20/walk/osm_stale_mirror/`, not deleted.
    * dev, train and the anchors are re-gated from the current server. All other cached responses are reused.
    * The first frozen list is kept as `configs/m20_pool/dev_units_v1_superseded.json` and is superseded by a new
      freeze. Changes in membership are reported. No metric was computed on either list.
    * F4's tables are superseded by F4c.
* **D4d note: an output-identical speed-up (games' suggestion, "profile first"; ML: only speed-ups that leave the
  output identical).**
  * **The profile.** 4000 rounds of A0 on the scratch 4096 m city core took 790 s. Of that, 87 % was one Python loop
    in `GenState.resolve_step`: for every candidate step, each existing edge was tested for membership in the given
    bridge/tunnel set with Python min/max (780 M calls). The cost grows as O(edges) per candidate, so quadratically
    over a run. `junction_reuse._ground_dist` had the same loop.
  * **The fix.** `generate.raised_mask`, a numpy `isin` on (min, max) keys.
    * It gives exactly the same boolean as the loop: checked on 200 random cases.
    * A 2000-round A0 on the scratch core (seed 3) gave the same graph sha256 and the same per-particle node and edge
      counts, in 63.6 s against 147.9 s (2.3×; the gain grows with the network).
    * The stored M19 A0 (Petra, TNg_s0, seed 1) replays bit for bit.
    * 78 sampler, M14, junction, hybrid and dev-look tests pass.
  * `live_edges` (rebuilt each call; the next hot spot) is left as it is. Caching it would need invalidation across
    modules that edit `s.edges` in place.
* **F4c. Re-gate after F4b: membership unchanged.**
  * All 124 walk responses now carry osm_base ≥ the snapshot, and none is stale.
  * The re-gate from the current server gave the same accepted ids for dev-H, train-H and the anchors, and the same
    unfilled quotas: dev R2 town 1, R3 town 2; train R3 city 2, R3 town 4.
  * The new freeze of `configs/m20_pool/dev_units.json` has the same reference sha256 (4e50b7b5…) as the superseded
    one.
  * F4's tables stand. Only the re-queried towns' gate values (vehicular km, coverage) changed slightly. The archived
    records in `configs/m20_pool/walk/` are refreshed.
* **F5. D3 validation gate on dev-H, first and only run (recorded before any deliberation).** 29 units built (21
  reference, 8 descriptive); every OSM response is fresh for the pinned snapshot. Archived in `configs/m20_pool/gate/`
  (report, logs, sha256 of `hilltown.py` 36baff79… and `m20_gate.py` 9d815cc5…).
  * **Gate 1: PASS.** n = 21, pooled LOO coverage 0.917 (threshold 0.859), KS p (approx.) 1.000, no town flagged,
    2 floor-bound cells. Leave-one-block-out: coverage 0.914, KS p 1.000, none flagged.
  * **Gate 2 (≥ 90 % of towns): switchback PASS (1.00), contour-parallel PASS (1.00), fall-line grid FAIL (0.62),
    raster zigzag FAIL (0.29).**

    | Case | Suite composite > p95 | Targeted group | P2 > p95 | M7 > LOO max |
    |---|---|---|---|---|
    | Fall-line grid | 21 / 21 | M2: 13 / 21 | – | – |
    | Raster zigzag | 6 / 21 | M7: 21 / 21 | 17 / 21 | 21 / 21 |

  * leastcostpath (single site, n = 1, deviation): not caught on the suite composite or the lens group; caught on
    P2. Real-Petra control as in D3c.
  * Descriptive units: Wadi Musa composite 0.50 (|z| ≤ 2 on 0.99 of 78 defined cells); Aguas Calientes (car-free)
    4.96 on 6 defined cells; villages 0.94–1.71.
  * Under D3 ("nothing is changed to make a case pass; a failure is recorded as a limitation") these results stand.
    Whether a gate-2 limitation still permits the freeze goes to the committee (D3d).

## 2026-11-28

* **D3d. The gate-2 outcome and the freeze (all five members; after F5, before any generator is scored on dev-H).**
  * **The question.** D3's status line freezes the suite "only after it is implemented and passes the validation
    gate". D3a says "nothing is changed to make a case pass; a failure is recorded as a limitation". In F5, gate 1
    passed. Gate 2 failed for the fall-line grid (0.62) and the raster zigzag (0.29).
  * **What the committee read.**
    * `outputs/m20/gate/report.json`, and `outputs/m20/gate/{real,adv}/*.json`.
    * The builders in `hilltown.py` and `heightfield.Terrain.gradient`.
    * Per-cell z, recomputed in memory with the frozen code (`score`, `fit_reference`, `signed`). It reproduces every
      group mean in the report.
    * Nothing was rebuilt, regenerated or written.
  * **Findings (descriptive).**
    1. **Fall-line grid, the M2 group** (null p95 of the real LOO sign-oriented means: 0.50). "Part" is each family's
       sign-oriented contribution to the group mean.

       | Town | M2 cells | Contour part | Grade p90 part | > 15 % part | Mean | Margin | Land > 20 % |
       |---|---|---|---|---|---|---|---|
       | DUC_17083 | 11 | −0.77 | +0.11 | +0.09 | −0.57 | −1.07 | 0.17 |
       | UC_4315 | 14 | −0.76 | +0.17 | +0.45 | −0.15 | −0.65 | 0.30 |
       | DUC_19296 | 12 | −0.98 | +0.57 | +0.78 | 0.37 | −0.14 | 0.46 |
       | UC_2859 | 14 | −0.76 | +0.45 | +0.69 | 0.39 | −0.11 | 0.31 |
       | UC_1298 | 14 | −0.86 | +0.43 | +0.83 | 0.40 | −0.10 | 0.35 |
       | UC_4263 | 14 | −0.77 | +0.49 | +0.70 | 0.42 | −0.08 | 0.47 |
       | DUC_19289 | 14 | −0.75 | +0.58 | +0.60 | 0.42 | −0.08 | 0.46 |
       | DUC_21321 | 14 | −0.83 | +0.55 | +0.78 | 0.495 | −0.005 | 0.37 |
       | 13 caught | 6–14 | −0.77 to −1.30 | +0.58 to +1.49 | +0.76 to +1.36 | 0.52–1.55 | +0.02 to +1.05 | 0.30–0.96 |

       * **The contour-index cells count against the case in every town.**
         * The grid's contour index is 0.61–0.67 in every town and class. The reference medians run from 0.30
           (> 30 %) to 0.57 (5–10 %).
         * Its z is positive in all 79 contour cells (+0.95 to +4.97).
         * The metric is |cos(piece, fall line)| (M12 protocol §3; `hilltown.py` line 320). It rises towards 1 on the
           fall line, and real towns lower it on steep land.
         * D3c's table declares "contour index −" for this case, which is inverted relative to the metric's own
           definition. `TARGET_SIGN` implements it faithfully, so these cells subtract 0.75–1.30 from every town's
           group mean. (Operator check: M12 protocol lines 43–44, "1 = straight up the slope", and `TARGET_SIGN`
           `"contour_index": -1`; confirmed.)
       * **Geometry.**
         * An orthogonal grid's length-weighted |cos| lies in [0.5, 0.707] at any orientation. It is 0.5 when one
           axis is exactly on the local fall line, because the other half of its length runs along the contour.
         * The observed 0.61–0.67 is close to 2/π (0.637), the value for an orientation unrelated to the local fall
           line. On non-planar hill terrain, the unit-mean gradient frame (D3a choice 17) aligns the grid with the
           local fall line only partly.
         * Under the declared sign, the contour cells could therefore not count for the case on steep land, whatever
           the builder did.
       * **The grade and share cells carry the signal on steep land.**
         * In the 20–30 % and > 30 % cells of every town, z is +1.65 to +5.
         * On 0–5 % and 5–10 % land, z runs from −2.56 to +4.31: a street's grade cannot exceed its land's slope.
       * **The eight misses.**
         * Six miss by at most 0.14; DUC_21321 misses by 0.005.
         * Two miss clearly:
           * DUC_17083: 17 % of its land is above 20 %, and its 0–20 % grade cells sit near 0.
           * UC_4315: the grid's grade p90 on 0–5 % land is below the reference (z −2.56).
       * The suite composite catches the grid in 21/21 towns (smallest margin +0.95).
    2. **Raster zigzag.**
       * The M7 sign-oriented mean is +5 (capped) in all 21 towns, above the largest real LOO value by at least 2.63.
       * The composite is the binding check. M7's 5 cells are among 39–91 scored cells. The zigzag raises each
         town's composite over its own real LOO composite by −0.07 to +0.32 (median +0.26).
       * The six towns where it is caught are exactly the six with the highest real LOO composites (1.05–1.37).
         Every missed town is at 0.99 or below. The composite's verdict reflects the town's baseline more than the
         flaw.
       * P2 catches the zigzag in 17/21 towns; it misses UC_1298, UC_2859, UC_4263 and UC_4315.
    3. **The builders (code reading only).**
       * `Terrain.gradient` returns (east, north), consistent with the pixel centres of `_frame`. The grid's axis is
         therefore on the unit-mean fall line, as choice 17 states.
       * The zigzag's M7 is capped everywhere, so it built what it claims.
       * No builder bug was found. The grid's local alignment has not been measured (diagnostic D-1 below).
  * **Reviews.**
    * **Statistics (S).**
      * The suite is frozen under D3a.
        * D3a is the later and more specific rule. The status line read literally could only be met by changing the
          suite after F5, which D3 itself forbids.
        * The unmet status-line condition is a declared deviation.
      * The sign is a pre-registration error, and it stays in the record.
        * The two corrections computed in this deliberation give different answers: the flipped sign gives 20/21
          (null p95 1.32), and grade cells only give 19/21 (null p95 1.27, a bare 0.90).
        * That is a garden of forking paths. Neither is the gate, and no further variant is computed.
      * The zigzag result means the composite check has little power against single-metric flaws.
    * **Urban morphology (U).**
      * The sign is a drafting error against a definition in force since M12. "Grid running straight up the slope"
        has only one meaning under that definition.
      * The sign-corrected check is what D3 meant, and U asks that it be the primary reading, with F5 reported.
      * The grid is a weak "fall-line" adversary: half its length runs along the contour by construction.
      * Grade is bounded by the class, so gentle classes cannot carry the grid's signal. That is morphology, not a
        defect.
    * **Graphics (G).**
      * The zigzag composite failure is structural. An equal-weight mean over about 90 cells cannot register a
        flaw confined to 5 cells.
      * Supports the freeze.
      * Asks for one measurement of the grid's local alignment before any claim about "fall-line" layouts.
      * Code reading found no frame or sign bug in the builders.
    * **ML (M).**
      * Nothing in the suite changes.
      * M2 is already targeted (J was fitted to it), so the fall-line failure costs little in realism claims.
      * The zigzag failure does cost something: P2's 17/21 means non-inferiority on P2 does not exclude a
        tortuosity artefact in about 1 town in 5.
      * Proposes adding M7 to the Holm family.
    * **Games (T).**
      * Approves the freeze.
      * Zigzag-type artefacts matter for driving, so M7, G2 and G3 should be shown per class next to P2.
      * Proposes dropping the composite criterion from future gates.
  * **Sign-off round.**
    * S, G and T approved the rulings below.
    * U objected that the sign-corrected result should be primary. After ruling (c)3 (prominent disclosure in the
      limitation and the paper), U approved, with a dissent recorded on primacy.
    * M withdrew the Holm proposal after ruling (b)3.
  * **Rulings (chair).**
    * **(a) The freeze proceeds, unchanged, with recorded limitations.**
      1. **What is frozen.** The suite is frozen as run in F5: `hilltown.py` 36baff79…, `m20_gate.py` 9d815cc5…, and
         their import closure, hashed in `configs/m20_pool/gate/d3_freeze_manifest.txt` (16 files, plus the venv
         package versions). `TARGET_SIGN` is not edited. It is used only by the gate, which is never re-run.
      2. **Wording for the log status:** "D3 is frozen as run in F5. Its status-line condition ('passes the
         validation gate') is met for gate 1 and for two of the four multi-town gate-2 cases only. The suite is
         frozen under D3a's limitation rule; this is a declared deviation from the status line."
      3. **Reasons.**
         * The alternatives are to change the suite after seeing F5, or to drop it for a new suite designed after F5.
           Both are worse forms of the same post-hoc freedom.
         * Gate 1 (the real-town envelope) passed.
         * The failures are characterised in detail above.
    * **(b) Claims.**

      | Object | May support | May not support |
      |---|---|---|
      | M2 cells (contour index, grade p90, share > 15 %) | Hybrid − A0 contrasts as targeted secondaries, as declared. The contour index is read by its M12 definition (higher = nearer the fall line); D4's over-adaptation note (M2 z < −2) reads correctly under it | "M2 was validated against a fall-line adversary"; any claim that relies on the M2 group's signed mean |
      | Holm "M2 share above 15 %" | Stays in the family as pre-registered. Its cells moved in the declared direction on steep land in every town (descriptive) | Citing gate 2 as evidence of its sensitivity |
      | Suite composite (not an endpoint) | "Detected multi-metric departures": fall-line grid 21/21, switchback 21/21, contour-parallel 21/21 | Any reading as overall realism, or as excluding single-metric flaws (zigzag 6/21) or braids (leastcostpath not caught) |
      | P2 | Non-inferiority as declared, with D3c's braid limitation and the tortuosity limitation below | "P2 excludes local-geometry artefacts" |
      | M7 | Detects raster zigzags (21/21, smallest margin 2.63 over the real LOO maximum) | — |

      1. Every method's M7, G2 and G3 are reported per class with hybrid − A0 CIs in one table next to P2. M7 stays
         sealed with P2 until the hybrid is frozen (D4).
      2. The paper reports P2 component by component.
      3. The Holm family is unchanged. M's proposal is rejected: changing the family after a gate result changes the
         multiplicity of every other secondary. M7 is reported descriptively.
      4. T's proposal to drop the composite criterion is noted for later milestones only, not for M20.
    * **(c) Diagnostics.**
      1. **Permitted, declared now, before they run.** Each is reported whatever it shows, and none changes the suite,
         the gate record or the freeze:
         * **D-1.** Rebuild the grid on each town's field with the frozen builder (deterministic; no generator, no
           new data). Report per class:
           * the length share within 15° of the local fall line, and within 15° of the local contour;
           * the distribution of the contour index.
         * **D-2.** For the zigzag staircases: the major-leg length distribution (declared U(4, 9) m) and the
           native-to-convention length ratio.
         * **D-3.** For every case and town: the composite increase over the town's own real LOO composite, read from
           the archive.
      2. **If a builder bug is found** (the code does not do what D3, D3a or choice 17 describe):
         * F5 stays the result of record.
         * The bug and the fix are written here before the corrected builder runs.
         * The corrected case runs once, on all 21 towns, with the frozen gate code. It is reported beside F5 as
           "post hoc, after F5 was seen".
         * It cannot turn the gate into a pass or change the frozen metrics, and the freeze does not wait for it.
         * The paper reports both results.
      3. **The sign is a specification error, not a builder bug, and is handled the same way.**
         * Record: an erratum to D3c's table. The declared "contour index −" for the fall-line grid is inverted
           relative to the metric's definition.
         * Disclosed in the limitation text and the paper: the post-hoc 20/21 result (sign flipped) and the 19/21
           result (grade cells only), both computed in this deliberation. Neither is the gate.
         * Not permitted: any further variant, or choosing between the variants.
      4. **Chair's reason against U.** A pre-registration binds as written. Its errors are disclosed, not repaired.
  * **The limitations, drafted now:**
    > The metric suite was frozen after a pre-registered validation gate on 21 development towns. Real towns fit the
    > reference envelope (pooled leave-one-out coverage 0.917; threshold 0.859). Of four adversarial networks built
    > on every town, a single switchback road and unjoined contour streets failed the suite in all 21 towns, as
    > required. Two did not meet the pre-registered criterion (failure in at least 90 % of towns). A grid on the mean
    > fall line failed in 62 % of towns: the suite composite flagged it everywhere, but the targeted orientation and
    > grade check missed eight towns. A raster zigzag failed in 29 %: tortuosity flagged it in every town, but the
    > equal-weight suite composite, in which tortuosity is 5 of up to 91 cells, did not. A single-site least-cost
    > braid was detected only by the untargeted composite P2. Nothing was changed after these results. After the
    > gate we found that the pre-registered direction of the contour index for the fall-line case was inverted
    > relative to the metric's definition. With it corrected, a post-hoc, non-pre-registered re-analysis has the
    > targeted check fail the grid in 20 of 21 towns. P2 detected the zigzag in 17 of 21 towns, so non-inferiority on
    > P2 does not exclude artefacts confined to tortuosity. Tortuosity, hairpin radius and vertical curvature are
    > reported separately for every method.
  * **Status: D3 is frozen as run in F5.** Its status-line condition ('passes the validation gate') is met for gate 1
    and for two of the four multi-town gate-2 cases only. The suite is frozen under D3a's limitation rule; this is a
    declared deviation from the status line. Manifest: `configs/m20_pool/gate/d3_freeze_manifest.txt`. Diagnostics
    D-1 to D-3 run after the freeze and are logged as F6.

* **D4e. Compute for the dev-H look: the round cap, seeds and speed (all five members; before the look).**
  * **Facts (scratch run; `data/processed/m20/scratch_unpinned/devlook/generate.log`).**
    * UC_2859 (Perugia core), 4096 m domain, 64 windows, cap 24,000 rounds, code after d2652a4:

      | Seed | Wall | CPU | Rounds | Windows started | Forward passes |
      |---|---|---|---|---|---|
      | 1 | 15,648 s | 14,839 s | 24,000 (cap) | 32 / 64 | 138,201 |
      | 2 | 15,761 s | 14,952 s | 24,000 (cap) | 35 / 64 | 138,527 |

    * Time per 1000 rounds grows from 19 s to about 1,600 s. Total time grows as about rounds^2.4: ×25.9 from 6,000
      to 24,000 rounds.
    * Peak memory is 0.94 GB per worker.
    * **Every reference unit is on the 4096 m domain.** Each site config's OSM box is about 5.3 km, and only villages
      are on 2048 or 8192 m. So all 21 units have 64 windows and the 24,000-round cap, and capped runs should be
      expected as the norm.
    * **D4d's compute line is superseded.** It assumed about 12 min per run and about 190 CPU-h for hold-H; it is low
      by about 22×.
    * **The cited profile (780 M min/max calls) predates d2652a4.**
      * There is no profile of the current code.
      * Code reading shows costs that grow with the number of edges for every candidate step:
        * `live_edges` rebuilds a Python list of every edge on each call;
        * the crossing and T-junction tests scan every edge;
        * `split_edge` loops over the edges in Python.
      * There is no spatial index.
    * **Disclosure (S).**
      * The scratch town is a dev-H reference unit, and seeds 1–2 are the look's seeds 1–2.
      * Its A0 process logs were seen before the look, and so were its km (domain 538 / 534 km, limits 350 / 298 km).
      * A0 is the frozen J, and nothing of the hybrid or of P2 was seen.
      * The km values are an M1-type outcome. No ruling here or in D4b uses them; the rulings below rest on time,
        rounds and windows only.
    * `scripts/m20_devlook.py` and its test have uncommitted changes. The look runs from a commit whose hash is
      logged.
  * **Budget** (planning values; one laptop, 6 workers, no paid compute).
    * Per run: A0 is 4.36 h (Perugia). The hybrid and measure stages are not yet measured; they are budgeted at
      +25 %. That makes c = 5.45 CPU-h per run.
    * The 6-worker load (5 performance and 10 efficiency cores) is assumed to slow each run by κ = 1.3, giving
      7.09 worker-h per run.
    * S is the further output-identical speed-up.
    * The window from launch (1 Dec 00:00) to 6 Dec 12:00 is 132 h, or 792 worker-h.

    | R | Look runs (21 × R) | CPU-h (S = 1) | Wall, S = 1 | S = 2 | S = 4 | Fits 132 h at |
    |---|---|---|---|---|---|---|
    | 24 | 504 | 2,747 | 596 h (24.8 d) | 298 h | 149 h | S ≥ 4.5 |
    | 16 | 336 | 1,831 | 397 h (16.5 d) | 199 h | 99 h | S ≥ 3.0 |
    | 12 | 252 | 1,373 | 298 h (12.4 d) | 149 h | 74 h | S ≥ 2.3 |
    | 8 | 168 | 916 | 199 h (8.3 d) | 99 h | 50 h | S ≥ 1.5 |
    | 6 | 126 | 687 | 149 h (6.2 d) | 74 h | 37 h | S ≥ 1.13 |
    | 4 | 84 | 458 | 99 h (4.1 d) | 50 h | 25 h | S ≥ 1 |

    * Hold-H, A0 + H1/H2 only (A5b, H3, the externals and the sensitivity arms are extra, budgeted in D4b):

      | N × R | Runs | CPU-h (S = 1) | Wall, S = 1 | Wall, S = 4 |
      |---|---|---|---|---|
      | 40 × 24 | 960 | 5,232 | 47 d | 11.8 d |
      | 40 × 8 | 320 | 1,744 | 15.8 d | 3.9 d |
      | 40 × 4 | 160 | 872 | 7.9 d | 2.0 d |
      | 60 × 8 | 480 | 2,616 | 23.6 d | 5.9 d |

  * **Reviews.**
    * **Games (T).**
      * The quadratic growth comes from scanning every edge for each candidate step. A uniform spatial hash for edges
        and nodes, plus an incrementally maintained live-edge array, should give a large gain late in a run. Profile
        from a late-round state first.
      * As a fallback, T proposes lowering the 64-window cap to 12,000 rounds, which costs 2,309 s against 15,700 s
        in the log, so that R = 24 is kept.
    * **Graphics (G).** Bit-identity hazards:
      * argmin tie order (a candidate subset must keep the global index order);
      * element-wise float results (the subset arithmetic must be the same IEEE operations);
      * edge insertion order;
      * `split_edge`.
      * G wants a differential test of `resolve_step` itself, not just whole-run hashes.
      * The 2000-round check of d2652a4 never reached a late-run state or the node-array guard.
      * A smaller domain gives nothing for city cores (the 3,496 m core needs about 49–64 windows) and changes towns'
        builds. Rejected.
    * **ML (M).**
      * Only output-identical changes.
      * The cap formula, the domain and the window order stay as they are. A unit-first window order, or a lower cap
        for 64-window domains, is a new generator.
      * The verification must include the capped Perugia runs and the M19 Petra replay.
      * The look and hold-H must run the same generator.
    * **Statistics (S).**
      * D4d already says what to do: "if compute binds, R is cut uniformly before N".
      * R is fixed before launch, from scratch timing only. Run time grows with network size, an outcome, so an
        adaptive R would select on it.
      * Hold-H's R equals the look's R, so the pilot estimates the variance hold-H will actually have.
      * Seeds run seed-major, and outcomes are not read until the look completes.
      * S disagrees with T: a lower cap is a generator change, chosen after A0's behaviour on a dev-H town was seen.
    * **Urban morphology (U).**
      * Under the cap, unit land that is never reached has no streets in either arm. Its M6 pairs fail as "not
        joined" in both, so P1a is attenuated towards 0. H1 cannot create fabric where A0 has none, so the contrast
        measures adaptation of an existing fabric, not coverage.
      * Asks for logs of where the unstarted windows fall, and for a pre-declared sensitivity on the pairs A0 reaches.
      * Against T's lower cap: it deepens the truncation.
  * **Sign-off round.**
    * S, M, G and U approved.
    * T approved the speed-up and seed rulings, with a dissent recorded on the 12,000-round fallback (T: "R = 24 at a
      lower cap beats R = 4 at the declared cap"), which the chair rejects in ruling 1.
  * **Rulings (chair).**
    1. **The generator is unchanged.**
       * D4d ruling 1 stands: the cap formula, the 4096 m domain and the window order.
       * Rejected:
         * the lower cap: a generator change specific to 64-window domains, which deepens truncation where M6 is
           measured, when the pre-registered remedy is to cut R;
         * the smaller domain: no gain for cores, and the units would change;
         * unit-first windows: not output-identical.
    2. **Output-identical speed-up: approved, time-boxed to 30 Nov 24:00, all or nothing.** Accepted only if:
       * a. a fresh profile is run from a late-round state;
       * b. a differential test of the new `resolve_step` against the committed d2652a4 version agrees on at least
         10⁵ random candidate steps, drawn from the stored final Perugia states and from states at several rounds.
         The kind, the integers and the bytes of every float array must be equal;
       * c. full replays give identical graph sha256, per-particle node and edge counts, forward passes, rounds used
         and windows started, for:
         * the stored Perugia seeds 1 and 2 (24,000 rounds, capped);
         * the stored M19 Petra A0 (TNg_s0, seed 1);
       * d. every sampler, M14, junction, hybrid and dev-look test passes;
       * e. the change is committed and its hash logged.
       * Any difference discards the whole change.
    3. **R is fixed once, before launch.**
       * R = max{r ∈ {24, 16, 12, 8, 6, 4} : 21 · r · c_m ≤ 6 · W}, where:
         * c_m is the worker-hours per run (A0 + hybrid + measure) measured on the Perugia scratch under the final
           code, while all 6 workers are loaded (the verification replays);
         * W is the hours from launch to 6 Dec 12:00.
       * The minimum is R = 4 (σ²_w then has 63 df).
       * Hold-H uses the same R. It may use more runs, with N unchanged (conservative), never fewer.
    4. **The N formula (D4d ruling 7), with R made explicit.**
       * v(R) = σ²_b + σ²_w / R.
       * v̂ is the variance of the 21 settlement means of the m6_15 difference, each over R runs.
       * v⁺ = 20 v̂ / χ²₀.₂₀,₂₀ = 1.372 v̂.
       * N = (1.96 + 1.2816)² v⁺ / 0.008² = 164,190 v⁺.
       * Block means are the sensitivity; the larger N is used, with N ≥ 40.
       * Reported, not used: σ̂²_b and σ̂²_w separately, and the N that R = 24 would have needed. A smaller R raises N;
         that cost falls on hold-H and is stated.
    5. **Run order and stopping.**
       * Seed-major: seed 1 for all 21 units, then seed 2, and so on.
       * Only process lines (round, seconds) are watched during the look. No outcome field (km, metrics) is read until
         every run is done; the operator filters the log.
       * If time runs out, the look uses complete seed blocks: R′ = the largest r for which all 21 units are done.
       * If R′ < 4, there is no look by 8 Dec. The TNg-H decision is then postponed, or taken explicitly without the
         look, and recorded.
       * The settlement list is never cut, and R never adapts to timing.
       * Descriptive units are generated only after the reference blocks are done, at the same R, if time remains.
         RC_175819 (8192 m, 256 windows) is excluded from the look on compute grounds, which is stated.
    6. **Capped runs: "flagged, never dropped" stands.**
       * Dropping capped runs would drop nearly all of them, and would select on network size.
       * The flag alone is now uninformative. Each run logs:
         * the ids of the windows started;
         * the share of unit land in windows started;
         * the share of the unit's M6 pairs with an endpoint more than 60 m from the A0 network.
       * This logging must leave the outputs unchanged.
       * **Estimand.** "A0 (J, δ = 0) under the D4d round cap; on 64-window domains the cap binds before every window
         is started." P1a is read as the hybrid's effect on capped A0 fabric.
       * **Declared sensitivity.** M6 is computed on the pairs whose two endpoints both join the A0 network within
         60 m. This conditions on the pre-treatment state shared by both arms. It is descriptive in the look, and a
         declared sensitivity of P1a on hold-H, outside the intersection–union test and Holm.
       * The cap is not revised after the look (D4d).
    7. **Hold-H budget.** The table above replaces D4d's compute line. D4b and D6 carry it, with the extra arms.
  * **Status.** The look launches only after:
    * the D3 freeze commit (done with this entry);
    * ruling 2 resolved (accepted, or discarded);
    * c_m measured, and R and its formula inputs logged here.
* **D4e ruling 2 resolved: the output-identical speed-up is accepted (games' change; the commit carrying this entry).**
  * **a. Profile from late rounds (code of d2652a4, cProfile, Perugia UC_2859, no pickled resume: the run itself was
    profiled once it got there).**
    * Seed 1, rounds 12,000–12,300: 137 s (0.46 s per round).
      * `resolve_step` 74 %. Most of it is `live_edges`: a Python list of every edge, then `np.array` of it (55 % of the
        run), on every candidate step.
      * `junction_reuse.reuse` 14 % (`nearest_junction` loops over every node in Python; `_ground_dist` builds the
        whole network for a 15–22 m search).
      * `GenState.copy` 10 % (2.3 copies a round; most of a copy was garbage-collector passes).
    * Seed 2, rounds 10,500–10,600: 35 s; `resolve_step` 78 %, `live_edges` 56 %.
  * **The change** (`graphs/generate.py`, `graphs/junction_reuse.py`; no other file).
    * Each GenState keeps a spatial index beside `edges` and `nodes` (never instead of them):
      * an edge array updated in `connect` and `split_edge`, and per-edge and per-node boxes;
      * a static part sorted on a Morton curve in blocks of 32, plus a tail of up to 4096 new entries;
      * it is copied by `copy`, left out of pickles (rebuilt on first use) and rebuilt whenever its counts disagree
        with `edges` or `n`.
    * `resolve_step` runs its three scans on the candidates the index returns, in global edge (node) order, with the
      same formulas, dtypes and operation order:
      * crossings: the step's box + 64 m;
      * the merge node and the T-junction: q's box of half side MERGE_M + 1 m.
      * A step plus the longest edge over 400 m scans every live edge, as before.
    * `live_edges` reads the edge array. `split_edge` finds the first live edge {a, b} through the index.
    * `nearest_junction` tests the nodes in x's box of half side r + 1 m. `_ground_dist` with a finite limit builds
      the graph from the edges in src's box of half side limit + 1 m.
    * `copy` pauses the garbage collector while it builds the per-edge lists and per-node sets. The bridge/tunnel keys
      of `raised_mask` are cached per state.
  * **Why the output cannot change.**
    * Every filter is conservative: whatever the full scan could select lies in the box.
      * Merge, T-junction and nearest junction: the selected item is closer than the threshold.
      * Paths of at most `limit`: they stay within `limit` of src.
      * A computed crossing: it needs |den| > 1e-9, so rounding moves the crossing point by under 10 m on steps and
        edges of at most 400 m in total, against the 64 m margin.
    * The survivors keep the global order, so `argmin` ties fall on the same edge or node.
    * The float operations on each survivor are element-wise and unchanged.
    * `edges` is built and edited exactly as before: same entries, types and order.
  * **b. Differential test** (the new functions against the d2652a4 code, imported from `git show d2652a4`).
    * 147,200 random candidate steps, all equal in kind, integers and the bytes of every float array. Of these:
      * 108,800 on 34 Perugia states: the 4 particles at rounds 3,000, 6,000, 9,000 and 12,000 (seed 1) and 1,500,
        4,500, 7,500 and 10,500 (seed 2), and both stored final states;
      * 38,400 on 12 synthetic states with bridges and tunnels, edges over 400 m and a full node array (the M16 guard).
    * The steps are of every kind: 65,366 crossing endpoints, 18,118 splits, 17,240 merges, 5,055 T-junctions,
      17,938 new nodes, 23,483 dropped, 8,912 grade-separated and 1,459 clipped.
    * Also equal:
      * 13,170 commit sequences, compared on the full state (edges with their types, adjacency, maps, queue, rules);
      * 630 direct `split_edge` calls;
      * 12,337 `reuse` calls, and 37,011 calls each of `nearest_junction` and `_ground_dist`;
      * `live_edges`, `graph`, `copy` and the pickle bytes.
  * **c. Full replays** (final code; outputs written to scratch only).
    * Perugia seeds 1 and 2, 24,000-round cap, against the stored records:
      * all identical: graph sha256 7a97beef… / 1352f50a…, the graph itself, the chosen particle (3 / 0), forward
        passes 138,201 / 138,527, stats, rounds used 24,000 (cap hit), windows started 32 / 35, nodes, edges, parts
        fingerprint;
      * the bytes of the stored state pickle are identical too.
    * Old code (d2652a4) replays of both seeds, against the new runs: all 4 particles' node and edge counts and
      state signature agree at all 16 checkpoints and at the end. Their records equal the new ones. The old replays took
      16,004 / 16,133 s under the same load.
    * M19 Petra A0 (TNg_s0, seed 1; `m19_arms.job`, as for d2652a4): graphs, forward passes (5,614), stats, mech,
      src_edges and the A5 snapshots and log are all identical.
  * **d.** All 467 tests pass (in the main tree, after the change was applied), among them the sampler, M14, junction, hybrid and dev-look tests.
  * **Speed** (Perugia, seeds 1 / 2, against the stored d2652a4 runs).
    * Whole run: 1,600 / 1,656 s against 15,648 / 15,761 s stored, so 9.8× / 9.5×. Against the old-code replays
      under the same 6-worker load (16,004 / 16,133 s) it is 10.0× / 9.7×.
    * Rounds 23,000–24,000: about 160 s against about 1,620 s, so about 10×.
    * Rounds 0–1,000: about 1.3×.
    * Time still grows with the network, now mostly in `copy` (9 copies a round at 21,000 rounds: the SMC
      resampling and the M14 closing look-ahead) and in the garbage collector. A 4096 m run remains roughly
      quadratic, at a tenth of the cost.
    * Petra A0: 24 s against 37 s.
    * Peak memory per worker is 1.52 GB against 1.29 GB for the old code in the same harness (+18 %).
  * **c_m, A0 part** (ruling 3; final code, 6 workers loaded: the two runs, the two old-code replays and the two hybrid
    jobs of the scratch look).
    * 0.444 and 0.460 worker-h per run (wall = CPU), so about 0.45 worker-h.
    * The hybrid and measure parts are still to be measured under this code. The hybrid's step evaluation goes
      through the same `resolve_step`.
* **D1-impl. Implementation note: the training data and recipes of TNg-32, TNg-H and TNg-R (written before any
  training run; no training result exists yet).** Code: `scripts/m20_tng_data.py` (data), `scripts/m20_train_tng.py`
  with `configs/m20_tng.toml` (training), `scripts/m20_flat.py` (the TNg-R walk). Data in `data/processed/m20/tng/`
  (git-ignored); tables in `outputs/m20/tng/`.
  * **Input recipe, the same for all three backbones.**
    * FABDEM V1-2 is averaged (as the walk and the town build do) onto a 32 m grid covering the tile and its 256 m
      margin (32 × 32 cells). That surface is interpolated bilinearly onto the unchanged 4 m model grid.
    * So the model's own slope channel (unchanged `terrain_sequence.tile_layers`) is the slope of the 32 m DEM, and
      `m12_train.py` is not edited. This is how "32 m slope channel" is implemented; the elevation channel comes from
      the same 32 m surface.
    * One normalisation for all three, from the M12 recipe on the FABDEM training tiles (473 with a full DEM):
      elev_scale 5.494, slope_scale 0.0643 (GLO-30: 6.920 / 0.2009).
    * Water and structure labels of the existing tiles are the M12 arrays.
  * **"The existing 525 training tiles"** is read as the M12 development tiles with a DEM (train 473, val 12,
    val_t 40: the M18 GLO-30 build). Their elevation is now FABDEM (all 525 fully valid).
    * The 212 Japanese training tiles keep their M12 arrays (no DEM), exactly as in TNg. Training lists are therefore
      685 tiles for TNg-32, like TNg.
    * Validation and model selection are unchanged (M12 val + val_t NLL, 59 tiles). dev-H is never used for
      selection.
  * **Training recipe.** `m12_train.py` is run unchanged (as M18 did) with the TN configuration (checked equal to
    `configs/m6_roads.toml`). The wrapper replaces three things:
    * the data loader;
    * `make_samples`, verbatim plus one key `w` (checked identical otherwise on 12 tile × symmetry cases);
    * `pop_nll` multiplied by `w` when present.
  * **Loss weights (D1).**
    * Each training decision gets the weight of the D3 slope class (0–5 / 5–10 / 10–20 / 20–30 / > 30 %, FABDEM 32 m,
      the cell under the current node).
    * w_c = f_c^−½ / Σ f_c^½, where f_c is the share of the backbone's own training nodes with a DEM in class c. The
      mean weight over those decisions is 1.
    * Decisions without a DEM (Japan) get weight 1. Validation NLL is unweighted.
    * TNg-32: shares 0.728 / 0.151 / 0.085 / 0.024 / 0.012, weights 0.65 / 1.43 / 1.91 / 3.61 / 5.02.
    * TNg-H: shares 0.455 / 0.156 / 0.213 / 0.110 / 0.067, weights 0.70 / 1.20 / 1.02 / 1.42 / 1.83.
    * Tile repeats: none. Every tile and window appears once per epoch, so the cap is 1.
  * **TNg-H windows (built).**
    * 26 train-H settlements; the 514 kept windows of the town build (≥ 70 % inside the polygon or, for cities, the
      D4d core; FABDEM and GLO-30 valid).
    * 20 windows without a vehicular edge are dropped (D1), leaving **494**.
    * Window networks are the town build's `graph` (the training build). Structure labels follow the M12 rule, with
      the water crossing tested on the 4 m water raster rather than the polygons (approximation).
  * **Street-km per slope class** (FABDEM 32 m class under the edge midpoint):

    | Set | Tiles / windows | 0–5 | 5–10 | 10–20 | 20–30 | > 30 | no DEM | Total |
    |---|---|---|---|---|---|---|---|---|
    | Existing training tiles (TNg-32) | 685 | 1,303.4 | 266.5 | 149.0 | 40.8 | 21.2 | 1,235.6 | 3,016.5 |
    | Added train-H windows | 494 | 169.4 | 229.2 | 515.5 | 298.8 | 185.3 | 0 | 1,398.2 |

  * **Region cap (≤ 40 % of steep street-km, steep = ≥ 20 %).**
    * Existing tiles are counted as R1 (Spain), R5 (US) and R3 (Japan, no DEM).
    * TNg-H: 546.1 km steep. Shares: R2 0.347, R1 0.303, R4 0.216, R5 0.096, R3 0.038. The cap holds without any
      intervention.
    * TNg-32 alone is 85 % R5 (Los Angeles), as the D1 framing says. It is the unchanged control, so the cap does not
      apply to it.
  * **Learning curve.**
    * Settlements are ordered by sha256("m20-D1-learning-curve" + id). The first ⌈p · 26⌉ are taken.
    * 25 %: 7 settlements, 155 windows, 428.3 km.
    * 50 %: 13 settlements, 246 windows, 702.1 km.
    * 100 %: TNg-H seed 0 itself.
    * Seed 0 for each.
  * **TNg-R selection rule (fixed here, before the flat walk and before any training result).**
    * **Pool:** the train-H list only (`lists/train.csv.gz`, R1–R4), taken in list order (rank) within each
      region × size stratum.
    * **Flatness:** a settlement qualifies if its built-up-weighted median slope (`m20_walk.terrain_one`, FABDEM 32 m)
      is under 6 %.
      * Terrain values already in `train_terrain.csv` are reused.
      * New evaluations use the same function and go to `train_flat_terrain.csv`.
    * **Gate:** the unchanged completeness gate (`m20_walk.osm_gate`) at the pinned snapshot, with the osm_base
      freshness check. A gate failure is final.
    * **Block cap:** at most 2 settlements per 1° block in the train split, counting the train-H settlements.
    * **Build:** the unchanged town build (`m20_towns` osm / site / real, split train), then the same window rules as
      TNg-H (windows without a vehicular edge dropped).
    * **Strata and targets:** the TNg-H strata, each with its TNg-H added street-km as the target:
      * R1 city 236.4, R1 town 234.5;
      * R2 city 412.9, R2 town 87.3;
      * R3 city 62.5;
      * R4 city 184.2, R4 town 180.4;
      * R3 town 0.
    * **Matching:**
      * Strata are visited round robin (sorted). Each takes its next qualifying candidate until its added km reaches
        the target.
      * The last settlement of a stratum contributes only the windows needed, in the order
        sha256("m20-D1-TNgR" + window id), so each stratum overshoots by less than one window.
      * A stratum that runs out of candidates passes its remaining km to the other size of the same region. Failing
        that, the shortfall is reported.
    * The counts actually obtained are appended to this note as built, before any training result is read.
* **F4d. A third Overpass instance for the TNg-R flat walk (implementation, 28 Nov).** overpass-api.de answered
  town-sized queries with HTTP 502 for hours and kumi.systems is stale (osm_base 2026-06-01, rejected by F4b).
  `maps.mail.ru/osm/tools/overpass` is current (osm_base 2026-11-28) and serves attic data: the same
  `[date:"2026-11-27T00:00:00Z"]` highway query around Perugia returned identical way ids (208) from it and from
  overpass-api.de. `scripts/m20_flat.py` inserts it second in the in-process server list (frozen `m20_walk.py`
  unchanged). The F4b freshness check still applies to every response; the walk resumed from its cache (no
  response re-queried, no selection changed). Responses record their endpoint.
* **D1-impl, TNg-R data (recorded before any TNg-R training).** The flat walk (rule as logged; F4d server) filled every
  stratum: R1 2 cities + 5 towns, R2 3 + 2, R3 1 city, R4 2 + 6 (21 settlements, weighted median slope < 6 %).
  354 windows kept, 22 dropped (no vehicular edge).

  | Set | 0–5 | 5–10 | 10–20 | 20–30 | > 30 | No DEM | Total km | Windows |
  |---|---|---|---|---|---|---|---|---|
  | Existing tiles | 1,303.4 | 266.5 | 149.0 | 40.8 | 21.2 | 1,235.6 | 3,016.5 | 685 |
  | Added, TNg-H | 169.4 | 229.2 | 515.5 | 298.8 | 185.3 | 0 | 1,398.2 | 494 |
  | Added, TNg-R | 1,158.8 | 151.6 | 89.0 | 16.0 | 4.6 | 0 | 1,419.9 | 354 |

  * Added km per region, H / R: R1 470.9 / 479.0, R2 500.2 / 505.9, R3 62.5 / 63.3, R4 364.6 / 371.8 (matched).
  * Steep (≥ 20 %) km and region shares: TNg-H 546.1 (R1 .30, R2 .35, R3 .04, R4 .22, R5 .10); TNg-R 82.6 (R5 .64).
* **F7. TNg-H freeze rule, condition 1 (dev-H NLL per slope class; `scripts/m20_tng_devnll.py`, best checkpoints;
  archived in `configs/m20_pool/tng/`).** Mean pop NLL per decision on the 391 windows of the 21 reference units:

  | Run | 0–5 | 5–10 | 10–20 | 20–30 | > 30 |
  |---|---|---|---|---|---|
  | TNg-32 s0 / s1 / s2 | 1.081 / 1.094 / 1.050 | 1.067 / 1.092 / 1.053 | 1.084 / 1.109 / 1.057 | 1.120 / 1.172 / 1.083 | 1.645 / 1.772 / 1.505 |
  | TNg-R s0 / s1 / s2 | 0.720 / 0.753 / 0.749 | 0.746 / 0.784 / 0.786 | 0.767 / 0.797 / 0.807 | 0.839 / 0.882 / 0.874 | 1.219 / 1.363 / 1.363 |
  | TNg-H s0 / s1 / s2 | 0.732 / 0.761 / 0.770 | 0.652 / 0.667 / 0.659 | 0.594 / 0.592 / 0.600 | 0.583 / 0.574 / 0.586 | 0.817 / 0.774 / 0.753 |

  * Seeds paired by index: TNg-H is below both TNg-32 and TNg-R on 20–30 % and > 30 % in 3 of 3 seeds. **Condition 1
    is met.**
  * Descriptive: on 0–5 % land TNg-R is as good as TNg-H (0.72–0.75 vs 0.73–0.77). The flat-land gain over TNg-32
    comes from in-domain town windows, not from slope; the steep-land gain is specific to the hill data.
  * Condition 2 (sampler realism on dev-H) is pending; TNg-H is not frozen until it is met.
* **D1-impl, condition 2 protocol (fixed before any generated network of a compared backbone exists or is seen).**
  Code: `scripts/m20_tng_cond2.py`; outputs `outputs/m20/tng/cond2/` (archived in `configs/m20_pool/tng/cond2/`).
  * **Generation unit: the 391 dev windows** (512 m, 256 m margin) of the 21 reference units, the condition-1 unit.
    Reason: the cheapest faithful option. A window takes about 2 s on one CPU thread against ≥ 25 min for a 4096 m
    domain (D4d/D4e), so 3 samples × 9 backbones fit in about 3 h of 2 processes. Real and generated are measured on
    the identical footprint. Limitation, stated: tile mode cannot test whole-town connectivity; condition 2's metrics
    are per-class shares and densities, which windows measure.
  * **Sampler, identical for all 9 backbones.**
    * The M14 tile sampler (`m14_sampler.sample_net`), NA-SMC as `methods.method("NA-SMC")`: network potentials
      `configs/m13_potentials/TN.json`, the M14 λ_dead / λ_island, 4 particles. Plus M17 F1 + F4 (junction reuse 15 m,
      degree prior 1.0; `m18_joint_round.F1F4`). No terrain potentials (tm_* empty; asserted), so not J's λ_dead 0.64
      either. Reason: the literal D1 text; J's λ was fitted jointly with the potentials.
    * All windows of a unit run as one `sample_net` call (batched tiles, as M18/M19 tile mode), in `towns_dev.pkl`
      order. CPU, 1 torch thread, ≤ 2 processes. Reason: the CPU limit beside the dev-H look.
    * The model sees its own trained input (the FABDEM-32 m dev window npz, `crop_tiles`). Reason: the recipe all three
      were trained and NLL-scored on.
    * The rules see the town build's 4 m GLO-30 window tile (`windows/<wid>.npz`), the dev-H generator's terrain.
      Reason: the sampler stays the dev-H sampler; only the backbone changes.
  * **Backbones and samples.**
    * All 9 `best.pt` (TNg-32, TNg-H and TNg-R, seeds 0–2), paired by seed index as in condition 1: TNg-H s_k against
      TNg-32 s_k.
    * Inference seeds 1, 2 and 3 for every backbone: 3 samples per window, 567 jobs (backbone × unit × seed).
      Reason: town values pool about 19 windows, and 3 samples give 63 generated values per backbone seed for the
      distance, at about 3 h.
    * TNg-R is reported descriptively only. The rule compares TNg-H with TNg-32 (D1 text).
  * **Measure: the frozen D3 code** (`urbanmorph.metrics.hilltown`).
    * Geometry and grade: convention geometry, 10 m pieces, grade on FABDEM 32 m.
    * Unit: the D3 window unit, `m20_towns.hill_field(real, w)` (the 512 m square minus water).
    * Per window and class, the code sums land, street km, graded km, km above 15 % grade and contour-index-weighted
      km. A unit's value is the sum over its windows, so it uses the `unit_metrics` formulas on the window footprint.
      `check` reproduces `unit_metrics` per window (max difference 7e-16).
    * Real = the real window networks (`native`, the suite's input).
    * Class groups: "10–30 %" = 10–20 and 20–30 pooled by length; "> 30 %"; flat 0–5 and 5–10 separately.
  * **Definedness (D3 cells).**
    * A town enters a group if its footprint has ≥ 0.05 km² of class land, and for share_gt15 and contour index also
      ≥ 1 km of real street.
    * Real-only counts (computed before any generation): 10–30 %: 21 towns; > 30 %: 20; 0–5 %: 14; 5–10 %: 19.
    * Missing-cell rule (D3): a generated sample with under 1 km in a defined cell takes the worst value, the end of
      [0, 1] farthest from the real median. These cells are counted and reported.
  * **Distance, "closer to the real distribution": Wasserstein-1.**
    * Between the real town values (defined towns, equal weight) and the generated (town, sample) values on the same
      towns (each town equally weighted).
    * Reason: W1 compares the whole distribution (location and spread) in the metric's own units, with no tuning. A
      difference of medians would ignore spread.
    * The paired per-town mean absolute error is reported descriptively.
  * **Flat-land density check.**
    * A generated town's density is its mean over the 3 samples.
    * Per class (0–5, 5–10), the check passes if |mean over towns of generated − mean over towns of real| ≤ the
      between-city SD of real.
    * The SD is the sample SD (ddof 1) of the real town densities, over the defined real towns, on the same footprint.
      Reason: the SD is a mean-scale spread; the footprint matches the generated one.
  * **Decision.**
    * Backbone seed k passes if all of these hold:
      * TNg-H s_k's W1 is strictly below TNg-32 s_k's on all four of share_gt15 and contour index × 10–30 % and
        > 30 % (D1 names both metrics on both groups);
      * TNg-H s_k's density is within 1 SD on both flat classes.
    * **Condition 2 is met if at least 2 of 3 seeds pass** (mirrors condition 1). If not, TNg-H is dropped (D1).
  * **Disclosure.**
    * One timing run used M18 TNg_s0, which is not a compared backbone: DUC_19289, 14 windows, 30 s. Its networks were
      deleted unread; only the seconds were printed.
    * The look's outputs (`outputs/m20/devlook/`), hold-H, study-H, the M12 test split and the M15 held-out metros are
      not opened.
* **F7b. TNg-H learning curve (D1; one seed each, nested 25 / 50 / 100 % of the added towns; dev-H NLL).**

  | Added hill data | 0–5 | 5–10 | 10–20 | 20–30 | > 30 |
  |---|---|---|---|---|---|
  | 0 % (TNg-32 s0) | 1.081 | 1.067 | 1.084 | 1.120 | 1.645 |
  | 25 % (7 towns) | 0.904 | 0.819 | 0.759 | 0.734 | 1.209 |
  | 50 % (13 towns) | 0.843 | 0.745 | 0.679 | 0.662 | 1.039 |
  | 100 % (26 towns, TNg-H s0) | 0.732 | 0.652 | 0.594 | 0.583 | 0.817 |

  * NLL is still falling at 100 % in every class (on > 30 %: −0.22 from 50 % to 100 %). By D1's reading, more hill
    data would help; the 26-town set is not saturated. Reported as a limitation and a direction, not acted on in M20.
* **F8. TNg-H freeze rule, condition 2: NOT MET (0 of 3 seeds). By D1, TNg-H is dropped.**
  * Protocol: the D1-impl condition 2 protocol, commit 2bc20b1, as fixed. Code `scripts/m20_tng_cond2.py`; archived in
    `configs/m20_pool/tng/cond2/`.
  * The run: 567 jobs, 391 windows × 9 backbones × inference seeds 1–3. 16,912 job-s; 2.36 h wall on 2 CPU processes
    (1 thread each).
  * Wasserstein-1 to the real town-level distribution (lower is closer). Real n: 21 towns on 10–30 %, 20 on > 30 %.
    Density in km/km² of class land, with (generated − real) / between-city SD in brackets. Real density: 0–5 % mean
    14.20, SD 4.00; 5–10 % mean 15.40, SD 5.15.

    | Run | share > 15 %, 10–30 | CI, 10–30 | share > 15 %, > 30 | CI, > 30 | Density 0–5 | Density 5–10 |
    |---|---|---|---|---|---|---|
    | TNg-32 s0 | 0.046 | 0.032 | 0.090 | 0.074 | 8.20 (−1.50) | 9.33 (−1.18) |
    | TNg-32 s1 | 0.038 | 0.024 | 0.096 | 0.082 | 9.64 (−1.14) | 11.12 (−0.83) |
    | TNg-32 s2 | 0.050 | 0.036 | 0.096 | 0.082 | 8.78 (−1.35) | 10.24 (−1.00) |
    | TNg-H s0 | 0.084 | 0.066 | 0.143 | 0.114 | 8.67 (−1.38) | 8.99 (−1.24) |
    | TNg-H s1 | 0.074 | 0.059 | 0.142 | 0.113 | 8.57 (−1.41) | 8.69 (−1.30) |
    | TNg-H s2 | 0.079 | 0.060 | 0.135 | 0.105 | 9.07 (−1.28) | 10.14 (−1.02) |
    | TNg-R s0 (descriptive) | 0.085 | 0.057 | 0.105 | 0.093 | 8.75 (−1.36) | 10.13 (−1.02) |
    | TNg-R s1 (descriptive) | 0.071 | 0.039 | 0.115 | 0.092 | 7.90 (−1.57) | 8.56 (−1.33) |
    | TNg-R s2 (descriptive) | 0.076 | 0.046 | 0.145 | 0.128 | 6.48 (−1.93) | 7.18 (−1.59) |

  * **The rule.**
    * In every seed, TNg-H is farther from real than TNg-32 on all four shape cells. That is 12 of 12 comparisons
      lost, so the shape part fails.
    * Its flat density is more than 1 SD below real on both classes in every seed, so the density part fails too.
    * Seeds passing: 0 of 3. **Condition 2 is not met. TNg-H is dropped (D1)**, although it met condition 1 (F7).
  * **Direction** (generated median against real median).
    * **Share of length above 15 %, generated is too gentle.**
      * 10–30 %: TNg-H 0.118–0.122, TNg-32 0.131–0.141, real 0.179.
      * > 30 %: TNg-H 0.150–0.162, TNg-32 0.201–0.209, real 0.305.
    * **Contour index, generated hugs the contours too much** (CI = |cos| to the fall line).
      * 10–30 %: TNg-H 0.43–0.44, TNg-32 0.45–0.47, real 0.465.
      * > 30 %: TNg-H 0.21, TNg-32 0.24–0.26, real 0.305.
    * Real steep-land streets climb more directly than any generator does. TNg-H is the most contour-bound and the
      gentlest of the three.
  * **Robustness (descriptive, `sensitivity_drop_worst.json`).**
    * The D3 missing-cell rule gave TNg-H 1–3 worst cells per group out of 60–63 values, against 0–2 for TNg-32.
      Most are DUC_58086 on 10–30 % land, with 0.4–0.9 km against ≥ 1 km required.
    * Dropping those cells, or using their raw values, leaves all 12 comparisons lost.
    * The paired per-town MAE also favours TNg-32 in every cell and seed (`report.json`).
  * **Surprising, for D6 and M21 (descriptive; it does not change the verdict).**
    1. **The flat-density part fails for every backbone**, TNg-32 and TNg-R included. In this window-mode sampler,
       all 9 build about 55–65 % of real density in every slope class. Mean density across backbones:
       * 0–5 %: 6.5–9.6 against 14.2;
       * > 30 %: 3.9–6.9 against 9.2.

       This is the opposite of the whole-town excess (about 3× flat density at Petra, M19 framing). It looks like a
       property of the tile sampler on these windows (each window starts empty, with no border continuity), not of
       the backbones. So 2b had little power to separate them. The pre-registered rule is applied as written.
    2. **Condition 1 and condition 2 disagree.** TNg-H's large dev-H NLL gain on steep land (F7: 0.75–0.82 against
       1.51–1.77 on > 30 %) does not carry over to the sampler. Under NA-SMC + F1 + F4 it produces gentler,
       more contour-following steep streets than TNg-32, farther from real.
       * A plausible mechanism, not tested: on steep land the network potentials, the grade rules and the
         4-particle selection act on the proposals. TNg-H's sharper proposals may make those terms favour gentle
         continuations more often.
    3. TNg-R (descriptive) sits between the other two on > 30 % land and is closest to TNg-32 on contour index
       10–30 %. Its flat density is the lowest.
  * **Consequence (D1):** TNg-H is not frozen. The frozen TNg (M18 TNg_s0, J) stays the backbone for D4 and hold-H.
    The TNg-H learning-curve runs (TNgH25_s0, TNgH50_s0) and the TNg-H checkpoints are kept as records only.
* **D4e ruling 2, addendum: an output-identical speed-up of the hybrid (H1 / H2), under the same acceptance rules
  (the commit carrying this entry).** The sampler speed-up (2d330f8) left H2 untouched: on the Perugia scratch (seed 1)
  H12 took 10,690 s under d2652a4 and 14,467 s under 2d330f8, against 42 s for H1.
  * **a. Profile** (cProfile, Perugia UC_2859 seed 1, H2 from the post-H1 state, code of 2d330f8).
    * First 400 s of H2: `Analysis` (the steep-run detection re-run after every change) 99 %; inside it
      `_touches` (does a run hold a hairpin window?) 89 %: every run was tested against every hairpin window of the
      network, piece by piece (29.6 M `_seg_dist` calls in 400 s).
    * After that fix, a whole-H2 profile: `Analysis` 81 % (`strokes` 41 %, window grades 20 %, hairpin windows 5 %);
      `State.vadj` / `State.edges` 15 % (per-edge Python dict lookups).
  * **The change** (`scripts/m20_hybrid.py` only; no frozen file, `generate.py` and `junction_reuse.py` untouched).
    * `_touches`: an optional box pre-filter (`window_boxes`): a window whose box, widened by tol + 1 m, misses the
      stretch's box is skipped; the survivors are tested by the old code. Windows with a non-finite vertex are never
      skipped.
    * `hairpin_windows`: per-polyline results cached by the polyline's bytes (a pure function of the polyline).
    * `window_grades_batched` replaces `hilltown.window_grades` inside `Analysis` (hilltown is not edited): the same
      polylines, arc positions, clipped windows and `np.interp` calls; the elementwise bilinear `Terrain.sample` runs once
      over all window ends; results written back polyline by polyline; per-polyline values cached on the field `F`
      under (window, vertex bytes, edge directions, piece counts).
    * `strokes_fast` replaces `network_outcomes.strokes` inside `Analysis`: the deflection of every candidate pair is
      vectorised; a node is decided from those values only if all are finite, more than 1e-4 deg from the 30 deg
      threshold and its candidates are more than 1e-4 deg apart (vectorised and scalar values differ by under 2e-6 deg);
      any other node runs the original scalar code. The pairing and the path walk are verbatim.
    * `Analysis` skips strokes with no piece above min(cap, force) (they yield no run); `merged_stretches` is not
      called for a threshold no piece exceeds.
    * `h2` reuses an `Analysis` when its state is unchanged: after a kept run or a failed placement (`self.st` is not
      replaced) and after stairs (the state `joined` analysed is adopted unedited). After a forced placement or a
      switchback it is recomputed, as before.
    * `_same_kept`: one KD-tree per length of `kept_mids` (append-only) instead of one per call.
    * `State.edges` / `State.vadj`: the kinds / raised lookups vectorised (`_dict_at`); the same edges, in the same order,
      added to the same sets.
  * **Why the output cannot change.** Every pre-filter is conservative (a vertex within tol of a piece lies in the piece's
    box + tol; a skipped stroke has no steep piece); caches hold pure functions of their keys; batched arithmetic is
    elementwise and identical; reused analyses are of byte-identical states; set insertion order is kept.
  * **b. Differential test** (working tree against `git show 2d330f8:scripts/m20_hybrid.py`; all equal in kind, ints and
    float bytes), on 28 Perugia states: seeds 1 and 2, each the A0 state, the post-H1 state and 12 states taken during
    H2 (every third analysis):
    * `Analysis` (pieces' window grades, every run and forced stretch: path with element types, arc positions, pieces,
      lengths, grade, midpoints, apex flag; `drivable`, `short_ramp`), cold and warm caches: 28 × 2;
    * `window_grades_batched` against `hilltown.window_grades` on the vehicular, pedestrian and whole views: 84;
    * `hairpin_windows`, cold and warm: 56; `strokes_fast` against `network_outcomes.strokes` on the vehicular and whole
      views: 56, plus 6,000 synthetic stars and rings with deflections at 30 deg ± 1e-15…1e-7 and exact / near ties;
    * `State.edges` and `State.vadj` (set iteration order included): 28;
    * `_touches`: 228,000 calls (224,000 on the real states' windows, one in ten with the full window list, the rest
      with random subsets; stretches = random runs of real pieces or random segments near windows; 30 % true), plus
      4,000 synthetic with NaN windows.
  * **c. Full replays** (`hybrid_job`, outputs to scratch only), Perugia seeds 1 and 2 from the stored A0 states:
    * s01 against the stored d2652a4 run and the 2d330f8 re-run (which equal each other): the hybrid record (arms'
      graphs, km, logs, events, unit logs, steep_left; timing fields seconds / cpu_s / maxrss_mb and the router's own
      clock `router_s` removed) sha256 3ce0d7dc…, the snapshot pickle bytes c8fe6528… and the sealed log bytes
      b2bd1b0d… are identical.
    * s02 against the 2d330f8 re-run: identical in the same terms: hybrid record 7924f576…, snapshot pickle bytes
      9ac8810e…, sealed log bytes a977ff0b….
    * M19 Petra (TNg_s0, seed 1; the A0 replays bit for bit): `run_hybrid` old and new give identical graphs, kinds,
      33 snapshots, logs, km, gross and final state pickle.
  * **d.** All 467 tests pass.
  * **Speed** (Perugia, 2 of the machine's processes while the dev-H look's 6 workers and MPS training run).
    * s01: H2 266 s against 10,649 s (d2652a4 run) and 14,428 s (2d330f8 re-run): 40× / 54×. Whole hybrid job
      (H1 arm + H12 arm) 385 s against 10,780 / 14,567 s: 28× / 38×.
    * s02: H2 516 s against 35,873 s (2d330f8 re-run): 70×. Whole job 634 s against 36,016 s: 57×.
    * H1 is unchanged (57 s here, 39–42 s in the reference runs: load and core placement, not code; the profile of the
      unchanged code also showed 58 s).
    * Peak memory per worker 0.75 GB (reference runs 0.95–1.16 GB).
  * **c_m, hybrid part** (ruling 3): 0.11 and 0.17 worker-h per run (s01 / s02, wall = CPU), so about 0.14 worker-h.
* **D4e ruling 3 applied: R fixed (29 Nov, before seed block 5; no outcome field of any dev-H run read).**
  * c_m, measured on the Perugia scratch under the final code (2d330f8 sampler, 04b59d1 hybrid) with the machine
    loaded: A0 0.444 / 0.460 worker-h (seeds 1 / 2; 2d330f8 replays), hybrid 0.077 / 0.126 (04b59d1 replay, both arms),
    measure 0.011 / 0.009. **c_m = 0.452 + 0.102 + 0.010 = 0.56 worker-h per run.**
  * W = hours from launch (28 Nov 06:26:42Z) to 6 Dec 12:00 KST = 188.6 h; 6 W = 1,131 worker-h.
  * R = max{r ∈ {24, 16, 12, 8, 6, 4} : 21 · r · c_m ≤ 6 W} = **24** (21 · 24 · 0.56 = 282). Hold-H uses R = 24.
  * Disclosure: seed blocks 1–4 (A0) were launched before R was fixed, because R ≥ 4 under every outcome of the rule and
    seed-major order makes those blocks part of any R. No outcome field was read; only process lines were watched.
  * The hybrid stage of blocks 1–4 began on the pre-04b59d1 hybrid from a clean HEAD worktree (2 runs finished) and
    continues on 04b59d1. Output identity across the two versions is verified (04b59d1 entry; operator replay of
    Perugia s1–s2: records, snapshots and sealed logs byte-identical).
  * Projected remaining look: A0 420 runs + hybrid 502 + measure 504 ≈ 245 worker-h ≈ 41 h on 6 workers.

## 2026-11-29

* **D5. Strategic review (29 Nov). All five members reviewed while the dev-H look runs, before any look outcome is read.**
  * **Read:**
    * this log in full;
    * M18 D13–D14 and F27–F28 (`scripts/m18_joint_round.py` `fit_delta`);
    * M19 F4–F6 and `docs/M20_PLAN.md`;
    * `scripts/m20_kaist_maps.py` and `scripts/m20_kaist_wholetown.py`;
    * `configs/m20_pool/tng/cond2/report.md`;
    * the figures `tngh_vs_old_vs_real`, `tngh_random_windows`, `cond2_density_by_slope`, `tng_devnll_by_slope`, `tngh_learning_curve`, `gate_adversarial_perugia`, `kaist_tng_models` and `kaist_wholetown_preview`.
  * **Not read and not computed:**
    * anything under `outputs/m20/devlook/` (D4e ruling 5);
    * the Perugia scratch km disclosed in D4e. D4e said no ruling uses them, and none here does.
    * No run was started for this review.
  * **Facts.**
    1. **The look.**
       * About 240 of 504 A0 runs and 190 of 504 hybrid runs are done.
       * It should finish on 30 Nov in the afternoon KST, well inside W: 282 of 1,131 worker-h.
       * Only process lines have been watched.
    2. **KAIST, an exploratory whole-town run.**
       * KAIST is not a study unit, and the guard passed.
       * The code path is the look's own: `m20_devlook.a0_job` and `hybrid_job`, with δ = none.

       | | Real | A0 (J, δ = 0), seed 1 |
       |---|---|---|
       | 4096 m domain | 173 km vehicular (service excluded) | 535 km (3.1×); 20 of 64 windows started; round cap hit |
       | 2 km KAIST square (4.19 km²) | 16.1 km vehicular (3.8 km/km²); with ~41 km of service roads, 13.6 km/km² | 160.7 km (38 km/km²): 2.8× real with service roads, 10× vehicular only |
       | Hybrid, seed 1 (domain) | | +151 vehicular connectors; 445 steep runs typed as stairs or stepped ramps |

       * **Texture.**
         * Tangled, maze-like streets on the forested ridges of the centre and west.
         * Orderly, grid-like fabric only on the flat north-west.
         * 44 windows never started, so most of the flat east and south is empty.
    3. **Earlier density evidence (none of it from the look).**

       | Source | Mode | Generated against real |
       |---|---|---|
       | M18 F27, Petra 0–10 % land, same model and site | tile / whole-town (off) | 10.9 / 41.9 km/km² against 15.6 |
       | M18 F27, Petra, D12 potentials on | whole-town | 46.4 against 15.6 (3.0×) |
       | M18 F28, D14 δ cross-fitted | whole-town | Machu Picchu densities matched (9.4 / 6.6 / 3.9 against 12.5 / 7.1 / 3.6). The largest piece fell 0.94 → 0.22 at Machu Picchu and 0.98 → 0.58 at Petra. Petra flat land was still 26.2 / 23.4 against 15.7 / 15.1 |
       | M20 F8, 391 dev-H windows | tile (cond2 sampler, no J) | all 9 backbones build 55–65 % of real density in every class |
       | KAIST | whole-town, J, δ = 0 | as above |

    4. **What the record already says about density.**
       * **D4 declares the primary arm as A0 + H3 + H1 + H2**, with P1a = hybrid − (A0 + H3).
         * H3 is a whole-town density calibration, "fitted to M1 only".
         * "Post-hoc pruning or a change inside growth are both allowed."
         * Its design was due in D4b, after the look.
       * **D4d choice 1 (δ = 0) and the estimand in D4e ruling 6 govern the look.** D4d ruling 7 calls the look's contrast "a proxy for P1a".
       * **Tension in the record.** D3 says no method is refitted on dev-H M1 after the freeze. D4 fits H3 to M1 after the dev-H look.
       * **M18 F28.** J's length weights for the steep classes reached their clip (−3) in a tile-mode fit, a mode that under-builds. D14's δ was the whole-town compensation, and D4d choice 1 removed it.
    5. **The GHSL city mask** exists for every town but only crops the measurements. Nothing in the generator knows about land use, forest or the settlement's extent.
  * **Reviews.**
    * **Statistics (S).**
      * **The look.**
        * Leave it untouched. Its two jobs, the variance for N and the run logs for D4b, still stand.
        * But it pilots H1 + H2 on a fabric that hold-H will not use unless H3 is the identity. N_look is therefore a proxy for a different base.
        * A sparser base may make H1's effect both larger and more variable. S asks for a second, conservative variance estimate on train-H under the final H3, with N taken as the larger of the two.
      * **Design H3 now, not after the look.**
        * Choosing H3 after seeing the look's M1 is the main forking path left before hold-H. Committing H3's design before unsealing removes it.
        * Fitting on train-H resolves the D3/D4 tension. S strongly supports both.
      * **The density guard.**
        * From Petra and KAIST alone (no look data), A0 (J, δ = 0) is plausibly at least 2.5× real density.
        * On the log scale, with a real between-town SD of about 0.3 (F8), that is |z| of roughly 3–4, outside the ±2 guard.
        * With H3 = identity, the primary would probably fail on the guard for reasons unrelated to H1/H2. That is no reason to change the guard; it is the reason H3 exists.
      * **Remedies.**
        * S prefers post-hoc pruning on statistical grounds. It keeps A0's sample path, so A0 runs once and every H3 variant is a cheap, paired, deterministic transform.
        * Against δ: F28 shows on two sites that it trades density for fragmentation. Fragmentation feeds H1 and inflates P1a for the wrong reason.
        * Against choosing among H3 candidates on any train-H outcome beyond M1, which would import forking paths. One H3, chosen a priori, with one scalar fitted on train-H M1.
      * **Results so far.**
        * Gate 1 is weak evidence. A KS p of 1.000 on 21 dependent leave-one-out composites means the test has no resolution, and a wide robust-z envelope passes real towns easily.
        * Gate 2 is the informative test, and it passed only 2 of 4 cases.
        * F7 and F8 are clean pre-registered applications. F8's flat-density part had little power, since every backbone failed it.
        * F7b uses one seed per point.
      * **Novelty.**
        * The protocol is unusual in procedural modelling: a beacon salt with fallback, spatial blocks, a CONSORT flow, a sealed look, an intersection–union test and a pre-registered metric audit.
        * It is the strongest asset for a CEUS, EPB-B or GIScience paper. It is not a statistical novelty.
    * **Urban morphology (U).**
      * **KAIST.**
        * It is neither a hill town nor a fair density benchmark: a campus and research park, mostly `service` roads, in a valley between forested hills.
        * It still shows the failure plainly: the generator fills the forest.
        * Real hill towns build on only part of their steep land; the rest is forest, terraces or pasture. A generator that sees terrain only can at best spread the class-average density over all steep land. That is the wrong spatial pattern even when M1 matches.
      * **Mask gating.**
        * This is the Parish & Müller (2001) setting: developable land is an outside input (zoning, protection).
        * It is legitimate and necessary for planners and level designers. U wants it in the primary.
      * **Usage pruning.**
        * Usage-driven networks have precedent: Weber et al. 2009 and Beneš et al. 2014 (traffic-driven growth), Yerra & Levinson 2005 (disinvestment), and Tero et al. 2010 (flow-reinforced pruning).
        * But low-betweenness streets are the residential fabric. Pruning by usage keeps the arterial skeleton and removes local streets and dead ends (real towns have 2.2 per km).
        * It is the right tool for a hierarchy (arterial and local classes) and the wrong tool for density. U places it in M21.
      * **Realism against drivability (blocks claims, not M20).**
        * In F8 (window mode), real steep-land streets climb more directly than any generator. On > 30 % land the share of length above 15 % grade is 0.305 for real towns and 0.15–0.21 for the generators.
        * H2 makes streets gentler still.
        * Paper 2 must claim drivable networks at realistic density, never "more realistic grades".
        * D4's over-adaptation note (M2 z < −2) will probably fire. That sign is expected, and it is reported.
      * **Request.**
        * A descriptive spatial-pattern diagnostic, declared now.
        * Per class: density inside GHS-BUILT-S cells with built share ≥ 0.2 (100 m) and outside them, for real towns and every arm.
        * This judges a terrain-only H3 on its spatial pattern, not only on averages.
    * **Graphics / procedural (G).**
      * **Mechanism, from the record alone.** Three causes compound:
        1. J's steep-class length weights sit at the clip. They were fitted in tile mode and are now uncompensated (δ = 0).
        2. Whole-town growth has no boundary loss.
           * In tile mode, streets that leave the window die: 0.55–0.65× real, and at Petra 10.9 against 41.9 km/km² for the same model and site (F27).
           * In whole-town mode they continue, so growth is self-sustaining (supercritical) and stops only at the round cap.
        3. The cap spends its rounds densifying windows already started instead of starting new ones: KAIST 20 of 64; Perugia 32 and 35 of 64 in D4e's process fields.
        * Over-density and truncation are one pathology.
      * **Proposal: H3 as a local density gate inside growth.**
        * It is a new commit rule, of the same class as the water and crossing rules.
        * An extension step (a new node, not a merge, T-junction or crossing) is dropped if the generated length within 128 m of its endpoint, per km² of land in that disc, exceeds κ · ρ_c. Here ρ_c is the real train-H density of the endpoint's slope class.
        * Closures are never gated, so loops still form. An extension ending within 30 m of a node of another component is never gated, so pieces can still join.
        * What it achieves:
          * it stops the maze before it forms;
          * it frees rounds, so more windows start, which answers U's D4e truncation concern without touching the cap;
          * it keeps connectivity by construction, because growth only adds;
          * it consumes no random numbers, and at κ = ∞ it is bit-identical to A0.
        * Discs rather than window boxes avoid density seams every 512 m.
      * **Against pruning as H3.**
        * Pruning cannot start the 44 KAIST windows that never started.
        * Removing two thirds of a maze leaves its skeleton, so the form stays tortuous.
      * **Honest limit.**
        * The gate fixes the amount of street, not its form. Contour-hugging mazes on ridges are a form failure, from J's terrain potentials and the backbone.
        * G asks that the KAIST texture (M7, junction spacing, face-area p10) be shown before and after H3, descriptively.
      * **The hybrid at KAIST.**
        * 445 stair conversions in one domain is a red flag: H2 converts the base's fall-line streets wholesale.
        * G expects the count to fall with H3. Stairs per km² must be shown per class against the real steps layer (descriptive, D4).
      * **Novelty.**
        * H1 and H2 alone are Galin 2010/2011-style post-processing. Typing stairs with a drivability guarantee is a practical contribution, not a TOG one.
        * Without the perceptual study and the Emilien-style baseline, no graphics venue is realistic.
    * **ML (M).**
      * **F7 and F8: the gap between NLL and generation is not new.**
        * Likelihood does not predict sample quality (Theis, van den Oord & Bethge 2016).
        * Training on real prefixes hides exposure bias (Bengio et al. 2015; Ranzato et al. 2016).
        * Decoding that chases likelihood degenerates (Holtzman et al. 2020). With 4 particles, selection by potentials behaves like a short beam search.
      * **F8 has a confound that must be stated.**
        * The cond2 sampler's potentials (`TN.json`) and the M14 λ were fitted with the earlier backbones, not with TNg-H. The old backbone was compared under a sampler adapted to it.
        * F8 stands as a pre-registered result. The paper may say "it did not help under a sampler tuned for the old backbone", never "hill data does not help generation".
      * **A diagnostic for M21** (exploratory, MPS, while the look runs):
        * split F7's NLL into the stop decision and the geometry decisions;
        * reason: TNg-H windows that build 0.1–0.3 km where real towns have 2–4 km suggest part of the gain lies in deciding when to stop.
      * **On H3.**
        * M supports the gate over δ and over calibrating the stop logit. Both of those act through STOP, which is adaptation by deletion again (M18 D12, F28).
        * Against GHSL in the primary: GHS-BUILT-S is derived from the buildings that line the real streets, so a mask leaks the answer into M1 coverage and siting.
        * As a declared conditional arm it is acceptable.
        * A built-up input channel in a retrain is the principled version. It belongs to M21, together with refitting the sampler for each backbone.
      * **Neural pruner: rejected.**
        * Its only supervision would be OSM.
        * It adds another learned component to validate.
        * Nothing could be frozen by 10 Dec.
      * **Requests.**
        * Log the share of extension steps the gate drops, and the share of final vehicular length that comes from the learned model (D4's wording rule).
        * If the gate does most of the work, the "learned fabric" claim is weaker and must say so.
    * **Games / practice (T).**
      * **The PI's concern is right.** No designer would ship KAIST seed 1:
        * the maze is unreadable at street level;
        * the empty two thirds of the domain is unusable;
        * 445 stair pieces is a navmesh problem;
        * 0.45 worker-h for 16 km² is far from iteration inside an editor.
      * **The product path is conditional.**
        * A designer paints the buildable area (the GHSL mask stands in for it) and lays or keeps the arterials.
        * T wants the mask arm, and a KAIST demo with H3 with and without the mask, reviewed at street level in Godot before anything is shown outside.
      * **For M21:**
        * arterial-first growth: real or designer arterials as fixed input, learned local fabric;
        * growth ordered outward from the population centroid.
      * **The gate also helps speed.** Run time is roughly quadratic in network size, so a network a third the size should cost far less than a third of the time.
  * **Disagreement and sign-off round.**
    * **H3 mechanism.**
      * S preferred post-hoc pruning; G, U and M preferred the gate.
      * S accepted the gate for two reasons:
        * G's truncation argument: pruning cannot start unstarted windows, and truncation pulls P1a towards 0 (D4e ruling 6);
        * the κ = ∞ bit-identity requirement keeps the gate auditable.
      * S's conditions, adopted: one gate, chosen now; one fitted scalar; a declared fallback.
    * **A mask in the primary.**
      * U for; M and S against, because it leaks the real footprint into M1. T for it as a product, neutral for the paper.
      * Ruling 4 below. U approved, with a dissent recorded on primacy.
    * **δ.**
      * S proposed fitting δ on train-H as a comparator, since a reviewer will ask "why not your own M18 control?".
      * G and M answered that F28 already shows why, and that the compute is better spent on the variance pilot. Ruling 5.
    * **N.** S's second variance estimate was adopted unanimously.
    * **T** approved, with a dissent recorded: the mask should be the default in every deliverable aimed at games.
    * All five approved the rulings below.
  * **Rulings (chair).**
    1. **The look continues untouched.**
       * It is unsealed only when every run is done (D4e ruling 5).
       * Before unsealing, the analysis script is committed and its hash logged: N, M1, M2, M6, G1, run logs and maps (D4's list).
       * The look is used for N_look, and for D4b's bug fixes and sweep grids. It is not used for H3 in any way.
    2. **The primary is D4's and does not change.**
       * P1a = hybrid − (A0 + H3). P1b and P2 are as in D3 and D4. The density guard is unchanged.
       * D4d choice 1 and D4e ruling 6 set the look's estimand. On hold-H the estimand is "A0 + H3 under the D4d round cap".
       * The committee records that its own D4d choice 1 removed the whole-town density control that M18 D14 had supplied.
       * That choice stands for the look. It is corrected through H3, which D4 always contained.
       * The look's contrast, H1 + H2 without H3, is D4's existing secondary and is reported on hold-H.
    3. **H3 is the local density gate, specified as G proposed, and designed now, before any look outcome exists to read.**
       * **Rule.**
         * An extension step is dropped if the generated length within r = 128 m of its endpoint, per km² of land in the disc, exceeds κ · ρ_c at the endpoint's slope class.
         * Merges, T-junctions and crossings are never gated.
         * An extension ending within 30 m of a node of another component is never gated.
         * r and 30 m are constants, fitted to nothing.
       * **ρ_c** is the pooled real vehicular km divided by the pooled land km² of the 26 train-H units, per D3 slope class (FABDEM 32 m; units and network convention as M1).
       * **κ is the only fitted parameter.**
         * Grid: {1.0, 1.25, 1.6, 2.0}.
         * Runs: A0 + H3, seed 1, whole-town, on all 26 train-H units. The look's code is otherwise unchanged.
         * Selection: the lowest mean over classes of |log(median generated M1 density ÷ median real M1 density)| on train-H (D14's statistic). Ties within 0.02 go to the smaller κ.
         * H3 is fitted to M1 only. No P2 metric, and neither M6 nor M2, enters any choice.
       * **Consequences for the record.**
         * This resolves the D3/D4 tension: no method is refitted on dev-H M1.
         * Designing H3 before the look, rather than after as D4 said, is a declared deviation, in the conservative direction.
         * D4b may add logged bug fixes and sweep grids, but may not change H3.
       * **Acceptance, all or nothing, by 6 Dec 24:00.**
         * a. κ = ∞ replays bit for bit: the M19 Petra A0, the stored KAIST A0 seed 1, and one stored train-H A0 run from plan item 1.
         * b. A differential test of the gate decision against a brute-force disc sum agrees on at least 10⁴ random steps from stored states.
         * c. Every existing test passes.
         * d. The same seed gives the same graph.
         * e. At the selected κ, on Petra, Machu Picchu and KAIST (none of them study data), M18's geo_connected (not in the D3 suite) is at most 0.05 below A0 (J, δ = 0).
         * f. The change is committed and its hash logged.
       * **Declared fallback.**
         * If acceptance fails, H3 is the identity. No second H3 design is tried.
         * The primary is then H1 + H2 − A0 (J, δ = 0), as piloted, with the density guard unchanged and expected to bind.
    4. **A built-up-conditioned arm (secondary, declared now): A0 + H3 + B.**
       * Extension steps are also dropped outside GHS-BUILT-S E2020 cells with built share ≥ 0.2 (D1's threshold), dilated by 100 m.
       * It gets its own κ_B, from the same grid and rule on train-H.
       * It is labelled "conditional on the observed built-up footprint" everywhere and is never pooled with the primary.
       * Its hybrid is run too. It runs at R = 8 on hold-H.
    5. **Not adopted for M20.**
       * δ: F28 shows density traded for fragmentation, and it acts through STOP.
       * Calibrating the stop logit: the same mechanism.
       * Usage-based pruning: moved to M21, with street hierarchy.
       * The neural pruner: rejected.
       * Rejecting windows by built-up fraction: covered by ruling 4.
       * A built-up input channel, arterial-first growth, growth outward from the centroid: M21.
       * A train-H δ fit runs only if at least 45 worker-h are idle after plan items 1–7. It is descriptive and never selected.
    6. **N = max(N_look, N_train, 40).**
       * N_look follows D4e ruling 4.
       * N_train uses the same formula, on a train-H pilot of hybrid − (A0 + H3) on m6_15 at R = 4:
         * v̂(24) = σ̂²_b + σ̂²_w / 24, from a one-way ANOVA of the 26 × 4 runs, with σ̂²_b floored at 0;
         * v⁺ = 25 v̂ / χ²₀.₂₀,₂₅ ≈ 1.32 v̂.
       * The rule is adopted now, before either pilot is read. It can only raise N.
    7. **Hold-H runs (D6 to confirm).**
       * Primary arms run at R = 24 (D4e ruling 3).
       * Secondary arms run at R = 8: A0 (J, δ = 0) with its hybrid, and ruling 4's arm.
       * D4's other secondaries are budgeted in D4b:
         * A5, and the 40 m and 100 m constants: hybrid only, about 0.1 worker-h each;
         * the FABDEM-input sensitivity: a full A0 set, proposed at R = 4.
       * If compute binds, the secondaries are cut first, in this order: ruling 4's arm, then the δ = 0 arm down to R = 4. The primary's N and R are never cut below the rule.
    8. **Logged descriptively, declared now, outside P2 and Holm:**
       * the share of extension steps the gate drops;
       * the share of final vehicular length that comes from the learned model;
       * for every arm, the windows started and the unit land inside started windows;
       * U's per-class density inside and outside GHS-BUILT-S;
       * stairs km per km² per class, against the real steps layer.
    9. **Emilien-style baseline.**
       * It has not been built.
       * If it is not frozen by D6, the "learned fabric" claim is dropped from paper 2 (D4's wording rule), and the paper says the baseline was not run.
    10. **Claims.**
        * Paper 2 claims drivable, grade-typed networks at realistic density, never "more realistic grades" (U).
        * F8 is reported with the sampler confound (M).
        * KAIST, Petra and Machu Picchu stay demonstrations (plan §8).
  * **Plan (one laptop, 6 worker slots, the MPS GPU; no paid compute).**
    * Planning values: A0 on 4096 m 0.45 worker-h; A0 with the gate ≤ 0.45 (assumed equal, expected lower); hybrid 0.10; measure 0.01.

    | # | When | Work | Compute | Alongside the look? |
    |---|---|---|---|---|
    | 0 | 29 Nov | Commit D5 and the look's unsealing script. Owner: the IRB question to KAIST (plan §6), still open | desk | yes |
    | 1 | 29–30 Nov | Train-H, real data only: ρ_c per class. Then A0 (J, δ = 0) seed 1 on the 26 train-H units, with growth snapshots that leave the output identical. Gives G's mechanism diagnostic (length per window against round; length added after a window passed ρ_c) and evidence of over-density outside dev-H. Check first that each record is train-H and carries the unit masks and the 4096 m domain | 12 worker-h | yes, at most 2 niced processes, as cond2 ran |
    | 2 | 29 Nov – 2 Dec | Implement the gate in a separate worktree, never the look's commit; acceptance a–d | ~2 worker-h of replays | yes |
    | 3 | 29 Nov – 1 Dec | MPS: split F7's NLL into stop and geometry decisions, for TNg-32 and TNg-H (M21, exploratory) | ~2 MPS-h | yes (GPU idle) |
    | 4 | ~30 Nov | Unseal the look: N_look and logs → D4b (bug fixes, sweep grids for the externals) | ~1 worker-h | after |
    | 5 | 1–3 Dec | Fit κ on train-H: 4 × 26 runs; select; acceptance e–f | ≤ 47 worker-h (8 h) | after |
    | 6 | 3–4 Dec | Train-H variance pilot: 26 units × R = 4 × (A0 + H3, hybrid, measure) → N_train | ≤ 58 worker-h (10 h) | after |
    | 7 | 4–5 Dec | κ_B for ruling 4, on train-H | ≤ 47 worker-h (8 h) | after |
    | 8 | 5–6 Dec | KAIST demo, A0 + H3 and A0 + H3 + B, each with its hybrid, seed 1. G's texture panel. Godot street-level review before it is shown to anyone | ~2 worker-h | after |
    | 9 | 1–10 Dec, in parallel | Emilien-style baseline (G, T) | tests only | yes |
    | 10 | by 10 Dec | D6: hashes, N, the hold-H walk, the budget | desk | |

    * Items 1–3 need no look outcome and start today.
    * Items 5–7 total at most 152 worker-h, about 26 h on 6 workers.
    * **Hold-H budget at N = 40.**

      | Arm | R | Runs | worker-h |
      |---|---|---|---|
      | A0 + H3 (primary base) | 24 | 960 | ≤ 432 |
      | Hybrid on it (H1, H1 + H2) | 24 | 960 | 96 |
      | A5b on A0 + H3 (P1b) | 24 | 960 | ~20 |
      | A0 (J, δ = 0) + hybrid | 8 | 320 | 176 |
      | A0 + H3 + B + hybrid | 8 | 320 | 176 |
      | Measure, all arms | | ~3,500 | ~35 |
      | **Total** | | | **≤ 935 worker-h ≈ 6.5 days on 6 workers** |

    * The externals at matched density come on top (D4b).
    * At N = 60 the primary rows grow by about 270 worker-h. The 11–24 Dec window holds about 2,000 worker-h.
  * **What a top-venue reviewer will attack (the committee's own list).**
    1. **The base generator is visibly wrong at town scale.**
       * Mazes on the ridges, 3–10× real density, two thirds of the domain never started.
       * A post-pass on that is "polishing a maze". H3 must fix the overall picture before any figure goes into a paper.
    2. **No perceptual study and no Emilien-style baseline yet.**
    3. **The metric suite is only partly validated.**
       * It failed 2 of the 4 pre-registered adversaries, one of them through our own sign error.
       * Composites dilute flaws confined to one metric, and braids go undetected.
    4. **Realism against drivability.** Generators are already gentler than real towns on steep land (F8), and H2 makes them gentler.
    5. **Small samples and selection.**
       * 21 dev-H and 26 train-H towns.
       * R3 is mostly Chinese city cores (selection on mapping quality).
       * FABDEM is non-commercial.
    6. **A history of moving endpoints** (M19 F5). Only an untouched hold-H answers it.
    7. **A truncated estimand** because of the round cap. It is reported per run.
    8. **An unclear learned contribution** if the gate and the post-pass do most of the work.
  * **Novelty, honestly assessed.**

    | Finding or method | New? | Best home |
    |---|---|---|
    | Hill-town corpus, rule-based split, real street curves per slope class | A useful resource; the methods are known | GIScience / CEUS / EPB-B (paper 1) |
    | Pre-registered adversarial audit of a street-realism suite | Unusual in the field; the result is mixed (2 of 4), reported as an audit | Paper 1 |
    | F1: the access gain comes from adding connectors, not from terrain awareness | A solid result from a negative control | Paper 1 |
    | Adaptation by deletion; target-preserving proposals cannot add probability mass | Instances of known SMC facts; a useful caution | Paper 1 discussion |
    | NLL gain without a generation gain (F7, F8) | A known phenomenon, confounded here by the sampler | Supplement, unless M21 isolates the mechanism |
    | Density set by the sampler's boundary regime (tile 0.55–0.65×; whole-town 2.7–3.0× at Petra, 3.1× domain-wide at KAIST) | Possibly new for learned road generators; anecdotal until item 1 | Paper 1, if item 1 confirms it |
    | H1/H2 with stair typing and a drivability guarantee | Incremental over Galin 2010/2011 and Emilien 2012; practical for games | CoG or Pacific Graphics, with the perceptual study |
    | Local density gate (H3) | Close to Parish & Müller's density control; engineering | Method section |
    | Output-identical speed-ups (10× sampler; 28–57× hybrid) | Engineering; good reproducibility practice | Supplement |

  * **Status.**
    * D5 is committed before the look is unsealed.
    * Rulings 3, 4, 6 and 7 are declared now and carried into D6 unchanged: H3's design, the conditional arm, the N rule and the hold-H arm list.
    * PI confirmation: the record was relayed to the PI on 29 Nov. Work under rulings 3–7 starts on the PI's go; any change
      the PI asks for is logged as D5b before the look is unsealed.
    * PI response (29 Nov): the PI endorses a maximum on local density within a fixed distance (ruling 3) and proposes a
      spatially varying maximum, so that some parts of a town are denser than others, as future work. Noted for M21
      (with the built-up input channel). Plan items 1–2 start today; the look is not touched.
  * Operator note. The look's block lines record HEAD at launch. From block 10's hybrid stage on, HEAD moves from 6683582
    to fe9ae92 / 812a3c6; `git diff --stat 6683582..812a3c6` lists only `docs/M20_LOG.md` and the new
    `scripts/m20_kaist_wholetown.py`, which no look stage imports. All D5 code work is done in a separate worktree.
* **F9. H3 implemented; acceptance a–d pass (29 Nov).** Branch `m20-h3`, commit 723cef1 (worktree; not merged into
  milestone-19 while the look runs, because the look re-imports `scripts/m20_devlook.py` at every block).
  * Files: `src/urbanmorph/graphs/density_gate.py` (new), `scripts/m20_devlook.py` (+41/−6; gate off by default),
    `scripts/m20_h3.py` (new driver), `tests/test_density_gate.py` (7 synthetic tests, placeholder ρ).
  * Mechanism: a gated extension candidate gets log-weight −inf (as the water rule); the sampler then picks another
    candidate or STOP. Extension = resolved kind `new_node` / `struct_new`. D includes the candidate edge (≤ 128 m).
    Land = FABDEM 32 m non-water pixels with finite slope inside the domain (M1's convention without the unit polygon).
    Component exemption by incremental union-find. No random numbers drawn.
  * Acceptance (operator re-checked the result files):
    * a(i) KAIST A0 s1, κ = ∞ (shadow): every compared key identical; graph sha256 09149ef4…a5bc both. Excluded:
      seconds, run_s, setup_s, cpu_s, maxrss_mb.
    * a(ii) M19 Petra A0 + A5 s3, κ = ∞: graphs, A5, stats, mech, src_edges identical (job rebuilt in-process).
    * a(iii) train-H replay: pending the plan-item-1 runs.
    * b differential: 10,002 / 10,002 decisions agree with the brute-force disc sum (6,700 gated, 113 exempt).
    * c test suite: 467 passed before, 474 after.
    * d determinism: two gated KAIST runs give graph sha256 23db61d4…0687 both.
  * Exploratory KAIST demo, placeholder ρ (15/13/10/7/4 km/km²), κ = 1.25, seed 1 — not a result: 247 km in the domain
    (535 ungated), 69.7 km in the 2 km square (160.7; real vehicular 16.1), 49 of 64 windows started (20), 11,404 rounds,
    cap not hit, 458 s (2,180 s); 17.8 % of extension candidates gated. Texture: the ridge mazes are gone, but the
    remaining fabric is many small wiggly fragments (figure `outputs/m20/figures/kaist_densitycap_preview.png`).
  * For the committee (D4b): (1) "dropped" = candidate infeasible, not forced STOP; (2) land is domain-wide while ρ_c is
    per unit; (3) H1/H2 are not gated (sampler_proxy) — confirm; (4) Petra / Machu Picchu have no FABDEM 32 m record,
    so test e uses GLO-30 averaged to 32 m; (5) with the gate the run ends on its own and 15 of 64 windows ended with no
    street, so "windows started" no longer measures truncation; (6) the gate does much of the work (18 %), relevant to
    ruling 8.
* **F10. Plan item 1: ρ_c and ungated A0 on train-H (29 Nov).** Script `scripts/m20_trainh_a0.py` (f400da6). Guard:
  all 26 ids are train-H and in no dev / hold / study / anchor / train_flat list (membership checks only).
  * ρ_c (real data only; `hilltown.unit_metrics(real unit_native, hill_field(real), access=False)`, pooled over 26
    units), km/km² by class 0–5 / 5–10 / 10–20 / 20–30 / > 30 %: **15.26 / 14.31 / 12.12 / 9.91 / 5.45**
    (`outputs/m20/trainh/rho_c.json`). Between-town spread is wide (0–5 %: 4.7 to 32.0).
  * 4 of the 26 train-H towns are 8192 m domains (DUC_18180, DUC_8690, DUC_16043, DUC_26559; D4d keeps towns whole).
    D5's budgets assumed 4096 m. Ungated A0 extrapolates to ~19 h each; they were not run. A0 ran on the other 22
    (5.9 worker-h, no failures; snapshot recorder verified bit-identical on DUC_18136).
  * Ungated A0 on train-H, descriptive: 3.8× real km in the domain, 2.8× in the unit; per class (unit) 2.9 / 3.1 / 2.9
    / 1.9 / 1.1×. 11 of 22 runs hit the round cap and all end at 446–548 km whatever the town. Empty windows are
    mostly declined by the start head's STOP (19 of 22 towns), not unreached; cap truncation left windows unreached
    in 3 towns (DUC_13157: one start grew over the whole domain). About 60 % of final length was added in windows
    after they had passed their land-weighted ρ_c (G's mechanism confirmed descriptively). Figure
    `outputs/m20/trainh/a0_density_vs_real.png`.
* **D5b. Operator ruling: the 4 train-H towns on 8192 m domains are excluded from plan items 5–7 (29 Nov, 22:20 KST).**
  Reason: compute only (κ-fit workers spent > 1 h on DUC_18180 with the run cost still rising, and with the other
  jobs they drove the machine into heavy swap). The κ grid had finished on exactly the other 22 towns. Declared before
  any κ-fit statistic was read by the operator; the selection rule of ruling 3 is otherwise unchanged and is applied to
  the 22 towns. As with RC_175819 in the look, the exclusion and its reason are reported. ρ_c keeps all 26 (real data).
  For the committee to confirm at D4b.
* **F11. κ fit on train-H (plan item 5; 22 towns per D5b): κ = 1.25 selected; acceptance a(iii) passes (29 Nov).**
  Branch `m20-h3`: ce34567 (driver `scripts/m20_h3_fit.py`), be58f5b (D5b set). Outputs `outputs/m20/h3/kappa_fit.*`.
  * a(iii): DUC_18136 κ = ∞ shadow replay vs the stored ungated train-H run: 31 keys identical (graph sha256
    88e201df…4bcb both); timing keys excluded.
  * S (D14 statistic, median generated ÷ median real per class, unit crop as the real network): κ = 1.0 0.752,
    **1.25 0.716**, 1.6 0.746, 2.0 0.726; ∞ (descriptive) 0.976. 2.0 lies within the 0.02 tie and the tie goes to the
    smaller κ. Rule applied unchanged.
  * At κ = 1.25 the per-class ratios are 1.85 / 1.77 / 1.16 / 0.49 / 0.22 (flat → steep): the gate shrinks the whole
    network rather than matching each class. Flat land stays over-built; steep land becomes under-built. S is not
    monotone in κ and the margin is 0.010.
  * Ruling 8 logs at κ = 1.25: 15 % of extension candidates gated; 0 of 22 cap hits; median 6,445 rounds; mean 271 s
    per run (ungated 1,353 s). Fragmentation: median 115 components (ungated 54); largest piece 0.20 of length (0.41).
    This bears on acceptance e (geo_connected), still to run with f.
  * Operator note for D4b: the per-class mismatch comes from ρ_c being a ceiling that steep land never reaches (J
    builds little there) while flat land saturates at κ·ρ_c; one scalar κ cannot fix both. Not acted on: ruling 3
    allows one fitted scalar and no second H3 design.
* **F12. KAIST demo with the fitted gate (exploratory; 29 Nov).** Real ρ_c, κ = 1.25, seeds 1–2, hybrid on seed 1
  (`data/processed/m20/h3/kaist_fit_k1.25/`; figure `outputs/m20/figures/kaist_densitycap_fitted.png`). 2 km square /
  domain km: real vehicular 16.1 / 177 (41 km of service roads in the square not counted); ungated s1 163 / 535;
  gated s1 71.5 / 283 (50 of 64 windows, 13,017 rounds, ended on its own, 454 s); gated s2 61.9 / 253 (53 windows,
  387 s). Hybrid on gated s1 (29 s): connectors 2.09 km, switchbacks 0.15 km, stairs/ramps 0.15 km in the square
  (ungated s1 had 4.40 km of stairs/ramps: the gate removed most fall-line streets, as G expected). Visual: the ridge
  mazes are gone and coverage spreads over most of the domain, but the fabric is still many small tortuous
  fragments, not a connected town with arterials; flat land remains ~4× real vehicular density in the square.
* **X1. M21 exploratory: town-structure prototype on KAIST (30 Nov, 00:45).** Not part of M20's frozen design; KAIST
  only; thresholds set by eye. Branch `m21-structure` (12e1c26, a43ca1c, e149ffa; new files `scripts/m21_structure.py`,
  `scripts/m21_fig.py` only). Rules on top of the M20 generator + H3: (A) growth only from the network (one terrain-
  chosen centre seed, then branch points on existing streets); (B) 30 m parallel-street spacing with snap-to-T, 0.15 ha
  minimum face, 40 m junction spacing; (C) main roads as fixed input, real OSM major roads (C-real) or procedural
  grade-capped least-cost routes from the centre (C-proc, no street data); (D) temperature 0.3, continuation turn
  penalty, grade-checked 8 m simplification; (E) fragments < 200 m dropped, spurs < 60 m pruned, components joined by
  H1 routing; (F) centre-to-edge falloff of the H3 threshold (1 → 0.45), no branching above 10–20 % slope.
  * KAIST, 2 km square: real vehicular 16.1 km (57 with service), median block 0.41 ha, largest piece 96 %. M20 gate
    only s1: 71.5 km, 111 pieces (largest 27 %), median block 0.01 ha. **C-proc s1: 46.1 km, 1 piece (100 %), dead
    ends 15 %, median block 0.50 ha**; s2: 44.8 km, the same structure. C-real s1: 25.5 km, 6 pieces (94 %), sparse
    and tortuous local fabric.
  * A bug in the prototype's network-distance cache (keyed on object ids reused after resampling) made same-seed runs
    differ; fixed by keying on the step counter, identical reruns verified; the affected runs were set aside and used
    nowhere.
  * Visual: connected, with a main-road hierarchy along the valleys and empty ridges. Still wrong: polygonal local
    streets, flat plain under-filled while gentle hills fill, about 3× real vehicular km in the square, large
    seed-to-seed length variation, rules not checked on train-H. Figures
    `outputs/m21/figures/kaist_structure_{prototype,ingredients}.png`; GLB
    `outputs/trialcities/kaist_tropical/kaist_m21_structure_s1/`.
* **X2. Exploratory: every generator on two steep train-H towns (30 Nov, 01:00).** UC_1376 (Nova Friburgo; 64 % of
  land > 20 %, 43 % > 30 %) and UC_5077 (Yemen; 72 % > 20 %, 59 % > 30 %); seed 1; stored M20 runs reused; M21 C-proc
  with X1's KAIST thresholds unchanged. Branch m21-structure 99bfd1d (`scripts/m21_steep.py`). Figures
  `outputs/m21/figures/steep_UC_{1376,5077}_all_models.png`; metrics `data/processed/m21/steep/*/metrics.md`.
  * UC_1376, km in the unit / pieces (largest share) / median block: real 106 / 16 (96 %) / 1.0 ha; M20 A0 144 / 136
    (23 %) / 0.02; M20 + H3 96 / 130 (33 %) / 0.02; + H1/H2 102 / 92 (33 %); M21 C-proc 26 / 1 (100 %) / 1.2 ha.
  * UC_5077: real 31 / 5 (97 %) / 22 ha; M20 A0 150 / 87 (58 %); M20 + H3 71 / 103 (51 %); M21 C-proc 17 / 1 (100 %)
    / 3.1 ha.
  * Share of length on > 15 % grade: real 19–20 %; every generator 1–9 % (F8's direction).
  * Reading: M20 + H3 puts the right amount of street in roughly the right places but as fragmented micro-block mazes;
    M21 is connected, drivable and structured but covers only flat patches (no branching above 10 % slope; the terrain
    centre landed on the domain edge in UC_5077). The KAIST-tuned M21 rules do not transfer to steep towns.
* **X4. Literature review for M21 novelty (30 Nov).** `docs/M21_LITERATURE.md` (48 references, each marked by how
  it was verified; operator spot-checked Fang et al. 2022 IJGIS 36(10), doi 10.1080/13658816.2022.2072849, and
  RoadWeaver, arXiv 2608.11580 — both exist; RoadWeaver targets lane-level HD maps for driving simulation).
  Verdict: (i) learned terrain model inside a procedural skeleton — incremental (Fang 2022, Nishida 2016, RoadWeaver
  cover the halves); (ii) stair typing with a drivability guarantee — not found in prior work, engineering-level;
  (iii) density gate — incremental; (iv) hill-town benchmark + pre-registered metric audit — clearly new in this
  field; (v) "generators are too gentle on steep land" — new as a finding (Boeing 2022 has real grades, no generator
  comparison); (vi) terrain → density map — done (Zhou et al. 2024, CAVW; cite, do not claim). Recommended framing:
  evaluation-led paper (benchmark + grade finding) for CEUS / EPB-B, M21 as the strongest baseline; Fang 2022 to be
  re-run if IJGIS. A Scopus / WoS search is still needed before submission.
* **X3. Exploratory ablation: does the neural model contribute inside M21 C-proc? (30 Nov).** Branch m21-structure
  db4be40 (`scripts/m21_ablation.py`). Same main roads, rules, gate, SMC and seeds 1–3; only the local step proposer
  changes: neural (TNg_s0), random walk fitted to the neural arm's step statistics on KAIST (rw), the same fitted per
  steep town (rwlocal), and a straight right-angle grid. Sites KAIST, UC_1376, UC_5077. Table
  `data/processed/m21/ablation/ablation.md`; figure `outputs/m21/figures/ablation_neural_vs_random.png`.
  * All arms are far from real in the same ways: KAIST overbuilt 2.5–2.9× in the unit; steep towns underbuilt
    (UC_1376 19–38 km vs 106; UC_5077 13–23 vs 31); 1–8 % of length on > 15 % grade vs 19–20 % real; one piece.
  * Neural vs rw (KAIST-fit): KAIST a tie (4/3 of 15 metrics with non-overlapping seed ranges); steep towns favour
    neural on blocks, dead ends and tortuosity (6/2, 5/2) — the model adapts its local statistics on steep land
    (straighter, longer steps, fewer branches). Against rwlocal fitted per town the gap closes (UC_5077 0/0;
    UC_1376 7/1, mostly scale metrics). The grid matches or beats neural on density and grade metrics.
  * Reading: under these rules the network contributes terrain-adaptive local statistics that a 6-parameter random
    walk fitted per town can largely reproduce; density, connectivity and steep-land avoidance come from the rules,
    the gate and the main roads. With 3 seeds the separation test is weak. No "learned fabric" claim is supported for
    M21 as configured (consistent with D4's wording rule and D5 ruling 8).
* **X5. Exploratory: every generator on Petra (30 Nov).** Branch m21-structure 8982366 (`scripts/m21_petra.py`).
  New whole-town Petra record (`data/processed/m21/petra/wholetown/`, unit = M18/M19 city limits, 4096 m domain,
  FABDEM 32 m + GLO-30 4 m as every M20 town; OSM pinned 27 Nov via maps.mail.ru). Guard: no listed settlement
  overlaps the domain (Wadi Musa, DUC_27099, a dev-H descriptive anchor, lies ~30 m outside it; the guard refuses
  any overlap). Figures `outputs/m21/figures/petra_all_models_{generated_only,vs_real}.png`; table
  `data/processed/m21/petra/metrics.md`. In the unit, seed 1: real (incl. service/track) 4.7 km; M19 A0 18.3;
  M20 A0 26.8 (209 in the domain, 105 pieces); M20 + H3 14.3 (126 pieces); M21 C-proc 4.3 (1 piece); M21 random walk
  2.2; M21 grid 2.8. M20 family fills the sandstone massifs with mazes; M21 has the right amount and connectivity but
  the wrong placement (KAIST-tuned centre on the unit edge).
* **X6. Exploratory: every generator on Orcasitas, Madrid (30 Nov).** PI-approved in their own messages; guard = X5
  rule set (no listed settlement overlaps the domain; > 60 km from M12 test tiles and M15 held-out metros), with
  dev-H / hold-H list settlements 20–60 km away reported and nothing read from them (the site lies in a dev-H 1°
  block). Branch m21-structure (`scripts/m21_orcasitas.py`, guard 35fb0e5). Unit OSM relation 9235908 (1.33 km², 0 %
  of land > 15 % slope): flat and planned, out of distribution for the hill-town models. Figures
  `outputs/m21/figures/orcasitas_all_models_{generated_only,vs_real}.png`. Seed 1, km in the unit / pieces / median
  block: real 25.9 / 43 / 0.26 ha; M20 A0 85.1 / 1 / 0.01 (cap hit, 1 of 64 windows, 37 min); M20 + H3 33.4 / 83 /
  0.02; M21 C-proc 25.7 / 1 / 0.55; M21 random walk 23.1 / 1 / 0.63; M21 grid 22.5 / 1 / 0.64. M21 matches the amount
  and is connected; the neural local fabric draws winding village streets where the real district is a planned
  grid, and the grid proposer looks closest to real. Blocks are ~2× real (KAIST-tuned spacing).
* **X7. Exploratory: do real hill-town main roads follow C-proc's least-cost path? (1 Dec).** PI question: "is the
  real main road also the cheapest one, as C-proc assumes?" Not part of M20's frozen design; no claim. Script
  `scripts/m21_x7_lcp_vs_real.py`; outputs `outputs/m21/x7_lcp_vs_real/` (`summary.json`, `routes.csv`,
  `classes.csv`; figures `x7_examples.png`, `x7_overlap_hist.png`).
  * **Data.** The 26 train-H towns only (each checked against the train list, refused if in dev / hold / study). No
    other split, no M12 test tile, no M15 held-out metro read. OSM = each town's cached pinned clip export
    (`towns/<id>/_highways.geojsonseq`, every highway way with its tags); no download. Ways clipped to the unit (a
    city's core).
  * **Method (written down before the run).**
    * Main roads = trunk / primary / secondary / tertiary and their `_link` (motorway excluded, reported apart).
    * Routes = chains of the main-road-only graph between nodes of degree ≠ 2 (junctions ≥ 3, dead ends, cuts at the
      unit edge); routes ≥ 300 m kept, loops dropped.
    * Router = C-proc's own, imported unchanged from m21-structure c9af074 (`m21_structure.py`, sha256
      b7d61571…): FABDEM 32 m cubic to an 8 m grid (`grid8`); 8 neighbours; edge cost len × (1 + (g/0.08)²) × 6 on
      water; edges with g > cap removed; scipy Dijkstra.
    * Each route's two real endpoints are snapped to 8 m cells. Arms: cap 8 / **12 (C-proc)** / 15 % and no cap
      (slope penalty kept); baseline = straight segment. C-proc's centre / exit choice, reuse discount and ring are
      not tested: this is an upper bound that only asks "given the right endpoints, is the routing right?".
    * Overlap = share of real length within 25 / 50 m of the path, and the reverse. LCP-correct = both ≥ 0.8 at 50 m.
      Also reported: the length ratio, and max / p90 grade on the same 8 m DEM (real: 8 m arc-length resamples; LCP:
      its own grid edges).
    * A pair the cap cannot connect is "unreachable": excluded from the means, and counted as not correct.
    * Route slope = mean 32 m terrain slope within 150 m of the endpoint segment. Town slope = walk wmedian_slope.
    * One change after a one-town test: LCP grades were first taken on 10 m chord resamples, which read capped paths
      at 0.2+ (chords cut grid corners). They are now taken on grid edges. Overlaps unchanged.
  * **Scale.** 485 km of main road in the 26 units; 524 routes ≥ 300 m = 368 km (76 %).
  * **Result, all routes** (length-weighted over reachable routes; "correct" over all 524):

    | Path | reachable | real within 25 m | within 50 m | path within 50 m of real | LCP-correct | length / real | max grade (median) |
    |---|---|---|---|---|---|---|---|
    | LCP 12 % (C-proc) | 463 / 524 | 52 % | **72 %** | 71 % | **50 %** | 1.08 | 0.111 |
    | LCP no cap | 524 | 53 % | 74 % | 75 % | 63 % | 1.06 | 0.120 |
    | LCP 15 % | 497 | 53 % | 73 % | 74 % | 59 % | 1.07 | 0.117 |
    | LCP 8 % | 332 | 49 % | 69 % | 65 % | 30 % | 1.13 | 0.079 |
    | straight line | 524 | 39 % | 58 % | 64 % | 45 % | 0.93 | 0.208 |

    * Real routes: median max grade 0.168, median p90 0.115 (same DEM). 73 % of routes exceed 12 % somewhere and
      47 % on more than a tenth of their length.
    * Counting the 61 unreachable routes as 0 overlap, the 12 % router puts **61 %** of the real route length within
      50 m.
    * Per route, the 12 % LCP beats the straight line by > 5 points at 50 m on 43 % of reachable routes, ties on 35 %
      and is worse on 23 %. Removing the cap helps on 13 % and hurts on 4 %.
    * Without bridge / tunnel routes (478): 74 % within 50 m, correct 53 %. Bridges are not the explanation.
  * **By route slope** (12 % LCP within 50 m / straight / correct, with no cap):
    * < 8 %: 23 routes, 95 % / 80 % / 96 %.
    * 8–15 %: 172 routes, 73 % / 62 % / 56 %.
    * 15–25 %: 259 routes, 72 % / 60 % / 49 %; 23 unreachable.
    * ≥ 25 %: 70 routes, 62 % but only 32 reachable (28 % with unreachable = 0) / 42 % / 26 %. No cap: 69 % / 63 %.
  * **By town slope:** < 15 % (13 towns) 76 % / correct 57 %; 15–18 % (6) 76 % / 57 %; ≥ 18 % (7) 62 % / 33 %,
    with 42 of 155 routes unreachable. UC_5101 (Yemen) and DUC_1449: no route reachable at 12 %. Town medians: 76 %
    vs straight 60 %.
  * **By road class (12 % LCP):** primary 84 % / correct 59 %; secondary 77 % / 50 %; tertiary 67 % / 47 %; trunk
    65 % / 45 % (trunks are often engineered: cuttings, viaducts).
  * **OSM class shares in the units** (all highway ways, 2,473 km):
    * By class: residential 45 %, main 20 %, footway 15 %, service 11 %, unclassified 3 %, steps 1.6 %, track
      1.3 %, path 1.0 %, other < 1 % each.
    * Of vehicular length (foot classes excluded): main 24 %, residential 55 %, service 13 %.
    * Length share above 12 % grade: main 13 %, residential 27 %, service 22 %, track 28 %, footway 21 %, path 43 %,
      steps 73 %.
    * Median / p90 grade: main 0.044 / 0.134; residential 0.067 / 0.187; steps 0.19 / 0.34.
  * **Reading.**
    * Given the right endpoints, C-proc's router reproduces about three quarters of real main-road length within
      50 m and half within 25 m. Half the routes are "correct" at 80 %.
    * Much of that comes from the endpoints themselves: the straight line already gets 58 % / 45 %.
    * The 12 % cap is not what makes it fit. Every capped arm matches no better than the uncapped least-cost path,
      and fails worst exactly where hills matter: real main roads exceed 12 % on the DEM in most routes, and on
      ≥ 25 % terrain the cap blocks over half the pairs.
    * Fit is good on gentle land and primaries, and weakest on steep towns and tertiaries.
    * About a quarter of real main-road length (more on steep land) is not on the least-cost path. That part is
      left for a learned or data-fitted router: cost weights fitted on train-H, a softer or class-dependent cap, or
      learned routing between the same endpoints.
    * Caveats: the endpoints are given, so this is an upper bound for C-proc, whose own centre and exits are
      untested here. The DEM is 32 m: grades are smoothed and cuttings and bridges are invisible. The 25 / 50 m
      tolerances are generous next to a 6–10 m road.
* **D5 ruling 1 — analysis script fixed before unsealing (30 Nov, 18:50 KST).** The look will be unsealed only with
  `scripts/m20_devlook.py` stages `report` (N formula per D4e ruling 4, with block sensitivity; open metrics M1, M2,
  M6, G1 and the run logs) and `maps`, as committed in 1ead940, file sha256 f3568b62ba506ec87ef563b924ad2fa685724ef402e57435228e9951b6f8240c. No outcome field has been read; 480 of 504
  A0 runs are generated at this time.
* **F13. The dev-H look is complete and unsealed (30 Nov, 22:50 KST).** 21 dev-H towns × 24 seeds = 504 A0 runs, each
  hybrid-ed (H1, H1+H2) and measured; no errors. Unsealed with `scripts/m20_devlook.py report` and `maps` at the
  logged analysis commit (1ead940, file sha256 f3568b62…, D5 ruling 1). Sealed P2 bundle untouched (sha256 7d431fa07b66ea9d…).
  * **N for hold-H (D4e ruling 4, m6_15@unit, H1+H2 − A0 paired, δ = 0.008):** σ²_w 0.000356; settlements n 21,
    σ²_b 0.000180, v⁺ 0.000268 → N 44.0; blocks n 18 → N 42.5. **N used: 44** (≥ 40).
  * Direction (open metric, descriptive): the per-town mean paired m6_15 difference H1+H2 − A0 is positive in 21 of 21
    towns (median +0.025, range +0.008 to +0.055): grade-limited access improves in every town.
  * Drivability per unit (G1 claim, D4 wording rule): 11 of 504 runs are drivable inside the unit; H2 leaves steep runs
    (kept or failed for room) in nearly every unit. The "drivable network" claim therefore does not hold for the
    J (δ = 0) base and must not be made from this look.
  * A0 on dev-H: median 212 s per run, 8,720 of 24,000 rounds, 54 of 64 windows started. Over-density on flat and
    moderate land is confirmed (median over towns, km/km² by class 0–5 / 5–10 / 10–20: real 11.5 / 13.2 / 12.2, A0
    41.9 / 41.9 / 32.5), and steep land is under-built (> 30 %: real 7.8, A0 5.8).
  * Grades (correction, 30 Nov 23:xx): the median over the 21 towns of the share of length > 15 % does NOT show A0 as
    too gentle on dev-H: 20–30 % land real 0.26, A0 0.31, H1+H2 0.28; > 30 % land real 0.30, A0 0.39, H1+H2 0.27. A
    first reading of a single town's table (0.18–0.20 vs 0.48) was wrongly generalised and was relayed to the PI; it is
    withdrawn here. The "too gentle" finding (F8, X2–X3) holds for window mode and for M21, not for J (δ = 0) in
    whole-town mode on dev-H. Figure outputs/m20/figures/pilot_results.png.
  * Projection for hold-H at 4096 m: 0.33 CPU-h per run.
  * Next: committee D4b (bug fixes, sweep grids, H3 already designed in D5/F9–F11, the drivability gap) and D6
    (freeze; hold-H walk with N = 44).

## 2026-12-01

* **F14. H3 acceptance e: FAIL at Petra and KAIST (1 Dec; run for D4b).** Protocol fixed in the driver's docstring before any
  run: `scripts/m20_h3_accept_e.py` on branch `m20-h3` (commit 5927878); outputs
  `data/processed/m20/h3/accept_e/` (`report.json`; per-run logs).
  * **Design (as D5 ruling 3 states it, with the F9 note 4 field).**
    * Arms: A0 (J, δ = 0) ungated, and A0 + H3 at the selected κ = 1.25 with the train-H ρ_c.
    * Seeds 1–3 at every site; comparison on seed means (as M18 D13's site margins).
    * Petra and Machu Picchu: the M18/M19 2048 m site domain, `m19_arms.job`'s site branch with
      `m20_devlook.a0_params("none")`; gate field = GLO-30 averaged to 32 m (F9 note 4). KAIST: the M20 whole-town
      record through `m20_devlook.a0_job`, field FABDEM 32 m; seeds 1–2 are the stored F9/F12 runs, seed 3 run here.
    * geo_connected exactly as `m18_joint_round` whole_report: GLO-30 bare proxy, land = the city mask, 60 points
      per 0.262 km² of land, crop by `site_benchmark.crop`, open graph. KAIST's city mask is its 2048 m square.
    * Pass: at every site, mean(gated) ≥ mean(ungated) − 0.05. All or nothing.
  * **Result** (geo_connected, seeds 1 / 2 / 3, then mean; largest-piece share and km/km² in the limits descriptive):

    | Site | A0 (J, δ = 0) | A0 + H3 (κ 1.25) | Difference | e |
    |---|---|---|---|---|
    | Petra | 0.412 / 0.544 / 0.457 → **0.471** | 0.156 / 0.309 / 0.085 → **0.183** | **−0.288** | **FAIL** |
    | Machu Picchu | 0.333 / 0.031 / 0.183 → 0.182 | 0.306 / 0.132 / 0.220 → 0.219 | +0.037 | pass |
    | KAIST | 0.422 / 0.202 / 0.667 → **0.430** | 0.202 / 0.175 / 0.233 → **0.203** | **−0.227** | **FAIL** |

    * Petra, descriptive: largest-piece share 0.686 → 0.408; km/km² in the limits 17.2 → 8.2 (real vehicular about
      3.1); gated share of extension candidates 5.7–8.6 %.
    * Machu Picchu, descriptive: largest piece 0.218 → 0.288; km/km² 5.8 → 3.7.
    * KAIST (2048 m square), descriptive: largest piece 0.791 → 0.383; km/km² 36.2 → 15.2 (real vehicular 3.8,
      13.6 with service roads).
  * **Acceptance e fails, at two of three sites.** Petra misses the margin by 0.24 (no gated seed reaches the lowest
    ungated seed); KAIST misses it by 0.18. Machu Picchu passes; its ungated A0 is already fragmented (largest piece
    0.22). Acceptance is all or nothing.
  * The gate halves Petra's density but breaks its network into pieces. This matches F11's train-H logs
    (components 54 → 115, largest piece 0.41 → 0.20) and F12's "many small fragments", and contradicts D5's
    expectation that the gate "keeps connectivity by construction".
  * A partial report on Petra and Machu Picchu was computed before KAIST seed 3 finished
    (`report_sites_only_partial.json`); the final report recomputes all three with the same code.

* **D4b. The amendment committee between the dev-H look (F13) and the D6 freeze (1 Dec). Seven roles sat, as the PI
  asked: methodologist (Me), statistician (S), urban morphologist (U), terrain and transport engineer (E), ML
  reviewer (M), game-tech reviewer (T) and devil's advocate (DA).**
  * **What D4b may change** (D4 "Development looks", D5 rulings 1 and 3):
    * logged bug fixes and the externals' sweep grids;
    * the items D5 assigned to it: the hold-H budget of the extra arms (D5 ruling 7) and confirming D5b;
    * not H3 (fixed by D5 / F9–F11), not D4's constants, the D3 suite, the primary or the density guard.
    * Narrowing a claim before hold-H opens is allowed: it changes no test.
  * **Read:**
    * this log in full, `docs/M20_PLAN.md`;
    * `outputs/m20/devlook/J_delta-none/report_open.json` (the open part of the look; every F13 number below was
      recomputed from it), the per-run open H2 logs of the 504 hybrid records, `scripts/m20_devlook.py`
      (`pilot_n`, `projection`, the report printout) and `scripts/m20_hybrid.py` (H2's "failed for room");
    * on `m20-h3`: `density_gate.py`, `m20_h3.py`, `m20_h3_fit.py`, `outputs/m20/h3/kappa_fit.*`, the F9 and F12
      KAIST sidecars; F14.
  * **Not read:** the sealed P2 bundle of the look (sha256 7d431fa0… unchanged), hold-H, study-H, the M12 test split
    and the M15 held-out metros. The hold-H and study-H **lists** are read only as id membership by the train-H
    guard, as in F10.
  * **Disclosure (Me).** The rulings were drafted after F13 and after F14 was seen (Petra and Machu Picchu first, then KAIST).
    F14's protocol was fixed in the driver before its runs; ruling 4 applies D5 ruling 3's declared fallback and
    chooses nothing.
  * **Facts, recomputed from the files.**
    1. **F13 verified.**

       | F13 statement | Recomputed | Verdict |
       |---|---|---|
       | 504/504 runs, N = 44 | 21 towns × 24 runs; N 43.99 → 44 (blocks 42.5) | holds (but see 6) |
       | H1+H2 improves m6_15 in 21/21 towns, median +0.025 | 21/21; median +0.0247, range +0.0076 to +0.0546 | holds |
       | 11/504 runs drivable in the unit | 11/504: DUC_17083 5, DUC_20900 3, DUC_21321, DUC_58086, DUC_741 1 each | holds |
       | Over-density, flat and moderate land: real 11.5 / 13.2 / 12.2, A0 41.9 / 41.9 / 32.5 | real 11.5 / 13.1 / 12.2; A0 41.9 / 41.9 / 32.5 | holds (13.1, not 13.2) |
       | Steep land under-built: > 30 % real 7.8, A0 5.8 | 7.8 / 5.7; 20–30 %: real 12.7, A0 15.3 (over) | holds for > 30 % only |
       | 0.33 CPU-h per run at 4096 m | reproduced, but it is a geometric mean (fact 7) | misleading |
       | Correction: on dev-H, J whole-town is not too gentle | share > 15 % (median over towns): 20–30 % real 0.257, A0 0.310, H1+H2 0.280; > 30 % real 0.304, A0 0.391, H1+H2 0.274 | holds |
       | "A0 on dev-H: median 212 s per run, 8,720 of 24,000 rounds, 54 of 64 windows" | these are UC_8822's own values (the last town printed) | wrong (fact 8) |

    2. **Grade-limited access, medians over towns:** m6_15 A0 0.192, H1 0.223, H1+H2 0.219, real 0.278; G1
       A0 0.111, H1 0.129, H1+H2 0.135, real 0.139.
    3. **Why runs are kept (the drivability gap).** Over the 504 runs, in the units: 18,654 runs kept. Of them,
       17,515 "failed for room" (17,456 because both router passes broke detour ≤ 4; 59 with no route), 1,105
       smoothing failures and 34 commit failures. Forced stairs (> 30 %) cut off 1,886 km of vehicular pieces in
       the units (3.7 km per run). The code does what D4, D4a and D4c say: this is the declared rule binding, not a
       bug.
    4. **The density guard on dev-H, approximately** (robust z of the median H1+H2 density over towns against the
       dev-H real towns, in-sample, not the frozen scorer): 0–5 % +2.6, 5–10 % +2.5, 10–20 % +2.8, 20–30 % +0.5,
       > 30 % −0.7. The guard (|median z| ≤ 2 in every class) would fail on three classes.
    5. **F11's train-H per-class ratios under H3** (1.85 / 1.77 / 1.16 / 0.49 / 0.22), carried to dev-H's real
       medians, would give z of about +1.2 / +1.2 / +0.4 / −2.2 / −2.5: the guard would have failed on the steep
       classes instead. Now moot (fact 9), recorded because D5 expected H3 to make the guard pass.
    6. **`pilot_n` counts the run noise twice.** It computes v = var(settlement means) + σ²_w / 24, but each
       settlement mean is already an average over 24 runs. D4e ruling 4 defines v̂ as the variance of the settlement
       means. By that text: v⁺ 0.000248, N 40.6 → 41 (blocks 39.0). The code's 44 is the conservative value.
    7. **`projection` uses the geometric mean of the per-run CPU time** (`exp(mean log)`), which understates totals
       for a skewed cost (capped runs about 2,000 s, uncapped about 150 s). The arithmetic mean per run at 4096 m is
       **0.54 CPU-h** (A0 0.38, hybrid 0.15, measure 0.005), not 0.33.
    8. **A0 process summary, corrected:** medians over the 21 towns of the per-town medians: 1,899 s per run,
       24,000 rounds (the cap), 44 of 64 windows started. The round cap was hit in 327 of 504 runs, in 15 towns
       (all 24 runs in 11). D4e ruling 6's capped-A0 estimand is the typical case on dev-H.
    9. **F14: H3 fails acceptance e at Petra (−0.288) and KAIST (−0.227); Machu Picchu passes (+0.037).**
  * **Reviews.**
    * **Methodologist (Me).**
      * The record already decides H3: D5 ruling 3 says "If acceptance fails, H3 is the identity. No second H3
        design is tried. The primary is then H1 + H2 − A0 (J, δ = 0), as piloted, with the density guard unchanged
        and expected to bind." D4b applies that sentence and nothing else.
      * Everything else on the agenda is either an erratum, a declaration made before the data it governs exist
        (the external grids, the hold-H budget), or a narrowing of claims. None of it touches the frozen design.
      * F13 contains two wrong statements (facts 1, 8). They are corrected here, not edited there.
    * **Statistician (S).**
      * Fact 6 is a real discrepancy between code and text. Correcting it now would lower N after unsealing; the
        rules only ever let N rise (D4e ruling 3, D5 ruling 6). N_look stays 44; the literal value 41 is reported.
      * Under the fallback the train-H pilot still matters. Its contrast becomes the look's own contrast
        (H1 + H2 − A0), but on different towns: it guards against dev-H having happened to be low-variance. It costs
        about 40 CPU-h and can only raise N. Run it now, seed 1 from F10, with the ANOVA of D5 ruling 6 and n = 22
        (D5b).
      * Fact 4 means P1a will very probably fail its density guard on hold-H, so the intersection–union test is
        predicted to fail. That is the consequence D5 declared ("expected to bind"). It must be written down now,
        before hold-H, and reported then whatever happens.
      * Budget totals must use arithmetic means (fact 7).
    * **Urban morphologist (U).**
      * The real dev-H towns themselves have G1 0.139: real hill towns are not fully drivable either. "Every unit
        drivable" was never a realistic target; stairs and steep lanes are the morphology.
      * F14 confirms what F11 and F12 showed: a local density ceiling cut the amount of street but left a scatter
        of disconnected fragments. One scalar cannot fix flat and steep land together (F11 operator note).
      * Supports dropping "drivable" and "at realistic density" from paper 2 before hold-H.
    * **Terrain and transport engineer (E).**
      * Geometry of the gap: a route climbing land of slope s at a grade of at most g needs at least s/g times the
        straight run, before turns. At s = 30 % and g = 15 %, that is already 2, and switchback turns, the 12 m
        radius and the ×10 band near existing streets add to it. In a fabric 3–4× as dense as real (fact 1), the
        ×10 band leaves little free land, so routes go long and break detour ≤ 4. The gap is mostly downstream of
        over-density (a mechanism, not tested).
      * The 3.7 km per run of vehicular pieces cut off by forced stairs also counts against G1 and is logged as D4
        required.
      * Changing the detour bound, the band or the 15 % cap now would be tuning on the look. Rejected.
    * **ML reviewer (M).**
      * With H3 gone, nothing in the primary is fitted on train-H or dev-H M1. "Learned fabric" stays under D4's
        wording rule and D5 ruling 9 (the Emilien-style baseline).
      * The externals must get the same treatment as the hybrid: no H3 (D4), matched by a declared density sweep,
        no parameter fitted to a P2 metric (D3).
      * The B arm is A0 + H3 + B with its own κ_B, i.e. the same gate plus a mask. With the gate failed, fitting
        κ_B would be a second gate design. Drop it.
    * **Game-tech reviewer (T).**
      * 11/504 drivable, about 37 kept runs per run in the unit and 3.7 km cut off by forced stairs: no designer
        would ship this as a drivable town. The claim must go.
      * The mask (designer-painted buildable area) and arterial-first growth remain the product path, in M21.
      * Any KAIST demo is reviewed at street level in Godot before it is shown to anyone.
    * **Devil's advocate (DA).**
      1. "Hold-H is now predicted to fail P1a's guard. Why spend about 1,400 CPU-h confirming a known failure?"
         Answer (S, Me): one pre-registered look, reported whatever it shows (plan §5). Skipping it after dev-H
         would be selective reporting. P1a's superiority part, P1b, P2, G1 and the matched externals are still
         informative, and paper 1's benchmark needs them on fresh geography. Recorded as the committee's
         prediction.
      2. "Petra's gate field is GLO-30, a surface model, so buildings steepen its slope classes and tighten the
         gate; e is unfair." Answer (S, U): the field was declared in F9 note 4 before e ran; KAIST, on the
         FABDEM field, fails too, and the train-H fragmentation (F11, FABDEM) points the same way. A second e with another field would be a forking
         path. Not adopted; recorded as a limitation of e.
      3. "An M6 gain on a fabric 3–4× too dense may only mean that more streets give connectors more to join."
         Answer: P1b (against terrain-blind A5b at matched added length) exists for this. It is unpiloted (D4d), as
         stated.
      4. "If H2 cannot make towns drivable, change it." Answer (all): post-look tuning of frozen constants. H2 stays
         as frozen; the claim narrows instead.
      5. "The 8192 m towns excluded in D5b will appear in hold-H, where nothing may be cut." Taken up in ruling 8.
  * **Sign-off round.** All seven approved the rulings below. DA records a dissent on ruling 4's consequence only:
    hold-H should be budgeted as paper 1's benchmark first and paper 2's confirmation second. The chair notes that
    the arms are the same either way; the order of reporting is for the papers.
  * **Rulings (chair).**
    1. **Bug fixes and errata. No generator, hybrid or metric code changes in D4b.**
       * **B1 (`pilot_n`, fact 6).** Logged. N_look stays **44**, the conservative value. The value under D4e's text
         (41; blocks 39) is reported beside it. The hashed analysis script (1ead940) is not edited.
       * **B2 (`projection`, fact 7).** Logged. Every budget from now on uses arithmetic means: **0.54 CPU-h per
         A0 (J, δ = 0) run with its hybrid and measure, at 4096 m.** The script is not edited; D6's budget table is
         computed from the arithmetic means of the stored records.
       * **B3 (F13's A0 process line, fact 8).** Corrected here: 1,899 s, 24,000 rounds, 44 of 64 windows; the cap
         binds in 327 of 504 runs. F13's text stays as written.
       * **B4 (wording).** The F13 correction's commit message (e714415) says "pooled over towns"; the statistic in
         F13 and in fact 1 is the median over towns. Minor F13 roundings: real 5–10 % 13.1 (not 13.2), A0 > 30 %
         5.7 (not 5.8).
    2. **Sweep grids for the external baselines, declared before any external is scored on dev-H.**
       * **Matching variable:** a settlement's unit-wide vehicular density (km per km² of unit land, all classes;
         D3 M1 on the unit crop), the hybrid's (H1 + H2) median over its runs. Per-class densities at the matched
         point are reported, never matched.
       * **Grid of target unit densities:** T ∈ {6, 9, 13.5, 20, 30, 45} km/km² (ratio 1.5). Reason: real dev-H
         unit densities run 5.4–21.5 (median 11.5); A0 (J, δ = 0) runs 4.9–40.8 (median 24.0), and the hybrid sits
         near A0.
       * **Per external** (no H3 on any of them, D4):

         | External | Density knob | Grid | Everything else |
         |---|---|---|---|
         | citygen P&M | stop when unit density reaches T (its M18 stop rule) | T as above | M18 settings (`m18_external.CG`); segment budget × max(1, unit km² / 1.47), so it never binds before T |
         | leastcostpath | anchors K | K ∈ {4, 6, 9, 13, 19, 28} | M18 settings (`m18_external.LCP`); routing inside the unit |
         | Emilien-style | target unit density T | T as above | frozen in its own design entry before D6 (D5 ruling 9) |
         | N0 (terrain-blind) | stop when unit density reaches T | T as above | run only if its whole-town mode passes a determinism test by D6; otherwise not run, and that is stated |

       * leastcostpath has no direct density knob. If its dev-H achieved densities do not span 6–45, the K grid may
         be extended once by ×1.5 steps at either end. That decision uses achieved M1 density only, before any
         other metric of it is read, and is logged.
       * **Interpolation:** each metric linear in log density between the two grid points that bracket the
         settlement's matching density (each point = the median over its runs). A settlement outside an external's
         achieved range is "unmatched": no extrapolation; the unmatched share is reported per external.
       * **Tuning budget:** at most 20 dev-H configurations per method (plan §5): the grid points plus any logged
         extension. No non-density parameter of any external is tuned. The hybrid's own fitted count is 0 (H3 is
         the identity).
       * **Seeds:** dev-H seeds 1–3 per grid point (Pareto fronts, descriptive); hold-H R = 4 per grid point.
       * **Learned contribution (D4):** H1 + H2 is applied to each external at the two grid points that bracket
         each hold-H settlement, chosen by the matching variable only, at R = 4.
       * **Mode:** whole-town (the settlement unit) only. Plan §5's tile mode is dropped for the externals, a
         declared deviation (compute; the unit has been the settlement since D3).
    3. **The drivability gap: H2 is not changed; the claim is narrowed.**
       * Fact 3: the kept runs are the declared detour rule binding, not a bug. Changing H2 now would be tuning on
         the look.
       * **Paper 2 does not claim "drivable networks".** D5 ruling 10's "drivable, grade-typed networks at realistic
         density" is replaced by: "grade typing that raises grade-limited access (M6) on the base generator's
         fabric". "At realistic density" is dropped too (ruling 4).
       * G1 stays a Holm key secondary as pre-registered. The per-unit "drivable" count is reported descriptively
         for every arm, with an exact (Clopper–Pearson) interval, and never called a property of the method. Pilot
         value: 11/504 (2.2 %).
       * Also reported: kept runs by reason, and the vehicular km cut off by forced stairs.
    4. **H3: acceptance fails (F14); the declared fallback applies.**
       * **H3 is the identity.** No second H3 design, no other κ, no other field, no re-run of e.
       * `m20-h3` is **not merged** into milestone-19: the hold-H generator stays the look's code. The branch is kept
         and pushed as the record (the gate off by default; acceptance a–d in F9 and F11, e in F14). Acceptance f is
         moot.
       * **The primary is H1 + H2 − A0 (J, δ = 0)**, as piloted. P1a = hybrid − A0; P1b = hybrid − (A0 + A5b) at
         matched added length; P2 as in D4. The density guard is unchanged.
       * **Declared prediction, before hold-H:** the density guard will probably fail on the 0–5, 5–10 and
         10–20 % classes (fact 4), so the intersection–union claim is expected to fail. Reported whatever happens.
       * The estimand is "A0 (J, δ = 0) under the D4d round cap" (D4e ruling 6).
       * The gate enters the graveyard table with F11, F12 and F14: it lowers density and fragments the network.
       * The secondaries "A0 (J, δ = 0) with its hybrid" and "H1 + H2 without H3" are now the primary; they are
         not run twice.
    5. **Train-H variance pilot: run now, on the fallback contrast.** Authorised by D5 ruling 6 (plan item 6),
       amended only in its base:
       * the 22 train-H towns on 4096 m domains (D5b confirmed, ruling 9); seeds 1–4 (R = 4); seed 1 is the F10 run;
       * the look's generator from milestone-19, unchanged: A0 (J, δ = 0), then H1 / H1 + H2, then measure;
       * contrast m6_15@unit, H1 + H2 − A0, paired;
       * N_train by the ANOVA of D5 ruling 6 with n = 22: v⁺ = 21 v̂ / χ²₀.₂₀,₂₁ = 1.360 v̂; block means as the
         sensitivity (run noise moved from R = 4 to R = 24 in the same way); the larger is used;
       * **N = max(44, N_train, 40)**;
       * driver `scripts/m20_trainh_pilot.py` (protocol in its docstring), committed before launch; only process
         lines are watched; `report` runs once, after every run is done.
    6. **κ_B and the built-up arm (D5 ruling 4): dropped.** The arm is A0 + H3 + B with its own κ_B, the same gate
       plus a mask. The gate failed acceptance, and refitting it under a mask would be a second H3 design. The arm
       was first in D5 ruling 7's cut order anyway. The mask moves to M21, with T's product path and the PI's
       spatially varying maximum (D5).
    7. **The KAIST mask demo (plan item 8): not run in M20.** It was A0 + H3 and A0 + H3 + B. It moves to M21 as
       exploratory work; any version shown to anyone is first reviewed at street level in Godot (T).
    8. **Hold-H budget for the arms that remain** (CPU-h at 4096 m; arithmetic means from the look; N = 44 until
       the pilot reports).

       | Arm | R | Runs | CPU-h per run | CPU-h |
       |---|---|---|---|---|
       | Primary: A0 (J, δ = 0) + H1 / H1 + H2 + measure | 24 | 1,056 | 0.54 | 570 |
       | A5b on A0 (P1b) + measure | 24 | 1,056 | ≈ 0.03 | ≈ 30 |
       | A5 (secondary, post-pass) | 8 | 352 | ≈ 0.02 | ≈ 7 |
       | Short-ramp constant at 40 m and 100 m (H2 only) | 8 | 704 | ≈ 0.10 | ≈ 70 |
       | FABDEM-input sensitivity (A0 + hybrid + measure) | 4 | 176 | 0.54 | 95 |
       | Externals: 4 × 6 grid points, + measure | 4 | 4,224 | ≤ 0.1 (citygen ≈ 0; N0 ≤ 0.2) | ≤ 450 |
       | Hybrid on externals, 2 bracketing points | 4 | 1,408 | ≈ 0.15 | ≈ 210 |
       | **Total** | | | | **≈ 1,430 CPU-h ≈ 10 days on 6 workers** |

       * The 11–24 Dec window holds about 2,000 worker-h. Each settlement above N = 44 adds about 13 CPU-h to the
         primary.
       * **Cut order if compute binds:** (1) hybrid on externals R 4 → 2; (2) externals R 4 → 2; (3) FABDEM
         sensitivity R 4 → 2; (4) 40 m / 100 m constants R 8 → 4; (5) A5 R 8 → 4. The primary's N and R and P1b's
         A5b are never cut.
       * **8192 m settlements (DA's point 5; referred to D6, outside D4b's remit).** An ungated A0 run on an 8192 m
         domain is about 19 h (F10's extrapolation), so one such town at R = 24 is about 460 CPU-h. Four of 26
         train-H towns needed 8192 m; none of the 21 dev-H reference units did. D4b recommends that D6, before the
         hold-H walk and without reading any hold-H data, apply D4d's core rule (4096 m domain on the
         population-weighted centroid; unit = polygon ∩ the 3,496 m square) to every hold-H settlement whose own
         domain would exceed 4096 m, labelled "town core". The settlement list itself is never cut.
    9. **Operator notes.**
       * **F9 (1)** "dropped" = the candidate is infeasible, as the water rule: confirmed as the implementation of D5
         ruling 3. **(2)** domain-wide land against unit ρ_c: confirmed. **(3)** H1/H2 not gated: confirmed (D4's
         H1/H2 are frozen). **(4)** GLO-30 32 m field at Petra / Machu Picchu: used in F14 as declared, and
         recorded as a limitation of e (DA 2). **(5)** "windows started" no longer measures truncation under the
         gate, and **(6)** the gate does much of the work: both moot under ruling 4. "Windows started", cap hits
         and the share of unit land in started windows stay logged for A0 (D4e ruling 6).
       * **F11 operator note** (one κ cannot fix flat and steep land): confirmed as a finding; the gate is not
         redesigned (ruling 4).
       * **D5b** (the four 8192 m train-H towns excluded from plan items 5–7, compute only, declared before any
         statistic was read): confirmed. It applies to the pilot (ruling 5); ρ_c keeps all 26.
       * **F13** errata: ruling 1 (B3, B4).
    10. **Claims, updated before hold-H.**
        * Paper 2: "grade typing that raises grade-limited access on the learned generator's fabric", with P1a's
          density guard predicted to fail and reported as such. Never "drivable" and never "at realistic density".
        * Paper 1 keeps the benchmark, the audit, F1, F8 (with M's sampler confound) and the density findings: the
          whole-town A0 over-builds flat and moderate land about 3.6× (dev-H medians), and a local density ceiling
          cuts length but fragments the network (F11, F14).
        * KAIST, Petra and Machu Picchu stay demonstrations (plan §8).
  * **What remains before D6 (by 10 Dec).**
    1. The train-H pilot finishes; `report` gives N_train and N (ruling 5).
    2. The externals: citygen and leastcostpath on the 4096 m town records (code adapted from the 2048 m sites, with
       a determinism test); the dev-H sweeps of ruling 2; N0's whole-town mode or its "not run" statement; the
       Emilien-style baseline frozen or declared not run (D5 ruling 9).
    3. The P2 margin from the real leave-one-out null (D3), and the dev-H P2 bundle unsealed only after the hybrid
       (H1 + H2 on A0) is frozen at D6.
    4. D6 itself: code, checkpoint, J config and metric hashes; N; the hold-H walk rule, including the 8192 m
       question (ruling 8); the budget with arithmetic means; the FABDEM-input sensitivity set-up.
    5. Owner: the IRB question to KAIST (plan §6), still open.
  * **Status.** D4b is the one amendment D4 allows. After it, only D6 remains before hold-H. Nothing of D6 or hold-H
    has been started.
* **D4b ruling 5 launched (1 Dec, 13:43 KST).** `scripts/m20_trainh_pilot.py run --workers 6` from milestone-19
  5ed1943 (nice 10; master PID 91032). 88 jobs (22 towns × seeds 1–4, seed-major; seed 1's A0 is F10's). Log
  `data/processed/m20/trainh/pilot/run.log`, per-job rows `data/processed/m20/trainh/pilot/runs.jsonl`. Planning
  estimate (arithmetic means: F10's ungated train-H A0 1,353 s; the look's hybrid 551 s, measure 20 s): about
  39 CPU-h, so about 7 h on 6 workers; expected finish around 21:00 KST. Only process lines are watched;
  `report` runs once after the last job.
* **D4b ruling 5 result: the train-H variance pilot (finished 1 Dec, 23:24 KST).** 88/88 runs ok, none re-run,
  none missing; `report` run once (`data/processed/m20/trainh/pilot/report.json`). Contrast H1 + H2 − A0 on
  m6_15@unit, 22 towns × 4 seeds:
  * Mean paired difference +0.0340 (median town +0.0346); **22/22 towns positive**.
  * Town-level ANOVA: s²_within 4.56e-4, s²_between 1.48e-4, v(24) 1.67e-4, 80 % upper bound 2.27e-4 →
    N_train = 37.2. Block sensitivity (19 one-degree blocks): N = 43.9. N_train = 43.9 (the larger).
  * **N = max(44, 43.9, 40) = 44.** Hold-H's N is unchanged from the look's.
  * Cost (for the D6 budget): A0 seeds 2–4 mean 1,497 s; hybrid mean 1,128 s (about 2× the 551 s planning value);
    55.0 CPU-h in all versus the 39 CPU-h estimate; wall 9.7 h on 6 workers. The D4d round cap was hit in 30 of
    the 66 new A0 runs. The hold-H budget is to be recomputed at D6 with these means.

## 2026-12-02

* **M22 committee (exploratory, train-H only): plan in `docs/M22_PLAN.md`.** Five reviewers (ML, statistics, urban
  planning / GIS, games / graphics, methods auditor); one blocking objection (where M22's confirmation towns come from)
  resolved by ruling 6 (a new sealed set, hold-H2, needs the PI's go). Nothing sealed was read; M20's D6 and hold-H
  look are unchanged (M22 ruling 1). Analyses: `scripts/m22_road_classes.py`, `scripts/m22_tile_class_check.py`,
  `scripts/m22_image_c2st_feasibility.py`; outputs `outputs/m22/`. Key measured facts (Mac, exploratory):
  * In whole-town mode the base neural generator (A0) puts 93.5 % of its street length in its pedestrian-type class
    "minor" (real train-H 1.25 %, training tiles 2.6 %); main roads 1.2 % (real 29 %); 718 vs 47 three- and four-way
    junctions per km² (22 towns × 4 seeds). Plain tile-mode sampling of the same network gives 2.8 % minor (24
    train-H windows), so the collapse comes from the whole-town sampler; E0 diagnoses it.
  * Real main roads vs ordinary streets (26 towns): median link grade 4.4 vs 6.8 % (25/26 towns), fall-line index
    0.41 vs 0.53 (25/26), continuous stroke 851 vs 269 m (26/26), dead-end links 0.1 vs 20 %. Main-road density
    5.3 → 1.1 km/km² from 0–5 % to > 30 % land; main share lower on steep land in 21/26 towns. No robust town-level
    slope relation (depends on the slope definition).
  * Tags vs functional hierarchy: stroke-length AUC for tagged main 0.83 (median), betweenness 0.70; main share
    0.08–0.79 by town, country effect p = 0.018 (Kruskal, exploratory).
  * Real density: variogram range median 392 m; terrain + position predict at most about 22 % of within-town density
    variation (peak at 384 m windows). Survey-1 pairs: "more ink = generated" gets 22/22.
