# M21 literature: novelty of the terrain-conditioned street-network generator

Compiled 2026-11-30. Focused search: WebSearch (standard and extended) plus WebFetch on primary pages. This review builds on `docs/M18_LITERATURE.md` (2026-11-25, about 50 papers) and `docs/M14_LITERATURE_AND_NOVELTY.md`. It adds the M21-specific questions: grade-aware post-passes with stair typing, the density gate, the hill-town benchmark, the "generators are too gentle" finding, and venues.

**Access labels.**
* **FT**: full text opened this session.
* **AO**: abstract or landing page only.
* **MD**: metadata only.
* **M18**: verified from an opened page in the M18 review; not re-opened today.

Nothing marked AO, MD or M18 is used for a fine-grained technical claim.

---

## 1. Closest prior work by area

### 1a. Procedural road and street generation on terrain

| Work | Venue / year | What it does | Terrain | Steep land / grade | Drivability guarantee | Real-town evaluation | Access |
|---|---|---|---|---|---|---|---|
| Parish & Müller, *Procedural Modeling of Cities* | SIGGRAPH 2001 | Extended L-system: global goals (patterns, density) and local constraints (water, elevation, snapping) | Elevation, water, density maps | "Follow least elevation" rule; no grade cap | No | Qualitative | M18 (FT) |
| Chen, Esch, Wonka, Müller, Zhang, *Interactive Procedural Street Modeling* | ACM TOG 27(3), SIGGRAPH 2008 | Streets traced from tensor fields; a height field makes major streets follow contours | Height map, water, parks | Contour following | No | Qualitative | AO + M18 (FT) |
| Galin, Peytavie, Maréchal, Guérin, *Procedural Generation of Roads* | CGF 29(2), Eurographics 2010 | One road between two points: weighted anisotropic shortest path, terrain carving, bridges and tunnels | Slope, curvature, water, forest | **Slope cost plus a hard maximum slope** | Per road, by construction | Qualitative | AO + M18 (FT) |
| Galin, Peytavie, Guérin, Beneš, *Authoring Hierarchical Road Networks* | CGF 30(7), Pacific Graphics 2011 | Hierarchical network between user-placed settlements; non-Euclidean metric; path merging | Slope, water, vegetation | Anisotropic metric | Per path | Qualitative | AO + M18 (FT) |
| Emilien, Bernhardt, Peytavie, Cani, Galin, *Procedural Generation of Villages on Arbitrary Terrains* | Visual Computer 28, 2012 | Interest maps → seeds and roads → anisotropic parcels → slope-adapted houses (houses get stairs) | Slope, water, interest | **Mountain hamlets**; roads with maximum slope and curvature | Per road | Compared against real data (qualitative) | AO + M18 (FT) |
| J. Beneš, Wilkie, Křivánek, *Procedural Modelling of Urban Road Networks* | CGF 33(6), 2014 | Traffic simulation grows major roads; minor roads by pattern | Elevation, waterways | Pathfinding from Galin 2010 | No | Qualitative | AO + M18 (FT) |
| Vanegas, Aliaga, Beneš, Waddell, *Interactive Design of Urban Spaces using Geometrical and Behavioral Modeling* | ACM TOG 28(5), SIGGRAPH Asia 2009 | Couples behavioural simulation with roads, blocks and buildings | Not central | No | No | Synthetic | AO |
| Nishida, Garcia-Dorado, Aliaga, *Example-Driven Procedural Urban Roads* | CGF 35(6), 2016 | Example patches plus statistics: **arterials first, local streets seeded along arterials**; slope threshold, contour bending | Height, water | **Segments bent perpendicular to the gradient, removed if too steep** | Slope threshold on segments | Statistics vs example | AO + M18 (FT) |
| Berwaldt, Bettker, Pozzer, *Procedural Generation of Favela Layouts on Arbitrary Terrains* | SBGames 2020 | A* roads with an exponential slope penalty; **maximum street slope**; zigzag streets; more dead ends on steep land | Height | **Zigzag and switchback-like streets under a slope cap**; no stairs found in the text | Slope cap on edges | Visual only; timings | FT (text grep) |

**Takeaway.** Grade caps, contour following, switchback-like zigzags and arterial-then-local growth are all established procedurally. None of these works learns local streets from data, types stairs, or measures grade distributions against real towns.

### 1b. Learned / neural street-network generation

| Work | Venue / year | Representation | Conditioning | Terrain | Evaluation | Access |
|---|---|---|---|---|---|---|
| Hartmann, Weinmann, Wessel, Klein, *StreetGAN* | WSCG 2017 | Raster GAN → extracted graph | Style of an example patch | No | Block statistics, visual | AO |
| Kempinska & Murcio, *Modelling urban networks using VAEs* | Applied Network Science 4, 2019 | 64×64 raster VAE | None (1,059 cities) | No | Network metrics in latent space | AO |
| **Chu et al., *Neural Turtle Graphics*** | ICCV 2019 (oral) | **Vector graph, autoregressive node/edge growth from a queue (encoder–decoder RNN)** | City ID, partial sketch; aerial image (parsing variant) | **No** | Diverse metrics on OSM; SpaceNet parsing | AO + M18 (FT) |
| Owaki & Machida, *RoadNetGAN* | ICONIP 2020 (CCIS 1332) | NetGAN random walks with displacements | Start node | No | n.v. | MD |
| Kelvin & Anand, *Procedural Generation of Roads with cGANs* | SIGGRAPH 2020 poster; IEEE BigMM 2020 | Pix2pix: primary-road sketch → secondary roads | Primary roads | No | Qualitative | AO |
| Fang, Yang, Jin, *DeepStreet* (arXiv 2010.04365) and *Incorporating planning intelligence…* (arXiv 2010.04536; J. Urban Technology 2021) | 2020–21 | Raster inpainting | Surrounding streets, SRTM elevation, slope aspect, junctions | **Yes** | Qualitative, model variants | M18 (FT) |
| **Fang, Qi, Fan, Huang, Jin, Yang, *A topography-aware approach to the automatic generation of urban road networks*** | **IJGIS 36(10), 2022** | Raster GAN inpainting with a geo-extractor gate and a geo-merging bypath | Surrounding streets, junction nodes, **7 DEM channels** (elevation, slope, aspect, 4 hillshades; 30 m DEM) | **Yes: hilly Italian towns** (train Florence, Perugia; test Rome, Siena; about 56k samples) | **Pixel MAE/MSE only**; the paper itself says the task "lacks good quantitative evaluation metrics" | **FT** |
| Fang, *A study of street network configurations using deep learning* (TopoStreet / StreetGEN) | PhD thesis, Cambridge 2022 | GAN | Topography | **Hilly vs flat gap**: APE on length-weighted choice falls from 17.02 % to 3.56 % | Same four cities | AO |
| Birsak, Kelly, Para, Wonka, *Large-Scale Auto-Regressive Modeling of Street Networks* | arXiv 2209.00281, 2022 | VQ index field + transformer → graph | Density, land/water, P1 roads for P2 | **No elevation** | vs prior work | AO + M18 (FT) |
| Yang, Zhu, Feng, *City Street Layout Generation via Conditional Adversarial Learning* | arXiv 2305.08186 (2023; Chinese journal version 2025) | cGAN image → graph | Natural and socio-economic rasters | Partly (elevation per M18) | "Visual and structural" similarity | AO |
| Gu, Zhang, Lyu, Ge, *Generating Urban Road Networks with Conditional Diffusion Models* | IJGI 13(6):203, 2024 | Raster DDPM → vectorised | Four context factors incl. intersections (most important); geographic barriers | Partly | 5 US cities; image metrics plus degree and length differences | AO |
| Zhou, Li, Zhang, Wang, Qin, Liu, *A novel transformer-based graph generation model for vectorized road design* | CAVW 35(3), 2024 | **Terrain → road density map → transformer → vector graph** | Elevation, water, vegetation | **Yes (non-urban roads)** | n.v. | M18 (AO) |
| Li et al., *RoBus* dataset | arXiv 2407.07835 (2024); *Computers* 15(8), 2026 | Raster + graphs + text, 72,400 samples | Roads, water, green, buildings, density | **No DEM** | FID, bearing entropy, "traffic convenience" | AO + M18 |
| Dong et al., *DRoLaS* (ICMR 2025); Feng et al., *CaRoLS* (Computers & Graphics 133, 2025) | 2025 | Diffusion, hierarchical road layouts | Natural and socio-economic conditions (DEM n.v.) | n.v. | n.v. | M18 (AO / MD) |
| Wang, Wen, Min, Luo, *GraphWalker* | IJCAI 2025 | Latent diffusion over walks | GPS trajectories (map inference, not design) | No | Map-inference metrics | AO |
| Guo, Jin, Xu, *SCOPE* | IJCNN 2026 | AR transformer for nodes + edge predictor | Global context; >35k cities | n.v. | Edge AP, graph statistics | M18 (AO) |
| **Li et al., *RoadWeaver*** | arXiv 2608.11580, Aug 2026 | **Learned skeleton (VQ-VAE + masked transformer) → procedural tensor-field local roads → A\* reconnection** | Style, density, gridness, radialness, organicness, bearing entropy | **No terrain** | Dead-end, cycle, LCC, reachability; vs MetaDrive, RoadGen, HDMapGen | M18 (FT\*) |

Layout and 3D-city generators take roads as given or as raster "stuff": GlobalMapper (ICCV 2023), COHO (ECCV 2024, 330 US cities), InfiniCity (ICCV 2023), CityDreamer (CVPR 2024), CityGen (arXiv 2312.01508), CityX (arXiv 2407.17572, LLM agents + procedural Blender), and CityGenAgent (arXiv 2602.05362, block and building programs; the abstract does not mention roads). None generates terrain-aware street graphs (all AO).

**No "street-network diffusion on graphs conditioned on terrain" was found.** Graph-native diffusion for roads exists only for map inference (GraphWalker) or without terrain.

### 1c. Hybrid procedural + learned

| Work | What is learned | What is procedural | Terrain | Access |
|---|---|---|---|---|
| Ritchie, Thomas, Hanrahan, Goodman, *Neurally-Guided Procedural Models* (NeurIPS 2016) | Networks that set the random choices of a procedural program | The program | No | AO |
| Ritchie, Mildenhall, Goodman, Hanrahan, *Controlling procedural modeling programs with stochastically-ordered SMC* (ACM TOG 34(4), SIGGRAPH 2015) | Nothing (inference) | **SMC over procedural programs**: the precedent for our SMC sampler | No | AO |
| Nishida et al. 2016 | Example statistics (non-parametric) | Arterials, then local growth | Yes | M18 (FT) |
| Kelvin & Anand 2020 | Secondary roads (cGAN) | Primary-road sketch | No | AO |
| Birsak et al. 2022 | Both levels | — (P1 conditions P2) | No | M18 |
| **RoadWeaver 2026** | **Global skeleton** | **Local roads (tensor field) + A\* repair** | **No** | M18 (FT\*) |
| CityX 2024, CityGenAgent 2026 | LLM planning of programs | Procedural geometry | Not for roads | AO |

**RoadWeaver is the inverse of M21.** It learns the skeleton and grows local streets procedurally, without terrain. M21 builds the skeleton procedurally (grade-capped least-cost) and grows local streets with a learned terrain-conditioned model.

### 1d. Terrain-adaptive and hill-town street generation specifically

* **Procedural:** Emilien 2012 (mountain hamlets), Galin 2010/2011, Nishida 2016 (slope bending), and Berwaldt et al. 2020 (favelas: zigzag streets under a slope cap).
* **Learned:** Fang 2022 and its TopoStreet thesis (the same four Italian cities, including the hill towns Siena and Perugia), Fang 2020 (DeepStreet), and Zhou 2024 (non-urban).
* **Stairs:** I found no paper that types streets as stairs or step-streets, or guarantees a drivable subnetwork on steep land. The only stair handling found is Emilien 2012 (building-level stairs) and hobby game code (GitHub *ProceduralRoads*, not citable as research).
* **Real-world grade data:** Boeing, *Street Network Models and Indicators for Every Urban Area in the World* (Geographical Analysis 2022, arXiv 2009.09106). It reports mean and median absolute street grade for 8,914 urban areas from about 30 m DEMs (M18 FT). Yang et al. 2021 (IJGI) find that relief correlates most with circuity, and Zhou, Bao & Liu 2022 (IJGI) find terrain-variation components (both M18 AO).

### 1e. Evaluation methodology

* **Street-network morphometrics:**
  * Boeing 2019 (*Urban Spatial Order*, Applied Network Science): orientation entropy, φ, circuity.
  * Boeing 2025 (Transactions in GIS): intersection consolidation; a 14 % median overcount without it.
  * Louf & Barthelemy 2014: block shape, P(Φ | A).
  * Barrington-Leigh & Millard-Ball 2019: SNDi.
  * Barthelemy & Boeing 2025 (PRL): a universal null model.
* **Generator evaluation:**
  * NTG metrics.
  * Gu 2024: image and degree metrics.
  * RoBus: FID, bearing entropy, traffic convenience.
  * RoadWeaver: dead-end and cycle ratios, LCC.
  * **Dobbie & Johansson 2026 (CitySprout), EPJ Data Science**: a framework for evaluating procedurally generated layouts against 6 OSMnx cities; no terrain (M18).
  * Raimbault 2021 (arXiv 2109.15206): benchmark of generative-model families by the feasible space of network measures (AO).
* **Metric validity:** O'Bray, Horn, Rieck, Borgwardt, *Evaluation Metrics for Graph Generative Models: Problems, Pitfalls, and Practical Solutions* (ICLR 2022) audits MMD-based graph metrics (AO). This is the closest precedent for an adversarial audit of metrics, but for generic graphs, not street networks.
* **Pre-registration in ML:** NeurIPS 2020 and 2021 pre-registration workshops (PMLR 181) (AO). I found **no pre-registered evaluation in street-network or urban-generation work.**
* **No benchmark of generators on real hill towns stratified by slope class was found.** Fang 2022 compares hilly and flat areas only by pixel error.

---

## 2. Differences from UrbanMorph, paper by paper (the closest eight)

1. **Fang et al. 2022 (IJGIS)**: the closest learned work. It is DEM-conditioned, on Italian hill towns, at a similar tile scale. It differs from ours in four ways:
   * raster inpainting, given surrounding streets *and* junction nodes;
   * no vector graph, no whole-town generation, no drivability notion;
   * evaluation by pixel MAE/MSE against a single ground truth;
   * no grade analysis of the generated streets.
2. **Neural Turtle Graphics 2019 (ICCV)**: the same model family (autoregressive vector growth). It has no terrain, no grade, and no post-passes beyond node merging.
3. **RoadWeaver 2026 (arXiv)**: the closest hybrid. Its split of learned and procedural parts is the reverse of ours, it has no terrain, and its connectivity comes from post-hoc A\* repair.
4. **Nishida et al. 2016 (CGF)**: arterials first, then local streets along them, with slope rules. It is example-based rather than learned, and has no stairs and no grade-distribution evaluation.
5. **Zhou et al. 2024 (CAVW)**: terrain → density map → vector graph. It is the precedent for learning density from terrain (contribution vi), but for non-urban roads, one-shot rather than autoregressive, and with evaluation n.v.
6. **Galin et al. 2010 / 2011 (CGF)**: grade-capped least-cost routing and hierarchy. This is the precedent for the M21 main-road skeleton.
7. **Emilien et al. 2012 (Visual Computer)**: procedural settlements on steep terrain (hamlets). It is not learned and has no quantitative realism evaluation.
8. **Berwaldt et al. 2020 (SBGames)**: a slope cap with zigzag streets on steep terrain. It is the nearest precedent for switchbacks, but has no stairs and only visual evaluation.

Also relevant: Dobbie & Johansson 2026 (evaluation framework, no terrain), Boeing 2022 (real grade baselines), and Ritchie et al. 2015 (SMC for procedural models).

---

## 3. Novelty verdict per contribution

| # | Contribution | Verdict | Strongest prior art | Notes for framing |
|---|---|---|---|---|
| i | Learned terrain-conditioned local-street model inside a procedural skeleton | **Incremental (narrowly new combination)** | RoadWeaver 2026 (reverse split, no terrain); Nishida 2016 (arterials then locals, slope rules, not learned); Fang 2022 (learned, terrain, raster) | The specific pairing (procedural grade-capped skeleton + learned DEM-conditioned vector infill, hill towns) is unoccupied, but each half is known. Claim it as a system design, not a core contribution. |
| ii | Drivability-guaranteed grade-aware post-processing with stair typing | **Grade-capped routing and switchbacks are done. Stair typing plus a guaranteed drivable subnetwork appears new, but it is engineering-level.** | Galin 2010 (max slope), Nishida 2016, Berwaldt 2020 (zigzag under a slope cap), Parish & Müller (bridges and tunnels) | Novel angle: a *typed* network (drivable vs stair/pedestrian) with a connectivity guarantee for the drivable layer, evaluated against real stair/step-street shares in OSM (`highway=steps`). Without that real-data comparison it is a heuristic. |
| iii | Local density gate (length within 128 m ≤ κ × real per-slope-class density) | **Incremental** | Density maps as inputs (Parish & Müller, Birsak 2022, RoBus); NTG's density limit; Zhou 2024's density map | A data-calibrated, slope-stratified cap is a reasonable detail, not a contribution. |
| iv | Hill-town benchmark + pre-registered metric suite + adversarial metric audit + sealed held-out towns | **Clearly new in this domain** | Fang 2022 (4 cities, pixel error); CitySprout 2026 (no terrain); O'Bray 2022 (metric audit, generic graphs); NeurIPS pre-registration workshops | The strongest contribution. No street-network work found with slope-stratified real-town benchmarks, pre-registration, or adversarial fake-network tests of the metrics. |
| v | Finding: real hill-town streets are steeper than any generator (about 20 % of length above 15 % grade vs 1–9 %) | **New as a finding** (the ingredients exist) | Boeing 2022 publishes real grades but does not compare them with generators. Galin 2010, Nishida 2016 and Berwaldt 2020 build in gentle grades by design. | Strong and citable if robust to DEM resolution (Boeing uses about 30 m; M18 warns not to compare absolute grades across DEMs) and to OSM `steps`/footway filtering. It implies that grade caps, the standard procedural device, systematically break realism on steep land. |
| vi | Learning a density map from terrain | **Already done (not ours to claim)** | Zhou 2024 (terrain → density map → graph); Birsak 2022 and Parish & Müller (density as input) | Cite Zhou 2024; present ours as an ablation or component only. |

Two further items are not claimable as methods: the SMC sampler with terrain potentials (Ritchie 2015, Lew 2023, Zhao 2024; see M14/M18) and the whole-town windowed generation (Birsak 2022 sliding window; NTG).

---

## 4. Venues

| Venue | Fit | What it would require |
|---|---|---|
| **CEUS** (Computers, Environment and Urban Systems) / **EPB-B** (Environment and Planning B: Urban Analytics and City Science) | **Best fit for (iv)+(v)** | A benchmark-and-evaluation paper: the slope-stratified hill-town data set, the metric suite, the audit, and the "too gentle" finding across several generators (procedural baselines + ours + Fang-style raster if feasible). Urban-science interpretation (why real towns are steep: pre-automobile fabric, stairs, pedestrian streets). Data and code release. No SOTA method needed. |
| **IJGIS** | Strong; Fang 2022 published here | The same as above, plus a clear GIScience method angle (terrain-conditioned vector generation). Must position directly against Fang 2022 and ideally re-run their released figshare model as a baseline. |
| **GIScience** (conference; LIPIcs) | Good short-paper venue | An 8–15-page paper on the finding (v) plus the benchmark protocol. A fast path to a citable first claim. |
| **NeurIPS Datasets & Benchmarks** | Possible for (iv) | Public, licence-clean data (OSM ODbL, DEM licences per country), hosting, datasheet and Croissant metadata, several learned baselines (NTG-family, raster diffusion/GAN), held-out splits, and a metric-validity study. A high bar on scale and baseline breadth. |
| **Eurographics / CGF / Pacific Graphics** | Possible for (i)+(ii) as a system | Visual quality at street level, comparisons with Nishida, Galin and Emilien-style procedural baselines, runtime, controllability, an ablation of the post-passes, and ideally a perceptual user study. The learned-in-procedural split needs a sharper technical idea than "combine". |
| **SIGGRAPH / TOG** | Weak at present | Would need a substantial technical novelty (e.g. a new generative formulation of typed, grade-feasible networks) and production-quality results. Not recommended. |
| **IEEE Conference on Games (CoG)** / **FDG** / **SBGames** | Good for the M21 prototype | A PCG framing (playable, drivable hill towns), a short paper, and a lighter evaluation bar. Precedent: the favela paper at SBGames. |

**Recommended framing.** Lead with evaluation: *"Generated street networks are too gentle: a pre-registered, slope-stratified benchmark of street generators on real hill towns."* Contributions in order:
1. the benchmark plus the audited metric suite (iv);
2. the empirical finding (v), with robustness to DEM resolution and OSM tagging;
3. a terrain-conditioned learned generator with grade-typed post-processing (i–iii) as the strongest *baseline*, which narrows but does not close the gap.

Target CEUS or EPB-B (or IJGIS). Possibly send the finding first to GIScience as a short paper and the M21 prototype to CoG.

---

## 5. Gaps and unverified items

* **Not verified (blocked or abstract-only):**
  * Zhou 2024 full text (CAVW, Wiley 403);
  * CaRoLS and DRoLaS methods;
  * Gu 2024's exact four factors;
  * RoadNetGAN evaluation;
  * the SCOPE details.
* **Two items to settle before submission:**
  * **Zhou 2024** must be read before claiming anything about learned terrain → vector roads.
  * **Library search needed:** run a Scopus / Web of Science search for "street network" AND (generat\*) AND (slope OR terrain OR hill\*) from 2024 to 2026. No 2026 terrain-conditioned graph generator was found in web search, but web search is not exhaustive.
* **Not found despite searching** (stated so, not assumed absent):
  * a "street network diffusion" paper conditioned on terrain;
  * any generator that types stairs;
  * any study comparing generator grade distributions with real ones.
* **Not included as literature:** GitHub *ProceduralRoads* (stair fallback rules) is hobby code, not research.

---

## References

Access labels as above. Where M18 holds the full verification, see `docs/M18_LITERATURE.md`.

1. Parish, Y. & Müller, P. (2001). Procedural modeling of cities. SIGGRAPH 2001, 301–308. https://history.siggraph.org/?p=116923 (M18)
2. Chen, G., Esch, G., Wonka, P., Müller, P., Zhang, E. (2008). Interactive procedural street modeling. ACM TOG 27(3):103. https://web.engr.oregonstate.edu/~zhange/images/street_sig08.pdf (AO; M18 FT)
3. Vanegas, C., Aliaga, D., Beneš, B., Waddell, P. (2009). Interactive design of urban spaces using geometrical and behavioral modeling. ACM TOG 28(5). https://www.cs.purdue.edu/homes/bbenes/papers/Vanegas09ToG.pdf (AO)
4. Galin, E., Peytavie, A., Maréchal, N., Guérin, E. (2010). Procedural generation of roads. CGF 29(2):429–438. https://perso.liris.cnrs.fr/egalin/Articles/2010-roads.pdf (AO; M18 FT)
5. Galin, E., Peytavie, A., Guérin, E., Beneš, B. (2011). Authoring hierarchical road networks. CGF 30(7):2021–2030. https://perso.liris.cnrs.fr/eric.guerin/download/pg2011.pdf (AO; M18 FT)
6. Emilien, A., Bernhardt, A., Peytavie, A., Cani, M.-P., Galin, E. (2012). Procedural generation of villages on arbitrary terrains. Visual Computer 28:809–818. https://hal.archives-ouvertes.fr/hal-00694525 (AO; M18 FT)
7. Beneš, J., Wilkie, A., Křivánek, J. (2014). Procedural modelling of urban road networks. CGF 33(6):132–142. https://cgg.mff.cuni.cz/~jaroslav/papers/2014-cities/ (AO; M18 FT)
8. Nishida, G., Garcia-Dorado, I., Aliaga, D. (2016). Example-driven procedural urban roads. CGF 35(6):5–17. https://www.cs.purdue.edu/cgvlab/www/publications/nishida2016example (AO; M18 FT)
9. Berwaldt, N. L. P., Bettker, R. V., Pozzer, C. T. (2020). Procedural generation of favela layouts on arbitrary terrains. SBGames 2020. https://www.sbgames.org/proceedings2020/ComputacaoFull/209687.pdf (FT, text search)
10. Hartmann, S., Weinmann, M., Wessel, R., Klein, R. (2017). StreetGAN: towards road network synthesis with generative adversarial networks. WSCG 2017, 133–142. https://otik.zcu.cz/bitstream/11025/29554/1/Hartmann.pdf (AO)
11. Kempinska, K. & Murcio, R. (2019). Modelling urban networks using variational autoencoders. Applied Network Science 4:114. https://arxiv.org/abs/1905.06465 (AO)
12. Chu, H. et al. (2019). Neural Turtle Graphics for modeling city road layouts. ICCV 2019. https://arxiv.org/abs/1910.02055 (AO; M18 FT)
13. Owaki, T. & Machida, T. (2020). RoadNetGAN: generating road networks in planar graph representation. ICONIP 2020, CCIS 1332:535–543. https://doi.org/10.1007/978-3-030-63820-7_61 (MD)
14. Kelvin, L. Z. & Anand, B. (2020). Procedural generation of roads with conditional generative adversarial networks. IEEE BigMM 2020; SIGGRAPH 2020 poster. https://dl.acm.org/doi/fullHtml/10.1145/3388770.3407422 (AO)
15. Fang, Z., Yang, T., Jin, Y. (2020). DeepStreet: a deep learning powered urban street network generation module. arXiv 2010.04365. https://arxiv.org/abs/2010.04365 (M18)
16. Fang, Z., Jin, Y., Yang, T. (2020/2021). Incorporating planning intelligence into deep learning: a planning support tool for street network design. arXiv 2010.04536; J. Urban Technology. https://arxiv.org/abs/2010.04536 (M18 FT)
17. Fang, Z., Qi, J., Fan, L., Huang, J., Jin, Y., Yang, T. (2022). A topography-aware approach to the automatic generation of urban road networks. IJGIS 36(10):2035–2059. https://doi.org/10.1080/13658816.2022.2072849 (FT)
18. Fang, Z. (2022). A study of street network configurations using deep learning. PhD thesis, University of Cambridge. https://www.repository.cam.ac.uk/items/c40f73eb-20ce-4b58-b1ea-96189030a3e1 (AO)
19. Birsak, M., Kelly, T., Para, W., Wonka, P. (2022). Large-scale auto-regressive modeling of street networks. arXiv 2209.00281. https://arxiv.org/abs/2209.00281 (AO; M18 FT)
20. Yang, L., Zhu, C., Feng, T. (2023/2025). City street layout generation via conditional adversarial learning. arXiv 2305.08186. https://arxiv.org/abs/2305.08186 (AO)
21. Gu, X., Zhang, M., Lyu, J., Ge, Q. (2024). Generating urban road networks with conditional diffusion models. IJGI 13(6):203. https://doi.org/10.3390/ijgi13060203 (AO)
22. Zhou, P., Li, C., Zhang, J., Wang, C., Qin, H., Liu, L. (2024). A novel transformer-based graph generation model for vectorized road design. CAVW 35(3):e2267. https://doi.org/10.1002/cav.2267 (M18 AO)
23. Li, T. et al. (2024/2026). RoBus: a multimodal dataset for controllable road networks and building layouts generation. arXiv 2407.07835; Computers 15(8):488. https://arxiv.org/abs/2407.07835 (AO; M18)
24. Dong, S. et al. (2025). DRoLaS: diffusion-based coarse-to-fine conditional synthesis of hierarchical road layouts. ICMR 2025. https://doi.org/10.1145/3731715.3733316 (M18 AO)
25. Feng, T. et al. (2025). CaRoLS: condition-adaptive multi-level road layout synthesis. Computers & Graphics 133:104451. https://doi.org/10.1016/j.cag.2025.104451 (M18 MD)
26. Wang, J., Wen, H., Min, G., Luo, M. (2025). High-fidelity road network generation with latent diffusion models (GraphWalker). IJCAI 2025, 6307–6315. https://www.ijcai.org/proceedings/2025/702 (AO)
27. Guo, Jin, Xu (2026). SCOPE: bridging global form and local geometry for urban street network generation. IJCNN 2026. https://doi.org/10.1109/ijcnn69854.2026.11728797 (M18 AO)
28. Li, Y. et al. (2026). RoadWeaver: large-scale lane-level HD map generation from scratch for autonomous driving simulation. arXiv 2608.11580. https://arxiv.org/abs/2608.11580 (M18 FT\*)
29. He, L. & Aliaga, D. (2023). GlobalMapper: arbitrary-shaped urban layout generation. ICCV 2023. https://arxiv.org/abs/2307.09693 (AO)
30. He, L. & Aliaga, D. (2024). COHO: context-sensitive city-scale hierarchical urban layout generation. ECCV 2024. https://arxiv.org/abs/2407.11294 (AO)
31. Lin, C. H. et al. (2023). InfiniCity: infinite-scale city synthesis. ICCV 2023. https://arxiv.org/abs/2301.09637 (AO)
32. Xie, H., Chen, Z., Hong, F., Liu, Z. (2024). CityDreamer: compositional generative model of unbounded 3D cities. CVPR 2024. https://arxiv.org/abs/2309.00610 (AO)
33. Deng, J. et al. CityGen: infinite and controllable city layout generation. arXiv 2312.01508. https://arxiv.org/abs/2312.01508 (AO)
34. Zhang, S. et al. (2024). CityX: controllable procedural content generation for unbounded 3D cities. arXiv 2407.17572. https://arxiv.org/abs/2407.17572 (AO)
35. Liu, Z. et al. (2026). Imagine a City: CityGenAgent for procedural 3D city generation. arXiv 2602.05362. https://arxiv.org/abs/2602.05362 (AO)
36. Ritchie, D., Mildenhall, B., Goodman, N., Hanrahan, P. (2015). Controlling procedural modeling programs with stochastically-ordered sequential Monte Carlo. ACM TOG 34(4). https://dritchie.github.io/pdf/sosmc.pdf (AO)
37. Ritchie, D., Thomas, A., Hanrahan, P., Goodman, N. (2016). Neurally-guided procedural models. NeurIPS 2016. https://arxiv.org/abs/1603.06143 (AO)
38. Boeing, G. (2019). Urban spatial order: street network orientation, configuration, and entropy. Applied Network Science 4:67. https://arxiv.org/abs/1808.00600 (M18 FT)
39. Boeing, G. (2022). Street network models and indicators for every urban area in the world. Geographical Analysis 54(3). https://arxiv.org/abs/2009.09106 (M18 FT)
40. Boeing, G. (2025). Topological graph simplification solutions to the street intersection miscount problem. Transactions in GIS. https://arxiv.org/abs/2407.00258 (M18 FT)
41. Louf, R. & Barthelemy, M. (2014). A typology of street patterns. J. R. Soc. Interface 11:20140924. https://arxiv.org/abs/1410.2094 (M18 FT)
42. Dobbie, C. & Johansson (first names not checked) (2026). Comparing urban network morphologies: a new living metric and a framework for evaluating procedurally generated city layouts (CitySprout). EPJ Data Science 15:76. https://doi.org/10.1140/epjds/s13688-026-00694-7 (M18; second author's initial not checked)
43. Raimbault, J. (2021). Complementarity of generative models for road networks. arXiv 2109.15206. https://arxiv.org/abs/2109.15206 (AO)
44. O'Bray, L., Horn, M., Rieck, B., Borgwardt, K. (2022). Evaluation metrics for graph generative models: problems, pitfalls, and practical solutions. ICLR 2022. https://arxiv.org/abs/2106.01098 (AO)
45. NeurIPS 2021 Workshop on Pre-registration in Machine Learning, PMLR 181. https://proceedings.mlr.press/v181 (AO)
46. Yang, Jiang, Chao, Li, Liu (2021). Influence of relief degree of land surface on street network complexity in China. IJGI 10(10):705. https://doi.org/10.3390/ijgi10100705 (M18 AO)
47. Zhou, Bao, Liu (2022). Mapping urban forms worldwide: an analysis of 8910 street networks and 25 indicators. IJGI 11(7):370. https://doi.org/10.3390/ijgi11070370 (M18 AO)
48. Post, O. J., Ledoux, H., Patil, A. (2026). A proposed framework for generating plausible cities (CityStack). ISPRS Annals XII-4/W1-2026:277–284. https://isprs-annals.copernicus.org/articles/XII-4-W1-2026/277/2026/ (M18 FT)
