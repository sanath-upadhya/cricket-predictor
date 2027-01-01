# Milestone 14 — Model improvements (gated feature families, ODI weather, 5-seed ensembles)

Status: implemented and validated; bundle format **v7**
(`m14-t20-odi-test-v1`). **2026 remains sealed** — no 2026 row was loaded
for training, tuning, feature fitting or metrics at any point.

Headline, honestly: most of what was tried did **not** ship. Of four new
input families measured per format, only remaining-resource strength for
ODI passed its gate. What ships is: ODI remaining resources + ODI morning
weather + 5-seed ensembles for T20 and ODI, with particle-filter
constants refit and re-gated for the new models. The Test model is
unchanged from Milestone 13: its Milestone 14 arms could not be measured
in the available environment (below), and the Test draw recalibration
failed its predeclared gate and stays disabled.

## Protocol (predeclared before any 2025 evaluation)

Written 2026-12-30 before evaluating any new variant on 2025. Unchanged
from earlier milestones: train pre-2025, inner-validate calendar 2024
(early stopping + temperature), validate calendar 2025 once per
predeclared variant, match-bootstrap 95% CIs (1,000 resamples). Same
architecture/hyperparameters as shipped per format unless the variant
itself changes seed count.

Gates:

- Each new input family is a separate ablation per format vs the
  shipped-equivalent reference on identical 2025 rows. A family ships
  for a format only if the log-loss difference CI is entirely below zero
  **and** binned ECE worsens by at most 0.002. Failures stay off for
  that format, disclosed.
- Seed ensembling: shipped models used 3 seeds (42/43/44). Ship 5 seeds
  only if 5-vs-3 improves 2025 log loss (CI below zero) within
  bundle/latency/RSS budget.
- ODI weather had already passed its gate on 2026-12-29
  (1.3023 → 1.3013, CI [-0.0014, -0.0005]); Milestone 14 enables it
  through repo code, retrains, and re-gates.
- Test draw recalibration: fit on pre-2025 only; ship only if 2025
  replay W/D/L log loss and draw calibration improve against
  predeclared criteria (see draw section).
- Combined shipped configuration re-validated once per format;
  particle filter refit on 2024 and re-gated on 2025 per format;
  simulator replay spot checks; exact DP re-verified.

## Audits, coverage and licensing

Four families were implemented as 75 new point-in-time columns
(`FEATURE_COLUMNS` 152 → 227): remaining resources (`rem_*`, 20),
experience/workload (`exp_*`, 34), venue physics (4), player
attributes + age (`attr_*` 8 + `age_*` 9). Shipping is per format, so
the served encoders carry only the columns that passed for that format
(T20 shipped set 125 columns; ODI shipped + remaining resources +
weather).

- **Remaining-resource strength** — derived from Cricsheet (ODC-BY)
  already in use: quality of batting/bowling resources still to come
  (remaining batters'/bowlers' point-in-time strength, wickets in hand
  interacted with who is left). Fully clean.
- **Experience/workload** — derived from Cricsheet: career span, days
  since debut, time-windowed balls bowled/faced, acute:chronic
  workload, cross-format workload. Fully clean.
- **Venue physics** — altitude only. `data/reference/venues_physics.csv`
  covers 429/431 venues via the Open-Meteo Elevation API over the
  Copernicus DEM GLO-90 (CC BY 4.0); coordinates are city centroids, so
  altitude is approximate in terrain. **Boundary dimensions were
  deferred**: no clean bulk source exists (specialist sites publish
  dimensions with no stated licence; Wikipedia ground articles are
  sparse and inconsistent), and a static dimension is a proxy anyway
  because the rope moves by match/format/pitch.
- **Player attributes / age** — Cricsheet has no attribute fields at all
  (0% local coverage). `data/reference/player_attributes.csv` joins
  6,056/9,419 players via the Cricsheet Register's Cricinfo identifiers
  (ODC-BY) to Wikidata (CC0): 5,986 dates of birth, 253 bowling types.
  Delivery-weighted coverage in 2025: age known for ~89–99% of
  deliveries depending on format/role; bowler type only ~8–10%;
  **batter hand is unknown for every player** (no clean bulk source;
  recorded as unknown rather than scraped from unlicensed sets).
  ESPNcricinfo-derived attribute sets were rejected as not defensible.
- **ODI weather** — Open-Meteo (CC BY 4.0): ERA5/ERA5-Land archive for
  training/what-if morning weather (11:00 local anchor; Cricsheet has
  match dates but no start times), forecast API for live ODI matches,
  NASA POWER MERRA-2 as the historical fallback. Venue coordinates in
  `data/reference/venues_odi.csv` ship in the bundle as
  `data/venues_odi.json`.

Attribution: ball-by-ball data © Cricsheet (ODC-BY); weather and
elevation data by Open-Meteo.com (CC BY 4.0), elevation over the
Copernicus DEM GLO-90; player dates of birth / bowling style from
Wikidata (CC0).

## Gate results per family per format (2025 validation)

Log loss is next-ball outcome log loss; diffs are vs the
shipped-equivalent reference on identical rows (negative = better).

| Arm | Format | Log loss | Ref | Diff | 95% CI | Verdict |
|---|---|---|---|---|---|---|
| Remaining resources | T20 | 1.565575 | 1.565695 | -0.000120 | [-0.000315, +0.000068] | FAIL — stays off |
| Remaining resources | ODI | 1.301915 | 1.302280 | -0.000364 | [-0.000577, -0.000151] | **PASS — ships (ODI)** |
| Remaining resources | Test | — | — | — | — | NOT MEASURED (environment) |
| Experience/workload | T20 | 1.565942 | 1.565695 | +0.000247 | [+0.000112, +0.000383] | FAIL (hurts) |
| Experience/workload | ODI | 1.302727 | 1.302280 | +0.000447 | [+0.000294, +0.000622] | FAIL (hurts) |
| Experience/workload | Test | — | — | — | — | NOT MEASURED (environment) |
| Venue altitude | T20 | 1.565664 | 1.565695 | -0.000031 | [-0.000149, +0.000098] | FAIL — stays off |
| Venue altitude | ODI | 1.302182 | 1.302280 | -0.000097 | [-0.000219, +0.000028] | FAIL — stays off |
| Venue altitude | Test | — | — | — | — | NOT MEASURED (environment) |
| Attributes + age | T20 | 1.565582 | 1.565695 | -0.000112 | [-0.000264, +0.000044] | FAIL — stays off |
| Attributes + age | ODI | 1.302354 | 1.302280 | +0.000074 | [-0.000119, +0.000266] | FAIL — stays off |
| Attributes + age | Test | — | — | — | — | NOT MEASURED (environment) |
| 5-seed ensemble (vs 3) | T20 | 1.565368 | 1.565695 | -0.000327 | [-0.000421, -0.000223] | **PASS — ships** |
| 5-seed ensemble (vs 3) | ODI (weather model) | 1.301321 | 1.301465 | -0.000144 | [-0.000258, -0.000020] | **PASS — ships** |
| 5-seed ensemble (vs 3) | Test | — | — | — | — | NOT MEASURED (environment) |
| ODI morning weather (5 seeds) | ODI | 1.301321 | 1.302280 | -0.000959 | [-0.001350, -0.000541] | **PASS — ships** |
| ODI morning weather (first 3 seeds, re-gate) | ODI | 1.301465 | 1.302280 | -0.000814 | [-0.001224, -0.000385] | PASS |
| Draw recalibration | Test | see below | | | | NO-SHIP — disabled |

ECE stayed within the +0.002 tolerance on every measured arm; the
binding constraint was the log-loss CI. Experience/workload features
actively hurt both measured formats, which is itself a useful negative
result: the existing form/career snapshots apparently already carry
that signal, and the extra columns only add variance.

### Test arms: incomplete, environment-blocked

The five Test arms (four families + 5-seed ensemble) were **not
measured**. Repeated attempts OOM-killed (exit -9) or page-thrashed on
the shared ~8 GB development VM (5.17M-row, 210-column frame plus
~2.75 GB of memmaps; one attempt read 177.7 GB from disk before being
stopped, >41 min/epoch vs ~9 min compute-bound), and VM restarts
killed runs before inner-seed checkpoints. Column-pruned inputs and a
memory guard mitigated but did not fix this. Rather than ship
unmeasured changes, **the Test model is exactly the Milestone 13
pooled 3-seed model, unchanged**. The ablation runner is resumable on
a quieter/more-RAM host; until those gates are measured, no Milestone
14 Test change ships. This is a disclosed gap, not a negative result.

### Test draw recalibration: NO-SHIP

Root cause found in audit: the Milestone 13 lost-time fit was truncated
(cap 539 lost balls), understating early draw probability. The
candidate (censoring-aware latent time + dispersion ×3, fitted
pre-2025 only) was gated on 2025 replay (40 Tests + 20 first-class,
298 checkpoint states, 200 sims) against predeclared criteria:

- Tests W/D/L log loss (smoothed) 0.599 vs Milestone 13 0.628, paired
  diff -0.0287, 95% CI [-0.090, +0.018], P(diff<0) = 0.782 — needed
  diff ≤ -0.03 and P ≥ 0.90. **FAIL.**
- P(draw) at match start: Tests 0.055 vs predeclared band [0.10, 0.28]
  (2025 actual draw rate was 0.075; the band was centred on pre-2025
  climatology 0.196). **FAIL.** First-class 0.247 vs band [0.25, 0.50],
  narrow fail.
- First-class log loss 1.069 vs 1.133, innings calibration/coverage and
  win-split MAE passed.

Verdict per protocol: **do not enable**. The candidate improves log
loss materially but early draw mass remains below the predeclared
climatology band, and tuning on 2025 to fix that would break the
protocol. The fitted tables are present in bundle v7
(`state/test_draw_policy.json`, manifest
`test_draw_recalibration_enabled: false`) but inert: the service does
not load or pass the policy, so `policy=None` reproduces Milestone 13
behaviour exactly. Early P(draw) keeps its lower-bound caveat in the
Model Report.

## Combined shipped configuration (re-validated once per format)

- **T20**: shipped features, 5 seeds (42–46). 2025 log loss
  **1.565368** vs 3-seed shipped 1.565695 (diff -0.000327,
  CI [-0.000421, -0.000223]), ECE 0.001252.
- **ODI**: shipped + remaining resources + morning weather, 5 seeds,
  selected epochs 3. 2025 log loss **1.300991** vs Milestone 12
  1.302280 (diff -0.001289, CI [-0.001717, -0.000873]), ECE 0.001896
  vs 0.002529. ODI internationals: 1.303997 vs 1.305603
  (diff -0.001606, CI [-0.002268, -0.000985]). Against the weather-only
  5-seed model, adding remaining resources also passes overall
  (diff -0.000330, CI [-0.000541, -0.000121]).
- **Test**: Milestone 13 pooled, 3 seeds, unchanged. 2025 log loss
  1.005758, ECE 0.001893; Test internationals 1.034626.

Live ODI matches fetch forecast weather for the venue (kill switch
available); manual ODI simulations use typical (median) conditions and
say so; what-if holds the actual match-day weather fixed. T20 and Test
weather remain off (their gates failed in Milestones 6/13).

## Particle filter refit and re-gate

Loadings refit on 2024 only (ridge empirical Bayes), prior
scales/drift selected by 2024 sequential replay, gated on 2025.
Constants live in `simulator/particle_filter.py`.

| Format | Scales (scoring/wicket/drift) | Static → filtered LL | Diff | 95% CI | Verdict |
|---|---|---|---|---|---|
| T20 | 0.04 / 0.12 / 0.01 | 1.565368 → 1.565219 | -0.000149 | [-0.000205, -0.000096] | PASS, enabled |
| ODI | 0.03 / 0.12 / 0.005 | 1.300991 → 1.300872 | -0.000119 | [-0.000180, -0.000065] | PASS, enabled |
| Test | 0.03 / 0.12 / 0.005 | 1.005758 → 1.005528 | -0.000231 | [-0.000282, -0.000184] | PASS, enabled (constants unchanged; exactly reproduces Milestone 13) |

## Simulator replay, exact DP, latency

Replay spot checks (2025 innings, 500 sims each): T20 (28 innings)
80% coverage 0.929, bias +0.14 runs, chase win log loss 0.237 vs
shipped 0.929 / +0.02 / 0.244. ODI (24 innings, weather on 24/24) 80%
coverage 0.875, bias -7.93, chase log loss 0.282 vs shipped 0.833 /
+0.86 / 0.295 — coverage and chase improve on a small sample, but the
ODI total bias worsened; noted, not hidden. Test spot check (3 Tests,
300 sims, match start): W/D/L sums to 1.0, favourite won 2/3, P(draw)
0.017–0.057 (the known under-prediction above).

Exact DP spot checks agree with 20k Monte Carlo in both limited-overs
formats (need 8 off 12: T20 DP win 0.9741 vs MC 0.9739; ODI 0.9598 vs
0.9623; discarded mass ~6e-5).

Latency (development VM under contention, final vs shipped):
next-ball batch-1 ~3.7 ms (T20) / ~3.5 ms (ODI), batch-4096 ~97 ms /
~99 ms; 2,000-sim match simulation ~13.0 s (T20) / ~27.3 s (ODI) vs
~9.2 s / ~19.2 s for the 3-seed models — the 5-seed ensembles cost
roughly 40% more simulation time. That is the price of the ensemble
gain and stays within the app's existing simulation caps/timeouts.

## Bundle v7

Built with:

```bash
cricket-predictor build-bundle \
  --artifact-dir artifacts/milestone-14/t20/ensemble5 \
  --odi-artifact-dir artifacts/milestone-14/odi/final \
  --test-artifact-dir artifacts/milestone-13 \
  --output-dir artifacts/serving-bundle-v7
```

Manifest: `bundle_format_version: 7`, `model_version:
m14-t20-odi-test-v1`, `ensemble_seeds` T20/ODI 42–46 and Test 42–44,
`odi_weather_enabled: true` with `weather_source` attribution and
`data/venues_odi.json` present, `test_draw_recalibration_enabled:
false`. The loader accepts bundle formats v2–v7; older bundles keep
their previous behaviour (missing formats' screens unavailable), and a
v7 bundle on an older image keeps Milestone 13 Test behaviour because
the draw tables are inert without service-side opt-in. Bundle size and
load-smoke results are recorded in the pull request.

## Limitations

- Test-format Milestone 14 families and the Test 5-seed ensemble are
  unmeasured (environment), so Test ships unchanged. Any future Test
  change needs those gates measured first, on a host with enough RAM.
- Early-match P(draw) for Tests remains a lower bound; the
  recalibration that would fix it failed its gate and is disabled.
- Batter hand is unknown for all players and bowler type covers only
  ~8–10% of deliveries, so the attributes arm was measured with weak
  inputs; its failure does not prove attributes are useless with
  complete data. Age coverage (89–99%) was adequate and still did not
  help.
- Venue altitude uses city-centroid coordinates; boundary dimensions
  are absent (no clean source).
- ODI weather anchors at 11:00 local because Cricsheet has no start
  times; day/night and dew effects are only crudely captured. Live
  forecast weather can differ from realised conditions.
- ODI replay bias worsened in the small spot check (n=24); worth
  watching in the next full replay.
- 2025 is validation, reused across many predeclared gates over
  milestones; 2026 remains the sealed final test and effect sizes here
  (diffs of order 1e-4–1e-3) should be read with that in mind.

## Deploy steps (owner)

1. Merge the Milestone 14 pull request (CI `test` green).
2. Cut release tag **v1.1.0** on the merge commit; wait for the
   release workflow to publish the image.
3. Upload `cricket-serving-bundle-v7.zip` as a release asset on
   v1.1.0 (asset box on the release edit page).
4. Open and merge the descriptor pull request updating
   `deploy/bundle-release.json` to bundle v7
   (`bundle_id: v7-m14-t20-odi-test-v1`, format 7, asset URL, SHA-256
   of the uploaded zip, expected what-if formats ODI/T20).
5. The server timer deploys image + bundle with health check and
   rollback; verify `/api/health` reports `m14-t20-odi-test-v1` and
   formats T20/ODI/TEST. Rollback is the previous descriptor/image.
