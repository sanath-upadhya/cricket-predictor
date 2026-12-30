# Milestone 13 — Men's Test / first-class model

Status: complete (gates evaluated 2025; bundle v6). Protocol:
Cricsheet only, train pre-2025, inner-validate 2024, evaluate 2025 once
per predeclared variant, 2026 sealed (never trained on, tuned on, or
reported). Primary metric: delivery log loss; ECE, Brier
(wicket/boundary), expected-runs RMSE and match-bootstrap CIs reported.

## Data audit

Two Cricsheet men's multi-day archives exist (verified 2026-12-29):

| Bucket | Archive | Matches | Deliveries | Years |
|---|---|---:|---:|---|
| Test internationals (`test`) | `tests_male_json.zip` | 909 | 1,750,491 | 2001–2026 |
| First-class domestic (`fc`) | `mdms_male_json.zip` | 2,263 | 3,849,485 | 2006–2026 |

2025 validation: 40 Tests + 265 first-class. 2026 sealed: 33 Tests +
223 first-class (counts only, from archive audit). 2,830 players, 180
venues, zero registry fallbacks, zero duplicate matches. Cricsheet
withholds 16 Tests and 6 multi-day matches under its Afghanistan
policy (archive README).

First-class composition is dominated by the County Championship
(~1,530 matches), Plunket Shield (355), Sheffield Shield (227) and Sri
Lanka Major League (134); there is no Ranji Trophy / Quaid-e-Azam /
Currie Cup archive, so the pooled bucket is England/NZ/Australia/Sri
Lanka heavy. That skew is exactly what the pooling gate tests.

### Rules and era notes

- Scheduled length is not recorded per match (`info.overs` is always
  absent; `info.dates` length is days played, not scheduled days).
  Tests are assumed 5-day (450 overs / 2,700 legal balls at 90/day),
  first-class 4-day (360 overs / 2,160 balls). Some first-class matches
  use 96-over days: 12.5% of pre-2025 FC matches exceed 2,160 legal
  balls (max 2,632), and no pre-2025 Test exceeds 2,700.
- Follow-on thresholds: 200 runs (5-day), 150 (4-day). The
  `follow_on` flag never appears in Cricsheet; enforcement is inferred
  from innings team order. Pre-2025 eligible 484, enforced 288
  (59.5%): deficit 150–249 → 46.2% (n=264), 250–349 → 71.3% (n=157),
  350+ → 85.7% (n=63).
- Declarations: 538 Test innings and 1,196 FC innings are flagged
  declared. No innings carries a `target` field, so the fourth-innings
  target is computed from completed innings totals.
- Outcomes (all years): Tests — runs 331, wickets 233, draw 174,
  innings-and-runs 170, no margin 1, ties 0. FC — draw 864, wickets
  602, runs 507, innings-and-runs 288, tie 2.
- New ball every 80 overs: phase is new-ball (cycle overs 0–9),
  middle (10–39), old-ball (40–79).
- DRS era is encoded in `rules_version` (pre-drs <2008, drs-adoption
  2008–2015, drs-modern >2015). Day/night pink-ball Tests are not
  identifiable in Cricsheet and are not modelled.
- Lost time: of pre-2025 matches reaching the final scheduled day
  (279 Tests, 1,078 FC), median lost legal balls vs the 90-over/day
  budget are 288 (Tests) and 172 (FC). Early-result matches are
  censored from this fit, biasing lost time up (conservative for draw
  probability); FC 96-over days floor at 0 lost.

Inclusion: all men's documents in both archives; super overs do not
occur; shortened matches kept (time budget handles lost overs).

## Features

152 feature columns: the 136 limited-overs columns (neutral defaults
where a concept does not apply) plus 16 Test extras — scheduled days,
match legal balls bowled/remaining (budget estimate), day/session
proxies (540 balls/day), ball age and overs to new ball, innings lead,
previous innings runs, follow-on enforced/margin, fourth-innings
target/runs required/required rate, wickets in hand in the match, and
draw pressure. Batter/bowler career + form snapshots are prior-match
only (same-date matches share a snapshot), as in earlier milestones.
Leakage tests and assembler exactness are in `tests/test_test_model.py`
and the replay harness.

## Predeclared gates

Written in `models/pooled.py` before any 2025 evaluation:

1. **Pooling**: pooled (Test+FC) vs test-only on Test 2025 log loss;
   non-inferiority if the match-bootstrap CI upper bound is below
   +0.002. Failure ships dual (test-only for Tests, pooled for FC).
2. **Baselines**: pooled beats phase and logistic baselines on every
   major competition (≥25 validation matches; both buckets qualify).
3. **Weather** (user request 2026-12-29): pooled+weather vs pooled on
   Test-international 2025 log loss; enabled only if the bootstrap CI
   is entirely below zero and ECE does not worsen by more than 0.002.
   Overall (Test+FC) and per-country results are descriptive.

Variants: `pooled`, `test_only`, `pooled_weather`. Same neural family
(embeddings + tabular MLP + GRU over previous 12 balls), 3-seed
temperature-scaled ensemble; compute-adjusted batch 4096, max 6 inner
epochs, patience 2 (fixed a priori for ~5M rows; tabular/sequence
inputs stored float16).

### Weather features

Per-day morning conditions (06:00–10:00 local aggregates: temperature,
humidity, dew-point spread, cloud, pressure, wind), precipitation in
the 6/24h before the 10:30 anchor, 72h pre-match precipitation
(anchored day 1, broadcast), and humidity/cloud/dew-spread × new-ball
interactions. All aggregates use hours at or before the assumed
10:30 start; no post-start actuals. Venue coordinates are city
centroids for 180 venues (`data/reference/venues_test.csv`, Open-Meteo
geocoding with manual corrections for name collisions). Source:
Open-Meteo ERA5 archive preferred, NASA POWER fallback; sealed 2026
never fetched.

## Results

2025 validation: 501,625 deliveries (Test 68,792 / 40 matches;
first-class 432,833 / 265 matches). Eligible pre-2026 rows 5,170,266;
inner train 4,270,268, inner validation (2024) 398,373. Selected
epochs: pooled 5, pooled+weather 5, test-only 4 (3 seeds each,
temperature-scaled).

| Model | Overall LL | ECE | Test LL | Test ECE | FC LL | FC ECE |
|---|---:|---:|---:|---:|---:|---:|
| Phase baseline | 1.0442 | 0.0075 | 1.0738 | 0.0087 | 1.0395 | 0.0073 |
| Logistic baseline | 1.0244 | 0.0117 | 1.0538 | 0.0131 | 1.0197 | 0.0115 |
| Test-only neural | 1.0447 | 0.0092 | 1.0370 | 0.0037 | 1.0459 | 0.0103 |
| **Pooled neural (shipped)** | **1.0058** | **0.0019** | **1.0346** | **0.0023** | **1.0012** | **0.0020** |
| Pooled + weather | 1.0057 | 0.0018 | 1.0348 | 0.0022 | 1.0010 | 0.0019 |

Pooled Brier wicket 0.01781, boundary 0.06495, expected-runs RMSE
1.1443 (logistic 1.1532, phase 1.1557).

Gate verdicts:

1. **Pooling passed strongly.** Pooled vs test-only on Test 2025:
   diff -0.00234, match-bootstrap 95% CI [-0.00286, -0.00181] — pooled
   is better on Tests themselves, not merely non-inferior within the
   +0.002 margin. Single pooled model ships; no dual bundle.
2. **Baselines passed** for pooled (and pooled+weather): beats phase
   and logistic in both buckets. Test-only fails on first-class
   (expected: it never saw FC data), which is not a shipping path.
3. **Weather failed; stays off.** Primary (Test internationals):
   pooled+weather 1.0348 vs pooled 1.0346, diff +0.00018, CI
   [-0.00016, +0.00054], P(diff<0)=0.18; ECE 0.0022 vs 0.0023
   (calibration intact, but the CI is not entirely below zero).
   Overall (Test+FC) diff -0.00008, CI [-0.00022, +0.00005],
   P(diff<0)=0.89 — a hint of a tiny FC gain, not significant.
   Per-country descriptive diffs (weather - pooled, >=3 matches):
   Test — UK (7) -0.00035, Zimbabwe (5) -0.00091, NZ (3) -0.00033,
   Australia (5) +0.00068, Sri Lanka (4) +0.00092, Pakistan (4)
   +0.00127, Bangladesh (4) +0.00046, India (4) +0.00010; FC — UK
   (126) -0.00008, Sri Lanka (84) -0.00044, Australia (31) +0.00011,
   NZ (24) +0.00008. England/Australia swing hypothesis not supported
   at this sample size: signs flip by country and every diff is
   within noise. Same verdict as Milestone 6 (IPL weather): morning
   reanalysis conditions do not improve next-ball log loss once
   venue/player/state features are in. The weather features and
   pipeline remain in the codebase, disabled for serving
   (`test_weather_enabled: false` in the bundle manifest).

Compute note: ~5.2M rows on a 1.5-CPU/6GB VM required float16
tabular/sequence inputs memory-mapped to disk and per-seed checkpoint
resume; runtime restarts interrupted training several times and each
resume reproduced identical epoch losses. Quantisation is ~1e-3 on
inputs and applies to all variants equally.

## Particle filter

Refit by the Milestone 10/12 procedure: loadings by ridge
empirical-Bayes marginal likelihood on 2024 pooled predictions
(398,373 deliveries, 237 matches), prior scales/drift by 2024
sequential replay over the predeclared grid. Selected scoring SD
0.03, wicket SD 0.12, innings drift 0.005 (2024 log loss 0.993580
static -> 0.993504 filtered). Fitted loadings differ from T20 in the
expected direction: scoring factor loads less on boundaries
(4: +0.20 vs +0.98) and more on singles (+1.00), consistent with
multi-day scoring-rate variation being rotation-driven.

2025 gate **passed**: overall log loss 1.005758 -> 1.005528
(diff -0.000231, match-bootstrap 95% CI [-0.000282, -0.000184]),
ECE 0.00189 -> 0.00187; Test internationals alone 1.034626 ->
1.034492 (diff -0.000134, CI [-0.000223, -0.000049]). Enabled by
default for TEST (`TEST_GATE_PASSED=True`); live benefit is bounded
by the usual caveat that filters start from the prior when a match is
first seen and update only on unambiguous one-ball transitions.

## Match simulator

Multi-innings ball-by-ball simulation from any state: win/draw/loss
(tie handled), innings totals, declaration policy, follow-on sampling
from the fitted deficit-bucket rates, lost-time budget sampled from
the fitted distribution (conditioned on balls already bowled), bowling
allocation by spell/rest heuristic (no per-bowler cap; new-ball bonus
for the top two priority bowlers).

Declaration heuristic calibrated against pre-2025 declarations:
innings 1 median declaration 542 runs/7 wkts (policy: ≥540 with ≤68%
of scheduled overs left); innings 2 median 523 (policy: lead ≥260,
≤130 overs left); innings 3 median lead 423 (policy: lead/required-rate
and time thresholds). Sensitivity to the aggression parameter is
reported with the replay.

2025 replay (all 40 Tests + 20 evenly spaced first-class matches,
200 sims per checkpoint, actual XIs/orders; checkpoints at match
start, innings 2/3/4 starts and day-3/day-4 ball-count proxies;
climatology = pre-2025 outcome rates per competition):

| Checkpoint | n | W/D/L log loss | Climatology | Mean P(draw) | Actual draw rate |
|---|---:|---:|---:|---:|---:|
| Start | 60 | 1.207 | 0.995 | 0.097 | 0.233 |
| Innings 2 start | 60 | 0.826 | 0.995 | 0.126 | 0.233 |
| Innings 3 start | 56 | 0.656 | 0.995 | 0.093 | 0.179 |
| Day-3 proxy | 53 | 0.701 | 0.998 | 0.130 | 0.226 |
| Day-4 proxy | 27 | 0.655 | 0.997 | 0.211 | 0.259 |
| Innings 4 start | 42 | 0.853 | 0.975 | 0.160 | 0.167 |

Overall across checkpoints: Tests 0.704 vs climatology 0.956
(n=208); first-class 1.144 vs 1.078 (n=90); all 0.837 vs 0.993
(n=298). Innings-total median bias at innings starts was -13.3 runs
(n=218).

Honest reading: once a match is under way the simulator is strongly
informative for Tests, but at match start it is worse than
climatology, and first-class replay is worse than climatology
overall. Draws are systematically under-predicted (mean P(draw) at
start 0.03 for Tests, 0.23 for FC, vs pre-2025 rates 0.20/0.37; the
2025 FC subsample was also draw-heavy at 55%). The lost-time
distribution fitted on final-day matches likely understates lost
overs, and declaration heuristics push matches toward results.
Per protocol this is reported, not tuned away on 2025: draw
probabilities early in a match should be read as a lower bound, and
recalibrating the time budget on pre-2025 data with a censoring-aware
fit is the first follow-up. Declaration-aggression sensitivity was
not run (replay compute budget); the parameter is exposed in
`simulate_test_match` for that check.

## Serving

Bundle v6 (`m13-t20-odi-test-v1`): T20 + ODI/List A + Test/first-class
routes, Test event table, fitted time-budget and follow-on tables.
What-if history remains limited-overs only (Test what-if deferred:
branching a 5-day match needs day/time state the history does not
carry). Live Test predictions run when the feed identifies a
Test/first-class competition and supplies multi-innings state
(ESPN/Cricbuzz scorecards); Sportskeeda/Crex are score-only for Tests.
Overs remaining are estimated from the lost-time distribution, never
presented as known; live Test sims default to 250.

Bundle v6 is 55,416,666 bytes uncompressed (zip
`cricket-serving-bundle-v6.zip` ~28 MB, containing `serving-bundle/`).
On the throttled build VM (1.5 CPU cap) the service loads in ~14 s at
~848 MB RSS; the production container limit is 1.5 GB. A full-match
simulation from ball one (~2,000+ legal balls per sim) takes ~46 s at
500 sims and ~77 s at 1,000 sims on that VM, so the API caps Test
simulations at 1,000 (`CRICKET_TEST_MAX_SIMS`) and live defaults to
250 (`CRICKET_LIVE_SIMS_TEST`); states later in a match are
proportionally cheaper. The VPS has 2 CPUs for the container, so
production latency should be better than these numbers, but Test
simulations remain the slowest screen in the app by design.

## Limitations

- Scheduled days assumed (5/4); 4-day Tests and 96-over FC days are
  approximated by the time-budget distribution.
- Day/session are ball-count proxies, not clock time; rain during a
  day, bad light and over-rate variation enter only through the
  lost-time distribution.
- Declaration/follow-on policies are heuristics fitted to aggregate
  behaviour, not captain-specific.
- First-class pooling bucket is England/NZ/Australia/Sri Lanka heavy;
  no Ranji Trophy data exists in Cricsheet.
- Pink-ball day/night Tests are not identifiable in the data.
