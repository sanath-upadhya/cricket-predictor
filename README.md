# Cricket Predictor

Probabilistic cricket prediction: next-ball outcome distributions, Monte Carlo
match simulation, and batter-run / bowler-wicket distributions.

V1 focused on the IPL; Milestone 8 pools men's T20 cricket from 18 Cricsheet competitions (IPL, 16
other men's leagues and men's T20 internationals) into one model with a
competition embedding, and Milestone 12 adds a pooled men's ODI/List A
model (ODI internationals + domestic List A, 6 buckets), and Milestone 13
adds a pooled men's Test/first-class model (Test internationals + domestic
first-class) with a multi-innings win/draw/loss simulator, behind the same
app. The women's model is a separate later milestone. Data is Cricsheet ball-by-ball, with point-in-time player form
features and a model ladder from phase-only baselines through LightGBM to a
neural network with player embeddings.

See [PLAN.md](PLAN.md) for the full build plan, feature design, evaluation
protocol and milestone gates.

## Status

Milestones 1 (data foundation), 2 (point-in-time features), 3 (baselines
and LightGBM), 4 (neural model), 5 (Monte Carlo simulator), 6
(weather/tracking ablations), 7 (web app), 8 (pooled men's T20), 9 (exact DP chase win
probability), 10 (particle filtering over latent match conditions
for live mode), 11 (what-if counterfactual simulator with common
random numbers), 12 (men's ODI/List A model), 13 (men's
Test/first-class model) and 14 (gated model improvements: ODI
remaining resources + morning weather, 5-seed T20/ODI ensembles) are
complete; see
[reports/milestone-14-model-improvements.md](reports/milestone-14-model-improvements.md)
for the per-family gate table (most families failed and stay off; Test
arms unmeasured, draw recalibration no-ship) and bundle v7,
[reports/milestone-13-mens-test.md](reports/milestone-13-mens-test.md) for
the Test data audit, pooling/weather gates, simulator replay and bundle
v6,
[reports/milestone-12-mens-odi.md](reports/milestone-12-mens-odi.md) for
the ODI data audit, pooling gate, per-competition 2025 validation,
particle-filter re-gate and bundle v5, and
[reports/milestone-11-what-if.md](reports/milestone-11-what-if.md) for
the what-if design/edits/validation,
[reports/milestone-10-particle-filtering.md](reports/milestone-10-particle-filtering.md)
for the filter design/gate verdict (passed narrowly, enabled by
default), [reports/milestone-9-exact-dp.md](reports/milestone-9-exact-dp.md) for
the DP design/validation and
[reports/milestone-8-pooled-t20.md](reports/milestone-8-pooled-t20.md)
for the pooled data audit, protocol, per-competition 2025 validation and
gate verdict. The app
(FastAPI + React: Live, Matchup Lab, Match Simulator, What-If, Model Report)
serves the pooled men's T20, ODI/List A and Test/first-class ensembles
from a locally built bundle (bundle format v7 with what-if historical
match indexes for the limited-overs formats; the loader still accepts
v6/v5/v4/v3 pooled and IPL-only v2 bundles, with the missing formats'
screens unavailable on those); see
[reports/milestone-7-web-app.md](reports/milestone-7-web-app.md) and
[DEPLOYMENT.md](DEPLOYMENT.md). Neither enrichment passed
its gate, so both stay off by default; see
[reports/milestone-6-weather-tracking.md](reports/milestone-6-weather-tracking.md). The neural model is the production candidate, subject to the
sealed 2026 final test; see
[reports/milestone-4-neural.md](reports/milestone-4-neural.md) for the
2025-validation results and
[reports/milestone-5-simulator.md](reports/milestone-5-simulator.md) for
simulator replay coverage on held-out 2025 innings.

The Cricsheet IPL archive currently builds to:

- 1,243 matches
- 295,732 delivery attempts, including wides and no-balls
- 816 canonical players by stable Cricsheet registry ID
- 36 canonical venues by stable Cricsheet registry ID (41 venue-name variants)
- 2,514 innings, 401,738 runs and 14,705 wickets

The initial audit's 806 players were distinct batter/bowler display names. The
canonical player table instead uses stable registry IDs and also includes
squad, non-striker and fielder-only players, giving 816 rows. Similarly, the
audit's 41 venues were distinct venue names; five grounds have historical name
variants sharing one registry ID, giving 36 canonical venues.

Initial model benchmark from the audit:

- Phase-only baseline log loss: 1.656 on 2025–26 held-out deliveries
- Milestone 3 on 2025-only validation (2026 sealed): phase-only 1.6431,
  logistic regression 1.6060, LightGBM 1.6315 — see
  [reports/milestone-3-baselines.md](reports/milestone-3-baselines.md)
- Milestone 4 neural ensemble on the same split: 1.5955 log loss, binned
  ECE 0.0024 — beats logistic regression; see
  [reports/milestone-4-neural.md](reports/milestone-4-neural.md)

## Logs

The web app, the command-line jobs and the server deploy scripts write one
JSON line per event. [LOGGING.md](LOGGING.md) lists every event and a
suggested alert for it.

## Setup

Python 3.11 or newer is required; Python 3.13 is the target version.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[dev]"
```

With [uv](https://docs.astral.sh/uv/) instead:

```bash
uv venv
uv pip install -e ".[dev]"
```

## Build the IPL data tables

Download the current Cricsheet IPL JSON archive, record its SHA-256 checksum in
`data/raw/source_manifest.json`, and build the canonical Parquet tables:

```bash
cricket-predictor download-and-build-ipl
```

Outputs are written locally and are not committed:

```text
data/raw/ipl_json.zip
data/raw/source_manifest.json   # checksum metadata; committed intentionally
data/processed/matches.parquet
data/processed/deliveries.parquet
data/processed/players.parquet
data/processed/venues.parquet
data/processed/build_report.json
```

The download and build steps can also be run separately:

```bash
cricket-predictor download-ipl
cricket-predictor build-ipl
```

Each delivery row includes competition, format, gender, season and rules-era
fields for future expansion, plus score, wickets and legal balls **before** the
delivery. Schema and reconciliation validation runs during every build,
including score/wicket/legal-ball progression for every innings.

## Build point-in-time features

```bash
cricket-predictor build-features
```

This reads `matches.parquet` and `deliveries.parquet` from `data/processed/`
and writes `data/processed/features.parquet` (one row per delivery attempt,
295,732 rows on the current archive) plus `features_build_report.json`.
Neither output is committed. `--input-dir` / `--output-dir` override the
locations.

Every feature is computable **before** the delivery it describes:

- **Match state** — season/era, innings, over, ball in over, phase, score,
  wickets, legal balls bowled/remaining, current run rate, and chase state
  (target, runs required, required run rate; null with `is_chase = false` in
  the first innings), plus toss winner/decision.
- **Current-match state** — batter balls/runs/boundaries/dots this innings,
  batting position, previous 6/12 balls faced, partnership runs/balls,
  non-striker figures, and bowler attempts/legal balls/runs/wickets/dots/
  boundaries/wides/no-balls this match, current spell, overs since last
  bowled, and previous 6/12 attempts. This updates ball by ball.
- **Career and recent form** — batter and bowler shrunk rates (runs,
  dismissal/wicket, dot, four, six; plus bowler wide/no-ball rates), exposure
  counts, matches played, days since previous match, and previous
  30/100/300-ball form rates with counts. These are **prior-match only**:
  snapshotted as of the match date, so the current match never contaminates
  them, and matches on the same date share one snapshot. Shrinkage priors
  are global means over prior dates only (a fixed neutral T20 prior before
  any data exists), so unseen players get the prior mean with zero exposure.
- **Matchup, venue and team** — batter-vs-bowler prior balls/runs/dismissals
  (shrunk), venue prior matches, scoring/wicket rates and first-innings par,
  and batting/bowling team prior scoring strength, all prior matches only.

Exposure semantics: a ball faced excludes wides but includes no-balls; a
legal ball bowled excludes both. Bowler career rates are per legal ball
(runs conceded include wide/no-ball penalties, exclude byes/leg-byes);
wide/no-ball rates and bowler recent form are per delivery attempt. Batter
recent form is per ball faced. Super-over deliveries get feature rows but
are excluded from career/form/venue/team aggregates.

Labels are kept strictly separate in `label_*` columns (delivery type,
wicket/bowler-wicket/striker-dismissed flags, dismissal kind, runs, and the
simplified outcome class `0`–`6`, `wicket`, `wide`, `no_ball`). Model code
should use `FEATURE_COLUMNS` from `cricket_predictor.features`, which
excludes labels and the `KEY_COLUMNS` join keys (`delivery_id`, `match_id`,
date, innings/delivery indices, striker/non-striker/bowler/venue IDs).

The leakage gate is tested in `tests/test_features_no_leakage.py`: adding or
altering a future match cannot change any earlier feature row, and flipping
the current delivery's outcome changes its label but not its features.

## Train baselines and LightGBM (Milestone 3)

```bash
cricket-predictor train-baselines
```

This reads `data/processed/features.parquet`, trains on seasons before 2025
and validates on the 2025 season only. The 2026 season is the sealed final
test set: the command filters `season_start_year <= 2025` in the lazy scan,
so 2026 rows are never loaded. Super-over deliveries are excluded. Models:
M0 global distribution, M1 phase-only distribution, M2 multinomial logistic
regression, M3 LightGBM, plus cumulative LightGBM feature-group ablations
(state → +career → +recent form → +matchup → +venue/team). Hyperparameters
are fixed a priori; nothing is tuned on validation.

Outputs:

```text
reports/milestone-3-baselines.md          # committed report; read this first
artifacts/milestone-3/metrics.json        # local only, gitignored
artifacts/milestone-3/validation_predictions.parquet
artifacts/milestone-3/models.pkl
```

The report contains log loss (primary), wicket/boundary Brier scores,
calibration by outcome class, expected-runs RMSE, match-level bootstrap
intervals vs the phase-only baseline, and the ablation table. Note the
audit's 1.656 phase-only log loss was measured on 2025–26 combined and is
not directly comparable to the 2025-only validation in the report.

## Train the neural model (Milestone 4)

PyTorch is an optional extra, deliberately kept out of the base install and
CI: the PyPI Linux wheel pulls multi-GB CUDA dependencies. Install it
explicitly:

```bash
# macOS (Apple Silicon wheel is CPU/MPS only, no CUDA bloat)
python -m pip install -e ".[neural]"

# Linux CPU-only
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[neural]" --no-deps
```

Then:

```bash
cricket-predictor train-neural
```

Model: batter/bowler/venue/team embeddings (unknown index + embedding
dropout for rare/unseen entities), a tabular MLP over the Milestone 2
features, and a small GRU over the previous 12 deliveries of the same
innings, with a single 10-class outcome head (conditional heads deferred).
Protocol: early stopping and temperature scaling on a 2024 inner-validation
season (training on seasons before 2024), final models retrained on all
pre-2025 data for the selected epoch count, evaluated once on 2025. The
2026 season is never loaded. The predeclared primary model is a 3-seed
temperature-scaled ensemble of the full model; a no-GRU ablation is
reported descriptively. Gate: it ships only if it beats logistic
regression (2025 log loss 1.6060 from Milestone 3), not just LightGBM,
with comparable calibration.

Outputs:

```text
reports/milestone-4-neural.md            # committed report; read this first
artifacts/milestone-4/metrics.json       # local only, gitignored
artifacts/milestone-4/validation_predictions.parquet
artifacts/milestone-4/*.pt               # per-seed checkpoints
```

Useful flags: `--seeds 42,43,44`, `--max-epochs`, `--patience`,
`--batch-size`, `--threads` (cap PyTorch CPU threads on quota-limited
machines). Without PyTorch installed the command fails with install
instructions, and the neural tests skip.

## Monte Carlo simulator (Milestone 5)

The simulator (`src/cricket_predictor/simulator/`) is a vectorised NumPy
state machine: a batch of simulations, across one or many innings
contexts, is stepped delivery by delivery, deterministic for a fixed
seed. Each delivery is generated in two stages — a predictor returns
probabilities over the 10 simplified outcome classes, then a detailed
event (runs breakdown, extras, dismissal, strike crossing) is sampled
from that class's empirical conditional distribution in pre-2025
deliveries, so co-occurring events such as a wide that stumps the batter
or a no-ball hit for four occur at historical rates.

Predictors behind one batch protocol: the phase baseline (M1), logistic
regression (M2, from `artifacts/milestone-3/models.pkl`) and the neural
ensemble (M4, from `artifacts/milestone-4/` checkpoints; requires the
`neural` extra). Model predictors rebuild the 129 point-in-time features (128 Milestone 2 features + competition)
for every simulated state — match/current-match columns from the
simulated state, career/form/matchup/venue/team columns from the
prior-match snapshot bundle as of the match date. The assembler is
validated to reproduce `features.parquet` rows exactly when real innings
are replayed through the state machine (see the Milestone 5 report).

Entry points: innings from the start, arbitrary mid-innings state, and
next-over-only. Outputs are distributions (raw arrays plus
mean/median/quantile summaries): innings total, wickets, win/tie/loss
probability, next-over runs/wickets, per-batter additional runs with
dismissal and 50/100 probabilities, and per-bowler additional
wickets/runs. Bowling can follow a supplied over-by-over plan
(validated: 4-over allocation, no consecutive overs) or the default
rotation policy.

```bash
# Replay eligible 2025 innings and regenerate the coverage report
cricket-predictor evaluate-simulator

# Simulate one historical innings from its start
cricket-predictor simulate --match-id 1473438 --innings 1 --predictor neural
```

Replay protocol: eligible 2025 innings (rain-truncated innings excluded)
from the innings start with the actual batting order and actual bowler
per over (oracle bowling allocation; overs beyond the actual innings
end are filled by the default policy from the rest of the bowling
squad). The gate is 80% innings-total interval coverage of roughly 80%
of held-out innings. Outputs:

```text
reports/milestone-5-simulator.md         # committed report; read this first
artifacts/milestone-5/metrics.json       # local only, gitignored
artifacts/milestone-5/replay_innings.parquet
```

Limitations: retired hurt, Impact Player substitutions, super overs and
rain-shortened allocations are not modelled; pre-match form stays fixed
during a simulated match; detailed events are sampled from the
class-conditional historical distribution (conditional heads deferred).

## Weather/tracking enrichments (Milestone 6)

Both enrichments are **off by default**: each was appended separately
to the Milestone 4 neural protocol and neither improved 2025 log loss
(weather 1.5961, tracking 1.5958, vs Milestone 4's 1.5955; bootstrap
CIs include zero). The code and audit remain for future seasons, when
more validation data may distinguish small effects.

```bash
# Historical hourly weather, batched by venue/date window and cached
# locally with a manifest (raw cache is gitignored). Primary source is
# Open-Meteo ERA5; NASA POWER MERRA-2 is the documented fallback when
# the Open-Meteo free-tier daily limit is exhausted.
cricket-predictor fetch-weather --source open-meteo
cricket-predictor build-weather-features \
  --hourly data/raw/weather/hourly_open-meteo.parquet

# Audit Ari Adaikalam's cricinfo_tracking.csv (place it under data/raw/;
# never commit it) against canonical IPL deliveries
cricket-predictor audit-tracking

# Rerun the predeclared ablations (requires the neural extra)
cricket-predictor train-enrichment-ablation \
  --weather-hourly data/raw/weather/hourly_open-meteo.parquet
```

Venue coordinates/timezones for all 36 canonical venues are committed
in `data/reference/venues.csv` (city-level centroids; reanalysis grids
are coarse). Cricsheet has match dates but no start times, so weather
features anchor at/before an assumed 19:30 local start and use no
post-start actuals. Tracking features are prior-match-only shrunk
tendencies plus previous-delivery indicators; current-ball
line/length/shot are never inputs. The app is personal-use and
non-commercial; Cricinfo-derived data is not redistributed here.

Outputs:

```text
reports/milestone-6-weather-tracking.md  # committed report
artifacts/milestone-6/metrics.json       # local only, gitignored
artifacts/milestone-6/validation_predictions.parquet
data/raw/weather/                        # local cache, gitignored
```

## Pooled men's T20 (Milestone 8)

```bash
cricket-predictor download-t20          # 18 Cricsheet archives + manifest
cricket-predictor build-t20             # canonical tables -> data/processed-t20
cricket-predictor build-features --input-dir data/processed-t20 \
  --output-dir data/processed-t20
cricket-predictor train-pooled          # needs the neural extra; all vs
                                        # restricted variants, 2026 sealed.
                                        # IPL gate uses artifacts/milestone-4/
                                        # validation_predictions.parquet;
                                        # without it the gate is unmeasured
                                        # and shipping defaults to dual.
cricket-predictor build-bundle --data-dir data/processed-t20 \
  --artifact-dir artifacts/milestone-8  # bundle format v4 (with what-if history)
# Dual-bundle design only (pooled model failed the IPL gate): first copy
# the current v2 bundle aside (cp -r artifacts/serving-bundle \
# artifacts/serving-bundle-v2), then add
#   --ipl-bundle-dir artifacts/serving-bundle-v2
# (Never point --ipl-bundle-dir at the output directory: the build
# replaces the output directory.)
# Outputs: artifacts/milestone-8/metrics.json,
# validation_predictions.parquet, and per-variant checkpoints.
```

The bundle loader also accepts the previous pooled (v4/v3) and IPL-only
(v2) bundles, so a release can deploy before the new bundle is swapped
in; see DEPLOYMENT.md for the safe sequence.

## Men's ODI / List A (Milestone 12)

```bash
cricket-predictor download-odi          # 6 Cricsheet archives + manifest
cricket-predictor build-odi             # canonical tables -> data/processed-odi
cricket-predictor build-features --input-dir data/processed-odi \
  --output-dir data/processed-odi
cricket-predictor train-odi             # pooled vs ODI-only variants,
                                        # predeclared pooling gate, 2026 sealed
cricket-predictor build-bundle          # bundle format v5 (T20 + ODI/List A)
# T20-only v4 instead: build-bundle --no-odi
```

Cricsheet has no Vijay Hazare / Ford Trophy / CSA One-Day / Super50
archives; domestic coverage is England, Australia, Ireland and Sri
Lanka plus associate internationals. The pooled model passed the ODI
non-inferiority gate (2025 ODI log loss 1.3056 vs 1.3052 ODI-only,
95% CI entirely below the +0.002 margin) and beat phase/logistic
baselines in every competition, so a single pooled model ships.
50-over simulations are slower: 2,000 sims from innings start took
~18s on the throttled dev VM; live ODI predictions default to 800 sims
(cached per state) and ODI what-if defaults to 500 paired sims. See
[reports/milestone-12-mens-odi.md](reports/milestone-12-mens-odi.md).

## Men's Test / First-Class (Milestone 13)

```bash
cricket-predictor download-test         # Test + multi-day Cricsheet archives
cricket-predictor build-test            # canonical tables -> data/processed-test
cricket-predictor build-features --input-dir data/processed-test \
  --output-dir data/processed-test
cricket-predictor fetch-weather --source open-meteo \
  --data-dir data/processed-test --cache-dir data/raw/weather-test \
  --venue-reference data/reference/venues_test.csv --pad-after-days 6
cricket-predictor build-test-weather-features
cricket-predictor train-test \
  --weather-input data/processed-test/features_weather.parquet
cricket-predictor build-bundle          # bundle format v6 (T20 + ODI + Test)
# v5 instead: build-bundle --no-test ; v4: build-bundle --no-odi
```

909 Tests + 2,263 first-class matches (5,599,976 deliveries, all years;
2026 sealed). Pooling gate passed strongly: pooled beats test-only even on Test internationals (2025 log loss 1.0346 vs 1.0370, diff -0.00234, bootstrap CI [-0.00286, -0.00181]), and pooled beats phase/logistic in both buckets (overall 1.0058, ECE 0.0019; logistic 1.0244, phase 1.0442), so a single pooled model ships. Weather ablation failed its gate: on Test internationals pooled+weather was slightly worse (1.0348, diff +0.00018, CI [-0.00016, +0.00054]); overall it was trivially better (1.0057, diff -0.00008, CI [-0.00022, +0.00005]) but not significantly, so weather stays off for Tests. Multi-innings simulation reports
win/draw/loss with empirical declaration/follow-on policies and a fitted
lost-time distribution; live Test sims default to 250 (cap 1,000). See
[reports/milestone-13-mens-test.md](reports/milestone-13-mens-test.md).

## Model improvements (Milestone 14)

Four new feature families (remaining-resource strength,
experience/workload, venue altitude, player attributes/age) were
measured as separate predeclared ablations per format on 2025
validation (2026 sealed). Only remaining resources for ODI passed
(diff -0.000364, CI [-0.000577, -0.000151]); experience hurt both
measured formats, and altitude/attributes/age did not clear their
CIs. Batter hand has no clean bulk source (unknown for all players),
bowler type covers ~8-10% of deliveries, age 89-99% (Wikidata CC0);
altitude covers 429/431 venues (Open-Meteo Elevation over Copernicus
DEM GLO-90, CC BY); boundary dimensions are deferred (no clean bulk
source). ODI morning weather (Open-Meteo CC BY) passed and is enabled
for ODI only. T20 and ODI ensembles grew 3 -> 5 seeds (both gates
passed): shipped 2025 log loss T20 1.565368, ODI 1.300991 (vs
Milestone 12 1.302280). Particle-filter constants were refit/re-gated
per format (all pass). The Test model is unchanged from Milestone 13:
its Milestone 14 arms were environment-blocked (OOM/page-thrash on
the dev VM) and are disclosed as unmeasured, and the draw
recalibration failed its predeclared gate (Tests log loss 0.599 vs
0.628 but P(draw) at start 0.055 vs band [0.10, 0.28]) so it stays
disabled in bundle v7. See
[reports/milestone-14-model-improvements.md](reports/milestone-14-model-improvements.md).

## Web app (Milestone 7)

Build the serving bundle from existing artifacts (model checkpoints,
serialised encoder/vocabularies, end-of-2025 snapshots; never
committed, no 2026 data), then serve API + built frontend:

```bash
cricket-predictor build-bundle --data-dir data/processed-t20 \
  --artifact-dir artifacts/milestone-8 --output-dir artifacts/serving-bundle-v4
cd frontend && npm ci && npm run build && cd ..
python -m pip install -e ".[api,neural]"   # CPU torch: see below
cricket-predictor serve --port 3400        # http://127.0.0.1:3400
```

For frontend development, `npm run dev` in `frontend/` proxies `/api` to
port 3400. Production deployment (Docker behind Caddy on the VPS,
`cricket.sanathupadhya.com`) is documented step by step in
[DEPLOYMENT.md](DEPLOYMENT.md); the Caddy site file lives in the
`server-edge` repo, with a copy in `deploy/cricket.caddy` for reference.
Releases are tag-driven: cutting a `vX.Y.Z` tag builds and pushes a GHCR
image, and a systemd timer on the server pulls and deploys it (with
automatic rollback on a failed health check) — see "Release automation"
in DEPLOYMENT.md.
Simulations default to 2,000 and cap at 5,000: 10,000 neural simulations
take ~33 s on the development VM, so the plan's 5-second gate is not met
and the app does not pretend otherwise (see the Milestone 7 report).

## Tests and lint

Tests use a synthetic Cricsheet fixture and do not require network access:

```bash
pytest
ruff check .
ruff format --check .
```

## Data credit

Core ball-by-ball data comes from [Cricsheet](https://cricsheet.org/) under
the Open Data Commons Attribution License. Raw downloads and processed Parquet
files are built locally and are not redistributed in this repository.

Weather data by [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0):
historical archive (ERA5/ERA5-Land) for training/what-if ODI morning
weather (Milestone 14; venue reference `data/reference/venues_odi.csv`),
forecast API for live ODI matches, with
[NASA POWER](https://power.larc.nasa.gov/) hourly MERRA-2 reanalysis
(courtesy of the NASA Langley Research Center POWER Project) as the
historical fallback. T20/Test weather ablations failed their gates and
stay off; manual ODI simulations use typical (median) conditions. Venue altitude (`data/reference/venues_physics.csv`): Open-Meteo
Elevation API over the Copernicus DEM GLO-90 (CC BY 4.0); coordinates are
city centroids, so altitude is approximate in terrain. Player attributes
(`data/reference/player_attributes.csv`: date of birth, bowling style):
Wikidata (CC0), joined to Cricsheet player IDs through the Cricsheet
Register's Cricinfo identifiers (ODC-BY); batting hand has no clean bulk
source and is recorded as unknown. Tracking audit source: Ari Adaikalam, *The Ultimate
Ball-by-Ball Cricket Dataset* (Kaggle), whose Cricinfo-derived fields
are used locally only and are not redistributed here.

## Live mode

The Live screen lists current/upcoming/recent matches and, for supported
men's T20, ODI/List A or Test/first-class matches in play (competition
identified from the feed; ODI/List A needs bundle v5, Test needs v6),
shows next-ball probabilities, a projected-total distribution (median +
80% interval), next-over outlook and chase win/tie/loss — or
win/draw/loss for multi-day matches — refreshing every 30 seconds.
Women's, 100-ball and unrecognised competitions are score-only with an
explicit reason; a model is never run outside its validated competition
set. Live Test predictions need a source with multi-innings state
(Cricbuzz/ESPNcricinfo); Sportskeeda/Crex stay score-only for Tests, and
overs remaining are estimated from the lost-time distribution, never
presented as known.

Live scores come from unofficial crawler adapters behind a swappable
interface (`src/cricket_predictor/live.py`), in fallback order
**Cricbuzz → ESPNcricinfo → Sportskeeda → Crex** (configurable via
`CRICKET_LIVE_SOURCES`, e.g. `espn,cricbuzz`). A shared server-side cache
polls upstream at most once per TTL (default 30s) regardless of visitors,
with stale-on-error serving and backoff; if every source is down the Live
page shows "feed unavailable" and the rest of the app is unaffected
(manual fallback: Matchup Lab / Match Simulator).

Feed evaluation (2026-12-27, from the dev VM): Cricbuzz internal JSON
(miniscore + scorecard) has the best state fields but 403s an identifiable
user agent, answering only browser-like ones; ESPNcricinfo's
`site.web.api.espn.com` header/summary JSON answers an identifiable UA
with full rosters and striker/bowler markers; Sportskeeda 405s an
identifiable UA and needs SSR-HTML parsing; Crex serves SSR HTML to an
identifiable UA but its JSON endpoints need undocumented parameters, so
it is a best-effort HTML parser. IPL official scores (403 / off-season
404), Sofascore (403 challenge), Flashscore (heavy HTML, score-only) were
evaluated and rejected for now. All sources are unofficial, personal-use
only, and may break or be blocked at any time; a paid feed
(CricketData.org / Sportmonks) can replace the crawlers behind the same
adapter interface later. Live data is never persisted for training.
