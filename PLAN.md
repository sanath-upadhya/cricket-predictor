# Cricket Predictor — Build Plan

Status: Milestones 1–8 complete (Milestone 8 pooled men's T20, 2026-12-27); live mode merged (PR #10).  
Working scope: men's T20 pooled model (IPL + 16 leagues + men's T20Is); probabilistic next-ball model plus Monte Carlo simulator; web app with live mode. Women's/ODI/Test are separate later models. Repository: public `sanath-upadhya/cricket-predictor`.

## 1. Product definition

Build an app that answers four questions from any valid men's T20 match state (IPL first, pooled across men's T20 from Milestone 8):

1. **Next ball:** probability of dot, 1, 2, 3, 4, 6, wicket, wide and no-ball outcomes.
2. **Next over:** distribution of runs and wickets over the next six legal balls.
3. **Batter:** distribution of additional runs, dismissal probability, and probabilities of reaching 50/100 from the current state.
4. **Bowler:** distribution of additional wickets and runs conceded over a specified remaining allocation.

The app will show distributions, medians and intervals — not a single “predicted score” presented as certainty.

### V1 user experience

Three screens:

- **Matchup Lab:** choose batter, bowler, venue, innings, over, wickets, score/target and batter’s current score; see next-ball probabilities and expected runs.
- **Match Simulator:** enter or replay a match state, choose batting order and bowling allocation policy, run 10,000 simulations, and see innings total, win probability, batter-run and bowler-wicket distributions.
- **Model Report:** held-out log loss, calibration, feature ablations, data coverage and known limitations. This is part of the product, not an afterthought.

Deferred until after v1: live score ingestion, all-format support, user accounts, betting features, ball-tracking visualisations and automated team selection.

### Expansion path after IPL v1

IPL is the first dataset, not an architectural limit. From day one, every match and delivery carries `competition`, `format`, `gender`, `season` and `rules_version`, and ingestion is built as source adapters that emit the same canonical tables. That lets later versions add data without rewriting the feature, model or simulator layers:

- **V2 — other T20 competitions:** done as Milestone 8 for men's T20 (IPL + 16 leagues + men's T20Is, competition embedding, per-competition 2025 validation, IPL non-inferiority gate; see reports/milestone-8-pooled-t20.md). Women's T20 (incl. WPL) is a separate model later, per the men's/women's separation decision.
- **V3 — ODI:** add 50-over phases, two-new-ball context, bowling allocation up to 10 overs and ODI-specific calibration. Player form can transfer across formats only through explicitly tested cross-format features.
- **V4 — Test/first-class:** separate model and simulator rules for sessions/days, declarations, follow-on, draw probability, pitch deterioration and unlimited bowler overs. Test cricket should not be forced through the limited-overs simulator.
- **Other sources:** Ari/Cricinfo tracking, weather, player profiles and any future licensed feed plug in as optional enrichment tables keyed to canonical match/delivery IDs, with source and licence recorded per field.

Expansion gate: a new competition or format ships only with its own chronological held-out evaluation and calibration report. More data is useful only if it improves the target competition; pooled data can otherwise hurt through scoring-environment and player-pool shift.

## 2. Exact stack

### Data and modelling

- **Python 3.13**
- **uv** for environment and dependency locking
- **Polars + PyArrow** for dataframes and Parquet files
- **DuckDB** for local analytical queries over Parquet
- **scikit-learn** for logistic-regression baselines and evaluation utilities
- **LightGBM** for the first serious tabular model
- **PyTorch** for the neural model with player/venue embeddings and a short delivery-sequence encoder
- **NumPy** for vectorised Monte Carlo simulation
- **pytest** for unit, leakage and simulator-rule tests
- **Ruff** for linting/formatting; **mypy** for the API and simulator packages

Training runs locally on the M6 MacBook Pro. No GPU or paid inference API is required.

### Application

- **FastAPI + Pydantic** for the prediction API
- **React + TypeScript + Vite** for the web app
- **TanStack Query** for API state
- **Recharts** for probability and distribution charts
- **Vitest** for frontend unit tests; **Playwright** for end-to-end tests
- **Docker** for the API container
- Existing **Caddy** reverse proxy on the VPS for HTTPS and static frontend hosting

### Storage

- Raw downloads: immutable files under `data/raw/`, never edited by hand
- Processed tables: Parquet under `data/processed/`
- Model artifacts: versioned files under `artifacts/<model-version>/`
- No database in v1. DuckDB reads Parquet directly.
- PostgreSQL only later if we add saved scenarios, user accounts or live-match state.

## 3. Data sources

### Core v1 source: Cricsheet IPL JSON

Already audited and built in Milestone 1:

- 1,243 IPL matches, 2007/08–2026
- 295,732 delivery attempts
- 816 canonical players by stable registry ID. The audit's 806 was distinct
  batter/bowler display names; the canonical table also includes squad,
  non-striker and fielder-only players.
- 36 canonical venues by stable registry ID, covering 41 venue-name variants.
- Source archive SHA-256 recorded in `data/raw/source_manifest.json`
- Licence: Open Data Commons Attribution License; credit Cricsheet in the app and repository

Cricsheet supplies match state, batter, bowler, runs, extras, wickets, venue and date. It does not supply delivery timestamps or line/length/shot labels.

### Enrichment source A: Ari Adaikalam dataset

Use only after the Cricsheet-only model works:

- `cricinfo_tracking.csv` for delivery timestamp, line, length, shot, shot direction and wagon-wheel data where available
- Join on `match_id + innings + delivery_number`
- Audit non-null coverage specifically for IPL by season before using any field
- Treat Cricinfo-derived fields as non-commercial/restricted unless rights are clarified; do not redistribute them in a public repository

Current-ball line/length/shot must never be inputs for predicting that same ball. Their permitted uses are:

- historical batter/bowler tendencies before the match
- previous-delivery sequence context
- auxiliary targets in a causal model: delivery type → shot → outcome

### Enrichment source B: Open-Meteo historical weather

- Map each of the 36 canonical venues to latitude, longitude and timezone in a manually reviewed `venues.csv`
- Fetch hourly ERA5/ERA5-Land data for match windows
- Variables: temperature, relative humidity, dew point, precipitation, cloud cover, pressure, wind speed/direction/gusts and soil moisture where available
- Derive temperature–dew-point spread, humidity change since innings start, rain in previous 6/24/72 hours and local start hour
- Cache weather by venue and date; never call the weather API per delivery
- Weather enters only as an ablation: it stays only if held-out log loss/calibration improves

## 4. Canonical data model

Build these tables:

- `matches.parquet` — one row per match: date, season, teams, venue, toss, result, target and playing XIs where available
- `deliveries.parquet` — one row per delivery attempt, including wides/no-balls, with innings, over, ball, striker, non-striker, bowler, runs breakdown, extras, wicket details and score state before the ball
- `players.parquet` — stable player ID, display name, batting hand, bowling arm/style where known
- `venues.parquet` — stable venue ID, name variants, city, coordinates and timezone
- `weather_hourly.parquet` — venue-hour weather observations/reanalysis
- `tracking.parquet` — optional Cricinfo-derived fields, kept separate from the open Cricsheet tables
- `features.parquet` — point-in-time model features, one row per delivery
- `predictions.parquet` — held-out predictions for every model version, enabling exact comparison

Every processed table gets a schema test: required columns, types, uniqueness keys, allowed values and row-count reconciliation against raw data.

## 5. Prediction target

A delivery is not just “runs”: wides, no-balls, wickets and runs can co-occur. The model will therefore predict a coherent event distribution through conditional heads:

1. **Delivery type:** legal, wide, no-ball
2. **Wicket:** yes/no, conditional on delivery type
3. **Runs:** total runs added, conditional on delivery type and wicket status
4. **Dismissal type:** bowled, caught, LBW, stumped, run out, hit wicket, other — used for analysis and simulator detail

For comparison with the initial audit, also derive the simplified outcome distribution: 0, 1, 2, 3, 4, 5, 6, wicket, wide, no-ball. The phase-only benchmark to beat on 2025–26 is **1.656 log loss**.

## 6. Feature set

All features must be computable before the delivery. Training features are generated in chronological order; no future match or later ball may contribute.

### Match state

- Season/era, innings, over, ball in over, phase
- Score, wickets lost, balls remaining, wickets remaining
- Current run rate; target, runs required and required run rate in a chase
- Batting/bowling team strength ratings as of the match
- Venue scoring par from prior matches only
- Toss winner and decision, where known before play

### Batter state

- Batting position and balls/runs in current innings
- Balls since arrival; runs, boundaries and dots in previous 6/12 balls faced
- Partnership runs and balls
- Career balls faced and shrunk rates for runs, dismissal, dot, four and six
- Recent-form windows: previous 30, 100 and 300 balls faced
- Exponentially decayed form with several half-lives
- Phase-specific and pace/spin-specific history
- Days since previous match and matches played in previous 14/30 days

### Bowler state

- Overs/balls bowled in match and current spell
- Runs, wickets, dots and boundaries in match and previous 6/12 balls
- Career balls bowled and shrunk rates for runs conceded, wickets, dots, fours and sixes
- Recent-form windows: previous 30, 100 and 300 balls bowled
- Exponentially decayed form with several half-lives
- Phase-specific and left/right-handed batter splits
- Days since previous match and balls bowled in previous 7/14 days

### Form definition

Form is not raw recent average. For each player we compute:

- expected outcome from match context and long-term player level
- residual: actual performance minus expected performance
- exponentially weighted residual over recent balls
- effective sample size and shrinkage weight

This separates:

- **long-term skill** — career/player effect
- **recent form** — context-adjusted residual trend
- **current-match state** — score, spell, partnership and recent balls today

### Matchup and context

- Batter-vs-bowler prior balls, runs and dismissals, heavily shrunk toward model expectation
- Batter hand vs bowler arm/style
- Venue effects and venue phase scoring rates from prior matches
- Remaining batting resources: quality of batters still to come
- Remaining bowling resources: quality/overs remaining for likely bowlers
- Optional weather and tracking-tendency features in later ablations

## 7. Model ladder

Each model is evaluated on the same chronological split before moving to the next:

- **M0:** global outcome distribution — audit log loss 1.677
- **M1:** phase-only distribution — audit log loss 1.656
- **M2:** multinomial logistic regression with match-state features and regularised player effects
- **M3:** LightGBM with match state, career rates, recent form, matchup and venue features
- **M4:** PyTorch neural network:
  - embeddings for batter, bowler, venue and teams
  - MLP for tabular state/form features
  - small GRU over previous 12 deliveries
  - conditional heads for delivery type, wicket, runs and dismissal type
  - embedding dropout/weight decay so rare players shrink toward average
- **M5:** M3/M4 plus weather features
- **M6:** M3/M4 plus Cricinfo tracking tendencies and previous-ball descriptive sequence

The neural network ships only if it beats the best Milestone 3 model on held-out log loss and calibration. Milestone 3 showed that is logistic regression (2025 log loss 1.6060), ahead of LightGBM (1.6315), so logistic regression is the bar and the current production candidate; otherwise the neural net remains an experiment and the negative result is documented.

### Evaluation protocol

- Train: matches before 2025
- Validation: 2025 season for model/feature selection
- Final test: 2026 season, touched only after design freeze
- Also report rolling-origin results by season to check era drift
- Primary metric: delivery-event log loss
- Secondary metrics: Brier score for wicket/boundary, calibration error by outcome, expected-runs RMSE
- Simulator metrics: innings-total interval coverage, batter-run interval coverage, bowler-wicket distribution calibration and win-probability log loss
- Bootstrap uncertainty by whole matches, never by individual balls
- Every feature group gets an ablation: state only; +career; +recent form; +matchup; +venue; +weather; +tracking

## 8. Monte Carlo simulator

The simulator is a deterministic cricket state machine plus sampled delivery events:

- Tracks score, wickets, legal balls, striker/non-striker, batting order, bowler overs and target
- Rotates strike on odd runs and at over end
- Handles wides, no-balls, run outs, innings end, chase completion and tied scores
- Default bowling policy: choose next bowler from remaining allocation using historical phase usage and captain-like constraints; user can override the next over’s bowler
- Default batting policy: supplied batting order; optional Impact Player substitution only after core rules pass tests
- Runs 10,000 simulations by default with a fixed seed option for reproducibility
- Updates batter/bowler current-match state inside each simulation; pre-match form stays fixed during a simulated match in v1
- Outputs distributions and intervals, not just means

Simulator rule tests come before model integration: strike rotation, extras, last-ball chase, all-out innings, bowler over limits and target reached mid-over.

## 9. API design

FastAPI endpoints:

- `GET /health`
- `GET /metadata` — model version, training window, data sources and limitations
- `GET /players?query=` — player search
- `GET /venues`
- `POST /predict/next-ball`
- `POST /simulate/over`
- `POST /simulate/innings`
- `GET /model-report` — metrics, calibration and ablations

Every prediction response includes:

- model version
- input state echoed back
- full probability distribution
- expected runs and wicket probability
- warnings for unseen players, missing weather or extrapolated match states

## 10. Repository structure

Repository: `sanath-upadhya/cricket-predictor` (public)

```text
cricket-predictor/
  README.md
  PLAN.md
  pyproject.toml
  uv.lock
  data/
    raw/                 # gitignored except source manifest
    processed/           # gitignored Parquet outputs
    reference/venues.csv
  src/cricket_predictor/
    ingest/
    features/
    models/
    simulator/
    api/
    evaluation/
  frontend/
    src/
    tests/
  tests/
    test_ingest.py
    test_features_no_leakage.py
    test_simulator_rules.py
    test_api.py
  artifacts/             # gitignored; release artifacts published separately
  reports/
    model-card.md
    ablations.md
  docker-compose.yml
  .github/workflows/ci.yml
```

Raw Cricsheet data and restricted Cricinfo-derived data are not committed. The repository contains download/build scripts, schemas, tests, model code and reports.

## 11. Build order and acceptance gates

### Milestone 1 — Data foundation ✅

- Download Cricsheet IPL archive with checksum manifest
- Flatten matches/deliveries/players/venues to Parquet
- Reproduced audit: 1,243 matches and 295,732 deliveries; canonical dimensions
  are 816 players and 36 venues by stable registry ID (see Section 3)
- Gate passed: schema tests pass; score, wicket and legal-ball state reconcile
  delivery by delivery for every innings

### Milestone 2 — Point-in-time features ✅

- Match-state features
- Career and recent-form features with shrinkage
- Leakage tests using synthetic future matches
- Gate passed: changing a future match cannot change any earlier feature row
- Implemented in `src/cricket_predictor/features/` with a `build-features`
  CLI writing `data/processed/features.parquet`: 128 feature columns plus
  separated `label_*` columns and join keys, one row per delivery
  (295,732 rows on the current archive). Career, recent-form (previous
  30/100/300 balls), matchup, venue and team aggregates are prior-match
  only, snapshotted by match date with shrinkage toward prior-date global
  means; current-match state updates ball by ball. Context-adjusted
  residual form, phase/pace-spin splits and weather/tracking features from
  Section 6 remain later ablations, not Milestone 2 scope.

### Milestone 3 — Baselines and LightGBM ✅

- Reproduce M0/M1
- Train M2 and M3
- Gate: beat phase-only log loss on validation, with calibration reported.
  (The audit's 1.656 was measured on 2025–26 combined; Milestone 3
  validates on 2025 only with 2026 sealed as final test, so M0/M1 were
  reproduced on the exact split and the gate applied there.)
- Gate passed on 2025 validation (17,275 deliveries, 74 matches; train
  260,759 deliveries pre-2025): M0 global 1.6657, M1 phase-only 1.6431,
  M2 logistic 1.6060, M3 LightGBM 1.6315 log loss. Logistic regression is
  currently the strongest model; fixed-hyperparameter LightGBM passes the
  gate but overfits relative to it, and its form/matchup/venue-team
  ablations add nothing. Full report:
  `reports/milestone-3-baselines.md`. Tuning/calibration, if pursued, must
  use inner rolling-origin folds within training seasons, never the 2025
  validation season. The Milestone 4 neural model must beat logistic
  regression, not just LightGBM, to ship.

### Milestone 4 — Neural model ✅

- Embeddings + tabular MLP + previous-ball GRU
- Compare against the best Milestone 3 model on identical splits
- Gate: ship only if it beats logistic regression (2025 log loss 1.6060,
  the strongest Milestone 3 model) on log loss with comparable
  calibration; otherwise document the negative result
- Gate passed on 2025 validation (2026 still sealed): the predeclared
  primary model — batter/bowler/venue/team embeddings + tabular MLP +
  previous-12-delivery GRU, 3-seed ensemble, temperature-scaled from a
  2024 inner-validation season — scored 1.5955 log loss vs logistic
  1.6060 (Δ −0.0105, match-level bootstrap 95% CI [−0.0129, −0.0082]),
  with better calibration (binned ECE 0.0024 vs 0.0049). The no-GRU
  ablation scored 1.5966, so the GRU contributes a small gain. The
  neural model is the production candidate, subject to the sealed 2026
  final test at design freeze. Full report:
  `reports/milestone-4-neural.md`. PyTorch is an optional `neural`
  extra so CI and the base package stay light; conditional heads
  (Section 5) remain deferred.

### Milestone 5 — Simulator ✅

- Rules engine, bowling/batting policies, 10,000-run Monte Carlo
- Historical replay evaluation
- Gate: rule tests pass; 80% innings-total intervals cover roughly 80% of held-out innings
- Gate passed on 2025 replay (2026 still sealed): vectorised NumPy state
  machine in `src/cricket_predictor/simulator/` with phase/logistic/neural
  predictors behind one batch protocol; detailed events sampled from the
  pre-2025 class-conditional distribution. Feature assembler reproduces
  `features.parquet` exactly on replayed real innings (max diff ~7e-15
  over 1,462 deliveries). Replaying 142 eligible 2025 innings (rain-
  truncated excluded) at 1,000 sims each with oracle bowling allocation,
  the neural ensemble's innings-total intervals covered 51.4% / 81.7% /
  94.4% at nominal 50/80/95% (80% Wilson CI [0.745, 0.872]), bias
  +0.5 runs; chase win log loss 0.545 at innings start. The era-naive
  phase baseline under-covers (43.0% at 80%, bias −21 runs), mostly
  scoring-environment drift. 10,000 full-innings sims take ~33s with the
  neural ensemble on the development VM (phase 2.8s, logistic 17.6s).
  Full report: `reports/milestone-5-simulator.md`. Retired hurt, Impact
  Player substitutions and super overs remain deferred.

### Milestone 6 — Weather/tracking ablations ✅ (neither enrichment enabled)

- Venue coordinates and Open-Meteo cache
- Ari dataset coverage audit, then tracking-tendency features
- Gate: each enrichment must improve held-out metrics to remain enabled
- Gate measured, neither enrichment passed (2025 validation, 2026
  sealed; predeclared criterion: log-loss improvement with match-level
  bootstrap 95% CI entirely below zero and calibration not materially
  worse, vs Milestone 4 neural 1.5955): neural+weather 1.5961
  (Δ +0.0006, 95% CI [−0.0003, +0.0014]), neural+tracking 1.5958
  (Δ +0.0003, 95% CI [−0.0008, +0.0015]); logistic sensitivity checks
  also showed no improvement. Both enrichments stay off by default;
  combined variant not run per the predeclared rule. Full report:
  `reports/milestone-6-weather-tracking.md`.
- Weather: `data/reference/venues.csv` (36 canonical venues, city
  centroids + timezones), batched cached fetch in
  `src/cricket_predictor/enrichment/weather.py`. Primary source is
  Open-Meteo ERA5; the 2026-12-26 run used the NASA POWER MERRA-2
  fallback because the Open-Meteo free-tier daily limit for the
  shared egress IP was already exhausted (429, reset midnight UTC).
  Features anchor at/before an assumed 19:30 local start (Cricsheet
  has dates, no start times); 1,169/1,169 matches covered.
- Tracking: Ari Adaikalam's `cricinfo_tracking.csv` obtained via
  Kaggle's public download endpoint; 277,961 rows joining 1,168/1,169
  IPL matches up to 2025. Line/length coverage is ~99.5%+ from 2014
  and near zero before; shot ~99.6% overall, timestamps ~98%+ from
  2020. Prior-match-only shrunk tendency features plus
  previous-delivery indicators; current-ball descriptors never inputs.
  No tracking data or row-level derivatives are committed.

### Milestone 7 — Web app ✅ (one gate not met, documented)

- FastAPI service, React Matchup Lab, Simulator and Model Report
- Docker deployment behind Caddy on the VPS
- Gate: API p95 under 300 ms for next-ball prediction; 10,000 simulations under 5 seconds on the VPS; Playwright happy-path tests pass
- Implemented: FastAPI + React/TypeScript/Vite in one container
  (multi-stage Dockerfile, CPU-only torch, non-root, healthcheck),
  serving the Milestone 4 ensemble from a 3.7 MB serialised bundle
  (`build-bundle`; no weights/data in the repo, 2026 excluded by
  construction) at `cricket.sanathupadhya.com` via a `server-edge`
  site file (127.0.0.1:3400, simulation rate limit 20/minute/visitor).
  Next-ball p95 measured 5.9 ms on the throttled dev VM (gate passed
  with ~50× margin). The 10,000-simulations-under-5-seconds gate is
  **not met** (~33 s on the dev VM; unmeasured on the VPS), so the app
  defaults to 2,000 simulations and caps at 5,000. Playwright was not
  run (no browser in the dev environment); API pytest + frontend
  typecheck/build + end-to-end curl verification instead, and the
  frontend build is not in CI. Full report:
  `reports/milestone-7-web-app.md`; deployment: `DEPLOYMENT.md`.

### Milestone 8 — Pooled men's T20

- 18 Cricsheet men's T20 competitions (IPL + 16 leagues + men's T20Is),
  canonical competition IDs, dedupe across downloads, checksum manifest;
  The Hundred/women's/ODI/Test/non-official T20Is excluded.
- Point-in-time features generalised: player career/form/matchup global
  across competitions, venue/team priors per competition, competition
  categorical + embedding; same-date snapshot isolation across
  competitions.
- Predeclared protocol: calendar-year splits, inner 2024, validate 2025
  per competition + pooled, all vs restricted (full-member T20Is)
  variants, IPL non-inferiority gate (bootstrap CI below +0.002 vs
  Milestone 4) and per-major-competition baseline gate; dual-bundle
  fallback if the IPL gate fails. 2026 sealed across all competitions.
- Serving bundle format v3 (loader also accepts v2), API competition
  parameter, live predictions for supported men's T20, frontend
  competition selector, per-competition Model Report.
- Results/gate verdict: `reports/milestone-8-pooled-t20.md`.

### Milestone 9 — Exact DP chase win probability

- Forward state-merging dynamic programming over aggregated chase
  states (score/wickets/legal balls/pair identity + figure buckets),
  branching over all detailed events from the simulator event table;
  epsilon pruning with tracked discarded mass; representative
  highest-probability path row per merged state for model features.
- Endgame window only (default last 12 legal balls, env-tunable);
  earlier chases keep the Monte Carlo estimate, labelled
  `monte-carlo` vs `exact-dp` in API/UI. Totals/next-over/batter/
  bowler distributions remain Monte Carlo.
- Backward DP with synthetic/historical representative figures and
  full-state branching were measured and rejected (bias / explosion);
  see `reports/milestone-9-exact-dp.md`.
- Queue after this: particle filtering for live mode (Milestone 10),
  then the what-if simulator with common random numbers.

### Milestone 10 — Particle filtering for live mode

- Two latent factors (match-level scoring environment, innings-level
  wicket propensity) shifting outcome log-probabilities; loadings and
  prior scales estimated on 2024 only (empirical Bayes + sequential
  replay); bootstrap particle filter with systematic resampling and
  Liu-West roughening; simulation draws one factor pair per sim;
  exact DP at posterior-mean factor, labelled.
- Live history is not reconstructable from the feeds (only recent
  commentary fragments), so the filter starts from the prior at first
  sight and updates only on unambiguous observed state transitions;
  balls-observed is reported in API/UI.
- Predeclared gate on all 262,122 held-out 2025 deliveries: filtered
  log loss 1.565604 vs static 1.565695, difference -0.000091,
  match-bootstrap 95% CI [-0.000157, -0.000025], ECE improves.
  Gate passed; enabled by default (`CRICKET_PARTICLE_FILTER=0` off).
  See `reports/milestone-10-particle-filtering.md`.
- Queue after this: what-if simulator with common random numbers.

### Milestone 11 — What-if counterfactual simulator

- Historical match browser over bundle format v4: compact encoded
  pre-2026 history (9,516 matches / 2,183,425 deliveries, 7,999
  eligible two-full-innings matches) + per-match prior-context
  aggregates; loader still accepts v3/v2 with What-If unavailable.
- Branch at any delivery; exact point-in-time snapshots as of the
  match date reconstructed from the encoded prefix (verified equal to
  the Milestone 2 prior state); branch state replayed through the
  simulator engine (figures/recent histories/GRU sequence exact).
- Structured edits: dismiss batter at branch / at a score, flip the
  branch delivery outcome, change target, swap not-yet-batted
  batting-order positions, change a future over's bowler. Deferred:
  toss/batting-first flip, swapping already-batted positions,
  rain-shortened/no-result matches, super-over branches.
- Paired simulation with common random numbers (same uniform streams
  per simulation index/step in both branches; paired delta + CI),
  whole-match (innings-1 branch simulates the chase with per-sim
  targets), exact DP headline for last-12-balls chases, particle-
  filter conditions posterior from actual balls before the branch.
- Rule-based natural-language parser with confirmation UI; never
  guesses silently. Honesty copy: model counterfactual, oracle
  bowling allocation, early branch = wide distributions.
- See `reports/milestone-11-what-if.md`.

### Milestone 12 — Men's ODI / List A model

- Cricsheet men's ODI internationals + domestic List A (England,
  Australia, Ireland, Sri Lanka Major Clubs) + other List A
  internationals: 6 buckets, 4,400 matches / 2,302,769 deliveries all
  years. No Vijay Hazare / Ford Trophy / CSA One-Day / Super50
  archives exist in Cricsheet.
- Format-generalised point-in-time features (50 overs, 4 phases, era
  rules-version, ball-age proxy, bowler max 10, shortened/DLS chase
  target/overs known at chase start; outcome_method never a feature).
- Predeclared pooling gate: pooled must not regress ODI 2025 log loss
  beyond +0.002 (match-bootstrap CI) vs ODI-only, and must beat
  phase/logistic in every major competition. Passed (diff +0.0004,
  CI [-0.0001, +0.0010]); single pooled model, no dual bundle.
  2025 log loss 1.3023 overall, ECE 0.0025.
- Simulator replay 72 innings: 80% coverage 0.806, bias -5.5 runs,
  chase log loss 0.415. Exact DP validated for ODI chases.
  Particle filter refit on 2024, re-gated 2025 (diff -0.000267,
  CI entirely below 0): enabled by default for ODI.
- Bundle format v5 (T20 + ODI, ~45 MiB), loader accepts v2-v5;
  format-aware Matchup/Simulator/What-If/Live/Model Report; live
  ODI/List A predictions when the feed identifies the competition.
- See `reports/milestone-12-mens-odi.md`.
- Queue after this: batting-order/bowling-allocation optimizer +
  par score, women's T20, Test; sealed-2026 final test at design
  freeze.

### Milestone 13 — Men's Test / first-class model

- Cricsheet men's Tests (909 matches / 1,750,491 deliveries) + domestic
  first-class multi-day (2,263 / 3,849,485), all years; 2026 sealed.
  First-class is County Championship/Plunket/Sheffield/Sri Lanka heavy;
  no Ranji Trophy archive exists.
- Point-in-time features + 16 Test extras (lead/deficit, day/session
  and ball-age proxies, follow-on state, 4th-innings target/required
  rate, draw pressure); scheduled days assumed 5 (Test) / 4 (FC).
- Predeclared gates: pooling non-inferiority on Test 2025 (+0.002
  margin, dual bundle on failure), beat phase/logistic in both
  buckets, and a weather ablation (per-day morning conditions, no
  post-start actuals) enabled only if its Test 2025 bootstrap CI is
  entirely below zero with calibration intact.
  Pooling gate passed strongly: pooled beats test-only even on Test internationals (2025 log loss 1.0346 vs 1.0370, diff -0.00234, bootstrap CI [-0.00286, -0.00181]), and pooled beats phase/logistic in both buckets (overall 1.0058, ECE 0.0019; logistic 1.0244, phase 1.0442), so a single pooled model ships. Weather ablation failed its gate: on Test internationals pooled+weather was slightly worse (1.0348, diff +0.00018, CI [-0.00016, +0.00054]); overall it was trivially better (1.0057, diff -0.00008, CI [-0.00022, +0.00005]) but not significantly, so weather stays off for Tests.
- Multi-innings simulator: win/draw/loss from any state, empirical
  declaration/follow-on policies, fitted lost-time budget, spell/rest
  bowling allocation. 2025 replay: W/D/L log loss Tests 0.704 vs climatology 0.956 across
  checkpoints (start worse than climatology, draws under-predicted);
  FC 1.144 vs 1.078. See report.
- Bundle format v6 (T20 + ODI + Test), loader accepts v2-v6;
  format-aware Matchup/Simulator/Live/Model Report; what-if stays
  limited-overs only (Test what-if deferred).
- See `reports/milestone-13-mens-test.md`.
- Queue after this: batting-order/bowling-allocation optimizer + par
  score, women's T20 then ODI, Test what-if; sealed-2026 final test
  at design freeze.

### Milestone 14 — Model improvements (gated families, ODI weather, ensembles)

- Predeclared protocol (2026-12-30, before 2025 evaluation): each new
  input family (remaining resources, experience/workload, venue
  altitude, player attributes/age) ablated per format vs shipped
  reference on identical 2025 rows; ships only if log-loss diff CI
  entirely below zero and ECE worsens by at most 0.002. 5-seed
  ensembles ship only if 5-vs-3 CI below zero. 2026 sealed.
- Results: only ODI remaining resources passed (-0.000364,
  CI [-0.000577, -0.000151]). T20 remaining resources, altitude and
  attributes/age failed both measured formats; experience hurt both.
  ODI morning weather passed (-0.000959 at 5 seeds) and is enabled
  ODI-only. T20/ODI 5-seed ensembles passed. Shipped 2025 log loss:
  T20 1.565368, ODI 1.300991, Test 1.005758 (unchanged Milestone 13).
- Coverage/licensing: batter hand unknown for all (no clean bulk
  source), bowler type ~8-10% of deliveries, age 89-99% (Wikidata
  CC0); altitude 429/431 venues (Open-Meteo Elevation / Copernicus
  DEM GLO-90, CC BY); boundary dimensions deferred.
- Test arms (families + ensemble) environment-blocked (OOM/thrash),
  unmeasured and disclosed; Test ships unchanged. Draw recalibration
  NO-SHIP (log loss improved but P(draw) at start 0.055 vs band
  [0.10, 0.28]); tables inert in bundle v7, disabled.
- Particle filter refit (2024) + re-gate (2025) passed all formats.
  Bundle format v7 (`m14-t20-odi-test-v1`), loader accepts v2-v7.
- See `reports/milestone-14-model-improvements.md`.

## 12. Decisions already made in this plan

- IPL first, then pooled men's T20 (Milestone 8); women's/ODI/Test separate models later
- Men's and women's models stay separate
- Probabilities and distributions, not point predictions
- Cricsheet-only core; weather/tracking as measured enrichments
- LightGBM before neural network; neural network must earn its place
- Form means context-adjusted recent residuals, separate from career skill
- No accounts or betting features; live mode added after v1 with unofficial crawler feeds (personal use), paid feed deferred
- Train on the Mac; serve a small API/frontend from the VPS
- New public repository named `cricket-predictor`, because none of the existing
  repositories is a cricket project

## 13. Owner decisions

1. Resolved 2026-12-26: the app is for personal use only and will not
   be monetised; it may be shared privately with friends/family, and
   possibly put on the owner's personal website. If a public website
   version happens, the proposed split is a public
   Cricsheet(+weather)-only demo with any Cricinfo-tracking version
   kept private/password-protected; final call deferred until after
   Milestone 6 (which found neither enrichment improves the model, so
   the production candidate remains Cricsheet-only).
2. Ari/Cricinfo-derived fields are acceptable to the owner in the
   private, non-commercial deployment if they ever pass the gate;
   committing or redistributing the raw tracking data in the public
   repository remains out.
