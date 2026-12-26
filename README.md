# Cricket Predictor

Probabilistic cricket prediction: next-ball outcome distributions, Monte Carlo
match simulation, and batter-run / bowler-wicket distributions.

V1 focuses on the IPL, using Cricsheet ball-by-ball data, point-in-time player
form features, and a model ladder from phase-only baselines through LightGBM to
a neural network with player embeddings. Later versions are designed to expand
to other T20 competitions, ODI and Test cricket.

See [PLAN.md](PLAN.md) for the full build plan, feature design, evaluation
protocol and milestone gates.

## Status

Milestone 1 (data foundation) is complete. No production model yet.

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
- Player skill, recent form, matchup, venue and weather features must beat that
  baseline on chronological held-out data to be kept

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
