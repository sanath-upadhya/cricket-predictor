# Milestone 7 — Web app and deployment

FastAPI service + React frontend serving the Milestone 4 neural ensemble
(Cricsheet-only; weather/tracking stayed off after Milestone 6), packaged as
one Docker container behind the existing Caddy on the VPS at
`cricket.sanathupadhya.com`. Deployment steps: [DEPLOYMENT.md](../DEPLOYMENT.md).

## Architecture

- **API** (`src/cricket_predictor/api/`): `GET /api/healthz`,
  `GET /api/metadata` (771 players, 36 venues, teams with most-recent-XI
  default squads, seasons), `POST /api/predict/next-ball`,
  `POST /api/simulate` (innings + next-over distributions, chase
  win/tie/loss, per-batter and per-bowler distributions, histograms),
  `GET /api/model-report` (2025 validation metrics, calibration, simulator
  coverage, ablations, data sources, limitations). Pydantic validation with
  422s for impossible states (chase without target, target already reached,
  duplicate order/pool, simulation count over the cap).
- **Serving bundle** (`cricket-predictor build-bundle`): model checkpoints,
  serialised fitted encoder + entity vocabularies, prior-match snapshots as
  of end-2025 for every player/matchup/venue-team combination, the simulator
  event table, and picker metadata — **3.7 MB** total, built in ~20 s from
  existing artifacts. Nothing is committed to the repo or baked into the
  image; the container mounts the bundle read-only at `/bundle`
  (`CRICKET_BUNDLE_DIR`). Every input is filtered to exclude the sealed 2026
  season before any state is derived. Serialising fitted state instead of
  shipping Parquet and replaying history cut startup from ~21 s to ~3 s and
  resident memory from ~1.25 GB to ~280 MB (measured on the dev VM), with
  bit-identical predictions.
- **Concurrency**: next-ball and simulation use separate predictor instances
  (shared weights) so a multi-second simulation never blocks a next-ball
  request; simulations run one at a time; small bounded result caches keyed
  by the exact request. Torch/BLAS threads capped at 2.
- **Frontend** (`frontend/`, React + TypeScript + Vite, TanStack Query,
  Recharts): Matchup Lab, Match Simulator, Model Report. Distributions,
  medians and 80% intervals throughout; no single "predicted score".
  Production build is 712 KB (214 KB gzipped JS). Served by the same
  container (multi-stage Dockerfile: node build → python:3.13-slim runtime,
  CPU-only torch from the PyTorch CPU index, non-root user, healthcheck).
- **Edge** (`server-edge` PR): `caddy/sites/cricket.caddy` following the
  poker/churn pattern (HSTS, shared security-headers snippet, encode,
  reverse proxy to `127.0.0.1:3400` — 3000/3200/3300 are taken), plus a
  `cricket_rate_limits` snippet: simulations 20/minute per visitor,
  other API 100/5 s, pages 200/5 s, with the same 429 answer shape as the
  other apps. README updated. Smoke-test coverage for cricket was
  verified locally against Caddy with the ratelimit plugin but is not in
  the PR: the GitHub integration's snapshot push cannot preserve file
  modes and stripped `smoke-test.sh`'s executable bit (server-edge #14,
  closed; replacement #15). The app itself is its own
  Compose project (`name: cricket`, `/opt/cricket`), `127.0.0.1`-only port,
  restart unless-stopped, log rotation and a 1.5 GB / 2 CPU limit matching
  server-edge conventions.

## Measured performance (dev VM, throttled — VPS numbers will differ)

End-to-end against the real bundle, cache-busting inputs:

| Measure | Result | Plan gate | Verdict |
|---|---:|---|---|
| Next-ball latency p50 / p95 | 4.2 ms / 5.9 ms | p95 < 300 ms | **Pass**, ~50× margin |
| Simulate chase from over 10, 500 sims | 1.3 s | — | |
| Simulate chase from over 10, 2,000 sims (default) | 3.8 s | — | |
| Simulate chase from over 10, 5,000 sims (cap) | 10.3 s | — | |
| Simulate full innings, 2,000 sims | 7.6 s | — | |
| 10,000 full-innings sims | ~33 s (Milestone 5 timing) | < 5 s on VPS | **Not met** on this VM; not measured on the VPS |

The 10,000-simulation gate is not met with the neural ensemble on this
hardware, so the app defaults to 2,000 simulations and caps at 5,000 rather
than pretending otherwise. The VPS is unthrottled and may be several times
faster, but 10k in 5 s would need ~7× — unlikely. If that ever matters, the
honest options are fewer sims (current choice), the logistic predictor
(~2× faster, worse log loss), or batching/quantisation work. Playwright
happy-path tests were not run (no browser in this environment); instead the
API is covered by pytest and the frontend by typecheck + production build,
plus the manual end-to-end curl verification above. Frontend build is not
in CI (the workflow file cannot be edited by the GitHub integration);
`npm run build` in `frontend/` is the check.

## Sizes and footprint

- Serving bundle: 3.7 MB. Frontend dist: 712 KB.
- Container resident memory: ~280 MB after load, ~400 MB after simulations
  (dev VM). Compose limit 1.5 GB is headroom, not expectation.
- Docker image: not built here (no Docker in this VM); expect roughly
  1–1.5 GB, dominated by CPU torch. Dockerfile validated statically;
  first real build happens at deploy time (DEPLOYMENT.md step 4).

## Tests

- `tests/test_api.py` (9 tests): health/metadata, next-ball distribution
  shape and validation, chase simulation (win/tie/loss sums to 1,
  histograms, batter/bowler tables), simulation cap and pool validation,
  model report, JSON 404, clear missing-bundle error, clear
  missing-pipeline-input error. Synthetic predictor/snapshots, so CI needs
  neither torch nor the bundle; FastAPI/httpx are in the `dev` extra so
  these run in CI, while uvicorn/torch stay in optional extras.
- Full suite, ruff check and format: see PR.

## Deferred

Live score ingestion, accounts/auth (rate limiting at Caddy instead),
Impact Player, retired hurt, super overs, rain-shortened allocations,
conditional-head model, other competitions/formats, and the sealed 2026
final test at design freeze. Player/venue snapshots are as of end-2025;
refreshing them means rebuilding the bundle after a future season is
unsealed and the model retrained.
