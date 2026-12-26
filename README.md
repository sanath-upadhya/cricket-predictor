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

Planning and data-audit stage. No production model yet.

Initial IPL audit:

- 1,243 matches and 295,732 deliveries in Cricsheet
- Phase-only baseline log loss: 1.656 on 2025–26 held-out deliveries
- Player skill, recent form, matchup, venue and weather features must beat that
  baseline on chronological held-out data to be kept

## Data credit

Core ball-by-ball data comes from [Cricsheet](https://cricsheet.org/) under
the Open Data Commons Attribution License.
