# Milestone 9 — Exact DP chase win probability

## Goal

Chase win/tie/loss was estimated from 1,500–2,000 Monte Carlo
simulations, so the headline number carried roughly ±1% sampling
noise (standard error ≈0.011 near p=0.5 at 2,000 sims). This milestone
computes win/tie/loss by dynamic programming — no sampling — where
the state space allows, and labels the method honestly where it does
not. Totals, next-over, batter and bowler distributions remain Monte
Carlo. 2026 stayed sealed throughout; nothing was tuned on 2025 (the
replay comparison below is measurement only).

## Design chosen: forward state-merging DP over aggregated states

`simulator/dp.py` propagates the probability distribution over match
states forward, attempt by attempt:

- Every state branches over **all 118 distinct detailed events** from
  the simulator's empirical event table (10 outcome classes ×
  conditional detailed events), so wides/no-balls, wide+stumping,
  no-ball+four, run-out crossing etc. follow exactly the simulator's
  semantics. Extras do not advance the legal-ball count; the target
  can be reached on a wide/no-ball mid-over; scores level at the end
  is a tie; all-out and allocation ends are terminal.
- States merge on the aggregated key
  `(score, wickets, legal balls, striker, non-striker, next batter,
  striker-balls bucket, non-striker-balls bucket, partnership-balls
  bucket, striker prev-6-runs bucket)`.
- Each merged state keeps the **highest-probability arriving path's
  full simulator row** as its representative for the next-ball model,
  so batter/bowler figures, recent-ball buffers and the previous-12
  sequence are always a real, path-consistent state — never synthetic.
  Bowler allocation/no-consecutive rules come from the simulator's
  deterministic bowling schedule via the representative row.
- States whose merged mass falls below `epsilon` (default 1e-7), and
  any mass above the `max_states` cap (default 30,000/step), are
  pruned with the **discarded mass tracked and reported**. Raw
  terminal mass + discarded mass = 1. Reported win/tie/loss are
  renormalised over retained mass and sum to 1.
- Branching is done in lightweight key/weight space in parent chunks;
  representative rows are materialised only for survivors. Distinct
  event branches are cached per event table (building them sorts the
  full empirical table and takes seconds; the service warms the cache
  at startup).

### Why not the alternatives (measured on the real bundle)

- **Backward DP over aggregated states** (balls/wickets/need/pair)
  with synthetic representative figures was fast (841 states for the
  last over, 5,929 for two overs) but **biased win probability by
  −0.03 to −0.05** at 12–30 balls left, because zeroed
  batter/partnership/recent figures make scoring look harder than the
  full simulator. Filling representative figures with historical
  conditional means or sampled historical profiles flipped the bias
  to **+0.03 to +0.09** (selection effects: a surviving set batter is
  not a newly arrived batter at the same score). Rejected.
- **Full-state branching without merging** is exact up to pruning but
  explodes: one over left already exceeded 140k states with >3%
  discarded mass at epsilon=1e-7 (and OOM-killed the dev VM at finer
  epsilon). Rejected.
- **Top-K beam pruning** discards most of the mass early in a chase
  (mass spreads over many states); epsilon pruning on merged mass is
  far better. A legal-ball-level DAG variant stranded extras-arriving
  mass in prototype form and was not pursued.
- Forward merging with the augmented key above was the only design
  that was both feasible and close to high-N Monte Carlo.

### Applicability window

State count grows roughly exponentially in balls remaining
(throttled dev VM, epsilon=1e-7, set pair 28 off 20 / 12 off 10):

| Balls left | Peak states | Total states | Discarded | Time |
|---:|---:|---:|---:|---:|
| 6 | ~1,100 | ~5,500 | ~5e-5 | ~0.3s |
| 12 | ~6,000–10,000 | ~48,000–72,000 | 0.0005–0.0009 | 2.3–3.9s |
| 18 | ~21,500 | ~246,000 | 0.0029 | ~16s |
| 24 | ~28,500 | ~452,000 | 0.0056 | ~31s |

Default window is therefore the **last 12 legal balls**
(`CRICKET_DP_MAX_BALLS_LEFT`, env-tunable), with fallback to Monte
Carlo if discarded mass exceeds 0.01 (`CRICKET_DP_MAX_DISCARDED`),
if DP errors, or if disabled (`CRICKET_EXACT_DP=0`). Results are
cached per chase state (excluding Monte Carlo `n_sims`/`seed`), so
repeat/live views of the same state are instant; the first
computation in the window costs seconds on the throttled dev VM and
should be less on the VPS. Earlier chases keep the Monte Carlo
estimate, labelled `monte-carlo`.

## Validation vs 50,000-sim Monte Carlo

Real pooled bundle, seed 7, set pair as above. MC standard error at
50k is ≈0.0022 near p=0.5.

| State | MC win | DP win | Diff | DP tie vs MC | Discarded | Peak states | DP time |
|---|---:|---:|---:|---:|---:|---:|---:|
| IPL 169/7, need 12 off 6 | 0.5147 | 0.5094 | −0.0053 | 0.0606 vs 0.0586 | 0.00005 | 1,141 | 0.3s* |
| IPL 156/6, need 25 off 12 | 0.5386 | 0.5302 | −0.0083 | 0.0434 vs 0.0415 | 0.00068 | 8,467 | 3.5s |
| IPL 143/5, need 38 off 18 | 0.5870 | 0.5846 | −0.0025 | 0.0345 vs 0.0339 | 0.00291 | 21,534 | 16.0s |
| BBL 150/6, need 22 off 12 | 0.3838 | 0.3798 | −0.0040 | 0.0517 vs 0.0526 | 0.00047 | 6,033 | 2.3s |
| BBL 160/7, need 12 off 6 | 0.3139 | 0.3124 | −0.0015 | 0.0650 vs 0.0651 | 0.00005 | 1,125 | 0.3s |
| T20I 140/5, need 25 off 12 | 0.0578 | 0.0574 | −0.0004 | 0.0156 vs 0.0158 | 0.00089 | 9,953 | 3.8s |
| T20I 152/6, need 13 off 6 | 0.1104 | 0.1083 | −0.0021 | 0.0351 vs 0.0351 | 0.00009 | 1,675 | 0.4s |

\* First DP call in that process included branch-cache construction;
the service now warms it at startup.

Honest reading: DP is **not** within MC-50k standard error on every
state — the aggregated-state merging leaves a small pessimistic bias
(mean |diff| ≈0.0034, worst −0.0083 in this grid). Discarded mass
bounds only the pruning error, not the merging approximation. The
bias is smaller than the ±0.011 sampling noise of the 2,000-sim
estimate it replaces in the endgame, and the number is deterministic
and reproducible for a given state, but "exact" means exact dynamic
programming over aggregated states with tracked discarded mass — not
exact integration over the full simulator state. The UI caption says
so.

Monotonicity (IPL 156/6, 12 balls left): need 20 → win 0.730,
25 → 0.530, 30 → 0.334, 35 → 0.178. Probabilities sum to 1 in all
tests and validation runs.

### 2025 chase replay (measurement only)

40 chases sampled round-robin across competitions from 2025
(oracle bowling plan, as-of-match snapshots, state taken after 18
overs, actual outcome scored): DP three-class log loss **0.3022**
vs 2,000-sim Monte Carlo **0.2961**; mean |DP − MC| win-probability
difference 0.0042; max discarded mass 0.0015. At n=40 the log-loss
difference is well within noise — DP neither clearly beats nor
trails Monte Carlo here; its advantage is determinism and removing
sampling noise, offset by the small aggregation bias above. Nothing
was tuned on this sample.

## Integration

- `PredictorService.simulate_innings`: in-window chases get
  `innings.chase` from DP plus `chase_method: "exact-dp"`,
  `chase_discarded_mass`, `chase_dp_states`, and the Monte Carlo
  estimate preserved as `chase_mc`. Out-of-window/disabled/failed DP
  gives `chase_method: "monte-carlo"`. Live mode inherits this
  through `simulate_innings`. DP runs under the simulation lock with
  the sim predictor, so next-ball latency is unaffected; DP failure
  never breaks simulation.
- Frontend: Simulator headline says "(exact DP, no sampling error)"
  with a discarded-mass caption instead of "of simulations"; Live
  gauge gets the same caption. Monte Carlo distributions unchanged.
- Env: `CRICKET_EXACT_DP`, `CRICKET_DP_MAX_BALLS_LEFT`,
  `CRICKET_DP_EPSILON`, `CRICKET_DP_MAX_STATES`,
  `CRICKET_DP_MAX_DISCARDED`. No bundle or compose change.

## Also fixed in this PR

- `DEPLOYMENT.md`: every bundle swap/rollback/troubleshooting
  sequence now uses `docker compose up --detach --force-recreate
  --wait`, with the explanation that plain `up` does not recreate
  the container and the app reads the bundle only at startup (the
  v0.4.0 deploy trap).
- Live API: `source` now reports the adapter that actually supplied
  the data (including fallback detail fetches), and `note` is
  source-aware ("unofficial Cricbuzz feed", etc.) instead of naming
  the wrong source.

## Limitations

- Endgame only by default (last 12 balls); earlier chase win
  probability remains Monte Carlo with its sampling noise.
- Aggregated-state merging bias ≈0.003 mean / up to ~0.008 in the
  validation grid, slightly pessimistic. Finer buckets reduce it
  marginally at large state-count cost.
- First DP computation per state costs seconds (cached afterwards);
  live refreshes that change state inside the window pay it once per
  state, shared across visitors.
- Same simulator caveats as Monte Carlo: fixed batting order,
  deterministic bowling schedule, no retired hurt/Impact Player,
  shortened matches simulated as 20 overs, manual/live entry lacks
  previous-12 sequence and toss context.
