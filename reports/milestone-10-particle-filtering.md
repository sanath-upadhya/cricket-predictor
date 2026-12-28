# Milestone 10 — Particle filtering over latent match conditions

## Question

Live predictions condition on the scoreboard state and pre-match
features. Balls already bowled in this match also carry information
about latent conditions — pitch pace, dew, outfield speed, how the
ball is behaving today — that no pre-match feature contains. Can a
sequential Monte Carlo (particle) filter over one or two latent
factors, updated ball by ball, improve next-ball predictions enough
to ship enabled, under the same gate standard that kept weather and
tracking off in Milestone 6?

**Answer: yes, narrowly.** On the full 2025 validation set the
filtered next-ball log loss improves by 0.000091 with a match-level
bootstrap 95% CI entirely below zero, and calibration improves
slightly. The effect is small — most of what conditions do is already
visible in the scoreboard state, current-match figures and the
previous-12-ball sequence the neural model consumes — but it is
consistent. The filter ships enabled by default
(`CRICKET_PARTICLE_FILTER=0` disables it), with honest labelling of
how many balls it has actually observed live.

## Design

Two latent factors shift the static model's outcome log-probabilities
additively and renormalise:

- **Scoring factor** (match-level): positive values move mass from
  dots/wickets toward singles and boundaries — batting-friendly
  conditions. It carries across the innings break with a small drift
  (SD 0.01), since pitch/outfield/dew persist while conditions evolve.
- **Wicket factor** (innings-level): positive values move mass toward
  wickets/dots and away from boundaries. It resets to the prior at
  the innings break; 2024 analysis preferred independent innings
  factors for this direction (below).

Loadings (outcome order 0, 1, 2, 3, 4, 5, 6, wicket, wide, no-ball):

| Factor | 0 | 1 | 2 | 3 | 4 | 5 | 6 | wicket | wide | no-ball |
|---|---|---|---|---|---|---|---|---|---|---|
| scoring | -0.887 | 0.317 | 0.308 | 0.599 | 0.978 | 1.048 | 1.147 | -0.842 | 0.102 | 0.130 |
| wicket | 0.204 | 0.156 | 0.051 | -0.296 | -0.602 | -0.397 | -0.601 | 0.935 | -0.041 | 0.090 |

Prior scales: scoring SD 0.04, wicket SD 0.12. A one-SD scoring shift
moves boundary probability by roughly ±8% relative; a one-SD wicket
shift moves wicket probability by roughly ±11% relative. These are
deliberately modest: the latent residual left after the neural model
is small.

Filter: bootstrap particle filter, 1,024 particles by default
(`CRICKET_PARTICLE_FILTER_PARTICLES`, bounded 64–8192), deterministic
seed, systematic resampling when ESS < 50% of particle count, Liu–West
roughening (shrinkage a = 0.98 plus jitter) after resampling so the
cloud cannot collapse. Posterior-predictive next-ball probabilities
are the particle-weighted mixture. Simulation draws one factor pair
per simulation from the posterior, so total/next-over distributions
widen appropriately. Exact DP (Milestone 9) runs at the
posterior-mean factor and is labelled as such
(`chase_conditions: "posterior-mean"`); it does not integrate over
the full posterior, and the UI caption says "at the estimated
conditions for this match" rather than claiming otherwise.

Latency on the throttled dev VM: update + posterior-predictive is
2.4 ms per ball at 1,024 particles (0.6 ms at 256, 4.6 ms at 2,048),
negligible next to the ~3 ms static next-ball prediction and cached
simulation. ESS stays healthy: resampling triggers only a few times
per innings in synthetic streams, and the deterministic-quadrature
gate replay (121 nodes) averaged ESS ≈ 13/121, i.e. the posterior is
concentrated but not degenerate.

## Prior estimation (2024 only; no 2025 tuning)

All constants were fixed using calendar 2024 only (275,484 deliveries,
1,221 matches), with base probabilities from the served pooled-all
ensemble. Caveat, disclosed: the served ensemble was trained on
pre-2025 data including 2024, so 2024 base probabilities are
in-sample and latent-variance estimates from them are, if anything,
understated. The 2025 gate below is the decisive held-out test;
2026 remains sealed and was never loaded.

- **Empirical-Bayes marginal likelihood** over a factor grid gave
  single-factor prior scales of ≈0.05 (scoring) and ≈0.09–0.10
  (wicket) at match level.
- **Carry-over analysis** (1,201 matches with both innings): the
  scoring factor is best treated as match-common (marginal 17.1 vs
  14.8 independent-innings, -5.4 sign-flipping, at SD 0.05); the
  wicket factor is best treated as innings-specific (14.6
  independent vs 6.4 common at SD 0.12).
- **Loadings** were estimated by ridge-regularised empirical-Bayes
  marginal likelihood around hand-set cricket loadings (ridge 10).
  Unregularised loadings exploited rare classes (3s, 5s, no-balls)
  and were rejected as overfit/miscalibrated; moment-method
  eigen-directions were likewise dominated by rare classes and
  rejected.
- **Sequential replay on 2024** selected prior SDs (0.04, 0.12):
  static log loss 1.540329 → filtered 1.540234 (gain 0.000095).
  Scoring-only gained 0.000066, wicket-only 0.000070; the two-factor
  model beat either alone. No-reset wicket factor and larger
  innings drift were both worse. Quadrature node count (7/11/15 per
  dimension) changed results by <1e-9.

## Predeclared gate protocol

Declared before any 2025 particle-filter evaluation:

- Base: served pooled-all ensemble static probabilities
  (`artifacts/milestone-8/validation_predictions.parquet`).
- Replay **all** eligible 2025 deliveries sequentially within match
  across innings: 262,122 deliveries, 1,158 matches, 14 competitions.
  Predict before updating on each delivery. Scoring factor carries
  across the break with drift; wicket factor resets.
- Primary metric: filtered − static next-ball log-loss difference.
  **Ship enabled only if the match-level bootstrap 95% CI is entirely
  below 0 and binned ECE does not worsen by more than 0.002
  absolute** — the Milestone 6 standard.
- Also report: phase breakdown, chase win log loss at checkpoints,
  interval coverage.
- Evaluation uses deterministic Gauss–Hermite quadrature particles
  (11×11), the limit the production particle filter approximates;
  exact adjusted probabilities, no moment approximation in the gate.
- If the gate fails, code lands flag-off by default, like Milestone 6.

## Gate results (2025, held out)

| | Static | Filtered | Difference |
|---|---|---|---|
| Next-ball log loss | 1.565695 | 1.565604 | **-0.000091** |
| Match-bootstrap 95% CI for difference | | | **[-0.000157, -0.000025]** |
| Binned ECE | 0.001493 | 0.001361 | -0.000132 (improves) |

**Gate passed:** CI entirely below zero, calibration not worse (it
improves). The filter ships enabled by default.

By phase (legal balls bowled in the innings):

| Phase | n | Static | Difference |
|---|---|---|---|
| 0–11 | 29,041 | 1.537218 | -0.000038 |
| 12–29 | 42,901 | 1.596612 | -0.000127 |
| 30–59 | 69,196 | 1.484814 | -0.000141 |
| 60–89 | 65,981 | 1.534836 | -0.000141 |
| 90+ | 55,003 | 1.695383 | +0.000033 |

The gain grows as evidence accumulates, then vanishes in the death
overs — plausibly because death-overs outcomes are dominated by
match-situation tactics (required rate, wickets in hand) that the
static model already sees, and the latent factor estimated mostly
from earlier phases transfers imperfectly. Innings 1 difference
-0.000085, innings 2 -0.000097: the carry-over scoring factor helps
the chase about as much as the first innings.

By competition the picture is mixed (differences range from -0.00036
PSL and -0.00032 SA20 to +0.00020 Super Smash and +0.00014 CPL; IPL
-0.000094; T20 internationals -0.000182 on the largest sample). The
pooled gate is what was predeclared; per-competition enable/disable
would be tuning on 2025 and was not done.

Chase checkpoints (diagnostic, not part of the gate): 28 sampled 2025
chases (up to 2 per competition), 300 simulations each, static vs
posterior-sampled factors at 60 and 90 legal balls. Both methods use
the serving bundle's snapshots, so this measures the filter's
incremental effect, not absolute calibration.

| Checkpoint | Method | Win log loss | 80% coverage | Interval width | Median bias |
|---|---|---|---|---|---|
| 60 balls | static | 0.226 | 0.929 | 38.1 | +1.23 |
| 60 balls | filtered | 0.211 | 0.929 | 39.9 | +1.05 |
| 90 balls | static | 0.161 | 0.893 | 25.9 | +0.46 |
| 90 balls | filtered | 0.153 | 0.929 | 26.5 | +0.27 |

## Live data reality

Ball-by-ball history is **not** reconstructable from the live feeds,
investigated 2026-12-28:

- **Cricbuzz** commentary exposes only the most recent ~23 entries
  (about three overs), with ambiguous outcome codes (`event: none`
  covers both dots and singles in some entries) and over summaries
  for completed overs only.
- **ESPNcricinfo** summary exposes only the most recent ~18
  commentary entries; structured (over, score value, dismissal) but
  still a fragment.
- Even with outcomes, exact pre-ball static probabilities for
  historical balls cannot be reconstructed from the current scorecard
  (striker/bowler figures, partnership and previous-12 sequence at
  each historical ball are not available). Updating on past outcomes
  with current-state probabilities would be biased.

So live behaviour is honest about what it knows:

- A match first seen mid-innings starts from the **prior**;
  `balls_observed` counts only balls actually used for updates.
- The filter updates on subsequently observed, **unambiguous**
  one-delivery state transitions between polls (runs/wickets/legal
  balls delta; a 0-legal-ball +1-run delta updates on the
  wide-or-no-ball group). Multi-ball gaps and ambiguous transitions
  (e.g. run-out with runs completed) are skipped — history is never
  fabricated.
- Feed regressions reset the filter; innings break carries the
  scoring factor with drift and resets the wicket factor.
- One filter per match id in a bounded server-side registry
  (64 entries, 6-hour TTL).
- The Live screen caption states the plain-English adjustment and
  how many balls it was estimated from, including that balls bowled
  before the page was opened are not reconstructed.

Consequence: live benefit will be **smaller** than the replay gate
numbers, which assume every delivery and its exact pre-ball
probabilities are observed from ball one. With 30-second polling,
many balls arrive in multi-ball gaps and are skipped. The direction
is right and the magnitude is bounded by the gate; the caption's
balls-observed count keeps the claim honest.

## Serving

- `CRICKET_PARTICLE_FILTER` (default on per gate; `0` disables),
  `CRICKET_PARTICLE_FILTER_PARTICLES` (default 1024).
- Live predictions response includes `conditions`: enabled, method
  (`particle-filter`), balls observed, particles, ESS, scoring/wicket
  posterior mean and 80% interval, plain-English label. Next-ball and
  simulation results carry the same summary; simulation cache keys
  include the latent factors, so filtered/unfiltered results never
  collide.
- No bundle change: loadings/priors are code constants; the model
  bundle is untouched.
- Frontend: conditions caption on the Live screen only when enabled;
  exact-DP caption notes posterior-mean conditions when applicable.

## Limitations

- The gain is tiny in absolute terms (-0.000091 log loss, ~0.006%
  relative). It passed a strict gate, but nobody should expect
  visibly different projections on most balls; the value is mostly
  in distribution width and late-match conditioning.
- Death-overs transfer is slightly negative (+0.000033). A
  phase-decayed factor might fix this, but choosing it now would be
  tuning on 2025; it is a candidate for the next inner-validation
  cycle, not this milestone.
- Per-competition effects are mixed; small competitions may not
  benefit. Pooled enablement follows the predeclared protocol.
- Live updating observes only unambiguous transitions between polls;
  extras sequences contaminate some inferred outcomes (e.g. wide +
  legal dot can look like a single). The update likelihoods are
  correspondingly approximate live, exact in replay.
- 2024 prior estimation used in-sample base probabilities (disclosed
  above); prior scales may be slightly understated.
- Exact DP uses the posterior mean, not the full posterior.
- Two factors only: no team-day, bowler-rhythm or batter-form latent
  states. Current-match figures and the sequence model already
  capture much of that; residual analysis gave no evidence a third
  interpretable factor would clear the same gate.
