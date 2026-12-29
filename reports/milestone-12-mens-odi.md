# Milestone 12 — Men's ODI / List A model

Status: complete locally; ships as bundle format v5 (`m12-t20-odi-v1`)
alongside the pooled men's T20 model. Single pooled ODI/List A model —
both predeclared gates passed, no dual bundle.

## Data audit (Cricsheet only)

Coverage was verified against the Cricsheet downloads index on
2026-12-28, not assumed. Men's one-day archives that exist:
`odis_male_json.zip` (ODI internationals), `odms_male_json.zip` (all
men's one-day matches), and named domestic archives for England
(`rlc`), Australia (`odc`), Ireland (`ipo`) and Sri Lanka Major Clubs
(`mcl`). There is **no** Vijay Hazare Trophy, Ford Trophy, CSA One-Day
Cup or Super50 ball-by-ball archive in Cricsheet, so those competitions
are absent — a coverage limitation, not an exclusion choice.

Ingest order is ODI internationals, then the named domestic archives,
then the broader one-day archive as the remainder bucket (`ola`, mostly
associate internationals: World Cricket League / CWC Challenge League /
ACC events). Match IDs are deduplicated, first competition wins
(1,264 duplicates skipped from the broader archive). Zero registry
fallbacks.

| Bucket | Competition | Matches (all years) | Deliveries | Span |
|---|---|---:|---:|---|
| `odi` | Men's ODI Internationals | 2,660 | 1,411,086 | 2002–2026 |
| `rlc` | One-Day Cup (England) | 887 | 468,287 | 2014–2026 |
| `ola` | Other List A Internationals | 476 | 238,719 | 2010–2026 |
| `mcl` | Major Clubs Limited Over (Sri Lanka) | 160 | 74,532 | 2024–2026 |
| `odc` | One-Day Cup (Australia) / Marsh Cup | 127 | 65,081 | 2021–2026 |
| `ipo` | Inter-Provincial Limited Over Cup (Ireland) | 90 | 45,064 | 2016–2026 |
| **Total** | | **4,400** | **2,302,769** | 4,572 players, 293 venues |

Pre-2026 (the usable universe; 2026 is sealed): 4,069 matches,
2,127,754 deliveries in the bundle history.

Odd matches and inclusion rules:

- Rain-shortened / DLS matches are **kept**: the deliveries are real
  and the chase target/overs are known at chase start. Audit counts
  (all years): D/L outcome method 435 matches; shortened chase innings
  614. `outcome_method` is audit-only and is never a feature (it is
  post-hoc and would leak).
- Ties (38), no-results with deliveries (180) contribute their
  deliveries; no-delivery matches contribute no training rows.
- Super-over innings (6 ODI matches) are flagged `is_super_over` and
  excluded from features/training/simulation, as in T20.
- Era coverage: ODI data starts 2002, spanning pre-powerplay-block,
  powerplay-block/supersub, two-new-balls + batting/bowling powerplay
  (2011) and modern (2016+) fielding-restriction eras. A coarse
  `rules_version` by season encodes the era; exact change dates within
  a season are approximated.
- Sri Lanka Major Clubs (`mcl`) starts in 2024: it has no
  inner-training history, only 2024 inner-validation and 2025
  validation rows. Its 2025 numbers should be read with that in mind.

## Protocol and predeclared gates

Same discipline as Milestones 4/8, declared in
`src/cricket_predictor/models/pooled.py` before any 2025 evaluation:
train pre-2025, inner-validate calendar 2024 (early stopping,
temperature), evaluate 2025 once per predeclared variant, 2026 sealed
across everything. Variants: `pooled` (ODI + all List A) and
`odi_only` (ODI internationals only), identical architecture,
hyperparameters, seeds (42/43/44) and ensemble as Milestone 8.

Gates:

1. **ODI non-inferiority:** match-bootstrap 95% CI for
   (pooled − odi_only) log loss on ODI internationals 2025 entirely
   below **+0.002**.
2. **Baselines:** pooled beats phase-only and logistic baselines in
   every major competition (≥25 validation matches).

Failing either gate would have shipped a dual design (odi_only for ODI
internationals, pooled for List A). Both passed.

## Features

The point-in-time pipeline is format-generalised; aggregates are
per-format (ODI priors never see T20 and vice versa). 136 feature
columns (135 model inputs; `is_super_over` excluded), 7 new for the
50-over game: `overs_per_innings`, `innings_total_legal_balls`,
`legal_balls_remaining_fraction`, `is_shortened_innings` (chase target
overs known at chase start; innings-1 shortening is not reliably known
in Cricsheet and is never inferred from the outcome),
`estimated_ball_age_overs` (two new balls from 2011 → age ≈ legal
balls/12 overs; before that ≈ overs), `bowler_balls_remaining_allowance`
(max 10 overs), `wickets_balls_resource`. Phases: powerplay 1–10,
consolidation 11–25, middle 26–40, death 41–50. The GRU sequence keeps
3 phase slots (consolidation maps to the middle slot); the tabular
phase categorical has all 4 labels. Leakage tests from Milestone 2 run
unchanged; the assembler check is below.

## Model results (2025 validation, 153,601 deliveries / 289 matches)

| Model | Log loss | Binned ECE | Brier wicket | Brier boundary |
|---|---:|---:|---:|---:|
| Phase-only | 1.3360 | 0.0027 | 0.0279 | 0.0895 |
| Logistic | 1.3177 | 0.0108 | 0.0278 | 0.0888 |
| ODI-only neural | 1.3032 | 0.0025 | 0.0278 | 0.0878 |
| **Pooled ODI/List A neural (shipped)** | **1.3023** | **0.0025** | **0.0278** | **0.0878** |

Pooling gate: on ODI internationals, pooled 1.3056 vs ODI-only 1.3052,
diff +0.0004, match-bootstrap 95% CI [−0.0001, +0.0010] (108 matches) —
entirely below the +0.002 margin. Pooling costs essentially nothing on
ODIs and helps List A (1.3003 pooled vs 1.3020 ODI-only on non-ODI
rows). Inner best epochs: pooled [2, 2, 3] → 2; odi_only [4, 3, 3] → 3.

Per competition (pooled model; phase/logistic for reference):

| Competition | Matches | Deliveries | Log loss | ECE | Phase | Logistic |
|---|---:|---:|---:|---:|---:|---:|
| ODI internationals | 108 | 57,931 | 1.3056 | 0.0015 | 1.3441 | 1.3212 |
| One-Day Cup (England) | 75 | 41,995 | 1.3150 | 0.0051 | 1.3429 | 1.3298 |
| Major Clubs (Sri Lanka) | 44 | 22,611 | 1.2678 | 0.0039 | 1.3049 | 1.2845 |
| Other List A | 28 | 12,705 | 1.2432 | 0.0043 | 1.2727 | 1.2603 |
| One-Day Cup (Australia) | 23 | 12,401 | 1.3551 | 0.0040 | 1.3900 | 1.3670 |
| Inter-Provincial (Ireland) | 11 | 5,958 | 1.3273 | 0.0060 | 1.3504 | 1.3435 |

The pooled model beats both baselines in every competition, including
the two below the major-competition threshold.

## Simulator, exact DP, particle filter

- **Replay gate:** 72 eligible 2025 innings (12 per competition,
  seeded sample; full 50-over allocation or all out, chases with
  unrevised targets only), 500 sims each from innings start. Neural
  80% interval coverage **0.806** (95% CI [0.700, 0.880]), bias
  −5.5 runs, chase win log loss 0.415 (26 chases). Phase baseline:
  coverage 0.542, bias −6.5, chase log loss 0.877. Bowler allocation
  respects max 10 overs / no consecutive overs; shortened innings and
  revised targets are simulated at their known length/target.
- **Assembler exactness:** 6 sampled innings (one per competition),
  1,548 rows × 136 columns. Five innings match features.parquet
  exactly (max diff ~1.8e-15). The sixth (CWC Challenge League,
  Singapore v Hong Kong, 2025-02-06) contains a **5-ball over in the
  Cricsheet source** (over 34 in 1-based terms has 5 legal balls, then
  the next over starts); the engine counts legal balls, so assembled
  state diverges from the source over numbering after that point. That
  is a source-data anomaly, documented rather than modelled. Mid-over
  bowler changes (injury) are handled in the validation harness.
  Innings with >11 distinct batters (substitute/concussion
  replacement) are not replayable by the fixed-XI engine and are
  skipped.
- **Exact DP:** last-12-balls chase DP works unchanged for ODI.
  Spot checks (India chasing 301 v Australia): 21 off 12, 6 down —
  DP win 0.257 vs MC-2000 0.273 (discarded mass 0.00030, 27,096
  states); 12 off 6, 4 down — DP 0.248 vs MC 0.263 (discarded
  0.00005); 35 off 12, 8 down — DP 0.009 vs MC 0.009. Differences are
  within MC-2000 noise, consistent with Milestone 9.
- **Particle filter:** refit on 2024 only (142,046 deliveries; ridge
  empirical-Bayes loadings around the T20 loadings; prior scales
  selected by 2024 sequential replay — best 0.04/0.12/0.01, same as
  T20). 2025 gate **passed**: log loss 1.302280 → 1.302013
  (diff −0.000267, match-bootstrap 95% CI [−0.000393, −0.000139],
  289 matches), ECE 0.00253 → 0.00199. Enabled by default for ODI;
  `CRICKET_PARTICLE_FILTER=0` disables both formats. Live history
  reconstruction has the same limits as T20 (prior at first sight,
  unambiguous one-delivery transitions only).

## Serving bundle v5 and latency

Bundle format v5 = v4 T20 contents + ODI route (`models/odi_pooled/`,
`state/odi_pooled/`, `state/event_table_odi.npz`,
`data/history_odi.{npz,index.json}`; ODI what-if history 4,069 matches,
3,196 eligible). Loader accepts v2–v5; the new image must deploy
**before** the v5 bundle swap (see DEPLOYMENT.md). Measured on the
throttled dev VM: bundle 47,309,720 bytes (~45 MiB, up from ~28.8 MiB
v4), service load ~11–13 s, RSS ~695 MB after load (~780 MB after
simulations). Metadata: 24 competitions (18 T20 + 6 ODI/List A),
9,058 players, `whatif_formats: ["ODI", "T20"]`.

Latency (throttled VM, so conservative): next-ball ~3–9 ms; simulate
2,000 sims from innings start ~18 s, from over 25 chase ~8.6 s,
12-balls-left chase incl. DP ~9.6 s. Live ODI predictions default to
800 sims (unless `CRICKET_LIVE_SIMS` is set) and are cached per state.
What-if ODI: early innings-1 branch, 500 paired sims ~18 s; chase
branch ~5 s — the UI defaults ODI what-if to 500 paired sims and warns
that 50-over simulations are slower. Caps unchanged (5,000 max).

## API / UI / live

Matchup Lab, Match Simulator, What-If and Model Report gain
format+competition selection (competitions grouped Men's T20 /
Men's ODI-List A). Live ODI/List A predictions enable when the feed
identifies the competition (alias mapping: ODI internationals incl.
World Cup/Champions Trophy/Asia Cup-ODI, Marsh Cup, Royal London
One-Day Cup, Major Clubs, Inter-Provincial, World Cricket
League/Challenge League); otherwise score-only with an honest reason.
Women's/Test/Hundred stay score-only. Known ambiguities: a bare
"One-Day Cup" feed label maps to England (Australia's is usually
"Marsh Cup"); Asia Cup is disambiguated by format text. Parsers do not
currently extract revised target overs, so a DLS-shortened live innings
is predicted at scheduled length unless the feed exposes target overs.

## Limitations

- No Vijay Hazare / Ford Trophy / CSA One-Day / Super50 data exists in
  Cricsheet; domestic List A coverage is partial.
- `mcl` has no pre-2024 history; `ola` associate cricket is
  heterogeneous and contains source anomalies (e.g. the 5-ball over).
- No DLS par-score model; what-if excludes rain/DLS matches (3,196 of
  4,069 pre-2026 ODI/List A matches are eligible).
- Era fielding restrictions are coarse; ball age is a proxy; the GRU
  sequence maps consolidation to the middle phase slot.
- 2026 remains sealed; these are 2025-validation numbers, subject to
  the final test at design freeze.
