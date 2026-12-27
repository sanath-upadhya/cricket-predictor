# Milestone 8 — Pooled men's T20 model

One neural model across men's T20 cricket: IPL + 16 other men's T20
leagues + men's T20 internationals, with a competition embedding.
Men's and women's models stay separate (women's is a later milestone);
ODI/Test are separate models later. Cricsheet only (ODC-BY). 2026 is the
sealed final test across **all** competitions and was never loaded for
training, tuning or metrics.

## Protocol (predeclared before any 2025 evaluation)

- Calendar-year splits: inner train <2024, inner validation 2024 (early
  stopping + temperature scaling), final train <2025, validation
  calendar 2025 per competition and pooled. Super overs excluded.
  (Calendar years, not season labels: BBL 2024/25 straddles the new year.
  IPL rows are unaffected.)
- Variants: **all** (every men's T20 incl. associate-nation T20Is) and
  **restricted** (all leagues + T20Is where both teams are ICC full
  members). Both evaluated on the identical full 2025 validation set.
- Architecture: Milestone 4 full model (batter/bowler/venue/team
  embeddings + tabular MLP + previous-12 GRU) plus an 8-dim competition
  embedding. Team/competition identity enters through embeddings only,
  not tabular one-hots (hundreds of teams). Player career/form/matchup
  aggregates are global across competitions (form carries across
  leagues and internationals); venue and team priors are per
  competition context; team identity is competition-qualified
  (`ipl:Mumbai Indians`). Same-date matches share one prior snapshot
  across competitions.
- Compute-adjusted hyperparameters fixed a priori for ~9x the IPL data:
  batch 2048, max 8 inner epochs, patience 2; otherwise Milestone 4
  settings. 3-seed temperature-scaled ensemble (seeds 42/43/44).
- Baselines: per-competition phase distribution and pooled multinomial
  logistic (SGD log-loss, alpha 1e-5, 3 epochs, competition one-hot, no
  team identity), both trained on pre-2025 rows only.
- Gates:
  1. **IPL non-inferiority:** match-level bootstrap 95% CI for
     (pooled − IPL-only Milestone 4) log loss on IPL 2025 entirely
     below **+0.002**. Milestone 4 reference: 1.5955.
  2. **Baselines:** pooled beats phase and logistic on every major
     competition (≥25 validation matches).
  If no pooled variant passes gate 1, serving ships the dual-bundle
     design (IPL-only model for IPL, pooled for everything else).
- Shipping variant: lower pooled 2025 log loss among gate-1 passers
  (selection on validation, disclosed; 2026 remains the unbiased final
  test), or lower pooled log loss for non-IPL in the dual design.
- Simulator replay: eligible 2025 innings sampled deterministically,
  up to 24 innings per competition, 500 sims/innings, oracle bowling
  allocation as in Milestone 5. Feature-assembler exactness revalidated
  against `features.parquet` on sampled innings across competitions.

## Data audit

Cricsheet downloads included (18): men's T20 internationals (`t20s_male`)
and IPL, Big Bash, Pakistan Super League, Caribbean Premier League, SA20,
International League T20, Major League Cricket, Lanka Premier League,
Bangladesh Premier League, T20 Blast, Super Smash (men), CSA T20
Challenge, Syed Mushtaq Ali Trophy, Inter-Provincial Twenty20 Trophy,
Major Clubs T20 Tournament, Mzansi Super League, Nepal Premier League.

Excluded: The Hundred (100-ball), all women's competitions, ODI/Test/
multi-day, non-official T20 internationals, and the European T20 Premier
League (31 matches) and CSA Pro20 (6 matches), whose archive codes could
not be verified against Cricsheet's download index. Cricsheet also
withholds some Afghanistan-related matches; nothing to do about that
from here.

Canonical build (all documents in the included archives were men's T20;
no gender/format exclusions, no duplicate match IDs across downloads, no
missing registry IDs):

| Competition | Matches | Deliveries |
|---|---:|---:|
| Men's T20 Internationals | 3,697 | 831,406 |
| T20 Blast | 1,570 | 360,545 |
| Indian Premier League | 1,243 | 295,732 |
| Syed Mushtaq Ali Trophy | 828 | 189,889 |
| Big Bash League | 670 | 155,124 |
| Bangladesh Premier League | 469 | 111,232 |
| Caribbean Premier League | 445 | 103,717 |
| Pakistan Super League | 357 | 83,799 |
| CSA T20 Challenge | 314 | 71,230 |
| Super Smash | 270 | 61,502 |
| International League T20 | 168 | 39,602 |
| Lanka Premier League | 143 | 32,917 |
| SA20 | 130 | 29,020 |
| Major Clubs T20 Tournament | 121 | 24,259 |
| Inter-Provincial Twenty20 Trophy | 111 | 24,011 |
| Major League Cricket | 109 | 25,529 |
| Nepal Premier League | 94 | 21,827 |
| Mzansi Super League | 56 | 12,651 |
| **Total** | **10,795** | **2,473,992** |

8,802 canonical players, 331 venues. Date range 2005-02-17 to
2026-12-21 in the raw archives; everything from 2026-01-01 is sealed:
local canonical/feature files contain those rows, but every training,
evaluation and serving derivation filters `match_date < 2026-01-01`
in the scan, so 2026 is never loaded for training/tuning/metrics. Eleven T20I
documents carry `overs=50` although every innings is 20 overs; the
field is normalised to 20 at ingestion and counted in the build report.
Only 1,151 of 3,697 T20Is are full-member vs full-member, which is the
quality-spread concern behind the restricted variant.

## Results

Training: eligible rows 2,182,634 (pre-2026, super overs excluded);
2025 validation 262,122 deliveries / 1,158 matches across 14
competitions (CSA T20 Challenge, Syed Mushtaq Ali Trophy, Lanka Premier League and
Mzansi Super League had no 2025 matches in the downloads). Inner best epochs: all [2, 2, 3] → selected 2, temperatures
1.018/1.001/0.998; restricted [2, 3, 3] → selected 3, temperatures
0.985/1.015/1.009. Wall time was roughly 2.5 hours total on the
throttled dev VM across an interrupted/resumed run (checkpoint resume
per seed), plus ~9 minutes simulator replay.

| Model | Pooled 2025 log loss | ECE | Brier wicket | Brier boundary | Exp-runs RMSE |
|---|---:|---:|---:|---:|---:|
| Phase-only (per competition) | 1.6104 | 0.0034 | 0.0529 | 0.1330 | 1.639 |
| Pooled logistic | 1.5801 | 0.0096 | 0.0527 | 0.1303 | 1.614 |
| Pooled neural, restricted | 1.5690 | 0.0026 | 0.0526 | 0.1295 | 1.607 |
| **Pooled neural, all (served)** | **1.5657** | **0.0015** | **0.0526** | **0.1293** | **1.606** |

Served vs logistic: Δ log loss −0.0145, match-bootstrap 95% CI
[−0.0152, −0.0137] over 1,158 matches.

### Per-competition 2025 validation

| Competition | Matches | Deliveries | Pooled (all) | ECE | Pooled (restricted) | Phase | Logistic |
|---|---:|---:|---:|---:|---:|---:|---:|
| Men's T20 Internationals | 531 | 117,490 | 1.5616 | 0.0022 | 1.5698 | 1.6106 | 1.5776 |
| T20 Blast | 132 | 30,874 | 1.5674 | 0.0030 | 1.5670 | 1.6035 | 1.5796 |
| Indian Premier League | 74 | 17,275 | 1.5944 | 0.0039 | 1.5927 | 1.6431 | 1.6107 |
| International League T20 | 65 | 15,505 | 1.5631 | 0.0026 | 1.5627 | 1.6067 | 1.5746 |
| Bangladesh Premier League | 48 | 11,200 | 1.5417 | 0.0035 | 1.5416 | 1.5813 | 1.5532 |
| Big Bash League | 42 | 9,750 | 1.6211 | 0.0041 | 1.6194 | 1.6634 | 1.6382 |
| SA20 | 41 | 8,942 | 1.5358 | 0.0037 | 1.5342 | 1.5809 | 1.5476 |
| Major Clubs T20 Tournament | 40 | 8,256 | 1.5278 | 0.0089 | 1.5284 | 1.5643 | 1.5412 |
| Pakistan Super League | 34 | 7,672 | 1.5999 | 0.0074 | 1.5981 | 1.6485 | 1.6149 |
| Major League Cricket | 33 | 7,736 | 1.6021 | 0.0045 | 1.6043 | 1.6492 | 1.6176 |
| Caribbean Premier League | 32 | 7,695 | 1.5637 | 0.0045 | 1.5624 | 1.6030 | 1.5801 |
| Nepal Premier League | 32 | 7,439 | 1.5143 | 0.0063 | 1.5125 | 1.5475 | 1.5214 |
| Super Smash | 32 | 7,381 | 1.5699 | 0.0037 | 1.5708 | 1.6053 | 1.5832 |
| Inter-Provincial Twenty20 Trophy | 22 | 4,907 | 1.5877 | 0.0057 | 1.5866 | 1.6293 | 1.5982 |

### Gate verdict: both gates pass; single pooled model ships

1. **IPL non-inferiority — PASS for both variants.** IPL 2025 log loss:
   pooled-all 1.5944 and pooled-restricted 1.5927 vs IPL-only
   Milestone 4 reference 1.5955 (reproduced exactly from saved
   predictions). Match-bootstrap Δ (pooled − M4): all −0.0011, 95% CI
   [−0.0031, +0.0008]; restricted −0.0028, CI [−0.0047, −0.0009]. Both
   CIs are entirely below the predeclared +0.002 margin, so pooling
   does not regress IPL — it slightly improves it. No dual bundle
   needed (the dual design remains implemented as a fallback).
2. **Baselines — PASS for both variants.** Pooled beats phase and
   logistic on every major competition (≥25 validation matches); in
   fact on every competition in the table.

Shipping variant per the predeclared rule: **all** (lower pooled log
loss among gate passers; restricted is better on IPL alone but worse
pooled, driven by associate-nation T20Is: 1.5698 vs 1.5616 — including
those matches in training helps predict them, as expected).

Two implementation bugs were caught and fixed after the first training
run, without retraining the neural variants: the logistic SGD baseline
diverged under its default step schedule (log loss 5.20; constant
eta0=0.01 gives 1.5801), and the IPL-gate join initially ran over all
competitions, leaving nulls on non-IPL rows and silently disabling the
gate. Both are fixed in code with regression tests; gates above are
recomputed from saved validation predictions.

### Simulator replay + assembler exactness

Assembler exactness revalidated on 18 sampled 2025 innings across
competitions: 2,041 deliveries × 129 feature columns, max numeric
difference 3.6e-15, zero categorical/NaN/sequence mismatches.

Replay: 336 eligible 2025 innings (24 per competition × 14), 500
sims/innings, oracle bowling allocation, event table pre-2025 by
calendar date. Coverage: 50% interval 0.488, **80% interval 0.818**
(95% CI [0.774, 0.856]), 95% interval 0.929. Mean 80% width 69.5 runs,
bias −1.59 runs (simulated totals slightly low), chase win log loss
0.587 over 157 chases. Per-competition 80% coverage ranged 0.71
(MLC, T20I) to 0.92 (ILT20, Nepal) at n=24 each — noisy, no competition
is grossly miscalibrated. Batter 80% coverage 0.848, bowler-wicket
80% coverage 0.941 (wicket intervals conservative, as in Milestone 5).

### Serving bundle v3

15.5 MB total (snapshots index 7.7 MB of matchup keys is the largest
file), load ~3.5 s, next-ball p50 ~3 ms, 2,000-simulation chase ~3.4 s
on the throttled dev VM; process RSS ~470 MB after loading both v3 and
v2 bundles in the smoke test. The loader also accepts the previous v2
IPL-only bundle, so the v0.4.0 image can deploy before the bundle swap
(safe sequence in DEPLOYMENT.md). Live predictions enable for all 18
registry competitions when the feed identifies them; women's/ODI/Test/
100-ball/unrecognised stay score-only with an explicit reason.

## Limitations

- One validation year per competition; small competitions (Mzansi,
  Nepal, MLC, IPT, Major Clubs) have few or no 2025 matches, so their
  per-competition numbers are noisy or absent. The pooled model still
  serves them, with competition embedding + player form carrying the
  signal, but trust should scale with the match counts above.
- Associate-nation T20I quality spread is real; the restricted ablation
  quantifies whether including those matches as training rows helps or
  hurts. Note the restricted variant's point-in-time history features
  still include prior associate T20I performances (form history is
  global); the ablation restricts training rows, not history.
- Shortened/rain-affected matches are included in training/validation
  (as in Milestone 4); the simulator still assumes a full 20-over
  innings, so live shortened matches are approximated.
- Temperature/epoch selection rests on a single inner year (2024).
- Selection between the two pooled variants uses 2025 validation
  (disclosed above); the sealed 2026 final test remains unbiased.
