# Milestone 11 — What-if counterfactual simulator

## What shipped

Pick a historical men's T20 match, branch at a delivery, change one
thing — "what if Kohli got out on 20", "what if that six was a dot",
"what if the target was 180" — and simulate the rest of the match
thousands of times against the unedited branch. The output is a
distribution comparison (win/tie/loss both branches, median and 80%
interval for the total, paired delta with confidence interval, actual
historical result marked), never a single "the result would have been
X".

- **Match browser** (`GET /api/whatif/matches`, `.../{id}` + What-If
  screen): filter by competition/year, search team or player; match
  detail with over-by-over timeline, wickets, batter scores, batting
  order and bowling pool; branch-point picker by delivery.
- **Structured edits** (validated): dismiss a batter at the branch
  point, dismiss a batter on a score (branch moves to the delivery
  where they reached it), flip the branch delivery outcome
  (boundary ↔ dot, or any runs-off-bat value), change the chase
  target, swap not-yet-batted batting-order positions, change a
  future over's bowler (allocation/consecutive rules validated).
- **Natural language**: rule-based parser (no external LLM) for the
  common phrasings, with a confirmation step showing the parsed edit
  before anything runs. Unparseable input returns examples; it never
  guesses silently. Structured controls are always available.
- **Common random numbers**: simulation *i* of both branches draws
  from the same uniform streams indexed by (step, *i*), including the
  detailed-event draw and the sampled particle-filter conditions, so
  the paired delta isolates the edit instead of simulation noise.
- **Exact DP** headline win probabilities when branching in a chase
  with ≤12 legal balls left (Milestone 9 machinery, at the
  posterior-mean conditions factor, labelled); the paired delta
  remains Monte Carlo.
- **Particle-filter conditions**: posterior over the latent scoring /
  wicket factors from the actual balls before the branch
  (predict-before-update replay), transitioning across the innings
  break for innings-2 branches and for the simulated chase after an
  innings-1 branch. `CRICKET_PARTICLE_FILTER=0` falls back to the
  prior mean, documented in the response.

## Historical data: bundle format v4

The serving bundle now carries a compact encoded history
(`data/history.npz` + `data/history_index.json`): every pre-2026
delivery of the 18 pooled competitions in typed arrays (player indices
int32, runs/extras/over int8, flag bits for wide/no-ball/legal/
super-over, dismissal kinds coded), a match index (squads, toss,
winner, innings bounds/totals/target, eligibility), player-appearance
lists, and per-match prior-context aggregates (global/venue/team raw
sums) captured during encoding. **2026 is excluded by construction**
(the sealed final test stays sealed; the encoder filters
`match_date < 2026-01-01` and a test asserts a 2026 match never
appears).

- 9,516 matches / 2,183,425 deliveries encoded; **7,999 eligible**
  for what-if (two full 20-over innings, target = first-innings
  total + 1, result or tie, no retired hurt/not out). Rain-shortened
  and no-result matches are excluded from the browser rather than
  simulated under wrong rules.
- History files: `history.npz` 6.17 MB + `history_index.json`
  8.56 MB. Total bundle **30,215,461 bytes (~28.8 MiB)**, up from
  15.5 MB for v3 — inside the ~40 MB target. Bundle build peak RSS
  ~4.2 GB on the dev VM (columnar encoding; an initial dict-based
  encoder OOMed and was rewritten).
- Loader backward compatibility: format v4 requires the history
  files; v3 (pooled) and v2 (IPL-only) bundles still load and serve
  everything else, with `whatif_available: false` in metadata, the
  What-If screen explaining the bundle swap, and `/api/whatif/*`
  returning 503. A v4 bundle on a pre-v0.7.0 image is rejected by that
  image's checker, hence the merge → tag → confirm image → swap
  sequence in DEPLOYMENT.md.

## Point-in-time correctness

The subtle part: a 2015 match must be simulated with 2015 form, not
end-2025 snapshots. Prior-match snapshots for the branch match are
reconstructed exactly as of its date:

- Player career/form/matchup aggregates are scanned from the encoded
  prefix (matches strictly before the date; same-date matches share
  the snapshot, Milestone 2 rule), appearances from the encoded
  appearance lists, and global/venue/team aggregates from the
  per-match context row captured at encode time.
- Those aggregates populate a Milestone 2 `_PriorState`, whose own
  snapshot methods (shrinkage formulas included) produce the bundle —
  so the feature assembler sees identical inputs to training/replay.
- Verified: reconstructed batter/bowler/matchup/venue-team snapshots
  equal the `SnapshotBuilder` reference exactly (max diff 0) on real
  2009 IPL matches and in a synthetic test.
- Branch state is replayed through the simulator engine delivery by
  delivery (crossing derived from the next delivery, as in the event
  table), so figures, partnership, bowler spell, recent-ball buffers
  and the GRU previous-12 sequence at the branch are the actual ones.
  An innings-1 branch then simulates the chase with a per-simulation
  target (new `target_override` plumbing through engine + feature
  assembler, so chase features stay exact).

## Assumptions and honesty copy

Stated in every response and in the UI:

- Model counterfactual, not causal proof. Real captains would adapt
  (bowling changes, batting order, intent) in ways the model does not
  know.
- Bowling allocation follows the actual match (oracle plan) for overs
  that were bowled, filled by policy rotation afterwards, unless the
  edit changes an over. Batting order is actual appearance order plus
  squad remainder, unless the edit swaps positions.
- Early branch points produce wide distributions; that width is the
  honest answer.

Deferred edits (documented, not silently approximated): toss /
batting-first flip (needs a swapped-innings counterfactual with an
unknown target), swapping already-batted positions (identity of the
pair at the crease would change), rain-shortened/no-result matches,
super-over branches, retired-hurt returns.

## Validation

- Tests: 9 new synthetic tests (`tests/test_whatif.py`) — encoding
  round-trip + 2026 exclusion, snapshot reconstruction vs
  `SnapshotBuilder`, branch reconstruction vs actual state, edit
  validation, CRN paired-delta variance, NL parser cases, end-to-end
  run, exact-DP endgame, API paths (list/detail/parse/simulate,
  404/422). Full suite **121 passed** (112 before + 9 new), ruff check + format
  clean, frontend `npm run build` clean.
- CRN variance (synthetic dismissal fixture, 2,000 pairs): paired
  total-delta variance **27.7** (SD 5.3 runs) vs **662.1** (SD 25.7)
  for independent streams — a ~24× variance reduction; mean delta
  agrees (-1.17 vs -1.12 runs), so CRN removes noise, not signal.
- Real-bundle check (2025 IPL final, RCB 190/9 beat PBKS 184/7,
  match 1473511), throttled dev VM:
  - Service load with v4 bundle: 15.2 s, RSS 534 MB (644 MB after
    what-if runs); match search 4 ms, detail 33 ms.
  - "Kohli dismissed on 20" (branch after delivery 52, 70/2):
    RCB win 50.1% unedited → 42.7% edited; PBKS paired delta
    +7.1 pp (95% CI +5.4 to +8.8, result flips in 16.3% of pairs);
    median total 188 → 181. 2,000 paired sims, both innings
    simulated: **36 s**.
  - Chase branch at delivery 100, target 191 → 201: PBKS win
    17.8% → 5.3%; **6.6 s** for 2,000 pairs.
  - Exact-DP endgame branch (108 legal balls, 149/7, target
    191 → 196): headline DP win 0.60% → 0.13%, discarded mass
    ~0.0008, peak states ~9k; 16 s including paired MC + DP.
  - Particle-filter replay of 229 pre-branch balls: 2.6 s
    (incremental replay; an O(n²) prefix-replay version took 11.5 s
    and was replaced).
  Latency honesty: an early first-innings branch simulates both
  innings for both branches (4 × 2,000 innings) and takes ~30 s on
  this throttled VM; chase branches are a few seconds. Results are
  cached per exact request; next-ball never blocks behind the
  simulation lock. The UI loading copy says so.

## Deployment

Merge → tag `v0.7.0` → confirm new image deployed against the v3
bundle (What-If unavailable, rest serving) → swap in the prebuilt v4
bundle zip → `docker compose up --detach --force-recreate --wait` →
verify health, `whatif_available: true`, and one what-if run. Exact
commands and rollback in DEPLOYMENT.md ("Milestone 11 bundle safe
sequence"). No compose/Caddy change; no new env vars.
