"""Model-report numbers served by the API (Milestone 8).

Copied from reports/milestone-8-pooled-t20.md, which is the source of
truth. All metrics are 2025 validation only; 2026 is the sealed final
test across all competitions and has never been loaded for training,
tuning or metrics.
"""

from __future__ import annotations

MODEL_VERSION = "m8-pooled-t20-v1"

# Men's Test/first-class report section (Milestone 13), filled from
# artifacts/milestone-13 metrics/replay/particle-filter/weather results;
# see reports/milestone-13-mens-test.md. None until the milestone lands.
TEST_MODEL_REPORT: dict | None = {
    "model": "Pooled men's Test/first-class neural ensemble (3 seeds, embeddings + MLP + "
    "GRU over previous 12 deliveries, competition embedding, 16 multi-day context "
    "features); single model for Test internationals and domestic first-class after "
    "passing the pooling gate. Weather features were ablated and stay off (gate failed).",
    "training_window": "Cricsheet men's Tests + multi-day first-class, pre-2025 "
    "(4,668,641 deliveries); inner validation calendar 2024 for early "
    "stopping/temperature. 2026 sealed.",
    "validation_window": "Calendar 2025: 501,625 deliveries, 305 matches "
    "(40 Tests, 265 first-class).",
    "gate": "Pooled vs test-only on Test internationals 2025: log loss 1.0346 vs 1.0370 "
    "(diff -0.00234, match-bootstrap 95% CI [-0.00286, -0.00181]); pooled also beat "
    "phase/logistic baselines in both buckets. Weather ablation on Tests: diff +0.00018, "
    "CI [-0.00016, +0.00054] - gate failed, weather stays off.",
    "particle_filter": "Refit on 2024, gated on 2025: log loss 1.005758 -> 1.005528 "
    "(diff -0.000231, 95% CI [-0.000282, -0.000184]), ECE 0.0019 -> 0.0019. "
    "Enabled by default for TEST.",
    "ladder": [
        {"model": "Phase-only baseline", "log_loss": 1.0442, "ece": 0.0075},
        {"model": "Logistic regression", "log_loss": 1.0244, "ece": 0.0117},
        {"model": "Test-only neural (gate comparator)", "log_loss": 1.0447, "ece": 0.0092},
        {"model": "Pooled Test/FC neural (shipped)", "log_loss": 1.0058, "ece": 0.0019},
        {"model": "Pooled + weather (not shipped)", "log_loss": 1.0057, "ece": 0.0018},
    ],
    "simulator_replay": {
        "protocol": "All 40 Tests + 20 first-class matches from 2025, 200 sims at "
        "start/innings-start/day-proxy checkpoints (298 states).",
        "wdl_log_loss": 0.837,
        "climatology_log_loss": 0.993,
        "bias_runs": -13.3,
    },
    "limitations": [
        "Scheduled days assumed (5 for Tests, 4 for first-class); day/session are "
        "ball-count proxies, not clock time, and lost time enters only through a "
        "fitted distribution - overs remaining in live matches are estimated, never known.",
        "Declaration and follow-on policies are empirical heuristics, not captain-specific.",
        "First-class coverage is County Championship/Plunket Shield/Sheffield Shield/"
        "Sri Lanka heavy; Cricsheet has no Ranji Trophy archive, and pink-ball Tests "
        "are not identifiable in the data.",
        "Live Test predictions need a feed with multi-innings state (Cricbuzz/"
        "ESPNcricinfo); Sportskeeda/Crex stay score-only for Tests.",
        "Early-match P(draw) is a lower bound: draws are under-predicted at match "
        "start. A Milestone 14 recalibration improved 2025 W/D/L log loss "
        "(0.599 vs 0.628 smoothed) but failed its predeclared gate "
        "(P(draw) at start 0.055 vs band [0.10, 0.28]) and stays disabled; "
        "Milestone 14 Test feature/ensemble arms were not measured "
        "(environment-blocked), so the Test model is unchanged from Milestone 13.",
    ],
}

# Men's ODI/List A report section (Milestone 12), filled from
# artifacts/milestone-12 metrics/replay/particle-filter results;
# see reports/milestone-12-mens-odi.md.
ODI_MODEL_REPORT: dict | None = {
    "model": "Pooled men's ODI/List A neural ensemble, 5 seeds (embeddings + MLP + "
    "GRU over previous 12 deliveries, competition embedding); single model for ODI "
    "internationals and domestic List A after passing the pooling gate. "
    "Milestone 14 adds remaining-resource strength features (the only new "
    "feature family to pass its gate, ODI only) and 20 morning-weather "
    "features (11:00 local anchor, Open-Meteo): live matches fetch forecast "
    "weather for the venue, manual simulations use typical (median) "
    "conditions, and what-if holds the actual match-day weather fixed. "
    "Experience/workload, venue-altitude and player-attribute/age families "
    "failed their gates and stay off.",
    "training_window": "Cricsheet men's ODI + List A, pre-2025 (1,974,087 deliveries); inner "
    "validation calendar 2024 for early stopping/temperature. 2026 sealed.",
    "validation_window": "Calendar 2025: 153,601 deliveries, 289 matches, 6 competitions.",
    "weather_gate": "Pooled+weather vs pooled on 2025 (predeclared ablation): log loss "
    "1.3013 vs 1.3023, diff -0.0010, match-bootstrap 95% CI [-0.0014, -0.0005], "
    "ECE 0.0019 vs 0.0025; ODI internationals 1.3047 vs 1.3056, diff -0.0009, "
    "CI [-0.0015, -0.0003]. Gate passed; weather enabled for ODI only "
    "(T20 Milestone 6 and Test Milestone 13 weather gates failed).",
    "gate": "Pooled vs ODI-only on ODI internationals 2025: log loss 1.3056 vs 1.3052 "
    "(diff +0.0004, match-bootstrap 95% CI [-0.0001, +0.0010], entirely "
    "below the predeclared +0.002 non-inferiority margin); pooled also "
    "beat phase/logistic baselines in every major "
    "competition. Single pooled model ships (no dual bundle).",
    "particle_filter": "Milestone 14 refit on 2024 against the shipped model, gated "
    "on 2025: log loss 1.300991 -> 1.300872 (diff -0.000119, 95% CI "
    "[-0.000180, -0.000065]), ECE 0.0019 -> 0.0018. Enabled by default for ODI.",
    "ladder": [
        {"model": "Phase-only baseline", "log_loss": 1.336, "ece": 0.0027},
        {"model": "Logistic regression", "log_loss": 1.3177, "ece": 0.0108},
        {"model": "ODI-only neural (gate comparator)", "log_loss": 1.3032, "ece": 0.0025},
        {
            "model": "Pooled ODI/List A neural, 3 seeds (Milestone 12)",
            "log_loss": 1.3023,
            "ece": 0.0025,
        },
        {
            "model": "Pooled + morning weather, 5 seeds (Milestone 14)",
            "log_loss": 1.3013,
            "ece": 0.0019,
        },
        {
            "model": "Pooled + remaining resources + weather, 5 seeds (shipped)",
            "log_loss": 1.301,
            "ece": 0.0019,
        },
    ],
    "data_sources": [
        {
            "name": "Cricsheet men's ODI/List A ball-by-ball data",
            "licence": "Open Data Commons Attribution License (ODC-BY)",
            "use": "Training, feature and simulator data. Credit: Cricsheet (cricsheet.org).",
        },
        {
            "name": "Open-Meteo weather (ERA5 archive + forecast)",
            "licence": "CC BY 4.0",
            "use": "ODI morning-weather features: historical reanalysis for "
            "training/what-if, forecast for live matches. Weather data by "
            "Open-Meteo.com (CC BY 4.0).",
        },
        {
            "name": "Open-Meteo Elevation / Copernicus DEM GLO-90; Wikidata",
            "licence": "CC BY 4.0 (elevation); CC0 (Wikidata)",
            "use": "Milestone 14 audits only: venue altitude (429/431 venues) and "
            "player date of birth / bowling style were evaluated as feature "
            "families, failed their gates, and are not used by the served model. "
            "Batter hand has no clean bulk source and is unknown for all players.",
        },
    ],
    "simulator_replay": {
        "protocol": "72 eligible 2025 innings (12 per competition, seeded sample), "
        "500 sims each, from innings start.",
        "coverage_80": 0.806,
        "bias_runs": -5.54,
        "chase_win_log_loss": 0.415,
    },
    "per_competition": [
        {
            "competition_id": "odi",
            "name": "Men's ODI Internationals",
            "matches": 108,
            "deliveries": 57931,
            "log_loss": 1.3056,
            "ece": 0.0015,
            "phase_log_loss": 1.3441,
            "logistic_log_loss": 1.3212,
        },
        {
            "competition_id": "rlc",
            "name": "One-Day Cup (England)",
            "matches": 75,
            "deliveries": 41995,
            "log_loss": 1.315,
            "ece": 0.0051,
            "phase_log_loss": 1.3429,
            "logistic_log_loss": 1.3298,
        },
        {
            "competition_id": "odc",
            "name": "One-Day Cup (Australia)",
            "matches": 23,
            "deliveries": 12401,
            "log_loss": 1.3551,
            "ece": 0.004,
            "phase_log_loss": 1.39,
            "logistic_log_loss": 1.367,
        },
        {
            "competition_id": "mcl",
            "name": "Major Clubs Limited Over Tournament",
            "matches": 44,
            "deliveries": 22611,
            "log_loss": 1.2678,
            "ece": 0.0039,
            "phase_log_loss": 1.3049,
            "logistic_log_loss": 1.2845,
        },
        {
            "competition_id": "ipo",
            "name": "Inter-Provincial Limited Over Cup",
            "matches": 11,
            "deliveries": 5958,
            "log_loss": 1.3273,
            "ece": 0.006,
            "phase_log_loss": 1.3504,
            "logistic_log_loss": 1.3435,
        },
        {
            "competition_id": "ola",
            "name": "Other List A Internationals",
            "matches": 28,
            "deliveries": 12705,
            "log_loss": 1.2432,
            "ece": 0.0043,
            "phase_log_loss": 1.2727,
            "logistic_log_loss": 1.2603,
        },
    ],
    "limitations": [
        "Cricsheet has no Vijay Hazare Trophy, Ford Trophy, CSA One-Day Cup or Super50 "
        "ball-by-ball archives; domestic coverage is England/Australia/Ireland/Sri Lanka "
        "plus associate internationals.",
        "Sri Lanka Major Clubs data starts in 2024, so it contributes no inner-training "
        "history; associate 'other List A' is heterogeneous.",
        "Rain-shortened/DLS matches: deliveries are trained on with the known chase "
        "target/overs, but there is no DLS par-score model; what-if excludes rain/DLS "
        "matches.",
        "Live ODI predictions need the feed to identify the competition; unrecognised "
        "List A matches stay score-only. Revised (DLS) live targets/overs are used only "
        "when the feed exposes them.",
        "Era fielding restrictions are a coarse rules-version feature; ball age is a "
        "proxy (two new balls from 2011).",
    ],
}

MODEL_REPORT: dict = {
    "model_version": "m8-pooled-t20-v1",
    "model": (
        "Pooled men's T20 neural ensemble: "
        "batter/bowler/venue/team/competition embeddings + tabular MLP over "
        "point-in-time features + GRU over the previous 12 deliveries; 5 "
        "seeds (Milestone 14; 5-vs-3 gate passed, 2025 log loss 1.565368 vs "
        "1.565695), temperature-scaled. One model across IPL, 16 other men's "
        "leagues and men's T20 internationals (Milestone 8, 'all' variant). "
        "Milestone 14 feature families (remaining resources, experience, "
        "venue altitude, attributes/age) all failed their T20 gates and "
        "stay off."
    ),
    "training_window": (
        "Men's T20 before 2025 (1,920,512 deliveries; inner validation 2024 "
        "for early stopping/temperature)"
    ),
    "validation_window": "Calendar 2025 across 14 competitions (262,122 deliveries, 1,158 matches)",
    "sealed_test": (
        "2026 is the sealed final test across all competitions: never loaded "
        "for training, tuning or metrics. It will be evaluated once at design "
        "freeze."
    ),
    "primary_metric": (
        "Next-ball outcome log loss over 10 classes (0, 1, 2, 3, 4, 5, 6, "
        "wicket, wide, no-ball); lower is better."
    ),
    "ladder": [
        {"model": "Phase-only (per competition)", "log_loss": 1.6104, "ece": 0.0034},
        {"model": "Pooled logistic regression", "log_loss": 1.5801, "ece": 0.0096},
        {"model": "Pooled neural, restricted variant", "log_loss": 1.569, "ece": 0.0026},
        {
            "model": "Pooled neural ensemble, 3 seeds (Milestone 8)",
            "log_loss": 1.5657,
            "ece": 0.0015,
        },
        {
            "model": "Pooled neural ensemble, 5 seeds (served, Milestone 14)",
            "log_loss": 1.5654,
            "ece": 0.0013,
        },
    ],
    "served_model_metrics": {
        "log_loss": 1.5654,
        "binned_ece": 0.0013,
        "brier_wicket": 0.0526,
        "brier_boundary": 0.1293,
        "expected_runs_rmse": 1.6061,
        "bootstrap_vs_logistic": {
            "mean_diff": -0.0145,
            "ci_95": [-0.0152, -0.0137],
            "note": (
                "Match-level bootstrap over 1158 validation matches; IPL 2025 log "
                "loss 1.5944 vs IPL-only Milestone 4 1.5955 (non-inferiority gate "
                "passed, CI entirely below +0.002)."
            ),
        },
    },
    "calibration_by_class": [
        {"outcome": "0", "predicted": 0.31, "observed": 0.307},
        {"outcome": "1", "predicted": 0.3682, "observed": 0.3652},
        {"outcome": "2", "predicted": 0.0644, "observed": 0.0666},
        {"outcome": "3", "predicted": 0.0037, "observed": 0.0034},
        {"outcome": "4", "predicted": 0.1031, "observed": 0.1046},
        {"outcome": "5", "predicted": 0.0002, "observed": 0.0002},
        {"outcome": "6", "predicted": 0.052, "observed": 0.0545},
        {"outcome": "wicket", "predicted": 0.0563, "observed": 0.0563},
        {"outcome": "wide", "predicted": 0.0377, "observed": 0.038},
        {"outcome": "no_ball", "predicted": 0.0044, "observed": 0.0042},
    ],
    "simulator_replay": {
        "protocol": (
            "336 eligible 2025 innings sampled across 14 competitions (up to 24 "
            "per competition), 500 simulations each, actual batting order and "
            "bowling allocation."
        ),
        "coverage_50": 0.488,
        "coverage_80": 0.818,
        "coverage_80_ci95": [0.774, 0.856],
        "coverage_95": 0.929,
        "mean_80_width_runs": 69.5,
        "bias_runs": -1.59,
        "chase_win_log_loss": 0.587,
    },
    "ablations": [
        {
            "enrichment": "Restricted training (full-member T20Is + leagues only)",
            "log_loss": 1.569,
            "delta_vs_served": 0.0033,
            "ci_95": None,
            "verdict": (
                "Not served: including associate-nation T20Is helps pooled log loss, "
                "though restricted is slightly better on IPL alone."
            ),
        },
        {
            "enrichment": "Weather (hourly reanalysis at venue, IPL Milestone 6)",
            "log_loss": 1.5961,
            "delta_vs_served": 0.0006,
            "ci_95": [-0.0003, 0.0014],
            "verdict": "Not enabled: no improvement on IPL; not retested pooled yet.",
        },
        {
            "enrichment": "Cricinfo tracking tendencies (IPL Milestone 6)",
            "log_loss": 1.5958,
            "delta_vs_served": 0.0003,
            "ci_95": [-0.0008, 0.0015],
            "verdict": "Not enabled for T20: no improvement on IPL. (ODI weather "
            "passed its own gate in Milestone 14; see the ODI section.)",
        },
    ],
    "data_sources": [
        {
            "name": "Cricsheet men's T20 ball-by-ball data (18 competitions)",
            "licence": "Open Data Commons Attribution License (ODC-BY)",
            "use": "All training, feature and simulator data. Credit: Cricsheet (cricsheet.org).",
        },
        {
            "name": "Weather / tracking enrichments (T20)",
            "licence": "Evaluated in Milestone 6 only",
            "use": (
                "Neither improved held-out IPL log loss, so both stay off for the "
                "T20 model. ODI morning weather (Open-Meteo, CC BY 4.0) passed "
                "its predeclared gate and is enabled for the ODI model only; "
                "see the ODI data sources."
            ),
        },
    ],
    "limitations": [
        (
            "This model is men's T20 only and is never run on other formats; "
            "ODI/List A and Test/first-class have their own models, while women's "
            "and 100-ball matches stay score-only in Live mode."
        ),
        (
            "Player/venue snapshots are as of the end of 2025; debutants and new "
            "venues shrink toward competition-average priors. Small competitions "
            "have few 2025 validation matches, so trust scales with the per-"
            "competition match counts."
        ),
        (
            "Career/form/matchup features are prior-match snapshots fixed during a "
            "match; current-match state updates ball by ball. Manual/live entry has "
            "no previous-12-delivery sequence or toss context, so served "
            "predictions approximate those features."
        ),
        (
            "Detailed delivery events (run-out crossing, wide+stumping, ...) are "
            "sampled from the pre-2025 class-conditional historical distribution."
        ),
        (
            "No Impact Player substitutions, retired hurt, super overs or rain- "
            "shortened allocations; shortened live matches are simulated as full "
            "20-over innings."
        ),
        (
            "Probabilities are estimates, not certainties; distributions and "
            "intervals are the product."
        ),
    ],
    "per_competition": [
        {
            "competition_id": "t20i",
            "name": "Men's T20 Internationals",
            "matches": 531,
            "deliveries": 117490,
            "log_loss": 1.5616,
            "ece": 0.0022,
            "phase_log_loss": 1.6106,
            "logistic_log_loss": 1.5776,
        },
        {
            "competition_id": "ntb",
            "name": "T20 Blast",
            "matches": 132,
            "deliveries": 30874,
            "log_loss": 1.5674,
            "ece": 0.003,
            "phase_log_loss": 1.6035,
            "logistic_log_loss": 1.5796,
        },
        {
            "competition_id": "ipl",
            "name": "Indian Premier League",
            "matches": 74,
            "deliveries": 17275,
            "log_loss": 1.5944,
            "ece": 0.0039,
            "phase_log_loss": 1.6431,
            "logistic_log_loss": 1.6107,
        },
        {
            "competition_id": "ilt",
            "name": "International League T20",
            "matches": 65,
            "deliveries": 15505,
            "log_loss": 1.5631,
            "ece": 0.0026,
            "phase_log_loss": 1.6067,
            "logistic_log_loss": 1.5746,
        },
        {
            "competition_id": "bpl",
            "name": "Bangladesh Premier League",
            "matches": 48,
            "deliveries": 11200,
            "log_loss": 1.5417,
            "ece": 0.0035,
            "phase_log_loss": 1.5813,
            "logistic_log_loss": 1.5532,
        },
        {
            "competition_id": "bbl",
            "name": "Big Bash League",
            "matches": 42,
            "deliveries": 9750,
            "log_loss": 1.6211,
            "ece": 0.0041,
            "phase_log_loss": 1.6634,
            "logistic_log_loss": 1.6382,
        },
        {
            "competition_id": "sat",
            "name": "SA20",
            "matches": 41,
            "deliveries": 8942,
            "log_loss": 1.5358,
            "ece": 0.0037,
            "phase_log_loss": 1.5809,
            "logistic_log_loss": 1.5476,
        },
        {
            "competition_id": "mct",
            "name": "Major Clubs T20 Tournament",
            "matches": 40,
            "deliveries": 8256,
            "log_loss": 1.5278,
            "ece": 0.0089,
            "phase_log_loss": 1.5643,
            "logistic_log_loss": 1.5412,
        },
        {
            "competition_id": "psl",
            "name": "Pakistan Super League",
            "matches": 34,
            "deliveries": 7672,
            "log_loss": 1.5999,
            "ece": 0.0074,
            "phase_log_loss": 1.6485,
            "logistic_log_loss": 1.6149,
        },
        {
            "competition_id": "mlc",
            "name": "Major League Cricket",
            "matches": 33,
            "deliveries": 7736,
            "log_loss": 1.6021,
            "ece": 0.0045,
            "phase_log_loss": 1.6492,
            "logistic_log_loss": 1.6176,
        },
        {
            "competition_id": "cpl",
            "name": "Caribbean Premier League",
            "matches": 32,
            "deliveries": 7695,
            "log_loss": 1.5637,
            "ece": 0.0045,
            "phase_log_loss": 1.603,
            "logistic_log_loss": 1.5801,
        },
        {
            "competition_id": "npl",
            "name": "Nepal Premier League",
            "matches": 32,
            "deliveries": 7439,
            "log_loss": 1.5143,
            "ece": 0.0063,
            "phase_log_loss": 1.5475,
            "logistic_log_loss": 1.5214,
        },
        {
            "competition_id": "ssm",
            "name": "Super Smash",
            "matches": 32,
            "deliveries": 7381,
            "log_loss": 1.5699,
            "ece": 0.0037,
            "phase_log_loss": 1.6053,
            "logistic_log_loss": 1.5832,
        },
        {
            "competition_id": "ipt",
            "name": "Inter-Provincial Twenty20 Trophy",
            "matches": 22,
            "deliveries": 4907,
            "log_loss": 1.5877,
            "ece": 0.0057,
            "phase_log_loss": 1.6293,
            "logistic_log_loss": 1.5982,
        },
    ],
}
