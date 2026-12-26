"""Model-report numbers served by the API (Milestone 7).

Copied from the committed milestone reports (reports/milestone-3..6),
which are the source of truth. All metrics are 2025 validation only;
the 2026 season is the sealed final test and has never been loaded
for training, tuning or metrics.
"""

from __future__ import annotations

MODEL_VERSION = "m4-neural-ensemble-v1"

MODEL_REPORT: dict = {
    "model_version": MODEL_VERSION,
    "model": "Neural ensemble: batter/bowler/venue/team embeddings + tabular MLP "
    "over 128 point-in-time features + GRU over the previous 12 deliveries; "
    "3 seeds, temperature-scaled.",
    "training_window": "IPL seasons before 2025 (260,759 deliveries, 1,095 matches)",
    "validation_window": "IPL 2025 (17,275 deliveries, 74 matches)",
    "sealed_test": "IPL 2026 is the sealed final test: never loaded for training, "
    "tuning or metrics. It will be evaluated once at design freeze.",
    "primary_metric": "Next-ball outcome log loss over 10 classes "
    "(0, 1, 2, 3, 4, 5, 6, wicket, wide, no-ball); lower is better.",
    "ladder": [
        {"model": "M0 global distribution", "log_loss": 1.6657, "ece": None},
        {"model": "M1 phase-only", "log_loss": 1.6431, "ece": 0.0105},
        {"model": "M3 LightGBM", "log_loss": 1.6315, "ece": 0.0101},
        {"model": "M2 logistic regression", "log_loss": 1.6060, "ece": 0.0049},
        {"model": "M4 neural ensemble (served)", "log_loss": 1.5955, "ece": 0.0024},
    ],
    "served_model_metrics": {
        "log_loss": 1.5955,
        "binned_ece": 0.0024,
        "brier_wicket": 0.0470,
        "brier_boundary": 0.1594,
        "expected_runs_rmse": 1.7597,
        "bootstrap_vs_logistic": {
            "mean_diff": -0.0105,
            "ci_95": [-0.0129, -0.0082],
            "note": "Match-level bootstrap over 74 validation matches; P(diff < 0) = 1.000.",
        },
    },
    "calibration_by_class": [
        {"outcome": "0", "predicted": 0.2599, "observed": 0.2599},
        {"outcome": "1", "predicted": 0.3773, "observed": 0.3806},
        {"outcome": "2", "predicted": 0.0583, "observed": 0.0566},
        {"outcome": "3", "predicted": 0.0021, "observed": 0.0016},
        {"outcome": "4", "predicted": 0.1314, "observed": 0.1319},
        {"outcome": "5", "predicted": 0.0003, "observed": 0.0001},
        {"outcome": "6", "predicted": 0.0728, "observed": 0.0748},
        {"outcome": "wicket", "predicted": 0.0502, "observed": 0.0500},
        {"outcome": "wide", "predicted": 0.0427, "observed": 0.0405},
        {"outcome": "no_ball", "predicted": 0.0050, "observed": 0.0040},
    ],
    "simulator_replay": {
        "protocol": "142 eligible 2025 innings replayed from the start, "
        "1,000 simulations each, actual batting order and bowling allocation.",
        "coverage_50": 0.514,
        "coverage_80": 0.817,
        "coverage_80_ci95": [0.745, 0.872],
        "coverage_95": 0.944,
        "mean_80_width_runs": 65.3,
        "bias_runs": 0.52,
        "chase_win_log_loss": 0.545,
        "phase_baseline_coverage_80": 0.430,
    },
    "ablations": [
        {
            "enrichment": "Weather (hourly reanalysis at venue)",
            "log_loss": 1.5961,
            "delta_vs_served": 0.0006,
            "ci_95": [-0.0003, 0.0014],
            "verdict": "Not enabled: no improvement.",
        },
        {
            "enrichment": "Cricinfo tracking tendencies (line/length/shot history)",
            "log_loss": 1.5958,
            "delta_vs_served": 0.0003,
            "ci_95": [-0.0008, 0.0015],
            "verdict": "Not enabled: no improvement.",
        },
        {
            "enrichment": "Previous-12-delivery GRU (part of served model)",
            "log_loss": 1.5966,
            "delta_vs_served": 0.0011,
            "ci_95": None,
            "verdict": "Kept: removing it worsens log loss (no-GRU variant shown).",
        },
    ],
    "data_sources": [
        {
            "name": "Cricsheet IPL ball-by-ball data",
            "licence": "Open Data Commons Attribution License (ODC-BY)",
            "use": "All training, feature and simulator data. Credit: Cricsheet (cricsheet.org).",
        },
        {
            "name": "Weather / tracking enrichments",
            "licence": "Evaluated in Milestone 6 only",
            "use": "Neither improved held-out log loss; both stay off, so the "
            "served model is Cricsheet-only.",
        },
    ],
    "limitations": [
        "IPL only, and player/venue snapshots are as of the end of the 2025 "
        "season; debutants and new venues shrink toward league-average priors.",
        "Career/form/matchup features are prior-match snapshots fixed during a "
        "match; current-match state updates ball by ball.",
        "Detailed delivery events (run-out crossing, wide+stumping, ...) are "
        "sampled from the pre-2025 class-conditional historical distribution.",
        "No Impact Player substitutions, retired hurt, super overs or rain-shortened allocations.",
        "One validation season: interval-coverage estimates carry wide "
        "uncertainty (80% coverage 95% CI [0.745, 0.872]).",
        "Probabilities are estimates, not certainties; distributions and "
        "intervals are the product.",
    ],
}
