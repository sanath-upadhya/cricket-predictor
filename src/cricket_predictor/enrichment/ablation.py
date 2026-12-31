"""Milestone 6 enrichment ablations: weather and tracking, measured.

Predeclared protocol (fixed before any Milestone 6 result was seen):

- Each enrichment is appended separately to the Milestone 4 primary
  neural protocol, unchanged: same inner split (pre-2024 train, 2024
  inner validation for early stopping/temperature), same seeds, same
  epoch-selection rule, evaluated once on 2025. The 2026 season is
  never loaded.
- Reference: the Milestone 4 neural ensemble validation predictions
  (log loss 1.5955, binned ECE 0.0024), aligned by delivery_id.
- Gate: an enrichment remains enabled only if its neural variant
  improves 2025 log loss with the match-level bootstrap 95% CI for the
  difference (variant minus Milestone 4) entirely below zero, without
  materially worsening calibration (binned ECE no more than 0.002
  above Milestone 4). Otherwise it stays off by default; code and
  report are kept either way.
- A combined weather+tracking variant runs only if each enrichment
  passes the gate alone.
- Logistic regression with each enrichment appended is a cheap
  sensitivity check, compared against Milestone 3 logistic (1.6060).
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path

import numpy as np
import polars as pl

from cricket_predictor.enrichment.tracking import (
    TRACKING_FEATURE_COLUMNS,
    audit_tracking,
    build_tracking_features,
    load_tracking,
)
from cricket_predictor.enrichment.weather import (
    WEATHER_FEATURE_COLUMNS,
    attach_weather_features,
    build_match_weather,
    load_venue_reference,
    weather_coverage,
)
from cricket_predictor.evaluation.metrics import (
    OUTCOME_CLASSES,
    bootstrap_log_loss_diff,
    encode_outcomes,
    summarise,
)
from cricket_predictor.logs import log_event
from cricket_predictor.models.neural import PRIMARY_VARIANT, train_neural
from cricket_predictor.models.train import (
    MODEL_FEATURE_COLUMNS,
    LogisticModel,
    conditional_mean_runs,
    split_train_validation,
)

logger = logging.getLogger("cricket_predictor.enrichment")

MILESTONE4_LOG_LOSS = 1.5955
MILESTONE4_ECE = 0.0024
ECE_TOLERANCE = 0.002
REFERENCE_NAME = "M4 neural (Milestone 4)"


def gate_verdict(metrics: dict, bootstrap: dict, reference_metrics: dict) -> dict:
    """Apply the predeclared Milestone 6 gate to one enrichment variant."""
    improves = metrics["log_loss"] < reference_metrics["log_loss"]
    ci_below_zero = bootstrap["ci_95_high"] < 0.0
    calibration_ok = metrics["binned_ece"] <= reference_metrics["binned_ece"] + ECE_TOLERANCE
    return {
        "improves_log_loss": bool(improves),
        "bootstrap_ci_below_zero": bool(ci_below_zero),
        "calibration_ok": bool(calibration_ok),
        "enabled": bool(improves and ci_below_zero and calibration_ok),
    }


def load_milestone4_reference(path: str | Path, validation: pl.DataFrame) -> np.ndarray:
    """Milestone 4 primary ensemble probabilities aligned to validation."""
    frame = pl.read_parquet(path)
    joined = validation.select("delivery_id").join(frame, on="delivery_id", how="left")
    columns = [f"m4_full_p_{outcome}" for outcome in OUTCOME_CLASSES]
    if joined.height != validation.height or joined[columns[0]].null_count() > 0:
        raise ValueError("Milestone 4 predictions do not align with validation rows")
    proba = joined.select(columns).to_numpy().astype(np.float64)
    y_val = encode_outcomes(validation["label_outcome_class"].to_list())
    picked = np.clip(proba[np.arange(len(y_val)), y_val], 1e-15, 1.0)
    log_loss = float(-np.mean(np.log(picked)))
    if abs(log_loss - MILESTONE4_LOG_LOSS) > 5e-5:
        raise ValueError(
            f"Milestone 4 reference log loss {log_loss:.4f} != reported "
            f"{MILESTONE4_LOG_LOSS}; refusing to compare against it"
        )
    return proba


def _logistic_variant(
    features: pl.DataFrame,
    extra_columns: tuple[str, ...],
    reference_proba: np.ndarray,
    reference_name: str,
) -> dict:
    train, validation = split_train_validation(features)
    y_train = encode_outcomes(train["label_outcome_class"].to_list())
    y_val = encode_outcomes(validation["label_outcome_class"].to_list())
    runs_val = validation["label_runs_total"].to_numpy().astype(np.float64)
    mean_runs = conditional_mean_runs(train, y_train)
    model = LogisticModel([*MODEL_FEATURE_COLUMNS, *extra_columns]).fit(train, y_train)
    proba = model.predict_proba(validation)
    return {
        "metrics": summarise(y_val, proba, runs_val, mean_runs),
        "predictions": proba,
        "bootstrap_vs_reference": bootstrap_log_loss_diff(
            y_val,
            proba,
            reference_proba,
            np.array(validation["match_id"].to_list()),
        ),
        "reference_name": reference_name,
    }


def run_enrichment_ablation(
    features: pl.DataFrame,
    match_weather: pl.DataFrame | None,
    tracking: pl.DataFrame | None,
    milestone4_predictions_path: str | Path = (
        "artifacts/milestone-4/validation_predictions.parquet"
    ),
    milestone3_predictions_path: str | Path = (
        "artifacts/milestone-3/validation_predictions.parquet"
    ),
    seeds: tuple[int, ...] = (42, 43, 44),
    threads: int | None = 2,
) -> dict:
    """Run the predeclared weather/tracking neural + logistic ablations."""
    from cricket_predictor.models.neural import _require_torch

    torch = _require_torch()
    if threads is not None:
        torch.set_num_threads(threads)
    started = time.monotonic()

    eligible = features.filter((pl.col("season_start_year") <= 2025) & (~pl.col("is_super_over")))
    _, validation = split_train_validation(eligible)
    reference_proba = load_milestone4_reference(milestone4_predictions_path, validation)
    y_val = encode_outcomes(validation["label_outcome_class"].to_list())
    runs_val = validation["label_runs_total"].to_numpy().astype(np.float64)
    train, _ = split_train_validation(eligible)
    mean_runs = conditional_mean_runs(
        train, encode_outcomes(train["label_outcome_class"].to_list())
    )
    reference_metrics = summarise(y_val, reference_proba, runs_val, mean_runs)

    # Logistic reference (Milestone 3) for the sensitivity check.
    logistic_reference = None
    if Path(milestone3_predictions_path).is_file():
        frame = pl.read_parquet(milestone3_predictions_path)
        joined = validation.select("delivery_id").join(frame, on="delivery_id", how="left")
        columns = [f"m2_p_{outcome}" for outcome in OUTCOME_CLASSES]
        if joined[columns[0]].null_count() == 0:
            logistic_reference = joined.select(columns).to_numpy().astype(np.float64)

    variants: dict[str, dict] = {}
    frames: dict[str, tuple[pl.DataFrame, tuple[str, ...]]] = {}
    if match_weather is not None:
        frames["weather"] = (
            attach_weather_features(eligible, match_weather),
            WEATHER_FEATURE_COLUMNS,
        )
    if tracking is not None:
        frames["tracking"] = (
            build_tracking_features(eligible, tracking),
            TRACKING_FEATURE_COLUMNS,
        )

    for name, (frame, extra_columns) in frames.items():
        log_event(logger, logging.INFO, "job.progress", f"Milestone 6 neural ablation: {name}")
        outcome = train_neural(
            frame,
            seeds=seeds,
            feature_columns=[*MODEL_FEATURE_COLUMNS, *extra_columns],
            variants_to_run=(PRIMARY_VARIANT,),
            reference_predictions={REFERENCE_NAME: reference_proba},
            reference_name=REFERENCE_NAME,
            reference_source_label=(
                "artifacts/milestone-4/validation_predictions.parquet (aligned)"
            ),
        )
        primary = outcome["variants"][PRIMARY_VARIANT]
        bootstrap = outcome["bootstrap_vs_reference"]
        entry = {
            "extra_feature_columns": list(extra_columns),
            "neural": {
                "metrics": primary["metrics"],
                "metrics_raw": primary["metrics_raw"],
                "selected_epochs": primary["selected_epochs"],
                "inner_runs": [
                    {k: v for k, v in run.items() if k != "history"}
                    for run in primary["inner_runs"]
                ],
                "final_runs": primary["final_runs"],
                "bootstrap_vs_milestone4": bootstrap,
                "predictions": primary["predictions"],
                "checkpoints": outcome["checkpoints"],
            },
        }
        entry["gate"] = gate_verdict(primary["metrics"], bootstrap, reference_metrics)
        if logistic_reference is not None:
            log_event(
                logger, logging.INFO, "job.progress", f"Milestone 6 logistic sensitivity: {name}"
            )
            entry["logistic"] = _logistic_variant(
                frame, extra_columns, logistic_reference, "M2 logistic (Milestone 3)"
            )
        variants[name] = entry

    combined = None
    if (
        "weather" in variants
        and "tracking" in variants
        and variants["weather"]["gate"]["enabled"]
        and variants["tracking"]["gate"]["enabled"]
    ):
        log_event(
            logger,
            logging.INFO,
            "job.progress",
            "Milestone 6 neural ablation: weather+tracking combined",
        )
        frame = build_tracking_features(frames["weather"][0], tracking)
        extra = WEATHER_FEATURE_COLUMNS + TRACKING_FEATURE_COLUMNS
        outcome = train_neural(
            frame,
            seeds=seeds,
            feature_columns=[*MODEL_FEATURE_COLUMNS, *extra],
            variants_to_run=(PRIMARY_VARIANT,),
            reference_predictions={REFERENCE_NAME: reference_proba},
            reference_name=REFERENCE_NAME,
            reference_source_label=(
                "artifacts/milestone-4/validation_predictions.parquet (aligned)"
            ),
        )
        primary = outcome["variants"][PRIMARY_VARIANT]
        bootstrap = outcome["bootstrap_vs_reference"]
        combined = {
            "extra_feature_columns": list(extra),
            "neural": {
                "metrics": primary["metrics"],
                "metrics_raw": primary["metrics_raw"],
                "selected_epochs": primary["selected_epochs"],
                "inner_runs": [
                    {k: v for k, v in run.items() if k != "history"}
                    for run in primary["inner_runs"]
                ],
                "final_runs": primary["final_runs"],
                "bootstrap_vs_milestone4": bootstrap,
                "predictions": primary["predictions"],
                "checkpoints": outcome["checkpoints"],
            },
            "gate": gate_verdict(primary["metrics"], bootstrap, reference_metrics),
        }

    return {
        "reference_name": REFERENCE_NAME,
        "reference_metrics": reference_metrics,
        "validation_rows": validation.height,
        "validation_matches": validation["match_id"].n_unique(),
        "validation_frame": validation,
        "variants": variants,
        "combined": combined,
        "runtime_seconds": time.monotonic() - started,
        "torch_version": torch.__version__,
        "torch_threads": torch.get_num_threads(),
    }


def _fmt(value: float, digits: int = 4) -> str:
    return f"{value:.{digits}f}"


def _metrics_row(name: str, metrics: dict, reference_log_loss: float) -> str:
    return (
        f"| {name} | {_fmt(metrics['log_loss'])} | "
        f"{metrics['log_loss'] - reference_log_loss:+.4f} | "
        f"{_fmt(metrics['brier_wicket'])} | {_fmt(metrics['brier_boundary'])} | "
        f"{_fmt(metrics['binned_ece'])} | {_fmt(metrics['expected_runs_rmse'])} |"
    )


def render_enrichment_report(
    outcome: dict,
    weather_summary: dict | None,
    tracking_audit: dict | None,
    weather_source_note: str,
) -> str:
    """Render the committed Milestone 6 report from real run outputs."""
    reference = outcome["reference_metrics"]
    lines = [
        "# Milestone 6 — Weather/tracking ablations",
        "",
        "Generated by `cricket-predictor train-enrichment-ablation`. "
        "Numbers below are from the real run; regenerate rather than "
        "editing by hand.",
        "",
        "## Predeclared protocol and gate",
        "",
        "- Each enrichment is appended separately to the Milestone 4 "
        "primary neural protocol, unchanged (pre-2024 inner train, 2024 "
        "inner validation for early stopping/temperature, seeds 42/43/44, "
        "final retrain pre-2025, evaluated once on 2025; 2026 sealed).",
        f"- Reference: Milestone 4 neural ensemble, 2025 log loss "
        f"{_fmt(reference['log_loss'])}, binned ECE {_fmt(reference['binned_ece'])} "
        f"({outcome['validation_rows']:,} deliveries, "
        f"{outcome['validation_matches']} matches).",
        "- Gate: an enrichment remains enabled only if log loss improves "
        "with the match-level bootstrap 95% CI for the difference "
        "entirely below zero and binned ECE worsens by at most 0.002. "
        "A combined variant runs only if each enrichment passes alone.",
        "- Logistic regression with each enrichment appended is a "
        "sensitivity check against Milestone 3 logistic (1.6060).",
        "",
        "## Verdicts",
        "",
    ]
    for name, entry in outcome["variants"].items():
        gate = entry["gate"]
        metrics = entry["neural"]["metrics"]
        boot = entry["neural"]["bootstrap_vs_milestone4"]
        verdict = "ENABLED" if gate["enabled"] else "NOT enabled (flag off by default)"
        lines.append(
            f"- **{name}: {verdict}.** Neural+{name} log loss "
            f"{_fmt(metrics['log_loss'])} vs Milestone 4 "
            f"{_fmt(reference['log_loss'])} (Δ {boot['mean_diff']:+.4f}, "
            f"bootstrap 95% CI [{boot['ci_95_low']:+.4f}, "
            f"{boot['ci_95_high']:+.4f}], P(Δ<0) = "
            f"{boot['prob_diff_below_zero']:.3f}); binned ECE "
            f"{_fmt(metrics['binned_ece'])} vs {_fmt(reference['binned_ece'])}."
        )
    if outcome["combined"] is not None:
        gate = outcome["combined"]["gate"]
        metrics = outcome["combined"]["neural"]["metrics"]
        lines.append(
            f"- **weather+tracking combined: "
            f"{'ENABLED' if gate['enabled'] else 'NOT enabled'}.** "
            f"Log loss {_fmt(metrics['log_loss'])}."
        )
    else:
        lines.append(
            "- Combined weather+tracking variant not run: the predeclared "
            "rule requires each enrichment to pass alone first."
        )

    lines += [
        "",
        "## Results (2025 validation, identical rows)",
        "",
        "| Model | Log loss | Δ vs M4 | Brier wicket | Brier boundary | "
        "Binned ECE | Exp. runs RMSE |",
        "|---|---:|---:|---:|---:|---:|---:|",
        _metrics_row("M4 neural (reference)", reference, reference["log_loss"]),
    ]
    for name, entry in outcome["variants"].items():
        lines.append(
            _metrics_row(f"M4 neural + {name}", entry["neural"]["metrics"], reference["log_loss"])
        )
        lines.append(
            _metrics_row(
                f"M4 neural + {name} (raw, descriptive)",
                entry["neural"]["metrics_raw"],
                reference["log_loss"],
            )
        )
        if "logistic" in entry:
            logistic = entry["logistic"]
            boot = logistic["bootstrap_vs_reference"]
            lines.append(
                f"| Logistic + {name} (sensitivity; Δ vs M2 logistic "
                f"{boot['mean_diff']:+.4f}, 95% CI [{boot['ci_95_low']:+.4f}, "
                f"{boot['ci_95_high']:+.4f}]) | "
                f"{_fmt(logistic['metrics']['log_loss'])} | "
                f"{logistic['metrics']['log_loss'] - reference['log_loss']:+.4f} | "
                f"{_fmt(logistic['metrics']['brier_wicket'])} | "
                f"{_fmt(logistic['metrics']['brier_boundary'])} | "
                f"{_fmt(logistic['metrics']['binned_ece'])} | "
                f"{_fmt(logistic['metrics']['expected_runs_rmse'])} |"
            )

    lines += ["", "## Weather enrichment", "", weather_source_note, ""]
    if weather_summary is not None:
        lines += [
            f"- Matches with weather features: "
            f"{weather_summary['matches_with_weather']:,}/"
            f"{weather_summary['matches']:,} "
            f"({weather_summary['coverage']:.1%}) across "
            f"{weather_summary['venues_with_weather']} venues.",
            "- Venue coordinates: `data/reference/venues.csv`, city-level "
            "centroids for all 36 canonical venues (including South "
            "Africa 2009 and UAE venues, with local timezones). "
            "Reanalysis grids are ~25-50 km, so city precision suffices.",
            "- Cricsheet has match dates but no start times. Features are "
            "anchored at or before an assumed 19:30 local start: "
            "afternoon (14:00-17:00) and evening-approach (17:00-20:00) "
            "temperature/humidity/dew-point/dew-spread means, humidity "
            "rise and dew-spread trend into the evening, precipitation "
            "sums over the prior 6/24/72 hours, cloud/pressure/wind, "
            "plus humidity/dew-spread interactions with the second "
            "innings. No post-start reanalysis actuals are used; in "
            "live use these would come from a forecast. Reanalysis is "
            "modelled area weather, not in-stadium measurement.",
            "- Fetching is batched by venue/date windows with a local "
            "cache and manifest (URL parameters, fetch time, SHA-256); "
            "raw cache is gitignored. Open-Meteo data is CC BY 4.0; "
            "NASA POWER data is courtesy of NASA Langley Research "
            "Center POWER Project.",
            "",
        ]

    lines += ["## Tracking enrichment", ""]
    if tracking_audit is not None:
        coverage = tracking_audit["field_coverage"]
        lines += [
            "- Source: Ari Adaikalam, *The Ultimate Ball-by-Ball Cricket "
            "Dataset* (Kaggle), `cricinfo_tracking.csv`, obtained via "
            "Kaggle's public download endpoint without credentials; "
            "joined on `match_id + innings + delivery_number`. No "
            "tracking data or row-level derivatives are committed.",
            f"- Join audit (seasons up to 2025): "
            f"{tracking_audit['tracking_rows_for_matches']:,} tracking "
            f"rows for {tracking_audit['matches_with_tracking_rows']:,}/"
            f"{tracking_audit['matches']:,} IPL matches; "
            f"{tracking_audit['deliveries']:,} canonical deliveries. "
            f"Matches without tracking rows: "
            f"{tracking_audit['matches_without_tracking_rows']}.",
            "- Field coverage over canonical deliveries: "
            + ", ".join(f"{field} {value:.1%}" for field, value in coverage.items())
            + ".",
            "- Coverage by season (line/length and timestamps are "
            "essentially absent in early seasons; shot/wagon are broad):",
            "",
            "| Season start | Deliveries | Line | Length | Shot | Wagon | Timestamp |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for row in tracking_audit["by_season"]:
            lines.append(
                f"| {row['season_start_year']} | {row['deliveries']:,} | "
                f"{row['ball_line']:.1%} | {row['ball_length']:.1%} | "
                f"{row['shot_played']:.1%} | {row['wagon_x']:.1%} | "
                f"{row['ball_timestamp']:.1%} |"
            )
        lines += [
            "",
            "- Features: prior-match-only, date-snapshotted tendencies "
            "shrunk toward prior-date global shares (bowler line/length "
            "distribution, induced not-in-control and wagon in-ring "
            "rates; batter shot-family distribution, in-control and "
            "in-ring rates; log exposure counts), plus previous-delivery "
            "line/length/control indicators within the innings. "
            "Current-ball line/length/shot are never inputs.",
            "- Licensing (PLAN.md Section 13): the owner has decided "
            "the app is personal-use only, non-commercial, possibly "
            "shared privately with friends/family. Using "
            "Cricinfo-derived fields in that private, access-controlled "
            "deployment is acceptable to him if the gate passes; "
            "committing or redistributing the raw tracking data in the "
            "public repository remains out.",
            "",
        ]

    lines += [
        "## Alternative description sources considered",
        "",
        '- Kaggle/GitHub "Cricket Scorecard and Commentary Dataset" '
        "(rvt123): per-match commentary CSVs, 2017-pre-COVID 2020, "
        "IPL/BBL/PSL + internationals. Older/partial; provenance and "
        "licence unclear.",
        "- Unofficial ESPNcricinfo clients (`cricdata`, "
        "`python-espncricinfo`) and Cricbuzz commentary scrapers/APIs: "
        "free to access, but ESPN/Cricbuzz terms restrict commercial "
        "and redistribution use, so not a clean licence. Not scraped.",
        '- Kaggle "Refined Hawk-eye: IPL 2026": true Hawk-Eye '
        "trajectory plus IPL-site commentary for 2026 only — the sealed "
        "test season, so it must not be used for training/tuning now; "
        "worth revisiting if earlier seasons appear.",
        "- Free-tier APIs (e.g. RapidAPI Cricket API, 50 requests/day, "
        "pitch position/length fields from Feb 2022; Crawlora free "
        "credits for Cricinfo/Cricbuzz commentary): rate-limited and "
        "terms restrict redistribution.",
        "",
        "## Limitations",
        "",
        "- One validation season (74 matches); bootstrap intervals are "
        "the honest uncertainty, and small enrichment effects may be "
        "indistinguishable from noise at this sample size.",
        "- Weather features approximate unknown start times with a "
        "19:30 local anchor and use reanalysis rather than stadium "
        "observations or forecasts; afternoon matches are "
        "mis-anchored, and second-innings dew is proxied, not measured.",
        "- Tracking tendencies are only as good as Cricinfo's "
        "descriptive labels and their era coverage; line/length "
        "tendencies are thin before 2014.",
        f"- Runtime: {outcome['runtime_seconds']:.0f}s for the ablation "
        f"training on this machine (torch {outcome['torch_version']}, "
        f"{outcome['torch_threads']} threads), excluding weather fetch.",
        "",
    ]
    return "\n".join(lines)


def train_enrichment_ablation_from_parquet(
    data_dir: str | Path = "data/processed",
    weather_hourly_path: str | Path | None = None,
    weather_source_note: str = "",
    tracking_path: str | Path | None = "data/raw/ari/cricinfo_tracking.csv",
    output_dir: str | Path = "artifacts/milestone-6",
    report_path: str | Path = "reports/milestone-6-weather-tracking.md",
    venue_reference_path: str | Path = "data/reference/venues.csv",
    threads: int | None = 2,
) -> dict:
    """Load local tables, run ablations, write artifacts + report."""
    from cricket_predictor.models.neural import _require_torch

    torch = _require_torch()
    data = Path(data_dir)
    features = (
        pl.scan_parquet(data / "features.parquet")
        .filter((pl.col("season_start_year") <= 2025) & (~pl.col("is_super_over")))
        .collect()
    )
    matches = pl.read_parquet(data / "matches.parquet")

    match_weather = None
    weather_summary = None
    if weather_hourly_path is not None and Path(weather_hourly_path).is_file():
        venues = load_venue_reference(venue_reference_path)
        hourly = pl.read_parquet(weather_hourly_path)
        match_weather = build_match_weather(matches, hourly, venues)
        weather_summary = weather_coverage(match_weather)

    tracking = None
    tracking_audit = None
    if tracking_path is not None and Path(tracking_path).is_file():
        tracking = load_tracking(tracking_path, match_ids=features["match_id"].unique().to_list())
        tracking_audit = audit_tracking(features, tracking)

    if match_weather is None and tracking is None:
        raise ValueError(
            "No enrichment data available: fetch weather first "
            "(fetch-weather) and/or place cricinfo_tracking.csv at "
            f"{tracking_path}"
        )

    outcome = run_enrichment_ablation(
        features,
        match_weather,
        tracking,
        threads=threads,
    )

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    validation = outcome["validation_frame"]
    prediction_frame = validation.select(
        ["delivery_id", "match_id", "match_date", "label_outcome_class", "label_runs_total"]
    )
    entries = dict(outcome["variants"])
    if outcome["combined"] is not None:
        entries["weather_tracking"] = outcome["combined"]
    for name, entry in entries.items():
        proba = entry["neural"]["predictions"]
        assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-6)
        for i, outcome_class in enumerate(OUTCOME_CLASSES):
            prediction_frame = prediction_frame.with_columns(
                pl.Series(f"m6_{name}_p_{outcome_class}", proba[:, i])
            )
        for checkpoint_name, state in entry["neural"]["checkpoints"].items():
            torch.save(state, output / f"{name}_{checkpoint_name}.pt")
        if "logistic" in entry:
            proba = entry["logistic"]["predictions"]
            for i, outcome_class in enumerate(OUTCOME_CLASSES):
                prediction_frame = prediction_frame.with_columns(
                    pl.Series(f"m6_logistic_{name}_p_{outcome_class}", proba[:, i])
                )
    prediction_frame.write_parquet(output / "validation_predictions.parquet")
    if match_weather is not None:
        match_weather.write_parquet(output / "match_weather.parquet")

    def strip(entry: dict) -> dict:
        result = {
            "extra_feature_columns": entry["extra_feature_columns"],
            "gate": entry["gate"],
            "neural": {
                key: entry["neural"][key]
                for key in (
                    "metrics",
                    "metrics_raw",
                    "selected_epochs",
                    "inner_runs",
                    "final_runs",
                    "bootstrap_vs_milestone4",
                )
            },
        }
        if "logistic" in entry:
            result["logistic"] = {
                "metrics": entry["logistic"]["metrics"],
                "bootstrap_vs_reference": entry["logistic"]["bootstrap_vs_reference"],
                "reference_name": entry["logistic"]["reference_name"],
            }
        return result

    summary = {
        "reference_name": outcome["reference_name"],
        "reference_metrics": {
            k: v for k, v in outcome["reference_metrics"].items() if k != "calibration_by_class"
        },
        "validation_rows": outcome["validation_rows"],
        "validation_matches": outcome["validation_matches"],
        "variants": {name: strip(entry) for name, entry in outcome["variants"].items()},
        "combined": strip(outcome["combined"]) if outcome["combined"] else None,
        "weather_summary": weather_summary,
        "tracking_audit": tracking_audit,
        "runtime_seconds": outcome["runtime_seconds"],
        "torch_version": outcome["torch_version"],
        "torch_threads": outcome["torch_threads"],
    }
    (output / "metrics.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=str) + "\n"
    )
    report = Path(report_path)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(
        render_enrichment_report(outcome, weather_summary, tracking_audit, weather_source_note)
    )
    summary["report_path"] = str(report)
    summary["output_dir"] = str(output)
    return summary
