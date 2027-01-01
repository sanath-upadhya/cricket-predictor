"""Static reference tables for Milestone 14 feature families.

Two committed CSVs under ``data/reference/`` (header comments carry the
attribution/provenance):

- ``venues_physics.csv`` — venue altitude from the Open-Meteo Elevation
  API (Copernicus DEM GLO-90, CC BY 4.0) at city-centroid coordinates.
  Boundary dimensions are deferred: no clean bulk source exists
  (see ``artifacts/milestone-14/audit-attributes/AUDIT.md``).
- ``player_attributes.csv`` — date of birth and bowling style from
  Wikidata structured data (CC0), joined by Cricinfo player ID through
  the Cricsheet People Register (ODC-BY). Batting hand has no clean
  bulk source and is ``unknown`` for every row; bowling style is sparse
  and spin-skewed. The schema is ready for a future curated table.

Both traits are time-invariant (DOB, hand/arm, altitude), so a static
table is point-in-time safe. Unknown players/venues get explicit
``unknown`` categories / known-flags of 0, never silent imputation:
numeric age/altitude values are null when unknown and the model
encoder's train-period median imputation handles them, with the
known-flag alongside.

Loaders return empty tables when the CSVs are absent (e.g. the serving
container, where the bundle metadata carries the same values), so every
consumer degrades to the unknown path instead of failing.
"""

from __future__ import annotations

import csv
import math
import os
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any

UNKNOWN = "unknown"

# Median altitude of located pre-2026 venues in venues_physics.csv is
# ~37 m; the unknown-altitude fill is 0 m with venue_altitude_known=0
# (audit recommendation: modal venue is near sea level, flag carries
# the missingness). venue_altitude_m itself stays null when unknown so
# the encoder median-imputes; sqrt uses the 0 fill.
UNKNOWN_ALTITUDE_M = 0.0


def _reference_dir() -> Path | None:
    candidates: list[Path] = []
    env = os.environ.get("CRICKET_REFERENCE_DIR")
    if env:
        candidates.append(Path(env))
    candidates.append(Path.cwd() / "data" / "reference")
    # Repo layout: src/cricket_predictor/features/reference.py
    candidates.append(Path(__file__).resolve().parents[3] / "data" / "reference")
    for candidate in candidates:
        if (candidate / "venues_physics.csv").is_file() or (
            candidate / "player_attributes.csv"
        ).is_file():
            return candidate
    return None


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="") as handle:
        lines = [line for line in handle if not line.startswith("#")]
    return list(csv.DictReader(lines))


@lru_cache(maxsize=1)
def load_venue_physics() -> dict[str, dict[str, Any]]:
    """venue_id -> {altitude_m, coordinate_precision} (altitude may be None)."""
    directory = _reference_dir()
    if directory is None:
        return {}
    table: dict[str, dict[str, Any]] = {}
    for row in _read_csv(directory / "venues_physics.csv"):
        altitude = row.get("altitude_m") or ""
        table[row["venue_id"]] = {
            "altitude_m": float(altitude) if altitude else None,
            "coordinate_precision": row.get("coordinate_precision") or UNKNOWN,
        }
    return table


@lru_cache(maxsize=1)
def load_player_attributes() -> dict[str, dict[str, Any]]:
    """player_id -> attribute dict (see player_attributes.csv columns)."""
    directory = _reference_dir()
    if directory is None:
        return {}
    table: dict[str, dict[str, Any]] = {}
    for row in _read_csv(directory / "player_attributes.csv"):
        table[row["player_id"]] = {
            "batting_hand": row.get("batting_hand") or UNKNOWN,
            "bowling_arm": row.get("bowling_arm") or UNKNOWN,
            "bowling_type": row.get("bowling_type") or UNKNOWN,
            "bowling_subtype": row.get("bowling_subtype") or UNKNOWN,
            "date_of_birth": row.get("date_of_birth") or "",
            "dob_precision": row.get("dob_precision") or "",
        }
    return table


def venue_physics_features(
    venue_id: str | None,
    table: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """venue_* feature columns for one venue (unknown -> flag 0)."""
    if table is None:
        table = load_venue_physics()
    entry = table.get(venue_id or "")
    altitude = entry["altitude_m"] if entry else None
    precision = entry["coordinate_precision"] if entry else UNKNOWN
    known = altitude is not None
    return {
        "venue_altitude_m": altitude,
        "venue_altitude_sqrt": math.sqrt(max(altitude, 0.0)) / 10.0 if known else 0.0,
        "venue_altitude_known": 1 if known else 0,
        "venue_coord_precision": precision if known else UNKNOWN,
    }


def _parse_dob(entry: dict[str, Any] | None) -> date | None:
    if not entry:
        return None
    raw = entry.get("date_of_birth") or ""
    if not raw:
        return None
    if len(raw) == 4 and raw.isdigit():
        # Year-precision DOB: 1 July of that year (audit convention).
        return date(int(raw), 7, 1)
    try:
        return date.fromisoformat(raw[:10])
    except ValueError:
        return None


def age_features(
    prefix: str,
    player_id: str | None,
    match_date: date | None,
    table: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """age_{prefix}_* columns; null value + known=0 when DOB/date unknown."""
    if table is None:
        table = load_player_attributes()
    dob = _parse_dob(table.get(player_id or ""))
    if dob is None or match_date is None:
        return {
            f"age_{prefix}_years": None,
            f"age_{prefix}_years_sq": None,
            f"age_{prefix}_known": 0,
        }
    age = (match_date - dob).days / 365.25
    if not (10.0 <= age <= 65.0):
        # Implausible age implies a join error; treat as unknown.
        return {
            f"age_{prefix}_years": None,
            f"age_{prefix}_years_sq": None,
            f"age_{prefix}_known": 0,
        }
    return {
        f"age_{prefix}_years": age,
        f"age_{prefix}_years_sq": (age - 28.0) ** 2 / 100.0,
        f"age_{prefix}_known": 1,
    }


def attribute_features(
    striker_id: str | None,
    non_striker_id: str | None,
    bowler_id: str | None,
    match_date: date | None,
    table: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """attr_* + age_* columns for the crease pair and bowler.

    Categorical values use the explicit ``unknown`` category (distinct
    from ``none`` = known non-bowler, which the current source never
    asserts). Interactions are null/``unknown`` unless both sides known.
    """
    if table is None:
        table = load_player_attributes()
    striker = table.get(striker_id or "") or {}
    non_striker = table.get(non_striker_id or "") or {}
    bowler = table.get(bowler_id or "") or {}
    batter_hand = striker.get("batting_hand") or UNKNOWN
    non_striker_hand = non_striker.get("batting_hand") or UNKNOWN
    bowler_arm = bowler.get("bowling_arm") or UNKNOWN
    bowler_type = bowler.get("bowling_type") or UNKNOWN
    bowler_subtype = bowler.get("bowling_subtype") or UNKNOWN

    same_hand: float | None = None
    if batter_hand in ("L", "R") and bowler_arm in ("L", "R"):
        same_hand = 1.0 if batter_hand == bowler_arm else 0.0
    pair_left_right: float | None = None
    if batter_hand in ("L", "R") and non_striker_hand in ("L", "R"):
        pair_left_right = 1.0 if batter_hand != non_striker_hand else 0.0
    hand_x_type = UNKNOWN
    if batter_hand in ("L", "R") and bowler_subtype != UNKNOWN:
        collapsed = bowler_subtype
        if bowler_type == "pace":
            collapsed = "pace"
        elif collapsed in ("other", "fast", "medium_fast", "medium"):
            collapsed = "other_spin" if bowler_type == "spin" else "pace"
        hand_x_type = f"{batter_hand}_{collapsed}"

    features: dict[str, Any] = {
        "attr_batter_batting_hand": batter_hand,
        "attr_non_striker_batting_hand": non_striker_hand,
        "attr_bowler_bowling_arm": bowler_arm,
        "attr_bowler_bowling_type": bowler_type,
        "attr_bowler_bowling_subtype": bowler_subtype,
        "attr_matchup_same_hand": same_hand,
        "attr_matchup_hand_x_type": hand_x_type,
        "attr_pair_left_right": pair_left_right,
    }
    features.update(age_features("batter", striker_id, match_date, table))
    features.update(age_features("non_striker", non_striker_id, match_date, table))
    features.update(age_features("bowler", bowler_id, match_date, table))
    return features
