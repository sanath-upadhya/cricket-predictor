"""Monte Carlo simulator (Milestone 5).

Vectorised innings state machine plus next-ball predictors (phase
baseline, logistic regression, neural ensemble) and historical replay
evaluation. PyTorch stays optional: the neural predictor imports it
lazily and fails with install instructions if absent.
"""

from cricket_predictor.simulator.engine import (
    EventTable,
    InitialState,
    InningsContext,
    SimulationResult,
    SimulationState,
    batter_summary,
    bowler_summary,
    bowling_schedule,
    innings_summary,
    simulate,
    summarise_distribution,
)
from cricket_predictor.simulator.predictors import (
    FeatureAssembler,
    LogisticPredictor,
    NeuralEnsemblePredictor,
    PhaseBaselinePredictor,
)
from cricket_predictor.simulator.snapshots import (
    PriorSnapshotProvider,
    SnapshotBuilder,
    SnapshotBundle,
    snapshot_provider_as_of,
)

__all__ = [
    "EventTable",
    "FeatureAssembler",
    "InitialState",
    "InningsContext",
    "LogisticPredictor",
    "NeuralEnsemblePredictor",
    "PhaseBaselinePredictor",
    "PriorSnapshotProvider",
    "SimulationResult",
    "SimulationState",
    "SnapshotBuilder",
    "SnapshotBundle",
    "batter_summary",
    "bowler_summary",
    "bowling_schedule",
    "innings_summary",
    "simulate",
    "snapshot_provider_as_of",
    "summarise_distribution",
]
