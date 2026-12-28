export interface Player {
  player_id: string;
  name: string;
  balls_faced: number;
  balls_bowled: number;
  last_seen: string;
}

export interface Venue {
  venue_id: string;
  name: string;
  city: string | null;
}

export interface Team {
  name: string;
  last_season: string;
  last_seen?: string;
  squad: { player_id: string; name: string }[];
}

export interface Competition {
  competition_id: string;
  name: string;
  matches?: number;
  teams: Team[];
  venues: Venue[];
}

export interface Metadata {
  model_version: string;
  snapshot_as_of: string;
  players: Player[];
  venues: Venue[];
  teams: Team[];
  competitions?: Competition[];
  seasons: string[];
  default_sims: number;
  max_sims: number;
}

export interface NextBallResult {
  conditions?: ConditionsSummary | null;
  model_version: string;
  distribution: { outcome: string; probability: number }[];
  expected_runs: number;
  wicket_probability: number;
  boundary_probability: number;
  warnings: string[];
}

export interface Distribution {
  mean: number;
  sd: number;
  p05: number;
  p10: number;
  p25: number;
  median: number;
  p75: number;
  p90: number;
  p95: number;
}

export interface HistogramBin {
  bin_start: number;
  bin_end: number;
  probability: number;
}

export interface SimulateResult {
  model_version: string;
  n_sims: number;
  seed: number;
  innings: {
    n_sims: number;
    final_score: Distribution;
    additional_runs: Distribution;
    final_wickets: Distribution;
    chase?: { win: number; tie: number; loss: number };
    chase_mc?: { win: number; tie: number; loss: number };
    chase_method?: "exact-dp" | "monte-carlo";
    chase_discarded_mass?: number;
    chase_dp_states?: number;
    chase_conditions?: string;
  };
  conditions?: ConditionsSummary | null;
  final_score_histogram: HistogramBin[];
  next_over: {
    runs: Distribution;
    wickets: Distribution;
    runs_histogram: HistogramBin[];
    prob_wicket: number;
  };
  batters: {
    player_id: string;
    name: string;
    additional_runs: Distribution;
    dismissal_probability: number;
    prob_50: number;
    prob_100: number;
  }[];
  bowlers: {
    player_id: string;
    name: string;
    additional_wickets: Distribution;
    prob_at_least_1_wicket: number;
    prob_at_least_3_wickets: number;
    additional_runs_conceded: Distribution;
  }[];
}

export interface ModelReport {
  model_version: string;
  model: string;
  training_window: string;
  validation_window: string;
  sealed_test: string;
  primary_metric: string;
  ladder: { model: string; log_loss: number; ece: number | null }[];
  served_model_metrics: {
    log_loss: number;
    binned_ece: number;
    brier_wicket: number;
    brier_boundary: number;
    expected_runs_rmse: number;
    bootstrap_vs_logistic: { mean_diff: number; ci_95: number[]; note: string };
  };
  calibration_by_class: { outcome: string; predicted: number; observed: number }[];
  simulator_replay: Record<string, number | number[] | string>;
  ablations: {
    enrichment: string;
    log_loss: number;
    delta_vs_served: number;
    ci_95: number[] | null;
    verdict: string;
  }[];
  data_sources: { name: string; licence: string; use: string }[];
  limitations: string[];
  per_competition?: {
    competition_id: string;
    name: string;
    matches: number;
    deliveries: number;
    log_loss: number;
    ece: number;
    phase_log_loss: number | null;
    logistic_log_loss: number | null;
  }[];
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...init,
  });
  if (!response.ok) {
    let detail = `${response.status} ${response.statusText}`;
    try {
      const body = await response.json();
      if (typeof body.detail === "string") detail = body.detail;
      else if (Array.isArray(body.detail))
        detail = body.detail.map((d: { msg?: string }) => d.msg ?? "").join("; ");
    } catch {
      /* keep status text */
    }
    throw new Error(detail);
  }
  return (await response.json()) as T;
}

export const fetchMetadata = () => request<Metadata>("/api/metadata");
export const fetchModelReport = () => request<ModelReport>("/api/model-report");
export const predictNextBall = (body: Record<string, unknown>) =>
  request<NextBallResult>("/api/predict/next-ball", {
    method: "POST",
    body: JSON.stringify(body),
  });
export const simulate = (body: Record<string, unknown>) =>
  request<SimulateResult>("/api/simulate", {
    method: "POST",
    body: JSON.stringify(body),
  });

export const pct = (value: number, digits = 1) =>
  `${(value * 100).toFixed(digits)}%`;
export const num = (value: number, digits = 1) => value.toFixed(digits);

export interface LiveTeam {
  name: string;
  abbreviation: string;
  score: string;
}

export interface ConditionsSummary {
  enabled: boolean;
  method: string;
  balls_observed: number;
  particles: number;
  ess: number;
  scoring_mean: number;
  scoring_interval: [number, number];
  wicket_mean: number;
  wicket_interval: [number, number];
  label: string;
}

export interface LiveMatchSummary {
  id: string;
  competition: string;
  description: string;
  name: string;
  venue: string;
  start_time: string;
  state: string;
  status_text: string;
  format: string;
  competition_id?: string | null;
  is_ipl: boolean;
  teams: LiveTeam[];
  predictions_available: boolean;
  predictions_reason: string;
}

export interface LivePlayer {
  feed_id: string;
  name: string;
  team: string;
  runs: number;
  balls_faced: number;
  bowling_legal_balls: number;
  bowling_runs_conceded: number;
  bowling_wickets: number;
}

export interface LiveMatchDetail extends LiveMatchSummary {
  innings: {
    number: number;
    batting_team: string;
    bowling_team: string;
    score: number;
    wickets: number;
    overs: number | null;
    legal_balls: number;
    target_runs: number | null;
  } | null;
  striker: LivePlayer | null;
  non_striker: LivePlayer | null;
  current_bowler: LivePlayer | null;
  partnership: { runs: number; balls: number };
}

export interface LiveFeedPayload<T> {
  available: boolean;
  feed_delayed?: boolean;
  age_seconds?: number | null;
  source?: string;
  note?: string;
  error?: string;
  data: T | null;
  predictions?: {
    available: boolean;
    reason?: string;
    n_sims?: number;
    next_ball?: NextBallResult;
    simulation?: SimulateResult;
    conditions?: ConditionsSummary | null;
    mapping?: Record<string, string | boolean>;
  };
}

export const fetchLiveMatches = () =>
  request<LiveFeedPayload<LiveMatchSummary[]>>("/api/live/matches");
export const fetchLiveMatch = (id: string) =>
  request<LiveFeedPayload<LiveMatchDetail>>(
    `/api/live/matches/${encodeURIComponent(id)}`,
  );
