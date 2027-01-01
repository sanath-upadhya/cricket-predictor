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
  format?: string;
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
  whatif_available?: boolean;
  whatif_formats?: string[];
  formats?: string[];
  odi_weather_enabled?: boolean;
}

export interface WeatherBlock {
  available: boolean;
  source: string;
  attribution?: string;
}

export interface NextBallResult {
  weather?: WeatherBlock;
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

export interface TestMatchResult {
  teams: [string, string];
  win_draw_loss: Record<string, number>;
  innings: {
    innings_number: number;
    batting_team?: string;
    played_probability: number;
    runs?: Distribution;
    wickets?: Distribution;
    declared_probability?: number;
  }[];
  follow_on_probability: number;
  match_legal_balls: Distribution;
  assumptions: string;
}

export interface SimulateResult {
  weather?: WeatherBlock;
  model_version: string;
  format?: string;
  test_match?: TestMatchResult;
  n_sims: number;
  seed: number;
  innings: {
    n_sims: number;
    final_score?: Distribution;
    additional_runs?: Distribution;
    final_wickets?: Distribution;
    chase?: { win: number; tie: number; loss: number };
    chase_mc?: { win: number; tie: number; loss: number };
    chase_method?: "exact-dp" | "monte-carlo";
    chase_discarded_mass?: number;
    chase_dp_states?: number;
    chase_conditions?: string;
  };
  conditions?: ConditionsSummary | null;
  final_score_histogram?: HistogramBin[];
  next_over?: {
    runs: Distribution;
    wickets: Distribution;
    runs_histogram: HistogramBin[];
    prob_wicket: number;
  };
  batters?: {
    player_id: string;
    name: string;
    additional_runs: Distribution;
    dismissal_probability: number;
    prob_50: number;
    prob_100: number;
  }[];
  bowlers?: {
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
  odi?: {
    model: string;
    training_window: string;
    validation_window: string;
    ladder: { model: string; log_loss: number; ece: number | null }[];
    gate: string;
    weather_gate?: string;
    data_sources?: { name: string; licence: string; use: string }[];
    simulator_replay: Record<string, number | number[] | string>;
    particle_filter: string;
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
    limitations: string[];
  };
  test?: {
    model: string;
    training_window: string;
    validation_window: string;
    ladder: { model: string; log_loss: number; ece: number | null }[];
    gate: string;
    weather_gate?: string;
    data_sources?: { name: string; licence: string; use: string }[];
    simulator_replay: Record<string, number | number[] | string>;
    particle_filter: string;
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
    limitations: string[];
  };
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
    weather?: WeatherBlock | null;
    mapping?: Record<string, string | boolean>;
  };
}

export const fetchLiveMatches = () =>
  request<LiveFeedPayload<LiveMatchSummary[]>>("/api/live/matches");
export const fetchLiveMatch = (id: string) =>
  request<LiveFeedPayload<LiveMatchDetail>>(
    `/api/live/matches/${encodeURIComponent(id)}`,
  );

export interface WhatIfMatchSummary {
  match_id: string;
  competition: string;
  format?: string;
  date: string;
  season: string;
  event: string | null;
  venue: string | null;
  team1: string;
  team2: string;
  winner: string | null;
  outcome_result: string | null;
  outcome_by_runs: number | null;
  outcome_by_wickets: number | null;
  eligible: boolean;
  innings: {
    number: number;
    batting_team: string;
    total: number;
    wickets: number;
    legal_balls: number;
    target: number | null;
  }[];
}

export interface WhatIfMatchDetail extends WhatIfMatchSummary {
  toss_winner: string | null;
  toss_decision: string | null;
  innings_detail: {
    number: number;
    batting_team: string;
    bowling_team: string;
    total: number;
    wickets: number;
    legal_balls: number;
    target: number | null;
    deliveries: {
      index: number;
      over: number;
      legal_balls_after: number;
      striker: string;
      striker_id: string;
      bowler: string;
      bowler_id: string;
      runs_batter: number;
      runs_total: number;
      is_wide: boolean;
      is_no_ball: boolean;
      wicket: boolean;
      dismissal: string | null;
      score_after: number;
      wickets_after: number;
    }[];
    overs: {
      over: number;
      runs: number;
      wickets: number;
      score_after: number;
      wickets_after: number;
    }[];
    batting_order: { player_id: string; name: string }[];
    bowling_pool: { player_id: string; name: string }[];
    batter_scores: {
      player_id: string;
      name: string;
      runs: number;
      balls: number;
      out: boolean;
    }[];
  }[];
}

export type WhatIfEdit = Record<string, unknown> & { type: string };

export interface WhatIfParseResult {
  parsed: boolean;
  message?: string;
  examples?: string[];
  edit?: WhatIfEdit;
  description?: string;
  innings?: number;
  branch_index?: number;
}

export interface WhatIfBranchSummary {
  total: Distribution;
  wickets: Distribution;
  innings1_total?: Distribution;
  win_probability?: Record<string, number>;
}

export interface WhatIfResult {
  match_id: string;
  competition: string;
  format?: string;
  date: string;
  innings: number;
  branch_index: number;
  branch_state: {
    score: number;
    wickets: number;
    legal_balls: number;
    striker: string;
    non_striker: string;
    next_delivery: {
      striker: string;
      bowler: string;
      bowler_id: string;
      runs_batter: number;
      runs_total: number;
    } | null;
  };
  edit: WhatIfEdit & { description: string };
  n_sims: number;
  seed: number;
  common_random_numbers: boolean;
  chase_method: "exact-dp" | "monte-carlo";
  dp: {
    discarded_mass: number[];
    states: number[];
    conditions: string;
    note: string;
  } | null;
  conditions: {
    enabled: boolean;
    balls_observed: number;
    label?: string;
    note: string;
  };
  weather?: WeatherBlock | null;
  unedited: WhatIfBranchSummary;
  edited: WhatIfBranchSummary;
  delta: {
    total_runs: Distribution;
    probability_edited_total_higher: number;
    probability_edited_total_equal: number;
    win_probability?: {
      team: string;
      mean_change: number;
      standard_error: number;
      ci95: [number, number];
      probability_result_flips: number;
    };
  };
  actual: {
    winner: string | null;
    outcome_result: string | null;
    outcome_by_runs: number | null;
    outcome_by_wickets: number | null;
    innings: {
      number: number;
      batting_team: string;
      total: number;
      wickets: number;
      target: number | null;
    }[];
  };
  assumptions: string[];
}

export const fetchWhatIfMatches = (params: Record<string, string>) => {
  const query = new URLSearchParams(params).toString();
  return request<{ total: number; limit: number; offset: number; matches: WhatIfMatchSummary[] }>(
    `/api/whatif/matches${query ? `?${query}` : ""}`,
  );
};
export const fetchWhatIfMatch = (id: string) =>
  request<WhatIfMatchDetail>(`/api/whatif/matches/${encodeURIComponent(id)}`);
export const parseWhatIf = (body: Record<string, unknown>) =>
  request<WhatIfParseResult>("/api/whatif/parse", {
    method: "POST",
    body: JSON.stringify(body),
  });
export const simulateWhatIf = (body: Record<string, unknown>) =>
  request<WhatIfResult>("/api/whatif/simulate", {
    method: "POST",
    body: JSON.stringify(body),
  });
