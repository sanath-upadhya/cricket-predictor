import { useMutation, useQuery } from "@tanstack/react-query";
import { useMemo, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  fetchMetadata,
  fetchModelReport,
  num,
  pct,
  predictNextBall,
  simulate,
  type Metadata,
  type NextBallResult,
  type SimulateResult,
} from "./api";

type Screen = "matchup" | "simulator" | "report";

const OUTCOME_LABELS: Record<string, string> = {
  "0": "Dot",
  "1": "1",
  "2": "2",
  "3": "3",
  "4": "Four",
  "5": "5",
  "6": "Six",
  wicket: "Wicket",
  wide: "Wide",
  no_ball: "No-ball",
};

function currentTeams(metadata: Metadata) {
  const latest = metadata.teams[0]?.last_season;
  return metadata.teams.filter((t) => t.last_season === latest);
}

function Field(props: { label: string; children: React.ReactNode }) {
  return (
    <label className="field">
      <span>{props.label}</span>
      {props.children}
    </label>
  );
}

function PlayerSelect(props: {
  metadata: Metadata;
  value: string;
  onChange: (id: string) => void;
  kind: "batter" | "bowler" | "any";
}) {
  const [filter, setFilter] = useState("");
  const players = useMemo(() => {
    const pool = props.metadata.players.filter((p) =>
      props.kind === "batter"
        ? p.balls_faced >= 100
        : props.kind === "bowler"
          ? p.balls_bowled >= 100
          : true,
    );
    const needle = filter.trim().toLowerCase();
    const matched = needle
      ? pool.filter((p) => p.name.toLowerCase().includes(needle))
      : pool;
    const selected = props.metadata.players.find((p) => p.player_id === props.value);
    const list = matched.slice(0, 200);
    if (selected && !list.some((p) => p.player_id === selected.player_id)) {
      list.unshift(selected);
    }
    return list;
  }, [props.metadata, props.kind, props.value, filter]);
  return (
    <span className="player-select">
      <input
        type="search"
        placeholder="Filter players…"
        value={filter}
        onChange={(e) => setFilter(e.target.value)}
        aria-label="Filter players"
      />
      <select value={props.value} onChange={(e) => props.onChange(e.target.value)}>
        {players.map((p) => (
          <option key={p.player_id} value={p.player_id}>
            {p.name}
          </option>
        ))}
      </select>
    </span>
  );
}

function TeamVenueFields(props: {
  metadata: Metadata;
  battingTeam: string;
  bowlingTeam: string;
  venueId: string;
  setBattingTeam: (v: string) => void;
  setBowlingTeam: (v: string) => void;
  setVenueId: (v: string) => void;
}) {
  const teams = currentTeams(props.metadata);
  return (
    <>
      <Field label="Batting team">
        <select
          value={props.battingTeam}
          onChange={(e) => props.setBattingTeam(e.target.value)}
        >
          {teams.map((t) => (
            <option key={t.name}>{t.name}</option>
          ))}
        </select>
      </Field>
      <Field label="Bowling team">
        <select
          value={props.bowlingTeam}
          onChange={(e) => props.setBowlingTeam(e.target.value)}
        >
          {teams.map((t) => (
            <option key={t.name}>{t.name}</option>
          ))}
        </select>
      </Field>
      <Field label="Venue">
        <select value={props.venueId} onChange={(e) => props.setVenueId(e.target.value)}>
          {props.metadata.venues.map((v) => (
            <option key={v.venue_id} value={v.venue_id}>
              {v.name}
              {v.city ? `, ${v.city}` : ""}
            </option>
          ))}
        </select>
      </Field>
    </>
  );
}

function StateFields(props: {
  innings: number;
  setInnings: (v: number) => void;
  over: number;
  setOver: (v: number) => void;
  ball: number;
  setBall: (v: number) => void;
  score: number;
  setScore: (v: number) => void;
  wickets: number;
  setWickets: (v: number) => void;
  target: number;
  setTarget: (v: number) => void;
}) {
  const number = (
    value: number,
    set: (v: number) => void,
    min: number,
    max: number,
  ) => (
    <input
      type="number"
      value={value}
      min={min}
      max={max}
      onChange={(e) => set(Number(e.target.value))}
    />
  );
  return (
    <>
      <Field label="Innings">
        <select
          value={props.innings}
          onChange={(e) => props.setInnings(Number(e.target.value))}
        >
          <option value={1}>1st innings</option>
          <option value={2}>Chase</option>
        </select>
      </Field>
      <Field label="Over (0–19)">{number(props.over, props.setOver, 0, 19)}</Field>
      <Field label="Ball in over (0–5)">{number(props.ball, props.setBall, 0, 5)}</Field>
      <Field label="Score">{number(props.score, props.setScore, 0, 400)}</Field>
      <Field label="Wickets lost">{number(props.wickets, props.setWickets, 0, 9)}</Field>
      {props.innings === 2 && (
        <Field label="Target">{number(props.target, props.setTarget, 1, 450)}</Field>
      )}
    </>
  );
}

function useDefaults(metadata: Metadata) {
  const teams = currentTeams(metadata);
  const batting = teams[0];
  const bowling = teams[1] ?? teams[0];
  const batters = [...metadata.players]
    .filter((p) => p.balls_faced >= 500)
    .slice(0, 5);
  const bowlers = [...metadata.players]
    .filter((p) => p.balls_bowled >= 500)
    .slice(0, 5);
  const venue =
    metadata.venues.find((v) => v.name.includes("Wankhede")) ?? metadata.venues[0];
  return { batting, bowling, batters, bowlers, venue };
}

function MatchupLab({ metadata }: { metadata: Metadata }) {
  const defaults = useMemo(() => useDefaults(metadata), [metadata]);
  const [battingTeam, setBattingTeam] = useState(defaults.batting.name);
  const [bowlingTeam, setBowlingTeam] = useState(defaults.bowling.name);
  const [venueId, setVenueId] = useState(defaults.venue.venue_id);
  const [striker, setStriker] = useState(defaults.batters[0].player_id);
  const [nonStriker, setNonStriker] = useState(defaults.batters[1].player_id);
  const [bowler, setBowler] = useState(defaults.bowlers[0].player_id);
  const [innings, setInnings] = useState(1);
  const [over, setOver] = useState(6);
  const [ball, setBall] = useState(0);
  const [score, setScore] = useState(58);
  const [wickets, setWickets] = useState(1);
  const [target, setTarget] = useState(181);
  const [strikerRuns, setStrikerRuns] = useState(34);
  const [strikerBalls, setStrikerBalls] = useState(21);

  const mutation = useMutation<NextBallResult, Error, void>({
    mutationFn: () =>
      predictNextBall({
        batting_team: battingTeam,
        bowling_team: bowlingTeam,
        striker_id: striker,
        non_striker_id: nonStriker,
        bowler_id: bowler,
        venue_id: venueId,
        innings_number: innings,
        over,
        ball_in_over: ball,
        score,
        wickets,
        target_runs: innings === 2 ? target : null,
        striker_runs: strikerRuns,
        striker_balls: strikerBalls,
      }),
  });
  const result = mutation.data;
  const chart = result?.distribution.map((d) => ({
    outcome: OUTCOME_LABELS[d.outcome] ?? d.outcome,
    probability: d.probability * 100,
    key: d.outcome,
  }));

  return (
    <section>
      <h2>Matchup Lab</h2>
      <p className="lede">
        Next-ball outcome distribution for a batter–bowler matchup in a match
        state. Player form and career snapshots are as of the end of IPL 2025.
      </p>
      <div className="grid">
        <div className="card form">
          <TeamVenueFields
            metadata={metadata}
            battingTeam={battingTeam}
            bowlingTeam={bowlingTeam}
            venueId={venueId}
            setBattingTeam={setBattingTeam}
            setBowlingTeam={setBowlingTeam}
            setVenueId={setVenueId}
          />
          <Field label="Striker">
            <PlayerSelect metadata={metadata} value={striker} onChange={setStriker} kind="batter" />
          </Field>
          <Field label="Non-striker">
            <PlayerSelect metadata={metadata} value={nonStriker} onChange={setNonStriker} kind="batter" />
          </Field>
          <Field label="Bowler">
            <PlayerSelect metadata={metadata} value={bowler} onChange={setBowler} kind="bowler" />
          </Field>
          <StateFields
            innings={innings} setInnings={setInnings}
            over={over} setOver={setOver}
            ball={ball} setBall={setBall}
            score={score} setScore={setScore}
            wickets={wickets} setWickets={setWickets}
            target={target} setTarget={setTarget}
          />
          <Field label="Striker runs">
            <input type="number" value={strikerRuns} min={0} max={300}
              onChange={(e) => setStrikerRuns(Number(e.target.value))} />
          </Field>
          <Field label="Striker balls faced">
            <input type="number" value={strikerBalls} min={0} max={140}
              onChange={(e) => setStrikerBalls(Number(e.target.value))} />
          </Field>
          <button className="primary" onClick={() => mutation.mutate()} disabled={mutation.isPending}>
            {mutation.isPending ? "Predicting…" : "Predict next ball"}
          </button>
          {mutation.isError && <p className="error">{mutation.error.message}</p>}
        </div>
        <div className="card">
          {result ? (
            <>
              <div className="stats">
                <div><span>Expected runs</span><strong>{num(result.expected_runs, 2)}</strong></div>
                <div><span>Wicket</span><strong>{pct(result.wicket_probability)}</strong></div>
                <div><span>Boundary</span><strong>{pct(result.boundary_probability)}</strong></div>
              </div>
              <ResponsiveContainer width="100%" height={320}>
                <BarChart data={chart} margin={{ top: 8, right: 8, bottom: 8, left: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="outcome" interval={0} angle={-25} textAnchor="end" height={50} />
                  <YAxis unit="%" />
                  <Tooltip formatter={(v) => `${Number(v ?? 0).toFixed(1)}%`} />
                  <Bar dataKey="probability" name="Probability">
                    {chart?.map((entry) => (
                      <Cell
                        key={entry.key}
                        fill={entry.key === "wicket" ? "#c0392b" : entry.key === "4" || entry.key === "6" ? "#1e8449" : "#2e6da4"}
                      />
                    ))}
                  </Bar>
                </BarChart>
              </ResponsiveContainer>
              {result.warnings.map((w) => (
                <p key={w} className="note">{w}</p>
              ))}
            </>
          ) : (
            <p className="note">Choose a matchup and predict. The full distribution is the answer — not a single guessed outcome.</p>
          )}
        </div>
      </div>
    </section>
  );
}

function Simulator({ metadata }: { metadata: Metadata }) {
  const defaults = useMemo(() => useDefaults(metadata), [metadata]);
  const [battingTeam, setBattingTeam] = useState(defaults.batting.name);
  const [bowlingTeam, setBowlingTeam] = useState(defaults.bowling.name);
  const [venueId, setVenueId] = useState(defaults.venue.venue_id);
  const [innings, setInnings] = useState(2);
  const [over, setOver] = useState(10);
  const [ball, setBall] = useState(0);
  const [score, setScore] = useState(92);
  const [wickets, setWickets] = useState(2);
  const [target, setTarget] = useState(181);
  const [nSims, setNSims] = useState(metadata.default_sims);

  const battingSquad = metadata.teams.find((t) => t.name === battingTeam)?.squad ?? [];
  const bowlingSquad = metadata.teams.find((t) => t.name === bowlingTeam)?.squad ?? [];
  // Bowling pool: squad members with a real bowling record, top six.
  const bowlingPool = useMemo(() => {
    const byId = new Map(metadata.players.map((p) => [p.player_id, p]));
    return [...bowlingSquad]
      .sort((a, b) => (byId.get(b.player_id)?.balls_bowled ?? 0) - (byId.get(a.player_id)?.balls_bowled ?? 0))
      .slice(0, 6)
      .map((p) => p.player_id);
  }, [metadata, bowlingSquad]);

  const mutation = useMutation<SimulateResult, Error, void>({
    mutationFn: () =>
      simulate({
        batting_team: battingTeam,
        bowling_team: bowlingTeam,
        batting_order: battingSquad.slice(0, 11).map((p) => p.player_id),
        bowling_pool: bowlingPool,
        venue_id: venueId,
        innings_number: innings,
        over,
        ball_in_over: ball,
        score,
        wickets,
        target_runs: innings === 2 ? target : null,
        striker_id: battingSquad[0]?.player_id,
        non_striker_id: battingSquad[1]?.player_id,
        current_bowler_id: bowlingPool[0],
        n_sims: nSims,
        seed: 42,
      }),
  });
  const result = mutation.data;
  const histogram = result?.final_score_histogram.map((b) => ({
    range: `${b.bin_start}–${b.bin_end - 1}`,
    probability: b.probability * 100,
  }));

  return (
    <section>
      <h2>Match Simulator</h2>
      <p className="lede">
        Monte Carlo simulation of the rest of the innings from a match state,
        using each team&apos;s most recent XI (end of 2025) as the default
        batting order and attack. Results are distributions with intervals.
      </p>
      <div className="grid">
        <div className="card form">
          <TeamVenueFields
            metadata={metadata}
            battingTeam={battingTeam}
            bowlingTeam={bowlingTeam}
            venueId={venueId}
            setBattingTeam={setBattingTeam}
            setBowlingTeam={setBowlingTeam}
            setVenueId={setVenueId}
          />
          <StateFields
            innings={innings} setInnings={setInnings}
            over={over} setOver={setOver}
            ball={ball} setBall={setBall}
            score={score} setScore={setScore}
            wickets={wickets} setWickets={setWickets}
            target={target} setTarget={setTarget}
          />
          <Field label={`Simulations (max ${metadata.max_sims})`}>
            <select value={nSims} onChange={(e) => setNSims(Number(e.target.value))}>
              {[500, 1000, 2000, 5000].map((n) => (
                <option key={n} value={n}>{n.toLocaleString()}</option>
              ))}
            </select>
          </Field>
          <p className="note">
            Batting order: {battingSquad.slice(0, 11).map((p) => p.name).join(", ")}
          </p>
          <button className="primary" onClick={() => mutation.mutate()} disabled={mutation.isPending}>
            {mutation.isPending ? "Simulating…" : "Run simulation"}
          </button>
          {mutation.isError && <p className="error">{mutation.error.message}</p>}
        </div>
        <div className="card">
          {result ? (
            <>
              <div className="stats">
                <div>
                  <span>Median total</span>
                  <strong>{num(result.innings.final_score.median, 0)}</strong>
                </div>
                <div>
                  <span>80% interval</span>
                  <strong>
                    {num(result.innings.final_score.p10, 0)}–{num(result.innings.final_score.p90, 0)}
                  </strong>
                </div>
                {result.innings.chase && (
                  <div>
                    <span>Win / tie / loss</span>
                    <strong>
                      {pct(result.innings.chase.win, 0)} / {pct(result.innings.chase.tie, 0)} /{" "}
                      {pct(result.innings.chase.loss, 0)}
                    </strong>
                  </div>
                )}
                <div>
                  <span>Next over (median runs)</span>
                  <strong>
                    {num(result.next_over.runs.median, 0)} ({num(result.next_over.runs.p10, 0)}–
                    {num(result.next_over.runs.p90, 0)})
                  </strong>
                </div>
              </div>
              <ResponsiveContainer width="100%" height={260}>
                <BarChart data={histogram} margin={{ top: 8, right: 8, bottom: 8, left: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="range" interval={1} angle={-25} textAnchor="end" height={50} />
                  <YAxis unit="%" />
                  <Tooltip formatter={(v) => `${Number(v ?? 0).toFixed(1)}%`} />
                  <Bar dataKey="probability" name="Final total" fill="#2e6da4" />
                </BarChart>
              </ResponsiveContainer>
              <h3>Batters — additional runs</h3>
              <table>
                <thead>
                  <tr><th>Batter</th><th>Median</th><th>80% interval</th><th>P(out)</th><th>P(50)</th></tr>
                </thead>
                <tbody>
                  {result.batters.slice(0, 7).map((b) => (
                    <tr key={b.player_id}>
                      <td>{b.name}</td>
                      <td>{num(b.additional_runs.median, 0)}</td>
                      <td>{num(b.additional_runs.p10, 0)}–{num(b.additional_runs.p90, 0)}</td>
                      <td>{pct(b.dismissal_probability, 0)}</td>
                      <td>{pct(b.prob_50, 0)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <h3>Bowlers — additional wickets</h3>
              <table>
                <thead>
                  <tr><th>Bowler</th><th>Median wkts</th><th>P(≥1)</th><th>P(≥3)</th><th>Median runs</th></tr>
                </thead>
                <tbody>
                  {result.bowlers.map((b) => (
                    <tr key={b.player_id}>
                      <td>{b.name}</td>
                      <td>{num(b.additional_wickets.median, 0)}</td>
                      <td>{pct(b.prob_at_least_1_wicket, 0)}</td>
                      <td>{pct(b.prob_at_least_3_wickets, 0)}</td>
                      <td>{num(b.additional_runs_conceded.median, 0)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              <p className="note">
                {result.n_sims.toLocaleString()} simulations, seed {result.seed}. Intervals
                are 10th–90th percentiles.
              </p>
            </>
          ) : (
            <p className="note">Set a match state and run. A chase shows win/tie/loss probabilities; a first innings shows the total distribution.</p>
          )}
        </div>
      </div>
    </section>
  );
}

function ModelReport() {
  const query = useQuery({ queryKey: ["model-report"], queryFn: fetchModelReport });
  if (query.isPending) return <p>Loading model report…</p>;
  if (query.isError) return <p className="error">{query.error.message}</p>;
  const report = query.data;
  const replay = report.simulator_replay;
  const calibration = report.calibration_by_class.map((c) => ({
    outcome: OUTCOME_LABELS[c.outcome] ?? c.outcome,
    predicted: c.predicted * 100,
    observed: c.observed * 100,
  }));
  return (
    <section>
      <h2>Model Report</h2>
      <p className="lede">{report.model}</p>
      <div className="card">
        <p><strong>Training:</strong> {report.training_window}</p>
        <p><strong>Validation:</strong> {report.validation_window}</p>
        <p><strong>Sealed test:</strong> {report.sealed_test}</p>
        <p><strong>Metric:</strong> {report.primary_metric}</p>
      </div>
      <div className="grid">
        <div className="card">
          <h3>Model ladder (2025 validation)</h3>
          <table>
            <thead><tr><th>Model</th><th>Log loss</th><th>ECE</th></tr></thead>
            <tbody>
              {report.ladder.map((row) => (
                <tr key={row.model}>
                  <td>{row.model}</td>
                  <td>{row.log_loss.toFixed(4)}</td>
                  <td>{row.ece === null ? "—" : row.ece.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="note">
            Served model vs logistic regression: Δ log loss{" "}
            {report.served_model_metrics.bootstrap_vs_logistic.mean_diff.toFixed(4)} (95% CI{" "}
            {report.served_model_metrics.bootstrap_vs_logistic.ci_95
              .map((v) => v.toFixed(4))
              .join(" to ")}
            ). {report.served_model_metrics.bootstrap_vs_logistic.note}
          </p>
          <h3>Simulator replay (2025)</h3>
          <p>{String(replay.protocol)}</p>
          <table>
            <tbody>
              <tr><td>50% interval coverage</td><td>{pct(Number(replay.coverage_50))}</td></tr>
              <tr><td>80% interval coverage</td><td>{pct(Number(replay.coverage_80))}</td></tr>
              <tr><td>95% interval coverage</td><td>{pct(Number(replay.coverage_95))}</td></tr>
              <tr><td>Mean 80% width</td><td>{num(Number(replay.mean_80_width_runs))} runs</td></tr>
              <tr><td>Bias</td><td>{num(Number(replay.bias_runs), 2)} runs</td></tr>
              <tr><td>Chase win log loss</td><td>{num(Number(replay.chase_win_log_loss), 3)}</td></tr>
            </tbody>
          </table>
        </div>
        <div className="card">
          <h3>Calibration by outcome (2025)</h3>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={calibration} margin={{ top: 8, right: 8, bottom: 8, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="outcome" interval={0} angle={-25} textAnchor="end" height={50} />
              <YAxis unit="%" />
              <Tooltip formatter={(v) => `${Number(v ?? 0).toFixed(2)}%`} />
              <Bar dataKey="predicted" name="Predicted" fill="#2e6da4" />
              <Bar dataKey="observed" name="Observed" fill="#95a5a6" />
            </BarChart>
          </ResponsiveContainer>
          <h3>Enrichment ablations</h3>
          <table>
            <thead><tr><th>Enrichment</th><th>Log loss</th><th>Verdict</th></tr></thead>
            <tbody>
              {report.ablations.map((a) => (
                <tr key={a.enrichment}>
                  <td>{a.enrichment}</td>
                  <td>{a.log_loss.toFixed(4)}</td>
                  <td>{a.verdict}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
      <div className="card">
        <h3>Data sources</h3>
        {report.data_sources.map((s) => (
          <p key={s.name}>
            <strong>{s.name}</strong> — {s.licence}. {s.use}
          </p>
        ))}
        <h3>Limitations</h3>
        <ul>
          {report.limitations.map((item) => (
            <li key={item}>{item}</li>
          ))}
        </ul>
      </div>
    </section>
  );
}

export default function App() {
  const [screen, setScreen] = useState<Screen>("matchup");
  const metadataQuery = useQuery({ queryKey: ["metadata"], queryFn: fetchMetadata });
  return (
    <div className="app">
      <header>
        <h1>Cricket Predictor</h1>
        <p>
          Probabilistic IPL predictions — distributions, not certainties.
          {metadataQuery.data && (
            <> Model {metadataQuery.data.model_version}, snapshots {metadataQuery.data.snapshot_as_of}.</>
          )}
        </p>
        <nav>
          {(
            [
              ["matchup", "Matchup Lab"],
              ["simulator", "Match Simulator"],
              ["report", "Model Report"],
            ] as [Screen, string][]
          ).map(([key, label]) => (
            <button
              key={key}
              className={screen === key ? "active" : ""}
              onClick={() => setScreen(key)}
            >
              {label}
            </button>
          ))}
        </nav>
      </header>
      <main>
        {screen === "report" ? (
          <ModelReport />
        ) : metadataQuery.isPending ? (
          <p>Loading players, teams and venues…</p>
        ) : metadataQuery.isError ? (
          <p className="error">
            Could not load metadata: {metadataQuery.error.message}
          </p>
        ) : screen === "matchup" ? (
          <MatchupLab metadata={metadataQuery.data} />
        ) : (
          <Simulator metadata={metadataQuery.data} />
        )}
      </main>
      <footer>
        <p>
          Ball-by-ball data: <a href="https://cricsheet.org">Cricsheet</a> (Open
          Data Commons Attribution License). Personal, non-commercial project.
          Probabilities are model estimates — see the Model Report for held-out
          performance and limitations.
        </p>
      </footer>
    </div>
  );
}
