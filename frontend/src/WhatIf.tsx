import { useMutation, useQuery } from "@tanstack/react-query";
import { useEffect, useMemo, useState } from "react";
import {
  fetchWhatIfMatch,
  fetchWhatIfMatches,
  num,
  parseWhatIf,
  pct,
  simulateWhatIf,
  type Metadata,
  type WhatIfEdit,
  type WhatIfResult,
} from "./api";

function Field(props: { label: string; hint?: string; children: React.ReactNode }) {
  return (
    <label className="field">
      <span>
        {props.label}
        {props.hint && <small className="hint"> {props.hint}</small>}
      </span>
      {props.children}
    </label>
  );
}

const EDIT_TYPES: { value: string; label: string }[] = [
  { value: "dismiss_batter_at_score", label: "Batter dismissed on a score" },
  { value: "dismiss_batter", label: "Batter dismissed at branch point" },
  { value: "flip_outcome", label: "Flip branch delivery (boundary ↔ dot)" },
  { value: "change_target", label: "Change target (chase)" },
  { value: "swap_batting_order", label: "Swap batting-order positions" },
  { value: "change_bowler_over", label: "Change bowler for an over" },
];

function ResultView(props: { result: WhatIfResult }) {
  const r = props.result;
  const teams = Object.keys(r.unedited.win_probability ?? {}).filter((t) => t !== "tie");
  const actualText = r.actual.winner
    ? `${r.actual.winner} won${
        r.actual.outcome_by_runs
          ? ` by ${r.actual.outcome_by_runs} runs`
          : r.actual.outcome_by_wickets
            ? ` by ${r.actual.outcome_by_wickets} wickets`
            : ""
      }`
    : r.actual.outcome_result === "tie"
      ? "Match tied"
      : "No result";
  return (
    <div className="card">
      <h3>
        {r.edit.description}: {teams[0]} win chance{" "}
        {pct(r.unedited.win_probability?.[teams[0]] ?? 0)} →{" "}
        {pct(r.edited.win_probability?.[teams[0]] ?? 0)}
      </h3>
      <p className="caption">
        Branch: innings {r.innings}, {r.branch_state.score}/{r.branch_state.wickets} after{" "}
        {r.branch_state.legal_balls} legal balls ({r.branch_state.striker} and{" "}
        {r.branch_state.non_striker} at the crease). Actual result: {actualText} (
        {r.actual.innings
          .map((inn) => `${inn.batting_team} ${inn.total}/${inn.wickets}`)
          .join("; ")}
        ). {r.n_sims.toLocaleString()} paired simulations with common random numbers
        {r.chase_method === "exact-dp"
          ? "; headline win probabilities by exact DP (last-12-balls endgame)"
          : ""}
        .
      </p>
      <table>
        <thead>
          <tr>
            <th></th>
            <th>Unedited branch</th>
            <th>Edited branch</th>
            <th>Paired change</th>
          </tr>
        </thead>
        <tbody>
          {teams.map((team) => (
            <tr key={team}>
              <td>{team} win</td>
              <td>{pct(r.unedited.win_probability?.[team] ?? 0)}</td>
              <td>{pct(r.edited.win_probability?.[team] ?? 0)}</td>
              <td>
                {r.delta.win_probability?.team === team
                  ? `${r.delta.win_probability.mean_change >= 0 ? "+" : ""}${pct(
                      r.delta.win_probability.mean_change,
                    )} (95% CI ${pct(r.delta.win_probability.ci95[0])} to ${pct(
                      r.delta.win_probability.ci95[1],
                    )})`
                  : "—"}
              </td>
            </tr>
          ))}
          <tr>
            <td>Tie</td>
            <td>{pct(r.unedited.win_probability?.tie ?? 0)}</td>
            <td>{pct(r.edited.win_probability?.tie ?? 0)}</td>
            <td>—</td>
          </tr>
          <tr>
            <td>
              {r.innings === 1 ? "First-innings total" : "Chase total"} (median, 80% interval)
            </td>
            <td>
              {num(r.unedited.total.median, 0)} ({num(r.unedited.total.p10, 0)}–
              {num(r.unedited.total.p90, 0)})
            </td>
            <td>
              {num(r.edited.total.median, 0)} ({num(r.edited.total.p10, 0)}–
              {num(r.edited.total.p90, 0)})
            </td>
            <td>
              median {num(r.delta.total_runs.median, 0)} runs (
              {num(r.delta.total_runs.p10, 0)} to {num(r.delta.total_runs.p90, 0)})
            </td>
          </tr>
        </tbody>
      </table>
      <p className="caption">
        The edited total finished higher in {pct(r.delta.probability_edited_total_higher, 0)}{" "}
        of paired simulations
        {r.delta.win_probability
          ? `; the match result flipped in ${pct(
              r.delta.win_probability.probability_result_flips,
              0,
            )} of pairs`
          : ""}
        . Conditions: {r.conditions.note}
        {r.conditions.enabled && r.conditions.label ? ` ${r.conditions.label}.` : ""}
      </p>
      <details className="help">
        <summary>Assumptions — read before quoting this</summary>
        <ul>
          {r.assumptions.map((note) => (
            <li key={note}>{note}</li>
          ))}
        </ul>
      </details>
    </div>
  );
}

export default function WhatIf(props: { metadata: Metadata }) {
  const params = useMemo(() => new URLSearchParams(window.location.search), []);
  const stored = useMemo(() => {
    try {
      const raw = window.sessionStorage.getItem("cp_whatif_state");
      return raw ? (JSON.parse(raw) as Record<string, string>) : {};
    } catch {
      return {};
    }
  }, []);
  const [format, setFormat] = useState(
    params.get("whatif_format") ?? stored.whatif_format ?? "T20",
  );
  const [competition, setCompetition] = useState(
    params.get("whatif_competition") ?? stored.whatif_competition ?? "",
  );
  const [year, setYear] = useState(params.get("whatif_year") ?? stored.whatif_year ?? "");
  const [query, setQuery] = useState(params.get("whatif_q") ?? stored.whatif_q ?? "");
  const [matchId, setMatchId] = useState(
    params.get("whatif_match") ?? stored.whatif_match ?? "",
  );
  const [innings, setInnings] = useState(1);
  const [branchIndex, setBranchIndex] = useState(60);
  const [text, setText] = useState("");
  const [editType, setEditType] = useState("dismiss_batter_at_score");
  const [playerId, setPlayerId] = useState("");
  const [otherPlayerId, setOtherPlayerId] = useState("");
  const [score, setScore] = useState(20);
  const [target, setTarget] = useState(180);
  const [toRuns, setToRuns] = useState(0);
  const [over, setOver] = useState(18);
  const [nSims, setNSims] = useState(2000);

  const whatifFormats = props.metadata.whatif_formats ?? ["T20"];
  const competitions = (props.metadata.competitions ?? []).filter(
    (c) => (c.format ?? "T20") === format,
  );
  const searchParams: Record<string, string> = { limit: "30", format };
  if (competition) searchParams.competition = competition;
  if (year) searchParams.year = year;
  if (query.trim()) searchParams.q = query.trim();
  const list = useQuery({
    queryKey: ["whatif-matches", searchParams],
    queryFn: () => fetchWhatIfMatches(searchParams),
    enabled: props.metadata.whatif_available !== false,
  });
  const detail = useQuery({
    queryKey: ["whatif-match", matchId],
    queryFn: () => fetchWhatIfMatch(matchId),
    enabled: Boolean(matchId) && props.metadata.whatif_available !== false,
  });
  const parse = useMutation({
    mutationFn: () =>
      parseWhatIf({ match_id: matchId, innings, branch_index: branchIndex, text }),
  });
  const run = useMutation({
    mutationFn: (edit: WhatIfEdit) =>
      simulateWhatIf({
        match_id: matchId,
        innings,
        branch_index: branchIndex,
        edit,
        n_sims: nSims,
        seed: 20261228,
      }),
  });

  const inningsDetail = detail.data?.innings_detail.find((inn) => inn.number === innings);
  const deliveries = inningsDetail?.deliveries ?? [];
  const branchDelivery = deliveries[branchIndex];
  const before = branchIndex > 0 ? deliveries[branchIndex - 1] : undefined;

  useEffect(() => {
    if (deliveries.length && branchIndex >= deliveries.length) {
      setBranchIndex(Math.max(0, deliveries.length - 1));
    }
  }, [deliveries.length, branchIndex]);

  useEffect(() => {
    try {
      window.sessionStorage.setItem(
        "cp_whatif_state",
        JSON.stringify({
          whatif_match: matchId,
          whatif_format: format,
          whatif_competition: competition,
          whatif_year: year,
          whatif_q: query,
        }),
      );
    } catch {
      /* ignore storage errors */
    }
    if (window.location.search !== "?screen=whatif") {
      window.history.replaceState(null, "", "?screen=whatif");
    }
  }, [matchId, format, competition, year, query]);

  if (props.metadata.whatif_available === false) {
    return (
      <section>
        <h2>What-If Simulator</h2>
        <div className="card">
          <p>
            What-if history is not in the currently deployed serving bundle (it ships in
            bundle format v4 for T20, v5 for ODI). The rest of the app is unaffected;
            this screen lights up after the bundle swap described in DEPLOYMENT.md.
          </p>
        </div>
      </section>
    );
  }

  const structuredEdit = (): WhatIfEdit => {
    switch (editType) {
      case "dismiss_batter_at_score":
        return { type: editType, player_id: playerId || inningsDetail?.batting_order[0]?.player_id, score };
      case "dismiss_batter":
        return { type: editType, player_id: playerId || undefined };
      case "flip_outcome":
        return { type: editType, to_runs: toRuns };
      case "change_target":
        return { type: editType, target_runs: target };
      case "swap_batting_order":
        return { type: editType, player_id: playerId, other_player_id: otherPlayerId };
      case "change_bowler_over":
        return { type: editType, over, bowler_id: playerId };
      default:
        return { type: editType };
    }
  };

  return (
    <section>
      <h2>What-If Simulator</h2>
      <p className="caption">
        Pick a historical men's T20 or ODI/List A match, branch at a delivery, change one thing, and
        simulate the rest thousands of times against the unedited branch (same random
        streams, so the difference is the edit, not simulation noise). Distributions,
        not certainties — a model counterfactual, not causal proof.
      </p>

      <div className="card">
        <h3>1. Find a match</h3>
        <div className="whatif-filters">
          {whatifFormats.length > 1 && (
            <Field label="Format">
              <select
                value={format}
                onChange={(e) => {
                  setFormat(e.target.value);
                  setCompetition("");
                  setMatchId("");
                  // 50-over paired branches are ~4x the T20 cost.
                  setNSims(e.target.value === "ODI" ? 500 : 2000);
                }}
              >
                {whatifFormats.map((f) => (
                  <option key={f} value={f}>
                    {f === "ODI" ? "Men's ODI / List A (50 overs)" : "Men's T20"}
                  </option>
                ))}
              </select>
            </Field>
          )}
          <Field label="Competition">
            <select value={competition} onChange={(e) => setCompetition(e.target.value)}>
              <option value="">All competitions</option>
              {competitions.map((c) => (
                <option key={c.competition_id} value={c.competition_id}>
                  {c.name}
                </option>
              ))}
            </select>
          </Field>
          <Field label="Year">
            <input
              type="number"
              min={2005}
              max={2025}
              value={year}
              onChange={(e) => setYear(e.target.value)}
              placeholder="e.g. 2024"
            />
          </Field>
          <Field label="Team or player search">
            <input
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="e.g. Mumbai or Kohli"
            />
          </Field>
        </div>
        {list.isPending ? (
          <p className="loading">Loading matches…</p>
        ) : list.isError ? (
          <div className="error-box" role="alert">
            <p>{list.error.message}</p>
            <button type="button" onClick={() => list.refetch()}>
              Try again
            </button>
          </div>
        ) : (
          <>
            <p className="caption">
              {list.data.total.toLocaleString()} eligible matches (two full{" "}
              {format === "ODI" ? "50-over" : "20-over"} innings with an unrevised
              target, pre-2026; rain-shortened/DLS matches excluded), newest first.
            </p>
            <ul className="match-list">
              {list.data.matches.map((match) => {
                const isSelected = match.match_id === matchId;
                return (
                  <li key={match.match_id}>
                    <button
                      type="button"
                      className={`match-item${isSelected ? " active" : ""}`}
                      onClick={() => {
                        setMatchId(match.match_id);
                        setInnings(1);
                        setBranchIndex(60);
                        run.reset();
                        parse.reset();
                      }}
                    >
                      <span className="match-item-main">
                        <span className="match-date">{match.date}</span>
                        <span className="match-teams">
                          {match.team1} v {match.team2}
                        </span>
                      </span>
                      <span className="match-item-meta">
                        {match.innings.length > 0 && (
                          <span>
                            {match.innings
                              .map((inn) => `${inn.batting_team} ${inn.total}/${inn.wickets}`)
                              .join(" · ")}
                          </span>
                        )}
                        {match.winner && <strong>{match.winner} won</strong>}
                        {isSelected && <span className="match-selected-pill">Selected</span>}
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          </>
        )}
      </div>

      {matchId && detail.isPending && <p className="loading">Loading match…</p>}
      {matchId && detail.isError && (
        <div className="error-box" role="alert">
          <p>{detail.error.message}</p>
          <button type="button" onClick={() => detail.refetch()}>
            Try again
          </button>
        </div>
      )}

      {detail.data && inningsDetail && (
        <div className="card">
          <h3>
            2. Branch point — {detail.data.team1} v {detail.data.team2}, {detail.data.date}
            {detail.data.venue ? ` at ${detail.data.venue}` : ""}
          </h3>
          <div className="whatif-filters">
            <Field label="Innings">
              <select
                value={innings}
                onChange={(e) => {
                  setInnings(Number(e.target.value));
                  setBranchIndex(60);
                }}
              >
                {detail.data.innings_detail.map((inn) => (
                  <option key={inn.number} value={inn.number}>
                    Innings {inn.number}: {inn.batting_team} {inn.total}/{inn.wickets}
                    {inn.target ? ` (target ${inn.target})` : ""}
                  </option>
                ))}
              </select>
            </Field>
            <Field
              label={`Branch before delivery ${branchIndex + 1} of ${deliveries.length}`}
              hint={
                before
                  ? `score ${before.score_after}/${before.wickets_after}`
                  : "innings start"
              }
            >
              <input
                type="range"
                min={0}
                max={Math.max(0, deliveries.length - 1)}
                value={branchIndex}
                onChange={(e) => setBranchIndex(Number(e.target.value))}
              />
            </Field>
            <Field label="Simulations (paired)" hint={format === "ODI" ? "— ODI branches are slower; 500 is a good default" : undefined}>
              <select value={nSims} onChange={(e) => setNSims(Number(e.target.value))}>
                {[500, 1000, 2000, 5000].map((value) => (
                  <option key={value} value={value}>
                    {value.toLocaleString()}
                  </option>
                ))}
              </select>
            </Field>
          </div>
          {branchDelivery && (
            <p className="caption">
              Next actual delivery: over {branchDelivery.over}, {branchDelivery.striker}{" "}
              facing {branchDelivery.bowler} — scored {branchDelivery.runs_batter} off the
              bat
              {branchDelivery.wicket ? `, wicket (${branchDelivery.dismissal})` : ""}.{" "}
              {inningsDetail.batter_scores
                .map((b) => `${b.name} ${b.runs} (${b.balls})${b.out ? " out" : "*"}`)
                .join(" · ")}
            </p>
          )}
          <details className="help">
            <summary>Over-by-over timeline</summary>
            <table>
              <thead>
                <tr>
                  <th>Over</th>
                  <th>Runs</th>
                  <th>Wickets</th>
                  <th>Score</th>
                </tr>
              </thead>
              <tbody>
                {inningsDetail.overs.map((overRow) => (
                  <tr key={overRow.over}>
                    <td>{overRow.over}</td>
                    <td>{overRow.runs}</td>
                    <td>{overRow.wickets}</td>
                    <td>
                      {overRow.score_after}/{overRow.wickets_after}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </details>

          <h3>3. The edit</h3>
          <div className="whatif-filters">
            <Field label="Ask in words" hint="parsed, then confirmed by you">
              <input
                value={text}
                onChange={(e) => setText(e.target.value)}
                placeholder="what if Kohli got out on 20"
              />
            </Field>
          </div>
          <button
            type="button"
            className="secondary"
            disabled={!text.trim() || parse.isPending}
            onClick={() => parse.mutate()}
          >
            {parse.isPending ? "Parsing…" : "Parse"}
          </button>
          {parse.isError && <p className="error">{parse.error.message}</p>}
          {parse.data && !parse.data.parsed && (
            <div className="error-box" role="alert">
              <p>{parse.data.message}</p>
              <ul>
                {(parse.data.examples ?? []).map((example) => (
                  <li key={example}>{example}</li>
                ))}
              </ul>
            </div>
          )}
          {parse.data?.parsed && parse.data.edit && (
            <div className="card">
              <p>
                Parsed as: <strong>{parse.data.description}</strong>. Nothing runs until
                you confirm.
              </p>
              <button
                type="button"
                className="primary"
                disabled={run.isPending}
                onClick={() => run.mutate(parse.data.edit as WhatIfEdit)}
              >
                {run.isPending ? "Simulating…" : "Confirm and simulate"}
              </button>
            </div>
          )}

          <details className="help">
            <summary>Or use structured controls</summary>
            <div className="whatif-filters">
              <Field label="Edit type">
                <select value={editType} onChange={(e) => setEditType(e.target.value)}>
                  {EDIT_TYPES.map((edit) => (
                    <option key={edit.value} value={edit.value}>
                      {edit.label}
                    </option>
                  ))}
                </select>
              </Field>
              {(editType === "dismiss_batter_at_score" ||
                editType === "dismiss_batter" ||
                editType === "swap_batting_order") && (
                <Field label="Batter">
                  <select value={playerId} onChange={(e) => setPlayerId(e.target.value)}>
                    <option value="">(choose)</option>
                    {inningsDetail.batting_order.map((player, i) => (
                      <option key={player.player_id} value={player.player_id}>
                        {i + 1}. {player.name}
                      </option>
                    ))}
                  </select>
                </Field>
              )}
              {editType === "swap_batting_order" && (
                <Field label="Swap with">
                  <select
                    value={otherPlayerId}
                    onChange={(e) => setOtherPlayerId(e.target.value)}
                  >
                    <option value="">(choose)</option>
                    {inningsDetail.batting_order.map((player, i) => (
                      <option key={player.player_id} value={player.player_id}>
                        {i + 1}. {player.name}
                      </option>
                    ))}
                  </select>
                </Field>
              )}
              {editType === "change_bowler_over" && (
                <>
                  <Field label="Bowler">
                    <select value={playerId} onChange={(e) => setPlayerId(e.target.value)}>
                      <option value="">(choose)</option>
                      {inningsDetail.bowling_pool.map((player) => (
                        <option key={player.player_id} value={player.player_id}>
                          {player.name}
                        </option>
                      ))}
                    </select>
                  </Field>
                  <Field label={`Over (1–${format === "ODI" ? 50 : 20})`}>
                    <input
                      type="number"
                      min={1}
                      max={format === "ODI" ? 50 : 20}
                      value={over}
                      onChange={(e) => setOver(Number(e.target.value))}
                    />
                  </Field>
                </>
              )}
              {editType === "dismiss_batter_at_score" && (
                <Field label="Dismissed on score">
                  <input
                    type="number"
                    min={0}
                    max={300}
                    value={score}
                    onChange={(e) => setScore(Number(e.target.value))}
                  />
                </Field>
              )}
              {editType === "change_target" && (
                <Field label="New target">
                  <input
                    type="number"
                    min={1}
                    max={450}
                    value={target}
                    onChange={(e) => setTarget(Number(e.target.value))}
                  />
                </Field>
              )}
              {editType === "flip_outcome" && (
                <Field label="Branch delivery becomes (runs off bat)">
                  <select value={toRuns} onChange={(e) => setToRuns(Number(e.target.value))}>
                    {[0, 1, 2, 3, 4, 6].map((value) => (
                      <option key={value} value={value}>
                        {value}
                      </option>
                    ))}
                  </select>
                </Field>
              )}
            </div>
            <button
              type="button"
              className="primary"
              disabled={run.isPending}
              onClick={() => run.mutate(structuredEdit())}
            >
              {run.isPending ? "Simulating…" : "Simulate structured edit"}
            </button>
          </details>
          {run.isPending && (
            <p className="loading">
              <span className="spinner" aria-hidden="true" /> Simulating both branches
              with common random numbers — chase branches take a few seconds at
              2,000 pairs; an early first-innings branch simulates both innings
              and can take ~30 seconds.
            </p>
          )}
          {run.isError && (
            <div className="error-box" role="alert">
              <p>{run.error.message}</p>
            </div>
          )}
        </div>
      )}

      {run.data && <ResultView result={run.data} />}
    </section>
  );
}
