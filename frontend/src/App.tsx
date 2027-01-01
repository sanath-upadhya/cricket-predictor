import { useMutation, useQuery } from "@tanstack/react-query";
import { useEffect, useMemo, useRef, useState } from "react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  fetchLiveMatch,
  fetchLiveMatches,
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
import WhatIf from "./WhatIf";

type Screen = "live" | "matchup" | "simulator" | "whatif" | "report";

const OUTCOME_LABELS: Record<string, string> = {
  "0": "Dot",
  "1": "1 run",
  "2": "2 runs",
  "3": "3 runs",
  "4": "Four",
  "5": "5 runs",
  "6": "Six",
  wicket: "Wicket",
  wide: "Wide",
  no_ball: "No-ball",
};

const OUTCOME_SHORT: Record<string, string> = {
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

// IPL team colours (accent only; unknown teams fall back to the app accent).
const TEAM_COLOURS: Record<string, string> = {
  "Chennai Super Kings": "#eab308",
  "Mumbai Indians": "#004ba0",
  "Royal Challengers Bengaluru": "#d4213d",
  "Royal Challengers Bangalore": "#d4213d",
  "Kolkata Knight Riders": "#4c1d95",
  "Delhi Capitals": "#17479e",
  "Delhi Daredevils": "#17479e",
  "Punjab Kings": "#d71920",
  "Kings XI Punjab": "#d71920",
  "Rajasthan Royals": "#db2777",
  "Sunrisers Hyderabad": "#ea580c",
  "Gujarat Titans": "#b4975a",
  "Lucknow Super Giants": "#0057a8",
  "Deccan Chargers": "#2f5aa6",
  "Pune Warriors": "#5b7fa6",
  "Rising Pune Supergiant": "#7b2d8b",
  "Rising Pune Supergiants": "#7b2d8b",
  "Gujarat Lions": "#e87722",
  "Kochi Tuskers Kerala": "#e87722",
};

function teamColour(name: string): string {
  return TEAM_COLOURS[name] ?? "#1e3a5f";
}

function hexToRgb(hex: string): [number, number, number] | null {
  const m = /^#?([a-f\d]{2})([a-f\d]{2})([a-f\d]{2})$/i.exec(hex);
  if (!m) return null;
  return [parseInt(m[1], 16), parseInt(m[2], 16), parseInt(m[3], 16)];
}

function colourDistance(a: string, b: string): number {
  const ra = hexToRgb(a);
  const rb = hexToRgb(b);
  if (!ra || !rb) return 999;
  return Math.hypot(ra[0] - rb[0], ra[1] - rb[1], ra[2] - rb[2]);
}

// Ensures batting and bowling teams never share indistinguishable colours
// (e.g. RCB vs PBKS both red, or MI vs DC both blue).
function teamColourPair(battingTeam: string, bowlingTeam: string): [string, string] {
  const c1 = teamColour(battingTeam);
  const c2 = teamColour(bowlingTeam);
  if (colourDistance(c1, c2) >= 115) return [c1, c2];
  const candidates = ["#1e3a5f", "#c2410c", "#15803d", "#0284c7", "#7c3aed"];
  const fallback = candidates.find((cand) => colourDistance(c1, cand) >= 140) ?? "#1e3a5f";
  return [c1, fallback];
}

function formatVenueLabel(name: string, city?: string | null): string {
  if (!city) return name;
  const trimmed = city.trim();
  if (!trimmed) return name;
  if (name.toLowerCase().includes(trimmed.toLowerCase())) return name;
  return `${name}, ${trimmed}`;
}

function competitionsOf(metadata: Metadata) {
  return (
    metadata.competitions ?? [
      {
        competition_id: "ipl",
        name: "Indian Premier League",
        teams: metadata.teams,
        venues: metadata.venues,
      },
    ]
  );
}

function formatOf(metadata: Metadata, competitionId: string): string {
  return competitionOf(metadata, competitionId).format ?? "T20";
}

function oversOf(format: string): number {
  // TEST has no innings over cap; 200 is a UI bound for a single innings.
  return format === "ODI" ? 50 : format === "TEST" ? 200 : 20;
}

function phaseLabel(format: string, over: number): string {
  if (format === "TEST") {
    const cycle = over % 80;
    return cycle < 10 ? "new ball" : cycle >= 40 ? "old ball" : "middle";
  }
  if (format === "ODI") {
    return over < 10
      ? "powerplay"
      : over < 25
        ? "consolidation"
        : over < 40
          ? "middle"
          : "death";
  }
  return over < 6 ? "powerplay" : over >= 15 ? "death" : "middle";
}

function competitionOf(metadata: Metadata, competitionId: string) {
  const competitions = competitionsOf(metadata);
  return (
    competitions.find((c) => c.competition_id === competitionId) ??
    competitions[0]
  );
}

function currentTeams(metadata: Metadata, competitionId = "ipl") {
  const teams = competitionOf(metadata, competitionId).teams;
  // Current = played within ~13 months of the competition's most recent
  // match. Exact season-string equality hides active teams in straddle
  // seasons (BBL 2024/25 vs 2025/26) and internationals.
  const seen = teams
    .map((t) => (t.last_seen ? Date.parse(t.last_seen) : NaN))
    .filter((v) => Number.isFinite(v));
  if (seen.length) {
    const latest = Math.max(...seen);
    const current = teams.filter(
      (t) => t.last_seen && latest - Date.parse(t.last_seen) <= 400 * 86400_000,
    );
    if (current.length >= 2) return current;
  }
  const latestSeason = teams[0]?.last_season;
  const current = teams.filter((t) => t.last_season === latestSeason);
  return current.length >= 2 ? current : teams.slice(0, Math.max(2, current.length));
}

function validCompetition(metadata: Metadata, id: string): string {
  return competitionsOf(metadata).some((c) => c.competition_id === id)
    ? id
    : competitionsOf(metadata)[0].competition_id;
}

// --- Session state & on-demand shareable links --------------------------
// Form inputs persist in sessionStorage so the browser URL stays clean
// (?screen=matchup). Incoming shared URLs still hydrate initial state, and
// "Copy share link" generates a full URL on demand.
function urlParams(): URLSearchParams {
  return new URLSearchParams(window.location.search);
}

function readSession(storageKey: string): Record<string, string | number> {
  try {
    const raw = window.sessionStorage.getItem(storageKey);
    return raw ? (JSON.parse(raw) as Record<string, string | number>) : {};
  } catch {
    return {};
  }
}

function writeSession(
  screen: Screen,
  storageKey: string,
  entries: Record<string, string | number>,
) {
  try {
    window.sessionStorage.setItem(storageKey, JSON.stringify(entries));
  } catch {
    /* ignore storage quota/privacy mode errors */
  }
  const current = urlParams().get("screen");
  if (current !== screen || window.location.search !== `?screen=${screen}`) {
    window.history.replaceState(null, "", `?screen=${screen}`);
  }
}

function paramStr(
  params: URLSearchParams,
  stored: Record<string, string | number>,
  key: string,
  fallback: string,
): string {
  const fromUrl = params.get(key);
  if (fromUrl !== null) return fromUrl;
  const fromStore = stored[key];
  return typeof fromStore === "string" ? fromStore : fallback;
}

function paramNum(
  params: URLSearchParams,
  stored: Record<string, string | number>,
  key: string,
  fallback: number,
): number {
  const raw = params.get(key);
  if (raw !== null) {
    const value = Number(raw);
    if (Number.isFinite(value)) return value;
  }
  const fromStore = stored[key];
  if (typeof fromStore === "number" && Number.isFinite(fromStore)) return fromStore;
  return fallback;
}

function buildShareUrl(screen: Screen, entries: Record<string, string | number>): string {
  const params = new URLSearchParams({ screen });
  for (const [key, value] of Object.entries(entries)) {
    params.set(key, String(value));
  }
  return `${window.location.origin}${window.location.pathname}?${params.toString()}`;
}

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

function Help(props: { title: string; children: React.ReactNode }) {
  return (
    <details className="help">
      <summary>{props.title}</summary>
      <div>{props.children}</div>
    </details>
  );
}

function PresetBar(props: {
  presets: { label: string; apply: () => void }[];
  getShareUrl?: () => string;
}) {
  const [copied, setCopied] = useState(false);
  const copyShare = async () => {
    if (!props.getShareUrl) return;
    const url = props.getShareUrl();
    try {
      await navigator.clipboard.writeText(url);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 2000);
    } catch {
      window.prompt("Copy this scenario link:", url);
    }
  };
  return (
    <div className="presets" aria-label="Scenario presets">
      <span className="presets-label">Try:</span>
      {props.presets.map((preset) => (
        <button key={preset.label} type="button" onClick={preset.apply}>
          {preset.label}
        </button>
      ))}
      {props.getShareUrl && (
        <button type="button" className="share-btn" onClick={copyShare}>
          {copied ? "Link copied!" : "Copy share link"}
        </button>
      )}
    </div>
  );
}

function ErrorBox(props: { message: string; onRetry: () => void }) {
  return (
    <div className="error-box" role="alert">
      <p>Something went wrong: {props.message}</p>
      <button type="button" onClick={props.onRetry}>
        Try again
      </button>
    </div>
  );
}

function PlayerSelect(props: {
  metadata: Metadata;
  value: string;
  onChange: (id: string) => void;
  kind: "batter" | "bowler" | "any";
  squadIds?: string[];
  squadLabel?: string;
}) {
  const [open, setOpen] = useState(false);
  const [filter, setFilter] = useState("");
  const [highlightedIndex, setHighlightedIndex] = useState(0);
  const rootRef = useRef<HTMLDivElement>(null);

  const selectedPlayer = useMemo(
    () => props.metadata.players.find((p) => p.player_id === props.value),
    [props.metadata, props.value],
  );

  const { squad, rest, flat } = useMemo(() => {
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
    const squadSet = new Set(props.squadIds ?? []);
    const squad = matched.filter((p) => squadSet.has(p.player_id));
    const rest = matched.filter((p) => !squadSet.has(p.player_id)).slice(0, 150);
    if (
      !needle &&
      selectedPlayer &&
      !squad.some((p) => p.player_id === selectedPlayer.player_id) &&
      !rest.some((p) => p.player_id === selectedPlayer.player_id)
    ) {
      rest.unshift(selectedPlayer);
    }
    return { squad, rest, flat: [...squad, ...rest] };
  }, [props.metadata, props.kind, props.squadIds, filter, selectedPlayer]);

  useEffect(() => {
    const onDocClick = (e: MouseEvent) => {
      if (rootRef.current && !rootRef.current.contains(e.target as Node)) {
        setOpen(false);
        setFilter("");
      }
    };
    document.addEventListener("mousedown", onDocClick);
    return () => document.removeEventListener("mousedown", onDocClick);
  }, []);

  const choose = (id: string) => {
    props.onChange(id);
    setOpen(false);
    setFilter("");
  };

  return (
    <div className="combobox" ref={rootRef}>
      <div className="combobox-input-wrap">
        <input
          type="text"
          role="combobox"
          aria-expanded={open}
          aria-autocomplete="list"
          placeholder="Search player…"
          value={open ? filter : (selectedPlayer?.name ?? "")}
          onFocus={() => {
            setOpen(true);
            setFilter("");
            setHighlightedIndex(0);
          }}
          onChange={(e) => {
            setFilter(e.target.value);
            setOpen(true);
            setHighlightedIndex(0);
          }}
          onKeyDown={(e) => {
            if (e.key === "ArrowDown") {
              e.preventDefault();
              setOpen(true);
              setHighlightedIndex((i) => Math.min(i + 1, Math.max(0, flat.length - 1)));
            } else if (e.key === "ArrowUp") {
              e.preventDefault();
              setHighlightedIndex((i) => Math.max(0, i - 1));
            } else if (e.key === "Enter" && open && flat[highlightedIndex]) {
              e.preventDefault();
              choose(flat[highlightedIndex].player_id);
            } else if (e.key === "Escape") {
              setOpen(false);
              setFilter("");
            }
          }}
        />
        <span className="combobox-chevron" aria-hidden="true">▾</span>
      </div>
      {open && (
        <div className="combobox-menu" role="listbox">
          {flat.length === 0 ? (
            <div className="combobox-empty">No matching players</div>
          ) : (
            <>
              {squad.length > 0 && (
                <>
                  <div className="combobox-group">{props.squadLabel ?? "Team squad"}</div>
                  {squad.map((p, idx) => (
                    <button
                      key={p.player_id}
                      type="button"
                      role="option"
                      aria-selected={p.player_id === props.value}
                      className={`combobox-option${p.player_id === props.value ? " selected" : ""}${idx === highlightedIndex ? " highlighted" : ""}`}
                      onMouseDown={(e) => {
                        e.preventDefault();
                        choose(p.player_id);
                      }}
                    >
                      <span>{p.name}</span>
                    </button>
                  ))}
                </>
              )}
              {rest.length > 0 && (
                <>
                  <div className="combobox-group">{squad.length > 0 ? "All other players" : "Players"}</div>
                  {rest.map((p, idx) => {
                    const flatIdx = squad.length + idx;
                    return (
                      <button
                        key={p.player_id}
                        type="button"
                        role="option"
                        aria-selected={p.player_id === props.value}
                        className={`combobox-option${p.player_id === props.value ? " selected" : ""}${flatIdx === highlightedIndex ? " highlighted" : ""}`}
                        onMouseDown={(e) => {
                          e.preventDefault();
                          choose(p.player_id);
                        }}
                      >
                        <span>{p.name}</span>
                      </button>
                    );
                  })}
                </>
              )}
            </>
          )}
        </div>
      )}
    </div>
  );
}

function TeamVenueFields(props: {
  metadata: Metadata;
  competition: string;
  battingTeam: string;
  bowlingTeam: string;
  venueId: string;
  setCompetition: (v: string) => void;
  setBattingTeam: (v: string) => void;
  setBowlingTeam: (v: string) => void;
  setVenueId: (v: string) => void;
}) {
  const competition = competitionOf(props.metadata, props.competition);
  const teams = currentTeams(props.metadata, props.competition);
  const [batColour, bowlColour] = teamColourPair(props.battingTeam, props.bowlingTeam);
  const teamField = (
    label: string,
    value: string,
    colour: string,
    set: (v: string) => void,
  ) => (
    <Field label={label}>
      <span className="team-select">
        <span
          className="team-swatch"
          style={{ background: colour }}
          aria-hidden="true"
        />
        <select value={value} onChange={(e) => set(e.target.value)}>
          {teams.map((t) => (
            <option key={t.name}>{t.name}</option>
          ))}
        </select>
      </span>
    </Field>
  );
  return (
    <>
      <Field label="Competition">
        <select
          value={props.competition}
          onChange={(e) => props.setCompetition(e.target.value)}
        >
          {(["T20", "ODI", "TEST"] as const).map((format) => {
            const group = competitionsOf(props.metadata).filter(
              (c) => (c.format ?? "T20") === format,
            );
            if (group.length === 0) return null;
            return (
              <optgroup
                key={format}
                label={format === "ODI" ? "Men's ODI / List A (50 overs)" : format === "TEST" ? "Men's Test / First-Class" : "Men's T20"}
              >
                {group.map((c) => (
                  <option key={c.competition_id} value={c.competition_id}>
                    {c.name}
                  </option>
                ))}
              </optgroup>
            );
          })}
        </select>
      </Field>
      {teamField("Batting team", props.battingTeam, batColour, props.setBattingTeam)}
      {teamField("Bowling team", props.bowlingTeam, bowlColour, props.setBowlingTeam)}
      <Field label="Venue">
        <select value={props.venueId} onChange={(e) => props.setVenueId(e.target.value)}>
          {competition.venues.map((v) => (
            <option key={v.venue_id} value={v.venue_id}>
              {formatVenueLabel(v.name, v.city)}
            </option>
          ))}
        </select>
      </Field>
    </>
  );
}

function SliderField(props: {
  label: string;
  value: number;
  set: (v: number) => void;
  min: number;
  max: number;
  format?: (v: number) => string;
}) {
  return (
    <Field label={`${props.label}: ${props.format ? props.format(props.value) : props.value}`}>
      <span className="slider-row">
        <input
          type="range"
          min={props.min}
          max={props.max}
          value={props.value}
          onChange={(e) => props.set(Number(e.target.value))}
          aria-label={props.label}
        />
        <input
          type="number"
          min={props.min}
          max={props.max}
          value={props.value}
          onChange={(e) => props.set(Number(e.target.value))}
          aria-label={`${props.label} (number)`}
        />
      </span>
    </Field>
  );
}

interface MatchState {
  innings: number;
  over: number;
  ball: number;
  score: number;
  wickets: number;
  target: number;
  // Completed innings totals for multi-day states (runs + overs each).
  prevRuns: [number, number, number];
  prevOvers: [number, number, number];
}

function inningsTotalsPayload(
  format: string,
  s: MatchState,
  battingTeam: string,
  bowlingTeam: string,
) {
  if (format !== "TEST") return [];
  // Teams alternate innings (follow-on states: enter via Live instead).
  const totals = [];
  for (let i = 0; i < s.innings - 1; i += 1) {
    const team = (s.innings - 1 - i) % 2 === 1 ? bowlingTeam : battingTeam;
    totals.push({
      team,
      runs: s.prevRuns[i],
      wickets: 10,
      legal_balls: Math.round(s.prevOvers[i] * 6),
    });
  }
  return totals;
}

function StateFields(props: {
  state: MatchState;
  set: (patch: Partial<MatchState>) => void;
  format?: string;
}) {
  const s = props.state;
  const format = props.format ?? "T20";
  const maxOver = oversOf(format) - 1;
  return (
    <>
      <Field label="Innings">
        <select
          value={s.innings}
          onChange={(e) => props.set({ innings: Number(e.target.value) })}
        >
          {format === "TEST" ? (
            <>
              <option value={1}>1st innings</option>
              <option value={2}>2nd innings</option>
              <option value={3}>3rd innings</option>
              <option value={4}>4th innings (chase)</option>
            </>
          ) : (
            <>
              <option value={1}>1st innings (setting a total)</option>
              <option value={2}>Chase (2nd innings)</option>
            </>
          )}
        </select>
      </Field>
      <SliderField
        label="Over"
        value={Math.min(s.over, maxOver)}
        set={(over) => props.set({ over })}
        min={0}
        max={maxOver}
        format={(v) => `${v} (${phaseLabel(format, v)})`}
      />
      <SliderField
        label="Ball in over"
        value={s.ball}
        set={(ball) => props.set({ ball })}
        min={0}
        max={5}
      />
      <Field label="Score (runs so far)">
        <input
          type="number"
          value={s.score}
          min={0}
          max={1200}
          onChange={(e) => props.set({ score: Number(e.target.value) })}
        />
      </Field>
      <SliderField
        label="Wickets lost"
        value={s.wickets}
        set={(wickets) => props.set({ wickets })}
        min={0}
        max={9}
      />
      {format === "TEST" && s.innings > 1
        ? Array.from({ length: s.innings - 1 }, (_, i) => (
            <span key={i} className="slider-row">
              <Field label={`Innings ${i + 1} total (runs)`}>
                <input type="number" min={0} max={1200} value={s.prevRuns[i]}
                  onChange={(e) => {
                    const prevRuns = [...s.prevRuns] as MatchState["prevRuns"];
                    prevRuns[i] = Number(e.target.value);
                    props.set({ prevRuns });
                  }} />
              </Field>
              <Field label={`Innings ${i + 1} overs`}>
                <input type="number" min={0} max={300} value={s.prevOvers[i]}
                  onChange={(e) => {
                    const prevOvers = [...s.prevOvers] as MatchState["prevOvers"];
                    prevOvers[i] = Number(e.target.value);
                    props.set({ prevOvers });
                  }} />
              </Field>
            </span>
          ))
        : null}
      {format === "TEST" && s.innings === 4 ? (
        <p className="note">
          Target is computed from the completed innings totals above
          (teams assumed to alternate; follow-on states are handled in Live).
        </p>
      ) : null}
      {s.innings === 2 && format !== "TEST" ? (
        <Field label="Target (runs to win)">
          <input
            type="number"
            value={s.target}
            min={1}
            max={1300}
            onChange={(e) => props.set({ target: Number(e.target.value) })}
          />
        </Field>
      ) : null}
    </>
  );
}

function stateErrors(
  battingTeam: string,
  bowlingTeam: string,
  s: MatchState,
  format = "T20",
): string[] {
  const errors: string[] = [];
  const maxOver = oversOf(format) - 1;
  if (battingTeam === bowlingTeam) errors.push("Batting and bowling teams must differ.");
  if (s.over < 0 || s.over > maxOver)
    errors.push(`Over must be between 0 and ${maxOver} for ${format}.`);
  if (s.ball < 0 || s.ball > 5) errors.push("Ball in over must be between 0 and 5.");
  if (s.score < 0) errors.push("Score can't be negative.");
  if (s.wickets < 0 || s.wickets > 9)
    errors.push("Wickets lost must be between 0 and 9 (10 means all out).");
  if (format !== "TEST" && s.innings === 2 && s.target <= s.score)
    errors.push("In a chase the target must be more than the current score.");
  if (format === "TEST" && s.innings === 4) {
    const target = s.prevRuns[0] + s.prevRuns[2] - s.prevRuns[1] + 1;
    if (target <= s.score)
      errors.push(
        `Completed totals imply a target of ${target}, already reached by the current score.`,
      );
  }
  if (format === "TEST" && s.prevRuns.some((r) => r < 0))
    errors.push("Completed innings totals can't be negative.");
  return errors;
}

function ValidationList({ errors }: { errors: string[] }) {
  if (errors.length === 0) return null;
  return (
    <ul className="validation" role="alert">
      {errors.map((e) => (
        <li key={e}>{e}</li>
      ))}
    </ul>
  );
}

function useDefaults(metadata: Metadata, competitionId = "ipl") {
  const teams = currentTeams(metadata, competitionId);
  const batting = teams[0];
  const bowling = teams[1] ?? teams[0];
  const byId = new Map(metadata.players.map((p) => [p.player_id, p]));
  const squadPlayers = (team: typeof batting) =>
    team.squad
      .map((entry) => byId.get(entry.player_id))
      .filter((p): p is NonNullable<typeof p> => Boolean(p));
  const batters = squadPlayers(batting)
    .sort((a, b) => b.balls_faced - a.balls_faced)
    .slice(0, 5);
  const bowlers = squadPlayers(bowling)
    .sort((a, b) => b.balls_bowled - a.balls_bowled)
    .slice(0, 5);
  const venues = competitionOf(metadata, competitionId).venues;
  const venue = venues.find((v) => v.name.includes("Wankhede")) ?? venues[0];
  return { batting, bowling, batters, bowlers, venue };
}

function validPlayer(metadata: Metadata, id: string, fallback: string): string {
  return metadata.players.some((p) => p.player_id === id) ? id : fallback;
}

function validTeam(
  metadata: Metadata,
  name: string,
  fallback: string,
  competitionId = "ipl",
): string {
  return currentTeams(metadata, competitionId).some((t) => t.name === name)
    ? name
    : fallback;
}

function validVenue(
  metadata: Metadata,
  id: string,
  fallback: string,
  competitionId = "ipl",
): string {
  return competitionOf(metadata, competitionId).venues.some(
    (v) => v.venue_id === id,
  )
    ? id
    : fallback;
}

function MatchupLab({ metadata }: { metadata: Metadata }) {
  const params = useMemo(urlParams, []);
  const stored = useMemo(() => readSession("cp_matchup_state"), []);
  const [competition, setCompetitionState] = useState(() =>
    validCompetition(metadata, paramStr(params, stored, "m_comp", "ipl")),
  );
  const defaults = useMemo(
    () => useDefaults(metadata, competition),
    [metadata, competition],
  );
  const [battingTeam, setBattingTeam] = useState(() =>
    validTeam(metadata, paramStr(params, stored, "m_bat", defaults.batting.name), defaults.batting.name, competition),
  );
  const [bowlingTeam, setBowlingTeam] = useState(() =>
    validTeam(metadata, paramStr(params, stored, "m_bowl", defaults.bowling.name), defaults.bowling.name, competition),
  );
  const [venueId, setVenueId] = useState(() =>
    validVenue(metadata, paramStr(params, stored, "m_venue", defaults.venue.venue_id), defaults.venue.venue_id, competition),
  );
  const [striker, setStriker] = useState(() =>
    validPlayer(metadata, paramStr(params, stored, "m_striker", defaults.batters[0].player_id), defaults.batters[0].player_id),
  );
  const [nonStriker, setNonStriker] = useState(() =>
    validPlayer(metadata, paramStr(params, stored, "m_nonstriker", defaults.batters[1].player_id), defaults.batters[1].player_id),
  );
  const [bowler, setBowler] = useState(() =>
    validPlayer(metadata, paramStr(params, stored, "m_bowler", defaults.bowlers[0].player_id), defaults.bowlers[0].player_id),
  );
  const [state, setState] = useState<MatchState>({
    innings: Math.min(4, Math.max(1, paramNum(params, stored, "m_innings", 1))),
    over: paramNum(params, stored, "m_over", 6),
    ball: paramNum(params, stored, "m_ball", 0),
    score: paramNum(params, stored, "m_score", 58),
    wickets: paramNum(params, stored, "m_wickets", 1),
    target: paramNum(params, stored, "m_target", 181),
    prevRuns: [320, 280, 240],
    prevOvers: [110, 95, 80],
  });
  const [strikerRuns, setStrikerRuns] = useState(() => paramNum(params, stored, "m_sruns", 34));
  const [strikerBalls, setStrikerBalls] = useState(() => paramNum(params, stored, "m_sballs", 21));
  const patch = (p: Partial<MatchState>) => setState((s) => ({ ...s, ...p }));

  const snapshotEntries = useMemo(
    () => ({
      m_comp: competition, m_bat: battingTeam, m_bowl: bowlingTeam, m_venue: venueId,
      m_striker: striker, m_nonstriker: nonStriker, m_bowler: bowler,
      m_innings: state.innings, m_over: state.over, m_ball: state.ball,
      m_score: state.score, m_wickets: state.wickets, m_target: state.target,
      m_sruns: strikerRuns, m_sballs: strikerBalls,
    }),
    [competition, battingTeam, bowlingTeam, venueId, striker, nonStriker, bowler, state, strikerRuns, strikerBalls],
  );

  useEffect(() => {
    writeSession("matchup", "cp_matchup_state", snapshotEntries);
  }, [snapshotEntries]);

  const errors = stateErrors(battingTeam, bowlingTeam, state, formatOf(metadata, competition));
  if (striker === nonStriker) errors.push("Striker and non-striker must be different players.");
  if (strikerRuns > state.score) errors.push("Striker's runs can't exceed the team score.");
  if (strikerRuns < 0 || strikerBalls < 0) errors.push("Striker runs/balls can't be negative.");

  const mutation = useMutation<NextBallResult, Error, void>({
    mutationFn: () =>
      predictNextBall({
        competition,
        batting_team: battingTeam,
        bowling_team: bowlingTeam,
        striker_id: striker,
        non_striker_id: nonStriker,
        bowler_id: bowler,
        venue_id: venueId,
        innings_number: state.innings,
        over: state.over,
        ball_in_over: state.ball,
        score: state.score,
        wickets: state.wickets,
        target_runs: formatOf(metadata, competition) !== "TEST" && state.innings === 2 ? state.target : null,
        innings_totals: inningsTotalsPayload(formatOf(metadata, competition), state, battingTeam, bowlingTeam),
        striker_runs: strikerRuns,
        striker_balls: strikerBalls,
      }),
  });
  const result = mutation.data;
  const mostLikely = result
    ? [...result.distribution].sort((a, b) => b.probability - a.probability)[0]
    : null;
  const compTeams = competitionOf(metadata, competition).teams;
  const battingSquadIds =
    compTeams.find((t) => t.name === battingTeam)?.squad.map((p) => p.player_id) ?? [];
  const bowlingSquadIds =
    compTeams.find((t) => t.name === bowlingTeam)?.squad.map((p) => p.player_id) ?? [];

  const presets = [
    {
      label: "Powerplay",
      apply: () => { patch({ innings: 1, over: 2, ball: 0, score: 24, wickets: 0 }); setStrikerRuns(16); setStrikerBalls(9); },
    },
    {
      label: "Middle overs",
      apply: () => { patch({ innings: 1, over: 11, ball: 0, score: 96, wickets: 3 }); setStrikerRuns(28); setStrikerBalls(22); },
    },
    {
      label: "Death overs",
      apply: () => { patch({ innings: 1, over: 18, ball: 0, score: 168, wickets: 5 }); setStrikerRuns(44); setStrikerBalls(24); },
    },
    {
      label: "Chase under pressure",
      apply: () => { patch({ innings: 2, over: 16, ball: 0, score: 132, wickets: 6, target: 181 }); setStrikerRuns(31); setStrikerBalls(20); },
    },
    {
      label: "Last over, 12 needed",
      apply: () => { patch({ innings: 2, over: 19, ball: 0, score: 169, wickets: 7, target: 181 }); setStrikerRuns(38); setStrikerBalls(19); },
    },
  ];

  return (
    <section>
      <h2>Matchup Lab</h2>
      <p className="lede">
        What happens on the <strong>next ball</strong> of this matchup? Pick the
        teams, players and match state — or start from a preset — and get the
        full probability distribution over outcomes. Player form and career
        snapshots are as of the end of 2025 (men's T20, ODI/List A and Test/first-class models). Use{" "}
        <strong>Copy share link</strong> to share a scenario.
      </p>
      {formatOf(metadata, competition) === "ODI" && metadata.odi_weather_enabled && (
        <p className="note">
          The ODI model uses morning weather when available (live matches);
          manual simulations use typical (median) conditions.
        </p>
      )}
      {formatOf(metadata, competition) === "T20" && (<PresetBar presets={presets} getShareUrl={() => buildShareUrl("matchup", snapshotEntries)} />)}
      <div className="grid">
        <div className="card form form-card">
          <TeamVenueFields
            metadata={metadata}
            competition={competition}
            setCompetition={(next) => {
              setCompetitionState(next);
              const nextDefaults = useDefaults(metadata, next);
              setBattingTeam(nextDefaults.batting.name);
              setBowlingTeam(nextDefaults.bowling.name);
              setVenueId(nextDefaults.venue.venue_id);
              if (nextDefaults.batters[0]) setStriker(nextDefaults.batters[0].player_id);
              if (nextDefaults.batters[1]) setNonStriker(nextDefaults.batters[1].player_id);
              if (nextDefaults.bowlers[0]) setBowler(nextDefaults.bowlers[0].player_id);
              mutation.reset();
            }}
            battingTeam={battingTeam}
            bowlingTeam={bowlingTeam}
            venueId={venueId}
            setBattingTeam={setBattingTeam}
            setBowlingTeam={setBowlingTeam}
            setVenueId={setVenueId}
          />
          <Field label="Striker (facing)">
            <PlayerSelect metadata={metadata} value={striker} onChange={setStriker} kind="batter"
              squadIds={battingSquadIds} squadLabel={`${battingTeam} squad`} />
          </Field>
          <Field label="Non-striker">
            <PlayerSelect metadata={metadata} value={nonStriker} onChange={setNonStriker} kind="batter"
              squadIds={battingSquadIds} squadLabel={`${battingTeam} squad`} />
          </Field>
          <Field label="Bowler">
            <PlayerSelect metadata={metadata} value={bowler} onChange={setBowler} kind="bowler"
              squadIds={bowlingSquadIds} squadLabel={`${bowlingTeam} squad`} />
          </Field>
          <StateFields state={state} set={patch} format={formatOf(metadata, competition)} />
          <Field label="Striker runs so far">
            <input type="number" value={strikerRuns} min={0} max={300}
              onChange={(e) => setStrikerRuns(Number(e.target.value))} />
          </Field>
          <Field label="Striker balls faced">
            <input type="number" value={strikerBalls} min={0} max={140}
              onChange={(e) => setStrikerBalls(Number(e.target.value))} />
          </Field>
          <div className="form-actions">
            <ValidationList errors={errors} />
            <button className="primary" onClick={() => mutation.mutate()}
              disabled={mutation.isPending || errors.length > 0}>
              {mutation.isPending ? "Predicting…" : "Predict next ball"}
            </button>
            {mutation.isError && (
              <ErrorBox message={mutation.error.message} onRetry={() => mutation.mutate()} />
            )}
          </div>
        </div>
        <div className="card">
          {mutation.isPending ? (
            <p className="loading"><span className="spinner" aria-hidden="true" /> Predicting…</p>
          ) : result && mostLikely ? (
            <>
              <p className="headline">
                Most likely: <strong>{(OUTCOME_LABELS[mostLikely.outcome] ?? mostLikely.outcome).toLowerCase()}</strong>{" "}
                ({pct(mostLikely.probability, 0)}). Boundary {pct(result.boundary_probability, 0)},
                wicket {pct(result.wicket_probability)} — about{" "}
                <strong>{num(result.expected_runs, 2)} runs</strong> expected off this ball.
              </p>
              <div className="stats">
                <div>
                  <span>Expected runs</span>
                  <strong>{num(result.expected_runs, 2)}</strong>
                </div>
                <div>
                  <span>Boundary chance</span>
                  <strong style={{ color: "var(--secondary)" }}>{pct(result.boundary_probability, 1)}</strong>
                </div>
                <div>
                  <span>Wicket chance</span>
                  <strong style={{ color: "var(--error)" }}>{pct(result.wicket_probability, 1)}</strong>
                </div>
              </div>
              <div className="prob-bars">
                {result.distribution.map((d) => (
                  <div className="prob-row" key={d.outcome}>
                    <span className="prob-label">{OUTCOME_LABELS[d.outcome] ?? d.outcome}</span>
                    <span className="prob-track">
                      <span
                        className="prob-fill"
                        style={{
                          width: `${Math.max(d.probability * 100, 0.5)}%`,
                          background:
                            d.outcome === "wicket"
                              ? "var(--error)"
                              : d.outcome === "4" || d.outcome === "6"
                                ? "var(--secondary)"
                                : "var(--accent)",
                        }}
                      />
                    </span>
                    <span className="prob-value">{pct(d.probability)}</span>
                  </div>
                ))}
              </div>
              <Help title="How to read this">
                <p>
                  Each bar is the model's probability for that outcome on the
                  next delivery, given the players, venue and match state.
                  "Expected runs" is the probability-weighted average — a
                  summary of the distribution, not a prediction that exactly
                  that many runs will be scored. Even a 60% outcome fails 40%
                  of the time; that's the nature of a single ball.
                </p>
              </Help>
              {result.warnings.map((w) => (
                <p key={w} className="note">{w}</p>
              ))}
            </>
          ) : (
            <p className="note">
              Choose a matchup (or tap a preset above) and press
              "Predict next ball". The full distribution is the answer — not a
              single guessed outcome.
            </p>
          )}
        </div>
      </div>
    </section>
  );
}

function WinGauge(props: { win: number; tie: number; loss: number; battingTeam: string; bowlingTeam: string }) {
  const [batColour, bowlColour] = teamColourPair(props.battingTeam, props.bowlingTeam);
  return (
    <div className="win-gauge">
      <div className="win-bar" role="img"
        aria-label={`Win ${pct(props.win, 0)}, tie ${pct(props.tie, 0)}, loss ${pct(props.loss, 0)}`}>
        <span className="win-seg" style={{ width: `${props.win * 100}%`, background: batColour }} />
        <span className="win-seg tie" style={{ width: `${props.tie * 100}%` }} />
        <span className="win-seg" style={{ width: `${props.loss * 100}%`, background: bowlColour }} />
      </div>
      <div className="win-legend">
        <span><i style={{ background: batColour }} /> {props.battingTeam} win {pct(props.win, 0)}</span>
        <span><i className="tie-swatch" /> Tie {pct(props.tie, 0)}</span>
        <span><i style={{ background: bowlColour }} /> {props.bowlingTeam} win {pct(props.loss, 0)}</span>
      </div>
    </div>
  );
}

function TestMatchPanel({ result }: { result: SimulateResult }) {
  const tm = result.test_match;
  if (!tm) return null;
  const [teamA, teamB] = tm.teams;
  const winA = tm.win_draw_loss[teamA] ?? 0;
  const draw = tm.win_draw_loss["draw"] ?? 0;
  const winB = tm.win_draw_loss[teamB] ?? 0;
  const tie = tm.win_draw_loss["tie"] ?? 0;
  return (
    <>
      <p className="headline">
        {teamA} win <strong>{pct(winA, 0)}</strong>, draw{" "}
        <strong>{pct(draw, 0)}</strong>, {teamB} win{" "}
        <strong>{pct(winB, 0)}</strong>
        {tie > 0.001 ? <>, tie {pct(tie, 1)}</> : null} — from{" "}
        {result.n_sims.toLocaleString()} simulated matches.
      </p>
      <div className="win-gauge" role="img"
        aria-label={`${teamA} win ${pct(winA, 0)}, draw ${pct(draw, 0)}, ${teamB} win ${pct(winB, 0)}`}>
        <div style={{ width: `${winA * 100}%`, background: "#1e3a5f" }} />
        <div style={{ width: `${draw * 100}%`, background: "#94a3b8" }} />
        <div style={{ width: `${winB * 100}%`, background: "#c2410c" }} />
      </div>
      <div className="win-legend">
        <span><i style={{ background: "#1e3a5f" }} /> {teamA} win {pct(winA, 0)}</span>
        <span><i className="tie-swatch" /> Draw {pct(draw, 0)}</span>
        <span><i style={{ background: "#c2410c" }} /> {teamB} win {pct(winB, 0)}</span>
      </div>
      <h3>Innings projections</h3>
      <table>
        <thead>
          <tr><th>Innings</th><th>Team</th><th>Played</th><th>Median</th><th>80% interval</th><th>Declared</th></tr>
        </thead>
        <tbody>
          {tm.innings.map((inn) => (
            <tr key={inn.innings_number}>
              <td>{inn.innings_number}</td>
              <td>{inn.batting_team ?? "—"}</td>
              <td>{pct(inn.played_probability, 0)}</td>
              <td>{inn.runs ? num(inn.runs.median, 0) : "—"}</td>
              <td>{inn.runs ? `${num(inn.runs.p10, 0)}–${num(inn.runs.p90, 0)}` : "—"}</td>
              <td>{inn.declared_probability != null ? pct(inn.declared_probability, 0) : "—"}</td>
            </tr>
          ))}
        </tbody>
      </table>
      <p className="note">{tm.assumptions}</p>
    </>
  );
}

function Simulator({ metadata }: { metadata: Metadata }) {
  const params = useMemo(urlParams, []);
  const stored = useMemo(() => readSession("cp_simulator_state"), []);
  const [competition, setCompetitionState] = useState(() =>
    validCompetition(metadata, paramStr(params, stored, "s_comp", "ipl")),
  );
  const defaults = useMemo(
    () => useDefaults(metadata, competition),
    [metadata, competition],
  );
  const [battingTeam, setBattingTeam] = useState(() =>
    validTeam(metadata, paramStr(params, stored, "s_bat", defaults.batting.name), defaults.batting.name, competition),
  );
  const [bowlingTeam, setBowlingTeam] = useState(() =>
    validTeam(metadata, paramStr(params, stored, "s_bowl", defaults.bowling.name), defaults.bowling.name, competition),
  );
  const [venueId, setVenueId] = useState(() =>
    validVenue(metadata, paramStr(params, stored, "s_venue", defaults.venue.venue_id), defaults.venue.venue_id, competition),
  );
  const [state, setState] = useState<MatchState>({
    innings: Math.min(4, Math.max(1, paramNum(params, stored, "s_innings", 2))),
    over: paramNum(params, stored, "s_over", 10),
    ball: paramNum(params, stored, "s_ball", 0),
    score: paramNum(params, stored, "s_score", 92),
    wickets: paramNum(params, stored, "s_wickets", 2),
    target: paramNum(params, stored, "s_target", 181),
    prevRuns: [320, 280, 240],
    prevOvers: [110, 95, 80],
  });
  const [nSims, setNSims] = useState(() => {
    const n = paramNum(params, stored, "s_sims", metadata.default_sims);
    return [500, 1000, 2000, 5000].includes(n) ? n : metadata.default_sims;
  });
  const patch = (p: Partial<MatchState>) => setState((s) => ({ ...s, ...p }));

  const snapshotEntries = useMemo(
    () => ({
      s_comp: competition, s_bat: battingTeam, s_bowl: bowlingTeam, s_venue: venueId,
      s_innings: state.innings, s_over: state.over, s_ball: state.ball,
      s_score: state.score, s_wickets: state.wickets, s_target: state.target,
      s_sims: nSims,
    }),
    [competition, battingTeam, bowlingTeam, venueId, state, nSims],
  );

  useEffect(() => {
    writeSession("simulator", "cp_simulator_state", snapshotEntries);
  }, [snapshotEntries]);

  const errors = stateErrors(battingTeam, bowlingTeam, state, formatOf(metadata, competition));

  const compTeams = competitionOf(metadata, competition).teams;
  const battingSquad = compTeams.find((t) => t.name === battingTeam)?.squad ?? [];
  const bowlingSquad = compTeams.find((t) => t.name === bowlingTeam)?.squad ?? [];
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
        competition,
        batting_team: battingTeam,
        bowling_team: bowlingTeam,
        batting_order: battingSquad.slice(0, 11).map((p) => p.player_id),
        bowling_pool: bowlingPool,
        venue_id: venueId,
        innings_number: state.innings,
        over: state.over,
        ball_in_over: state.ball,
        score: state.score,
        wickets: state.wickets,
        target_runs: formatOf(metadata, competition) !== "TEST" && state.innings === 2 ? state.target : null,
        innings_totals: inningsTotalsPayload(formatOf(metadata, competition), state, battingTeam, bowlingTeam),
        striker_id: battingSquad[0]?.player_id,
        non_striker_id: battingSquad[1]?.player_id,
        current_bowler_id: bowlingPool[0],
        n_sims: nSims,
        seed: 42,
      }),
  });
  const result = mutation.data;
  const fs = result?.innings.final_score;
  const histogram = result?.final_score_histogram?.map((b) => ({
    range: `${b.bin_start}–${b.bin_end - 1}`,
    probability: b.probability * 100,
    inInterval: fs ? b.bin_end > fs.p10 && b.bin_start < fs.p90 : false,
  }));
  const binLabel = (value: number) => {
    const bin = result?.final_score_histogram?.find(
      (b) => value >= b.bin_start && value < b.bin_end,
    );
    return bin ? `${bin.bin_start}–${bin.bin_end - 1}` : undefined;
  };

  const presets = [
    { label: "Powerplay start", apply: () => patch({ innings: 1, over: 0, ball: 0, score: 0, wickets: 0 }) },
    { label: "Middle overs", apply: () => patch({ innings: 1, over: 11, ball: 0, score: 96, wickets: 3 }) },
    { label: "Death overs", apply: () => patch({ innings: 1, over: 17, ball: 0, score: 152, wickets: 5 }) },
    { label: "Chase under pressure", apply: () => patch({ innings: 2, over: 16, ball: 0, score: 132, wickets: 6, target: 181 }) },
    { label: "Last over, 12 needed", apply: () => patch({ innings: 2, over: 19, ball: 0, score: 169, wickets: 7, target: 181 }) },
  ];

  const chase = result?.innings.chase;
  const ballsLeft = (20 - state.over) * 6 - state.ball;
  const runsNeeded = state.target - state.score;

  return (
    <section>
      <h2>Match Simulator</h2>
      <p className="lede">
        Plays out the rest of the match <strong>thousands of times</strong>{" "}
        ball by ball and reports the spread of outcomes — median total, an 80%
        interval, win/tie/loss in a limited-overs chase, and
        win/draw/loss for Tests. Uses each team&apos;s
        most recent XI (end of 2025). Use <strong>Copy share link</strong> to
        share a scenario.
      </p>
      {formatOf(metadata, competition) === "ODI" && metadata.odi_weather_enabled && (
        <p className="note">
          The ODI model uses morning weather when available (live matches);
          manual simulations use typical (median) conditions.
        </p>
      )}
      {formatOf(metadata, competition) === "T20" && (<PresetBar presets={presets} getShareUrl={() => buildShareUrl("simulator", snapshotEntries)} />)}
      <div className="grid">
        <div className="card form form-card">
          <TeamVenueFields
            metadata={metadata}
            competition={competition}
            setCompetition={(next) => {
              setCompetitionState(next);
              const nextDefaults = useDefaults(metadata, next);
              setBattingTeam(nextDefaults.batting.name);
              setBowlingTeam(nextDefaults.bowling.name);
              setVenueId(nextDefaults.venue.venue_id);
              mutation.reset();
            }}
            battingTeam={battingTeam}
            bowlingTeam={bowlingTeam}
            venueId={venueId}
            setBattingTeam={setBattingTeam}
            setBowlingTeam={setBowlingTeam}
            setVenueId={setVenueId}
          />
          <StateFields state={state} set={patch} format={formatOf(metadata, competition)} />
          {state.innings === 2 && formatOf(metadata, competition) !== "TEST" && errors.length === 0 && (
            <p className="note">
              {runsNeeded} needed off {ballsLeft} balls
              {ballsLeft > 0 && <> — required rate {num((runsNeeded / ballsLeft) * 6, 1)} per over</>}.
            </p>
          )}
          <Field label={`Simulations (max ${metadata.max_sims.toLocaleString()})`}
            hint="— more = smoother, slower">
            <select value={nSims} onChange={(e) => setNSims(Number(e.target.value))}>
              {[500, 1000, 2000, 5000].map((n) => (
                <option key={n} value={n}>{n.toLocaleString()}</option>
              ))}
            </select>
          </Field>
          <details className="help">
            <summary>Batting order &amp; attack used</summary>
            <p className="note">
              {battingTeam}: {battingSquad.slice(0, 11).map((p) => p.name).join(", ")}.
            </p>
          </details>
          <div className="form-actions">
            <ValidationList errors={errors} />
            <button className="primary" onClick={() => mutation.mutate()}
              disabled={mutation.isPending || errors.length > 0}>
              {mutation.isPending ? "Simulating…" : "Run simulation"}
            </button>
            {mutation.isPending && (
              <p className="loading">
                <span className="spinner" aria-hidden="true" /> Playing out{" "}
                {nSims.toLocaleString()}{" "}
                {formatOf(metadata, competition) === "TEST" ? "matches" : "innings"} —{" "}
                {formatOf(metadata, competition) === "TEST"
                  ? "multi-day match simulations are slower (capped at 1,000; 500 is quicker)"
                  : formatOf(metadata, competition) === "ODI"
                    ? "50-over simulations are slower (2,000 can take ~15–20s; 500–1,000 is quicker)"
                    : "usually a few seconds"}
                {nSims >= 5000 ? " (5,000 can take ~10s+)" : ""}…
              </p>
            )}
            {mutation.isError && (
              <ErrorBox message={mutation.error.message} onRetry={() => mutation.mutate()} />
            )}
          </div>
        </div>
        <div className="card">
          {result && fs ? (
            <>
              <p className="headline">
                {result.test_match ? "Current innings median total" : "Median total"}{" "}
                <strong>{num(fs.median, 0)}</strong>, with an 80%
                interval of <strong>{num(fs.p10, 0)}–{num(fs.p90, 0)}</strong>
                {chase && (
                  <> — {battingTeam} win <strong>{pct(chase.win, 0)}</strong>
                  {result.innings.chase_method === "exact-dp"
                    ? " (exact DP, no sampling error)"
                    : " of simulations"}
                  , tie {pct(chase.tie, 0)}, {bowlingTeam} win{" "}
                  {pct(chase.loss, 0)}</>
                )}
                .
              </p>
              {chase && (
                <WinGauge win={chase.win} tie={chase.tie} loss={chase.loss}
                  battingTeam={battingTeam} bowlingTeam={bowlingTeam} />
              )}
              <TestMatchPanel result={result} />
              {chase && result.innings.chase_method === "exact-dp" && (
                <p className="note">
                  Win/tie/loss computed exactly by dynamic programming over
                  aggregated match states (discarded probability mass{" "}
                  {pct(result.innings.chase_discarded_mass ?? 0, 2)}); totals
                  and batter/bowler distributions still come from the{" "}
                  {result.n_sims.toLocaleString()} simulations.
                </p>
              )}
              <div className="stats">
                <div>
                  <span>Median total</span>
                  <strong>{num(fs.median, 0)}</strong>
                </div>
                <div>
                  <span>80% interval</span>
                  <strong>{num(fs.p10, 0)}–{num(fs.p90, 0)}</strong>
                </div>
                {result.next_over && (
                  <>
                    <div>
                      <span>Next over runs (median, 80% int.)</span>
                      <strong>
                        {num(result.next_over.runs.median, 0)} ({num(result.next_over.runs.p10, 0)}–
                        {num(result.next_over.runs.p90, 0)})
                      </strong>
                    </div>
                    <div>
                      <span>Wicket next over</span>
                      <strong>{pct(result.next_over.prob_wicket, 0)}</strong>
                    </div>
                  </>
                )}
              </div>
              {histogram && (<>
              <div className="chart-header">
                <h3>Final total distribution</h3>
                <div className="chart-pills">
                  <span className="chart-pill accent">Median: {num(fs.median, 0)}</span>
                  <span className="chart-pill secondary">80% interval: {num(fs.p10, 0)}–{num(fs.p90, 0)}</span>
                </div>
              </div>
              <ResponsiveContainer width="100%" height={260}>
                <BarChart data={histogram} margin={{ top: 26, right: 12, bottom: 8, left: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" vertical={false} />
                  <XAxis dataKey="range" interval={1} angle={-25} textAnchor="end" height={50}
                    tick={{ fill: "currentColor", fontSize: 12 }} />
                  <YAxis unit="%" tick={{ fill: "currentColor", fontSize: 12 }} />
                  <Tooltip formatter={(v) => `${Number(v ?? 0).toFixed(1)}%`} />
                  <Bar dataKey="probability" name="Final total">
                    {histogram?.map((entry) => (
                      <Cell key={entry.range} fill={entry.inInterval ? "#1e3a5f" : "#cbd5e1"} />
                    ))}
                  </Bar>
                  {binLabel(fs.median) && (
                    <ReferenceLine x={binLabel(fs.median)} stroke="#c2410c" strokeWidth={2}
                      label={{ value: `Med ${num(fs.median, 0)}`, fill: "#c2410c", fontSize: 12, fontWeight: 600, position: "top", dy: -4 }} />
                  )}
                  {binLabel(fs.p10) && binLabel(fs.p10) !== binLabel(fs.median) && (
                    <ReferenceLine x={binLabel(fs.p10)} stroke="#64748b" strokeDasharray="4 4"
                      label={{ value: "p10", fill: "#64748b", fontSize: 11, position: "insideTopLeft", dy: 4 }} />
                  )}
                  {binLabel(fs.p90) && binLabel(fs.p90) !== binLabel(fs.median) && (
                    <ReferenceLine x={binLabel(fs.p90)} stroke="#64748b" strokeDasharray="4 4"
                      label={{ value: "p90", fill: "#64748b", fontSize: 11, position: "insideTopRight", dy: 4 }} />
                  )}
                </BarChart>
              </ResponsiveContainer>
              <p className="note">
                Darker bars are inside the 80% interval: in 8 of 10 simulated
                innings the total lands there. The median is the middle outcome
                — half of simulations finish above it, half below.
              </p>
              </>)}
              {result.batters && (<>
              <h3>Batters — additional runs from here</h3>
              <table>
                <thead>
                  <tr><th>Batter</th><th>Median</th><th>80% interval</th><th>P(out)</th><th>P(50)</th><th>P(100)</th></tr>
                </thead>
                <tbody>
                  {result.batters.slice(0, 7).map((b) => (
                    <tr key={b.player_id}>
                      <td>{b.name}</td>
                      <td>{num(b.additional_runs.median, 0)}</td>
                      <td>{num(b.additional_runs.p10, 0)}–{num(b.additional_runs.p90, 0)}</td>
                      <td>{pct(b.dismissal_probability, 0)}</td>
                      <td>{pct(b.prob_50, 0)}</td>
                      <td>{pct(b.prob_100, 0)}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
              </>)}
              {result.bowlers && (<>
              <h3>Bowlers — additional wickets from here</h3>
              <table>
                <thead>
                  <tr><th>Bowler</th><th>Median wkts</th><th>P(≥1)</th><th>P(≥3)</th><th>Median runs conceded</th></tr>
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
              </>)}
              <p className="note">
                {result.n_sims.toLocaleString()} simulations, seed {result.seed}.
                Intervals are 10th–90th percentiles. Re-running with the same
                inputs and seed gives the same numbers.
              </p>
            </>
          ) : (
            <p className="note">
              Set a match state (or tap a preset) and run. A chase shows
              win/tie/loss probabilities; a first innings shows the total
              distribution.
            </p>
          )}
        </div>
      </div>
    </section>
  );
}

function ModelReport() {
  const query = useQuery({ queryKey: ["model-report"], queryFn: fetchModelReport });
  if (query.isPending)
    return (
      <p className="loading">
        <span className="spinner" aria-hidden="true" /> Loading model report…
      </p>
    );
  if (query.isError)
    return <ErrorBox message={query.error.message} onRetry={() => query.refetch()} />;
  const report = query.data;
  const replay = report.simulator_replay;
  const calibration = report.calibration_by_class.map((c) => ({
    outcome: OUTCOME_SHORT[c.outcome] ?? c.outcome,
    predicted: c.predicted * 100,
    observed: c.observed * 100,
  }));
  const served = report.served_model_metrics;
  return (
    <section>
      <h2>Model Report</h2>
      <p className="lede">
        Why you should (and shouldn&apos;t) trust the numbers on the other
        tabs: how the model scored on a season it never trained on, whether
        its probabilities are honest, and what it can&apos;t do.
      </p>
      <p className="headline">
        On held-out 2025, the served model&apos;s next-ball log loss was{" "}
        <strong>{served.log_loss.toFixed(4)}</strong> — better than logistic
        regression, and its 80% innings-total intervals contained the actual
        total <strong>{pct(Number(replay.coverage_80), 0)}</strong> of the
        time in replay.
      </p>
      <div className="card">
        <p><strong>Model:</strong> {report.model}</p>
        <p><strong>Training:</strong> {report.training_window}</p>
        <p><strong>Validation:</strong> {report.validation_window}</p>
        <p><strong>Sealed test:</strong> {report.sealed_test}</p>
        <p><strong>Metric:</strong> {report.primary_metric}</p>
        <Help title="What is log loss?">
          <p>
            Log loss scores probability forecasts: it rewards putting high
            probability on what actually happened and punishes confident
            wrongness heavily. Lower is better. A model that always guesses
            the league-average outcome distribution scores about 1.67 here;
            the served model&apos;s {served.log_loss.toFixed(4)} means its
            player/state-aware probabilities are meaningfully sharper — while
            still being probabilities, not certainties.
          </p>
        </Help>
      </div>
      <div className="grid">
        <div className="card">
          <h3>Model ladder (2025 validation)</h3>
          <table>
            <thead><tr><th>Model</th><th>Log loss ↓</th><th>ECE ↓</th></tr></thead>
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
            ECE (expected calibration error) measures whether "30% chances"
            happen about 30% of the time; lower is more honest. Served model
            vs logistic regression: Δ log loss{" "}
            {served.bootstrap_vs_logistic.mean_diff.toFixed(4)} (95% CI{" "}
            {served.bootstrap_vs_logistic.ci_95
              .map((v) => v.toFixed(4))
              .join(" to ")}
            ). {served.bootstrap_vs_logistic.note}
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
          <Help title="What does interval coverage mean?">
            <p>
              If the simulator is well calibrated, an 80% interval should
              contain the actual final total about 80% of the time. Much
              lower means overconfident; much higher means the intervals are
              wider than they need to be.
            </p>
          </Help>
        </div>
        <div className="card">
          <h3>Calibration by outcome (2025)</h3>
          <p className="note">
            Predicted vs actually observed frequency per outcome. Close bars =
            honest probabilities.
          </p>
          <ResponsiveContainer width="100%" height={300}>
            <BarChart data={calibration} margin={{ top: 8, right: 8, bottom: 8, left: 0 }}>
              <CartesianGrid strokeDasharray="3 3" vertical={false} />
              <XAxis dataKey="outcome" interval={0} angle={-25} textAnchor="end" height={50}
                tick={{ fill: "currentColor", fontSize: 12 }} />
              <YAxis unit="%" tick={{ fill: "currentColor", fontSize: 12 }} />
              <Tooltip formatter={(v) => `${Number(v ?? 0).toFixed(2)}%`} />
              <Bar dataKey="predicted" name="Predicted" fill="#1e3a5f" />
              <Bar dataKey="observed" name="Observed" fill="#c2410c" />
            </BarChart>
          </ResponsiveContainer>
          <h3>Enrichment ablations</h3>
          <p className="note">
            Extra data only stays in the model if it measurably helps on
            held-out data. Neither of these did, so both are off.
          </p>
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
      {report.per_competition && report.per_competition.length > 0 && (
        <div className="card">
          <h3>Validation by competition (2025)</h3>
          <p className="note">
            One pooled model across men's T20 leagues and internationals.
            Log loss lower is better; phase/logistic are baselines trained
            on pre-2025 data only.
          </p>
          <table>
            <thead>
              <tr>
                <th>Competition</th><th>Matches</th><th>Log loss ↓</th>
                <th>ECE ↓</th><th>Phase</th><th>Logistic</th>
              </tr>
            </thead>
            <tbody>
              {report.per_competition.map((row) => (
                <tr key={row.competition_id}>
                  <td>{row.name}</td>
                  <td>{row.matches}</td>
                  <td>{row.log_loss.toFixed(4)}</td>
                  <td>{row.ece.toFixed(4)}</td>
                  <td>{row.phase_log_loss?.toFixed(4) ?? "—"}</td>
                  <td>{row.logistic_log_loss?.toFixed(4) ?? "—"}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {report.test && (
        <div className="card">
          <h3>Men&apos;s Test / first-class model (2025 validation)</h3>
          <p><strong>Model:</strong> {report.test.model}</p>
          <p><strong>Training:</strong> {report.test.training_window}</p>
          <p><strong>Validation:</strong> {report.test.validation_window}</p>
          <p><strong>Pooling / weather gates:</strong> {report.test.gate}</p>
          <p><strong>Particle filter:</strong> {report.test.particle_filter}</p>
          <table>
            <thead>
              <tr><th>Model</th><th>Log loss</th><th>ECE</th></tr>
            </thead>
            <tbody>
              {report.test.ladder.map((row) => (
                <tr key={row.model}>
                  <td>{row.model}</td>
                  <td>{num(row.log_loss, 4)}</td>
                  <td>{row.ece == null ? "—" : num(row.ece, 4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="note">
            Simulator replay: {String(report.test.simulator_replay.protocol)}{" "}
            win/draw/loss log loss{" "}
            {num(Number(report.test.simulator_replay.wdl_log_loss ?? 0), 3)}{" "}
            vs climatology{" "}
            {num(Number(report.test.simulator_replay.climatology_log_loss ?? 0), 3)},
            innings-total median bias{" "}
            {num(Number(report.test.simulator_replay.bias_runs ?? 0), 1)} runs.
            Draws are under-predicted early in a match; see the milestone
            report.
          </p>
          <ul>
            {report.test.limitations.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
      )}
      {report.odi && (
        <div className="card">
          <h3>Men&apos;s ODI / List A model (2025 validation)</h3>
          <p><strong>Model:</strong> {report.odi.model}</p>
          <p><strong>Training:</strong> {report.odi.training_window}</p>
          <p><strong>Validation:</strong> {report.odi.validation_window}</p>
          <p><strong>Pooling gate:</strong> {report.odi.gate}</p>
          {report.odi.weather_gate && (
            <p><strong>Weather gate:</strong> {report.odi.weather_gate}</p>
          )}
          <p><strong>Particle filter:</strong> {report.odi.particle_filter}</p>
          <table>
            <thead><tr><th>Model</th><th>Log loss ↓</th><th>ECE ↓</th></tr></thead>
            <tbody>
              {report.odi.ladder.map((row) => (
                <tr key={row.model}>
                  <td>{row.model}</td>
                  <td>{row.log_loss.toFixed(4)}</td>
                  <td>{row.ece === null ? "—" : row.ece.toFixed(4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="note">
            Simulator replay: {String(report.odi.simulator_replay.protocol)} 80%
            interval coverage {pct(Number(report.odi.simulator_replay.coverage_80))},
            bias {num(Number(report.odi.simulator_replay.bias_runs), 2)} runs, chase
            win log loss {num(Number(report.odi.simulator_replay.chase_win_log_loss), 3)}.
          </p>
          {report.odi.per_competition && report.odi.per_competition.length > 0 && (
            <table>
              <thead>
                <tr>
                  <th>Competition</th><th>Matches</th><th>Log loss ↓</th>
                  <th>ECE ↓</th><th>Phase</th><th>Logistic</th>
                </tr>
              </thead>
              <tbody>
                {report.odi.per_competition.map((row) => (
                  <tr key={row.competition_id}>
                    <td>{row.name}</td>
                    <td>{row.matches}</td>
                    <td>{row.log_loss.toFixed(4)}</td>
                    <td>{row.ece.toFixed(4)}</td>
                    <td>{row.phase_log_loss?.toFixed(4) ?? "—"}</td>
                    <td>{row.logistic_log_loss?.toFixed(4) ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {report.odi.data_sources?.map((s) => (
            <p key={s.name} className="note">
              <strong>{s.name}</strong> — {s.licence}. {s.use}
            </p>
          ))}
          <ul>
            {report.odi.limitations.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
      )}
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


function Live() {
  const [selected, setSelected] = useState<string | null>(
    () => urlParams().get("live_match"),
  );
  const list = useQuery({
    queryKey: ["live-matches"],
    queryFn: fetchLiveMatches,
    refetchInterval: 30_000,
  });
  const detail = useQuery({
    queryKey: ["live-match", selected],
    queryFn: () => fetchLiveMatch(selected as string),
    enabled: selected !== null,
    refetchInterval: 30_000,
  });
  const pick = (id: string) => {
    setSelected(id);
    const params = urlParams();
    params.set("screen", "live");
    params.set("live_match", id);
    window.history.replaceState(null, "", `?${params.toString()}`);
  };
  const payload = list.data;
  const matches = payload?.data ?? [];
  const groups: [string, typeof matches][] = [
    ["Live now", matches.filter((m) => m.state === "in")],
    ["Upcoming", matches.filter((m) => m.state === "pre")],
    ["Recent", matches.filter((m) => m.state === "post")],
  ];
  const d = detail.data?.data;
  const pred = detail.data?.predictions;
  const sim = pred?.simulation;
  const chase = sim?.innings.chase;
  return (
    <section>
      <p className="lede">
        Live scores refresh every 30 seconds. Predictions run for supported
        men's T20, ODI/List A and Test/first-class competitions in the served bundle;
        women's, 100-ball and unrecognised competitions are
        score-only rather than fed through the wrong model. If the feed is
        down, enter the state manually in the Matchup Lab / Match Simulator.
      </p>
      {list.isPending ? (
        <p className="loading"><span className="spinner" aria-hidden="true" /> Loading live matches…</p>
      ) : list.isError ? (
        <ErrorBox message={`Live feed unavailable: ${list.error.message}`} onRetry={() => list.refetch()} />
      ) : !payload?.available ? (
        <div className="card"><p className="error">Live feed unavailable{payload?.error ? `: ${payload.error}` : ""}. The rest of the app still works — try the Matchup Lab.</p></div>
      ) : (
        <>
          <p className={`feed-status${payload.feed_delayed ? " delayed" : ""}`}>
            Source: {payload.source ?? "unofficial feed"}
            {payload.age_seconds != null && <> · updated {Math.round(payload.age_seconds)}s ago</>}
            {payload.feed_delayed && <> · feed delayed — showing last good state</>}
          </p>
          <div className="grid">
            <div>
              {groups.map(([label, group]) =>
                group.length ? (
                  <div className="card" key={label}>
                    <h2>{label}</h2>
                    <div className="live-list">
                      {group.map((m) => (
                        <button key={m.id} className={`live-match${selected === m.id ? " selected" : ""}`} onClick={() => pick(m.id)}>
                          <span className="meta">{m.competition || m.description}{m.format ? ` · ${m.format}` : ""}</span>
                          <div className="teams">
                            {m.teams.map((t) => `${t.name}${t.score ? ` ${t.score}` : ""}`).join("  vs  ") || m.name}
                          </div>
                          <span className={`live-badge${m.state === "in" ? " live" : ""}`}>{m.state === "in" ? "LIVE" : m.status_text}</span>
                          {m.predictions_available ? (
                            <span className="live-badge predictions">Predictions</span>
                          ) : (
                            <span className="live-badge">Score only</span>
                          )}
                        </button>
                      ))}
                    </div>
                  </div>
                ) : null,
              )}
            </div>
            <div>
              {selected === null ? (
                <div className="card"><p className="note">Pick a match to see its live state and, for supported games, predictions.</p></div>
              ) : detail.isPending ? (
                <p className="loading"><span className="spinner" aria-hidden="true" /> Loading match…</p>
              ) : detail.isError || !d ? (
                <div className="card"><p className="error">Match feed unavailable{detail.data?.error ? `: ${detail.data.error}` : ""}.</p></div>
              ) : (
                <div className="card">
                  <h2>{d.name}</h2>
                  <p className="note">{d.competition}{d.venue ? ` · ${d.venue}` : ""} · {d.status_text}</p>
                  {d.innings && (
                    <div className="stats">
                      <div><span>{d.innings.batting_team}</span><strong>{d.innings.score}/{d.innings.wickets}</strong></div>
                      <div><span>Overs</span><strong>{d.innings.overs ?? "—"}</strong></div>
                      {d.innings.target_runs != null && (
                        <div><span>Target</span><strong>{d.innings.target_runs}</strong></div>
                      )}
                      {d.striker && <div><span>Striker</span><strong>{d.striker.name} {d.striker.runs} ({d.striker.balls_faced})</strong></div>}
                      {d.non_striker && <div><span>Non-striker</span><strong>{d.non_striker.name} {d.non_striker.runs} ({d.non_striker.balls_faced})</strong></div>}
                      {d.current_bowler && <div><span>Bowler</span><strong>{d.current_bowler.name}</strong></div>}
                    </div>
                  )}
                  {pred?.available && sim ? (
                    <>
                      {sim.innings.final_score && (
                      <p className="headline">
                        Projected {sim.test_match ? "current-innings " : ""}total: median {num(sim.innings.final_score.median)} (
                        80% interval {num(sim.innings.final_score.p10)}–{num(sim.innings.final_score.p90)}),
                        from {pred.n_sims?.toLocaleString()} simulations.
                        {sim.next_over && (
                          <> Next over: median {num(sim.next_over.runs.median)} runs,{" "}
                          {pct(sim.next_over.prob_wicket)} chance of a wicket.</>
                        )}
                      </p>
                      )}
                      <TestMatchPanel result={sim} />
                      {chase && d.innings && (
                        <WinGauge win={chase.win} tie={chase.tie} loss={chase.loss}
                          battingTeam={d.innings.batting_team} bowlingTeam={d.innings.bowling_team} />
                      )}
                      {chase && sim.innings.chase_method === "exact-dp" && (
                        <p className="note">
                          Win probability computed exactly by dynamic
                          programming (no sampling error; discarded mass{" "}
                          {pct(sim.innings.chase_discarded_mass ?? 0, 2)}
                          {sim.innings.chase_conditions === "posterior-mean"
                            ? "; at the estimated conditions for this match"
                            : ""}).
                        </p>
                      )}
                      {pred.conditions?.enabled && (
                        <p className="note">
                          {pred.conditions.label} — estimated from{" "}
                          {pred.conditions.balls_observed} ball
                          {pred.conditions.balls_observed === 1 ? "" : "s"} observed
                          live in this match (particle filter; balls bowled
                          before you opened this page are not reconstructed).
                        </p>
                      )}
                      {pred.next_ball && (
                        <>
                          <h3>Next ball</h3>
                          <div className="prob-bars">
                            {pred.next_ball.distribution.map((row) => (
                              <div className="prob-row" key={row.outcome}>
                                <span className="prob-label">{OUTCOME_LABELS[row.outcome] ?? row.outcome}</span>
                                <span className="prob-track">
                                  <span className="prob-fill" style={{ width: `${Math.max(row.probability * 100, 1)}%`, background: "var(--accent)" }} />
                                </span>
                                <span className="prob-value">{pct(row.probability)}</span>
                              </div>
                            ))}
                          </div>
                        </>
                      )}
                      {pred.mapping && (
                        <p className="note">
                          Player mapping: batting order {String(pred.mapping.batting_order_known)},
                          bowling pool {String(pred.mapping.bowling_pool_known)}
                          {pred.mapping.venue_known === false && "; venue not in model history (league-average priors)"}.
                        </p>
                      )}
                      {pred.weather?.available && (
                        <p className="note">
                          ODI morning weather included. Weather data by{" "}
                          <a href="https://open-meteo.com">Open-Meteo.com</a> (CC BY 4.0).
                        </p>
                      )}
                      {pred.weather && !pred.weather.available && (
                        <p className="note">
                          ODI weather unavailable for this venue; typical (median)
                          conditions used.
                        </p>
                      )}
                    </>
                  ) : (
                    <p className="note">{pred?.reason ?? d.predictions_reason}</p>
                  )}
                </div>
              )}
            </div>
          </div>
          <p className="note">{payload.note}</p>
        </>
      )}
    </section>
  );
}

export default function App() {
  const [screen, setScreen] = useState<Screen>(() => {
    const raw = urlParams().get("screen");
    return raw === "live" || raw === "simulator" || raw === "whatif" || raw === "report"
      ? raw
      : "matchup";
  });
  const metadataQuery = useQuery({ queryKey: ["metadata"], queryFn: fetchMetadata });
  const selectScreen = (next: Screen) => {
    setScreen(next);
    window.history.replaceState(null, "", `?screen=${next}`);
  };
  return (
    <div className="app">
      <header className="topbar">
        <div className="topbar-inner">
          <div className="brand">
            <div className="brand-mark" aria-hidden="true">CP</div>
            <div>
              <div className="brand-title-row">
                <h1>Cricket Predictor</h1>
                {metadataQuery.data && (
                  <span className="model-pill">{metadataQuery.data.model_version}</span>
                )}
              </div>
              <p className="brand-sub">
                Probabilistic men&apos;s T20, ODI &amp; Test predictions — distributions, not certainties.
              </p>
            </div>
          </div>
          <nav aria-label="Primary navigation">
            {(
              [
                ["live", "Live"],
                ["matchup", "Matchup Lab"],
                ["simulator", "Match Simulator"],
                ["whatif", "What-If"],
                ["report", "Model Report"],
              ] as [Screen, string][]
            ).map(([key, label]) => (
              <button
                key={key}
                type="button"
                className={screen === key ? "active" : ""}
                aria-pressed={screen === key}
                onClick={() => selectScreen(key)}
              >
                {label}
              </button>
            ))}
          </nav>
        </div>
      </header>
      <main>
        {screen === "live" ? (
          <Live />
        ) : screen === "report" ? (
          <ModelReport />
        ) : metadataQuery.isPending ? (
          <p className="loading">
            <span className="spinner" aria-hidden="true" /> Loading players,
            teams and venues…
          </p>
        ) : metadataQuery.isError ? (
          <ErrorBox
            message={`Could not load metadata: ${metadataQuery.error.message}`}
            onRetry={() => metadataQuery.refetch()}
          />
        ) : screen === "matchup" ? (
          <MatchupLab metadata={metadataQuery.data} />
        ) : screen === "whatif" ? (
          <WhatIf metadata={metadataQuery.data} />
        ) : (
          <Simulator metadata={metadataQuery.data} />
        )}
      </main>
      <footer>
        <p>
          Ball-by-ball data: <a href="https://cricsheet.org">Cricsheet</a> (Open
          Data Commons Attribution License). Weather data by{" "}
          <a href="https://open-meteo.com">Open-Meteo.com</a> (CC BY 4.0).
          Personal, non-commercial project.
          Probabilities are model estimates — see the Model Report for held-out
          performance and limitations.
        </p>
      </footer>
    </div>
  );
}
