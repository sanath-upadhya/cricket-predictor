# Logging

Everything that can go wrong writes one JSON line with a fixed `event` name.
Build alerts on `event` and `level`, never on the wording of `msg`.

```json
{"ts": "2026-12-31T12:00:00.000+00:00", "level": "ERROR", "service": "cricket-api", "event": "sim.timeout", "msg": "simulation timed out; ...", "logger": "cricket_predictor.api", "request_id": "3f0c...", "operation": "simulate", "timeout_seconds": 120.0}
```

| Level | Meaning | Alerting |
|---|---|---|
| `ERROR` | Broken for a visitor or a job | Alert |
| `WARNING` | Handled, or running degraded | Alert when it repeats |
| `INFO` | Normal activity | Context and rates only |

## Where the logs are

| `service` | What it is | Where to read it |
|---|---|---|
| `cricket-api` | Web app | `docker compose logs cricket` (stderr) |
| `cricket-cli` | Data, training and bundle commands | stderr of the command; results stay on stdout |
| `cricket-deploy` | `deploy/auto-deploy.sh` | `journalctl -u cricket-deploy.service -o cat` |
| `cricket-bundle-deploy` | `deploy/bundle_deploy.py` | same journal |

In an interactive terminal the web app and the commands print readable text
instead of JSON. Docker and systemd print a few plain lines of their own around
these, so skip any line that does not parse as JSON.

Fields on every line: `ts` (UTC), `level`, `service`, `event`, `msg`. The web
app and commands add `logger`, and errors add `error_type`, `error` and often
`traceback`. Lines written while serving a request share a `request_id`, which
the response also returns as `X-Request-ID`, so one failure can be followed
across lines. Request bodies and visitor addresses are never logged.

## Settings

| Variable | Default | |
|---|---|---|
| `CRICKET_LOG_LEVEL` | `INFO` | `DEBUG` also shows successful health checks |
| `CRICKET_LOG_FORMAT` | automatic | `json` or `text` |
| `CRICKET_SLOW_REQUEST_MS` | `15000` | Requests at least this slow become warnings |

## Events: web app

| Event | Level | Meaning | Suggested alert |
|---|---|---|---|
| `bundle.load_failed` | ERROR | Model bundle unreadable; no predictions | Any |
| `model.invalid_output` | ERROR | Model produced NaN, negative or misshapen probabilities | Any |
| `http.unhandled_exception` | ERROR | A bug reached the visitor as a 500; has the traceback | Any |
| `sim.timeout` | ERROR | Simulation passed its time limit and still blocks the queue | Any |
| `live.prediction_failed` | ERROR | A supported live match could not be predicted | 3 in 10 minutes |
| `live.fetch_failed` | ERROR, or WARNING for a single match | Every live source failed. `consecutive_failures` counts up | ERROR with `consecutive_failures` of 3 or more |
| `http.request` | INFO; WARNING if slow; ERROR for 5xx | One per request: `route`, `status`, `duration_ms` | 5xx above 2% over 5 minutes, or slow requests repeating |
| `live.source_failed` | WARNING | One source failed; the next is tried. The site may look fine | Same `source` for 1 hour |
| `live.no_matches` | WARNING | A source answered with nothing; its page has probably changed | Lasts 1 hour |
| `live.state_regressed` | WARNING | Score went backwards; last good score kept | 10 in 1 hour |
| `live.names_unmatched` | WARNING | Player or venue not in the bundle; averages used | Daily summary |
| `request.rejected` | WARNING | Valid-looking request refused with 404, 422 or 503. Usually input, sometimes a simulator fault | Sudden rise |
| `sim.exact_dp_failed` | WARNING | Exact chase odds failed; simulated odds shown | 5 in 1 hour |
| `client.error` | WARNING | JavaScript error in a visitor's browser. Public endpoint, so treat the text as untrusted | 5 in 10 minutes |
| `bundle.component_missing` | WARNING | Bundle lacks Test calibration data | Any |
| `config.invalid` | WARNING | A setting was ignored | Any |
| `live.recovered` | INFO | Live feed is back | Use to close `live.fetch_failed` |
| `live.prediction_unavailable` | INFO | Normal gap, such as an innings break | None |
| `live.filter_reset` | INFO | Score corrected; conditions estimate restarted | None |
| `sim.completed` | INFO | `duration_ms` and `queue_ms` for each simulation | `queue_ms` above 30000 |
| `bundle.loaded` | INFO | Model version and load time | None |
| `app.started`, `app.stopped` | INFO | Web app lifecycle | 3 starts in 15 minutes means a crash loop |

Lines from libraries have an event of `log.` plus the logger name. A 500 also
produces `log.uvicorn.error`, so alert on `http.unhandled_exception` only.

## Events: commands

| Event | Level | Meaning | Suggested alert |
|---|---|---|---|
| `job.failed` | ERROR | A command stopped with an error | Any |
| `ingest.download_failed` | ERROR | A Cricsheet download failed | Any |
| `train.loss_not_finite` | ERROR | Training diverged | Any |
| `train.reference_missing` | WARNING | IPL comparison skipped; ships the dual bundle | Any |
| `weather.retry` | WARNING | A weather request is being retried | None; `job.failed` follows if it gives up |
| `job.started`, `job.completed`, `job.progress` | INFO | Progress, with `duration_seconds` at the end | None |

## Events: deployment

| Event | Level | Meaning | Suggested alert |
|---|---|---|---|
| `deploy.failed` | ERROR | New release was unhealthy | Any |
| `deploy.rollback_failed` | ERROR | Site is probably down; needs a person | Any, urgent |
| `deploy.pull_failed` | ERROR | Could not pull the image | 3 in a row |
| `deploy.rolling_back`, `deploy.rolled_back` | WARNING | Old release is being, or has been, restored | None; follows `deploy.failed` |
| `deploy.rollback_unavailable` | WARNING | Deploying without a way back | Any |
| `deploy.skipped_failed` | WARNING | Still on the old release; repeats every cycle | Once a day |
| `deploy.started`, `deploy.completed`, `deploy.already_running` | INFO | Normal activity | None |
| `bundle_deploy.failed` | ERROR | New bundle rejected; `reason` says why | Any |
| `bundle_deploy.rollback_failed` | ERROR | Site is probably down; needs a person | Any, urgent |
| `bundle_deploy.crashed` | ERROR | Deployer hit an unexpected error, such as a full disk | Any |
| `bundle_deploy.recreate_failed`, `bundle_deploy.incompatible` | ERROR | Detail behind `bundle_deploy.failed` | None; avoid double alerts |
| `bundle_deploy.not_serving` | WARNING | Expected model is not the one being served | Any |
| `bundle_deploy.rolled_back` | WARNING | Old bundle restored | None; follows `bundle_deploy.failed` |
| `bundle_deploy.skipped_failed` | WARNING | Still on the old bundle; repeats every cycle | Once a day |
| `bundle_deploy.check_skipped`, `bundle_deploy.download_failed` | WARNING | GitHub unreachable or asset missing; retries next cycle | Lasts 1 hour |
| `bundle_deploy.started`, `bundle_deploy.completed`, `bundle_deploy.dry_run` | INFO | Normal activity | None |

## What logs cannot tell you

A server that is off, out of memory or stuck writes nothing. Pair these alerts
with an outside check of `/api/healthz` that requires `"bundle_loaded": true`,
not just a 200, because the endpoint answers 200 without a bundle too.
