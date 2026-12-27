# Deploying the Cricket Predictor

Exact steps to put the app on the VPS at **https://cricket.sanathupadhya.com**,
following the server's existing pattern (`sanath-upadhya/server-edge`): each app
is its own Compose project publishing a port on `127.0.0.1` only, and Caddy
forwards the subdomain to it. Hold'em is 3000, Churn of Ages 3200, the contact
sender 3300; **Cricket Predictor is 3400**.

Prerequisites: the Milestone 7 PR in `cricket-predictor` and the cricket site
PR in `server-edge` are merged. You need SSH access to the server and access
to the Cloudflare DNS settings for sanathupadhya.com. The only placeholder
below is `<server>` (your SSH host). Server access follows your usual
pattern: connect as `sanath@<server>`, then `sudo -i` on the box for root
work — nothing below logs in as root directly.

## 1. DNS

In Cloudflare, add a record for the new name pointing straight at the server
(**DNS only**, grey cloud — Caddy needs to see visitors' real addresses and
answer Let's Encrypt's checks itself):

| Type | Name | Content | Proxy status |
|---|---|---|---|
| A | `cricket` | the same IPv4 address as `poker` / `churn` | DNS only |

(If the other names also have AAAA records, add the matching AAAA for
`cricket` too.) Check it resolves before continuing:

```bash
dig +short cricket.sanathupadhya.com
```

## 2. Get the serving bundle

The bundle (model weights, fitted encoder/vocabularies, end-of-2025 player
snapshots, simulator event table, picker metadata) is **not** in the public
repo and is not baked into the Docker image. It can only be built where the
pipeline artifacts already are (`data/processed/` and
`artifacts/milestone-4/` present, with the project's `.venv`) — a fresh
clone has neither, so `build-bundle` will not run there:

```bash
cd ~/path/to/cricket-predictor   # a checkout WITH pipeline artifacts
git pull --ff-only origin main
.venv/bin/cricket-predictor build-bundle
du -sh artifacts/serving-bundle
```

Expected: about **3.7 MB**, built in well under a minute. If you don't have
such a checkout handy, use a prebuilt bundle supplied as a zip instead
(unzip it so you have an `artifacts/serving-bundle/` directory) — that is
how the first production deploy was done. (Building on the server instead
would mean running the whole data + training pipeline there; don't.) The
bundle contains no 2026 data — that season is the sealed final test, and
the builder filters it out of every input.

## 3. Clone the app on the server and copy the bundle up

From your Mac, copy the bundle to `/tmp` as `sanath`:

```bash
scp -r artifacts/serving-bundle sanath@<server>:/tmp/
```

Then on the server, as root via `sudo -i`, clone and move it into place:

```bash
ssh sanath@<server>
sudo -i
git clone https://github.com/sanath-upadhya/cricket-predictor.git /opt/cricket
mkdir -p /opt/cricket/artifacts
mv /tmp/serving-bundle /opt/cricket/artifacts/
chmod -R a+rX /opt/cricket/artifacts/serving-bundle
```

The `chmod` matters: the container runs as a non-root user, and a bundle
that arrives via zip/scp/root-move can be unreadable to it — the container
then crash-loops with `PermissionError` on `/bundle/manifest.json`. This
bit us on the first production deploy; always run it after copying a bundle.

## 4. Build and start the container

Still on the server as root (or reconnect with `ssh sanath@<server>` then
`sudo -i`):

```bash
cd /opt/cricket
docker compose up --detach --build --wait
docker compose ps
```

(`--build` is for this first deploy and local development. Once release
automation below is set up, production runs the GHCR image and updates
itself; `--build` is then only a manual fallback.)

The first build downloads the CPU-only PyTorch wheel and builds the frontend;
expect a few minutes and roughly 1–1.5 GB of image. `--wait` blocks until the
healthcheck passes (bundle load is a few seconds once the image exists).
The container publishes `127.0.0.1:3400` only, restarts unless stopped, and
is limited to 1.5 GB RAM / 2 CPUs in `docker-compose.yml`.

Verify locally on the server before touching Caddy:

```bash
curl -s http://127.0.0.1:3400/api/healthz
# {"status":"ok","model_version":"m4-neural-ensemble-v1","bundle_loaded":true}

curl -s http://127.0.0.1:3400/api/model-report | head -c 200; echo
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:3400/   # 200
```

A next-ball prediction (IDs come from `/api/metadata`; this uses the first
two players it lists — any valid IDs work):

```bash
curl -s http://127.0.0.1:3400/api/metadata > /tmp/meta.json
python3 - <<'PY'
import json
meta = json.load(open("/tmp/meta.json"))
bat, bowl = meta["teams"][0], meta["teams"][1]
by_id = {p["player_id"]: p for p in meta["players"]}
pool = sorted((p["player_id"] for p in bowl["squad"]),
              key=lambda pid: -by_id.get(pid, {}).get("balls_bowled", 0))[:6]
print(json.dumps({
    "batting_team": bat["name"], "bowling_team": bowl["name"],
    "striker_id": bat["squad"][0]["player_id"],
    "non_striker_id": bat["squad"][1]["player_id"],
    "bowler_id": pool[0], "venue_id": meta["venues"][0]["venue_id"],
    "innings_number": 2, "over": 15, "ball_in_over": 2,
    "score": 140, "wickets": 4, "target_runs": 181,
    "striker_runs": 52, "striker_balls": 30,
}))
PY
# paste the JSON it prints into:
curl -s -X POST http://127.0.0.1:3400/api/predict/next-ball \
  -H 'Content-Type: application/json' -d '<paste JSON here>'
```

You should get a 10-outcome probability distribution summing to 1.

## 5. Put Caddy in front

The `server-edge` PR adds `caddy/sites/cricket.caddy` plus a
`cricket_rate_limits` snippet (simulations capped at 20/minute per visitor;
the app itself also caps a run at 5,000 simulations and runs one at a time).
Merging that PR deploys itself within about a minute via the
`server-edge-deploy` timer. To do it by hand, or to check:

```bash
cd /opt/server-edge && ./scripts/deploy.sh
docker compose logs --tail 50 caddy   # certificate for cricket.* obtained
```

Order matters only for the certificate: DNS (step 1) must resolve before
Caddy can get it; until then Caddy retries and the other sites are unaffected.

## 6. Verify from anywhere

```bash
curl -sI https://cricket.sanathupadhya.com          # 200, strict-transport-security
curl -sI http://cricket.sanathupadhya.com           # 308 to https://
curl -s https://cricket.sanathupadhya.com/api/healthz
```

Then open https://cricket.sanathupadhya.com and run one Matchup Lab
prediction and one simulation. Add the link to the personal site whenever
you like — the served model is Cricsheet-only, so a public demo is clean.

## Release automation (one-time setup)

After this setup, deploying is: merge PR → cut a `vX.Y.Z` tag → the server
updates itself within ~5 minutes. GitHub Actions builds the image and
pushes it to GHCR; a systemd timer on the server
(`deploy/auto-deploy.sh`) pulls `latest`, restarts onto it if it changed,
verifies `/api/healthz`, and rolls back to the previous image if the new
one is unhealthy (a failed image is recorded in `/opt/cricket/.deploy-state`
and not retried until a newer release replaces it).

Order matters — do these in sequence:

1. **Merge the release-automation PR**, then update the server checkout so
   it has the new compose file and deploy script (image releases are
   automatic after setup; repo changes like compose/script/systemd are
   always pulled manually, so a bad compose change on `main` can't break
   the deployer unattended):

   ```bash
   ssh sanath@<server>
   sudo -i
   cd /opt/cricket && git pull --ff-only origin main
   ```

2. **Add the workflow file via the GitHub web UI.** Muse's GitHub
   integration cannot write `.github/workflows/*`, so the workflow ships
   as a template at `deploy/github-workflows/release.yml`. In the repo on
   github.com: **Add file → Create new file**, name it
   `.github/workflows/release.yml`, paste the template's contents, commit
   to `main`. (Or from a local clone: copy the file to that path, commit,
   push.)

3. **Cut the first release tag** (see "Updating" below). The Actions run
   tests, builds, and pushes
   `ghcr.io/sanath-upadhya/cricket-predictor:vX.Y.Z` and `:latest`.

4. **Make the GHCR package public** so the server can pull without
   credentials: on GitHub, your profile → **Packages** →
   `cricket-predictor` → **Package settings** → **Change visibility** →
   Public. (The image contains no secrets and no model bundle — the bundle
   stays a server-side volume — so public is safe and matches the public
   repo. The alternative is `docker login ghcr.io` on the server with a
   `read:packages` token.) Verify from the server:
   `docker pull ghcr.io/sanath-upadhya/cricket-predictor:latest`.

5. **Install the systemd units** on the server (root via `sudo -i`):

   ```bash
   cp /opt/cricket/deploy/systemd/cricket-deploy.{service,timer} /etc/systemd/system/
   systemctl daemon-reload
   systemctl enable --now cricket-deploy.timer
   systemctl list-timers cricket-deploy.timer
   journalctl -u cricket-deploy.service -n 20
   ```

   The first timer run performs the transition from the locally built
   image to the released GHCR image. To trigger a check immediately
   instead of waiting: `systemctl start cricket-deploy.service`, then
   watch `journalctl -u cricket-deploy.service -f`. Note the script is
   invoked via `bash` on purpose — snapshot pushes don't preserve the
   executable bit.

## Logs and resource check

```bash
cd /opt/cricket
docker compose logs -f cricket        # request log lines with timings
docker stats --no-stream              # memory/CPU next to the other apps
```

Expect roughly 300–450 MB resident for the cricket container. Rate-limit
refusals show in Caddy's log: `cd /opt/server-edge && docker compose logs
caddy | grep "rate limit exceeded"`.

## Updating to a future version

Code/frontend updates are release-tag driven (after the one-time setup
above):

1. Merge the PR to `main` (CI `test` must pass, as usual).
2. Cut a tag: on GitHub, **Releases → Draft a new release → Choose a tag**
   → type `vX.Y.Z` (new tag, target `main`) → **Publish release**. Or from
   a local clone: `git tag vX.Y.Z && git push origin vX.Y.Z`. The release
   workflow refuses tags that aren't on `main`.
3. Actions runs the tests, builds the image, and pushes
   `ghcr.io/sanath-upadhya/cricket-predictor:vX.Y.Z` + `:latest`.
4. Within ~5 minutes the server's `cricket-deploy` timer pulls the new
   image, restarts the container, and health-checks it, rolling back
   automatically if unhealthy. Watch it with
   `journalctl -u cricket-deploy.service -f` (root via `sudo -i`), or
   force an immediate check with `systemctl start cricket-deploy.service`.
5. Verify: `curl -s https://cricket.sanathupadhya.com/api/healthz`.

Two things remain manual, by design:

- **Repo changes** (`docker-compose.yml`, `deploy/auto-deploy.sh`, systemd
  units): `cd /opt/cricket && git pull --ff-only origin main` on the
  server (root via `sudo -i`); re-copy systemd units and
  `systemctl daemon-reload` if they changed. This keeps a bad compose
  change from reaching the deployer unattended.
- **Model bundle updates**: build or obtain the new bundle (step 2),
  `scp -r artifacts/serving-bundle sanath@<server>:/tmp/`, then on the
  server (root via `sudo -i`) keep the old one
  (`cp -r artifacts/serving-bundle artifacts/serving-bundle.prev`),
  replace it, `chmod -R a+rX artifacts/serving-bundle`, and
  `docker compose restart cricket`. Bundle changes don't need a release
  tag unless code changed too.

Caddy needs no reload for app updates (same port). Only `server-edge`
changes go through its `scripts/deploy.sh` / auto-deploy timer.

## Rollback

A release that fails its health check rolls back automatically. To roll
back manually to a previous release, pin the image on the server (root via
`sudo -i`):

```bash
cd /opt/cricket
CRICKET_IMAGE=ghcr.io/sanath-upadhya/cricket-predictor:vX.Y.Z \
  docker compose up --detach --wait
curl -s http://127.0.0.1:3400/api/healthz
```

Note the timer will re-deploy `:latest` on its next cycle if it differs
from what's running — so a manual rollback only sticks if you also stop
the timer (`systemctl stop cricket-deploy.timer`) or, better, cut a fixed
release. (`cricket-predictor:rollback` also exists locally: it's the image
that was running before the last automatic deploy.)

If a bad bundle is the problem, restore the previous
`artifacts/serving-bundle` directory (`artifacts/serving-bundle.prev`),
`chmod -R a+rX` it, and `docker compose restart cricket`. To take the site
down entirely without touching the other apps: `docker compose down` in
`/opt/cricket` (Caddy will answer 502 for cricket.* only), and remove the
site file via a `server-edge` PR if it should stay down.

## Troubleshooting

- **Container unhealthy / exits at startup, log says the bundle is missing
  files:** the bundle wasn't copied, or was copied to the wrong place. It
  must be at `/opt/cricket/artifacts/serving-bundle/` containing
  `manifest.json`, `model/`, `state/`, `data/`. Re-run step 3's `scp`.
  To use a different host path, set `CRICKET_BUNDLE_DIR` for compose.
- **Container crash-loops with `PermissionError` on
  `/bundle/manifest.json`:** the bundle files aren't readable by the
  container's non-root user. Run
  `chmod -R a+rX /opt/cricket/artifacts/serving-bundle` and
  `docker compose up --detach --wait`.
- **A release didn't deploy:** check the Actions run for the tag finished
  green, then `journalctl -u cricket-deploy.service -n 50` on the server.
  `docker pull` failures usually mean the GHCR package is still private
  (step 4 of the one-time setup). A "skipping … failed a previous deploy"
  line means that image already failed once and is recorded in
  `/opt/cricket/.deploy-state` — cut a fixed release rather than retrying
  the same one.
- **`address already in use` on 3400:** something else took the port
  (`ss -ltnp | grep 3400`). Either stop it or set `CRICKET_PORT` — and if
  you change the port, `caddy/sites/cricket.caddy` in server-edge must
  change to match, via PR.
- **502 from Caddy but `curl 127.0.0.1:3400` works:** Caddy hasn't reloaded
  the merged config yet (wait a minute for auto-deploy, or run
  `/opt/server-edge/scripts/deploy.sh`), or the cricket container is down
  (`docker compose ps` in `/opt/cricket`).
- **Certificate errors in Caddy's log:** DNS for `cricket` doesn't point at
  the server yet, or the record is proxied (orange cloud). Fix DNS to
  DNS-only; Caddy retries on its own. Never delete the `holdem_caddy-data`
  volume (Let's Encrypt rate limits).
- **429 responses:** per-visitor rate limits working as intended —
  simulations are 20/minute per address. The frontend shows the API's
  message; wait and retry.
- **Simulation feels slow:** default is 2,000 simulations (a few seconds);
  5,000 is the cap. Simulations run one at a time by design so the games
  sharing the VPS keep their CPU.

## Live mode configuration

Live mode is enabled by default and failure-isolated (a dead feed only
affects the Live screen). Environment variables, all optional, no secrets:

- `CRICKET_LIVE_ENABLED=0` disables the crawler entirely.
- `CRICKET_LIVE_SOURCES=cricbuzz,espn,sportskeeda,crex` — fallback order
  (default shown; set e.g. `espn` for identifiable-UA-only operation).
- `CRICKET_LIVE_TTL_SECONDS=30` — shared cache TTL / upstream poll floor
  (minimum 15).
- `CRICKET_LIVE_SIMS=1500` — Monte Carlo sims per live state (cached).

These have in-code defaults, so no compose change or server `git pull`
is needed for the v0.3.0 release; set them in `docker-compose.yml`
environment only if you want non-defaults (that edit does need a pull).
