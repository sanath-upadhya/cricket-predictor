# Deploying the Cricket Predictor

Exact steps to put the app on the VPS at **https://cricket.sanathupadhya.com**,
following the server's existing pattern (`sanath-upadhya/server-edge`): each app
is its own Compose project publishing a port on `127.0.0.1` only, and Caddy
forwards the subdomain to it. Hold'em is 3000, Churn of Ages 3200, the contact
sender 3300; **Cricket Predictor is 3400**.

Prerequisites: the Milestone 7 PR in `cricket-predictor` and the cricket site
PR in `server-edge` are merged. You need SSH access to the server (root, as
with the other apps) and access to the Cloudflare DNS settings for
sanathupadhya.com. The only placeholder below is `<server>` (your SSH host).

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

## 2. Build the serving bundle (on your Mac)

The bundle (model weights, fitted encoder/vocabularies, end-of-2025 player
snapshots, simulator event table, picker metadata) is **not** in the public
repo and is not baked into the Docker image. Build it where the pipeline
artifacts already are — your Mac checkout with `data/processed/` and
`artifacts/milestone-4/` present:

```bash
cd ~/path/to/cricket-predictor   # your local checkout
git pull --ff-only origin main
.venv/bin/cricket-predictor build-bundle
du -sh artifacts/serving-bundle
```

Expected: about **3.7 MB**, built in well under a minute. (Building on the
server instead would mean running the whole data + training pipeline there;
don't.) The bundle contains no 2026 data — that season is the sealed final
test, and the builder filters it out of every input.

## 3. Clone the app on the server and copy the bundle up

```bash
ssh root@<server>
git clone https://github.com/sanath-upadhya/cricket-predictor.git /opt/cricket
mkdir -p /opt/cricket/artifacts
exit
```

From your Mac:

```bash
scp -r artifacts/serving-bundle root@<server>:/opt/cricket/artifacts/
```

## 4. Build and start the container

```bash
ssh root@<server>
cd /opt/cricket
docker compose up --detach --build --wait
docker compose ps
```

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

```bash
# On your Mac, if the model/bundle changed:
.venv/bin/cricket-predictor build-bundle
scp -r artifacts/serving-bundle root@<server>:/opt/cricket/artifacts/

# On the server:
cd /opt/cricket
git pull --ff-only origin main
docker compose up --detach --build --wait
curl -s http://127.0.0.1:3400/api/healthz
```

Caddy needs no reload for app updates (same port). Only `server-edge`
changes go through its `scripts/deploy.sh` / auto-deploy timer.

## Rollback

```bash
cd /opt/cricket
git log --oneline -5                  # find the last good commit
git checkout <last-good-commit>
docker compose up --detach --build --wait
```

If a bad bundle is the problem, restore the previous
`artifacts/serving-bundle` directory (keep a copy before overwriting:
`cp -r artifacts/serving-bundle artifacts/serving-bundle.prev`) and
`docker compose restart cricket`. To take the site down entirely without
touching the other apps: `docker compose down` in `/opt/cricket` (Caddy will
answer 502 for cricket.* only), and remove the site file via a `server-edge`
PR if it should stay down.

## Troubleshooting

- **Container unhealthy / exits at startup, log says the bundle is missing
  files:** the bundle wasn't copied, or was copied to the wrong place. It
  must be at `/opt/cricket/artifacts/serving-bundle/` containing
  `manifest.json`, `model/`, `state/`, `data/`. Re-run step 3's `scp`.
  To use a different host path, set `CRICKET_BUNDLE_DIR` for compose.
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
