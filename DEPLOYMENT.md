# Deploying the Cricket Predictor

Exact steps to put the app on the VPS at **https://cricket.sanathupadhya.com**,
following the server's existing pattern (`sanath-upadhya/server-edge`): each app
is its own Compose project publishing a port on `127.0.0.1` only, and Caddy
forwards the subdomain to it. Hold'em is 3000, Churn of Ages 3200, the contact
sender 3300; **Cricket Predictor is 3400**.

Prerequisites: the cricket site PR in `server-edge` is merged (done for
the live site); for the pooled model, the Milestone 8 PR is merged and
tag `v0.4.0` cut (see the v3 safe sequence below). You need SSH access to the server and access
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
pipeline artifacts already are (`data/processed-t20/`,
`artifacts/milestone-8/`, and for v5 also `data/processed-odi/` +
`artifacts/milestone-12/`, with the project's `.venv`) — a fresh
clone has neither, so `build-bundle` will not run there:

```bash
cd ~/path/to/cricket-predictor   # a checkout WITH pipeline artifacts
git pull --ff-only origin main
.venv/bin/cricket-predictor build-bundle   # T20+ODI v5 -> artifacts/serving-bundle-v5
# T20-only v4 instead: build-bundle --no-odi
du -sh artifacts/serving-bundle-v5
cat artifacts/serving-bundle-v5/manifest.json | head -20
```

Check the manifest before uploading: `bundle_format_version: 5`, the
expected `model_version` (`m12-t20-odi-v1`), `pooled_variant`,
`dual_bundle` and `odi_dual_bundle` flags. (The
legacy IPL-only v2 bundle, ~3.7 MB, is
`build-bundle --data-dir data/processed --artifact-dir artifacts/milestone-4
--output-dir artifacts/serving-bundle`.) If you don't have such a
checkout handy, use a prebuilt bundle supplied as a zip instead (unzip
it so you have a `serving-bundle/` directory, and check its manifest the
same way) — that is how the first production deploy was done. (Building on the server instead
would mean running the whole data + training pipeline there; don't.) The
bundle contains no 2026 data — that season is the sealed final test, and
the builder filters it out of every input.

## 3. Clone the app on the server and copy the bundle up

From your Mac, copy the bundle to `/tmp` as `sanath`:

```bash
scp -r artifacts/serving-bundle-v5 sanath@<server>:/tmp/serving-bundle
# (legacy v2 bundle: scp -r artifacts/serving-bundle sanath@<server>:/tmp/)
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
# {"status":"ok","model_version":"m12-t20-odi-v1","bundle_loaded":true}
# (v4/v3 pooled T20: "m8-pooled-t20-v1"; legacy v2: "m4-neural-ensemble-v1")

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
comps = meta.get("competitions") or []
comp = next((c for c in comps if c["competition_id"] == "ipl"), comps[0] if comps else None)
teams = comp["teams"] if comp else meta["teams"]
venues = comp["venues"] if comp and comp.get("venues") else meta["venues"]
bat, bowl = teams[0], teams[1]
by_id = {p["player_id"]: p for p in meta["players"]}
pool = sorted((p["player_id"] for p in bowl["squad"]),
              key=lambda pid: -by_id.get(pid, {}).get("balls_bowled", 0))[:6]
print(json.dumps({
    "competition": comp["competition_id"] if comp else "ipl",
    "batting_team": bat["name"], "bowling_team": bowl["name"],
    "striker_id": bat["squad"][0]["player_id"],
    "non_striker_id": bat["squad"][1]["player_id"],
    "bowler_id": pool[0], "venue_id": venues[0]["venue_id"],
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
docker compose logs -f cricket        # JSON lines, one event each
docker stats --no-stream              # memory/CPU next to the other apps

# only warnings and errors
docker compose logs --no-log-prefix cricket | grep -E '"level": "(WARNING|ERROR)"'
journalctl -u cricket-deploy.service -o cat | grep -E '"level": "(WARNING|ERROR)"'
```

Every event, what it means and a suggested alert rule are in
[LOGGING.md](LOGGING.md).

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
- **Model bundle updates** are automated once the one-time setup in
  "Automated bundle deploys" below is done: publish the bundle zip as a
  GitHub Release asset and merge the `deploy/bundle-release.json`
  descriptor change; the server timer downloads, verifies, swaps,
  force-recreates and verifies the new model serving, rolling back to
  `artifacts/serving-bundle.prev` on any failure. The manual
  scp/unzip/chmod/force-recreate sequences further down remain as the
  fallback (and as the record of how v3-v5 were deployed).

## Automated bundle deploys

The serving bundle is built where the training artifacts live, not in
CI, so publishing stays a builder step; everything after publishing is
automatic. The desired bundle is declared in `deploy/bundle-release.json`
on `main` (bundle id, model version, format, release-asset URL,
SHA-256, expected what-if formats). On every `cricket-deploy` timer
cycle, after the image step, `deploy/bundle_deploy.py`:

1. fetches the descriptor raw from `main` (the server checkout is never
   git-pulled by the deployer, as before);
2. stops quietly if that bundle is already verified serving
   (`artifacts/.bundle-deployed.json` marker + health model match);
3. downloads the release asset, verifies its SHA-256, safe-unzips to a
   staging directory, and checks the manifest matches the descriptor;
4. proves the target image can read the bundle by running the image's
   own `check_bundle` against it -- an old image never receives a
   bundle format it rejects, so the image-first ordering of the manual
   sequences below is enforced by construction;
5. swaps atomically (current bundle becomes
   `artifacts/serving-bundle.prev`), `chmod -R a+rX`, and
   `docker compose up --detach --force-recreate --wait`;
6. verifies `/api/healthz` reports `status: ok`, `bundle_loaded: true`
   and the descriptor's `model_version`, plus the expected
   `whatif_formats` in `/api/metadata`. Only then is the deploy done.
   Any failure swaps `.prev` back, force-recreates, verifies the old
   model, keeps the bad bundle at `artifacts/serving-bundle.bad`, and
   records the failure in `artifacts/.bundle-failed.json` so it is not
   retried until the image or descriptor changes.

### One-time setup (bundle automation)

1. Merge the bundle-automation PR.
2. Update the release workflow: copy `deploy/github-workflows/release.yml`
   over `.github/workflows/release.yml` via the GitHub web UI (Muse's
   integration cannot write workflow files). The change adds an
   `org.opencontainers.image.version` label so the running release is
   identifiable on the server.
3. Publish the current bundle as the first automated asset, so the
   first run proves the path on a known-good bundle: create release
   tag `v0.8.0` on `main` (this also builds the image with the version
   label) and upload `cricket-serving-bundle-v5.zip` as a release asset
   with exactly that filename. The committed descriptor already pins
   this asset's SHA-256 and model `m12-t20-odi-v1`.
4. On the server (`ssh sanath@<server>`, then `sudo -i`), pull the new
   deployer once -- script changes are never auto-pulled:

   ```bash
   cd /opt/cricket && git pull --ff-only origin main
   systemctl start cricket-deploy.service
   journalctl -u cricket-deploy.service -n 30 --no-pager
   curl -s http://127.0.0.1:3400/api/healthz
   # {"status":"ok","model_version":"m12-t20-odi-v1","bundle_loaded":true}
   ```

   Expected journal lines: the image deploy (or "already on the latest
   release" silence), then `bundle deploy OK: v5-m12-t20-odi-v1
   verified serving (model m12-t20-odi-v1)`. No systemd unit change is
   needed; the existing timer/service run the updated script. If the
   asset is not uploaded yet, the journal shows `skipping bundle
   deploy: asset download failed` and it retries next cycle -- upload
   the asset and wait, nothing else to redo.

### Publishing a future bundle

1. Build the bundle zip where the artifacts live (step 2), named
   `cricket-serving-bundle-v<N>.zip` containing `serving-bundle/`.
2. Generate the descriptor and land it through a PR:

   ```bash
   python3 deploy/bundle_descriptor.py cricket-serving-bundle-v6.zip \
       --release-tag v0.9.0 --whatif-formats ODI,T20 \
       > deploy/bundle-release.json
   ```

3. Upload the zip as an asset on release `v0.9.0` (exact filename), and
   cut that tag if code changed too -- image and bundle then deploy in
   the same timer cycle, image first. Bundle-only updates need no tag:
   attach the asset to any existing release and point the descriptor
   at it.
4. Merge the descriptor PR. Within ~5 minutes the server swaps and
   verifies; watch `journalctl -u cricket-deploy.service -f`. Verify
   `curl -s https://cricket.sanathupadhya.com/api/healthz` shows the
   new `model_version`.

Rollback is automatic on verification failure. To roll back a bundle
that verified but misbehaves later, revert the descriptor PR (the
previous descriptor re-deploys the previous asset the same way), or use
the manual `.prev` restore in the sequences below.


### Milestone 8 bundle (format v3) safe sequence

The v0.4.0 image reads **both** bundle formats (v2 IPL-only and v3
pooled), but the old image cannot read v3. So order matters:

1. Merge the PR and cut tag `v0.4.0` first. Confirm the **new image**
   actually deployed before touching the bundle — health alone cannot
   distinguish old image from new. On the server (`ssh sanath@<server>`,
   then `sudo -i`): `systemctl start cricket-deploy.service` to force a
   check, then `journalctl -u cricket-deploy.service -n 20` should show
   the new image deployed / health OK, and
   `docker compose images` should show the v0.4.0 image. Also
   `cd /opt/cricket && git pull --ff-only origin main` for any repo
   changes (compose/deploy script), per "Repo changes" above. Verify
   health (`model_version` still the IPL one, site works, IPL-only).
2. From wherever the prebuilt bundle zip was unpacked (or a checkout
   with pipeline artifacts, step 2), check
   `serving-bundle/manifest.json` (`bundle_format_version: 3`, expected
   variant/dual flag), then upload to a fresh path:
   `scp -r serving-bundle sanath@<server>:/tmp/serving-bundle-v3`
   (if `/tmp/serving-bundle-v3` already exists on the server from a
   prior attempt, remove it first — `scp -r` into an existing directory
   nests).
3. On the server (`ssh sanath@<server>`, then `sudo -i`), validate
   before replacing anything, keep the old bundle, swap, and wait for
   health:

   ```bash
   cd /opt/cricket
   test -f /tmp/serving-bundle-v3/manifest.json
   grep -E 'bundle_format_version|model_version|dual_bundle' /tmp/serving-bundle-v3/manifest.json
   rm -rf artifacts/serving-bundle.prev
   cp -r artifacts/serving-bundle artifacts/serving-bundle.prev
   rm -rf artifacts/serving-bundle
   mv /tmp/serving-bundle-v3 artifacts/serving-bundle
   chmod -R a+rX artifacts/serving-bundle
   docker compose up --detach --force-recreate --wait
   curl -s http://127.0.0.1:3400/api/healthz
   # {"status":"ok","model_version":"m8-pooled-t20-v1","bundle_loaded":true}

   `--force-recreate` is required after a bundle swap: plain
   `docker compose up` does not recreate the container when the compose
   configuration is unchanged, and the app reads the bundle only at
   startup, so the old model would keep serving (this bit the v0.4.0
   deploy). The same applies to every bundle rollback below.
   # (dual bundle: "m8-pooled-t20-dual-v1")
   ```

4. Verify https://cricket.sanathupadhya.com — competition selector in
   Matchup Lab/Simulator, per-competition table in Model Report, and a
   live supported men's T20 match showing predictions.
5. Rollback (bundle only; the new image reads the old bundle):

   ```bash
   cd /opt/cricket
   rm -rf artifacts/serving-bundle.bad
   mv artifacts/serving-bundle artifacts/serving-bundle.bad
   cp -r artifacts/serving-bundle.prev artifacts/serving-bundle
   chmod -R a+rX artifacts/serving-bundle
   docker compose up --detach --force-recreate --wait
   curl -s http://127.0.0.1:3400/api/healthz
   ```

   Keep `.prev` until the new bundle has served through a live match.

Caddy needs no reload for app updates (same port). Only `server-edge`
changes go through its `scripts/deploy.sh` / auto-deploy timer.

### Milestone 11 bundle (format v4, what-if history) safe sequence

The v0.7.0 image reads bundle formats **v2, v3 and v4**; older images
reject v4, so order matters exactly as for v3:

1. Merge the PR and cut tag `v0.7.0` first. Confirm the new image
   deployed (force a check: `systemctl start cricket-deploy.service`,
   then `journalctl -u cricket-deploy.service -n 20`) against the
   current v3 bundle. Health stays `m8-pooled-t20-v1`, the site works,
   and What-If shows "not in the currently deployed bundle" — expected
   until the swap.
2. Unzip the prebuilt v4 bundle zip so you have `serving-bundle/`,
   check `serving-bundle/manifest.json`
   (`bundle_format_version: 4`, `model_version: m8-pooled-t20-v1`,
   `history_matches: 9516`, `history_eligible: 7999`), then upload to a
   fresh path (remove any stale `/tmp/serving-bundle-v4` on the server
   first — `scp -r` into an existing directory nests):

   ```bash
   scp -r serving-bundle sanath@<server>:/tmp/serving-bundle-v4
   ```

3. On the server (`ssh sanath@<server>`, then `sudo -i`), validate,
   keep the old bundle, swap, force-recreate, verify:

   ```bash
   cd /opt/cricket
   test -f /tmp/serving-bundle-v4/manifest.json
   grep -E 'bundle_format_version|model_version|history_' /tmp/serving-bundle-v4/manifest.json
   rm -rf artifacts/serving-bundle.prev
   cp -r artifacts/serving-bundle artifacts/serving-bundle.prev
   rm -rf artifacts/serving-bundle
   mv /tmp/serving-bundle-v4 artifacts/serving-bundle
   chmod -R a+rX artifacts/serving-bundle
   docker compose up --detach --force-recreate --wait
   curl -s http://127.0.0.1:3400/api/healthz
   # {"status":"ok","model_version":"m8-pooled-t20-v1","bundle_loaded":true}
   curl -s "http://127.0.0.1:3400/api/metadata" | grep -o '"whatif_available":[^,}]*'
   # "whatif_available":true
   curl -s "http://127.0.0.1:3400/api/whatif/matches?competition=ipl&limit=1" | head -c 300
   ```

   `--force-recreate` is required (bundle is read only at startup).
4. Verify https://cricket.sanathupadhya.com — What-If tab lists
   matches; run one, e.g. search a player, branch mid-chase, "what if
   that six was a dot" after picking the delivery, confirm, simulate.
5. Rollback (bundle only; the v0.7.0 image reads the v3 bundle, What-If
   goes unavailable again): restore `artifacts/serving-bundle.prev`
   exactly as in the v3 rollback above, `chmod -R a+rX`, and
   `docker compose up --detach --force-recreate --wait`. Never pin a
   pre-v0.7.0 image while the v4 bundle is in place.


### Milestone 12 bundle (format v5, men's ODI/List A) safe sequence

The v0.8.0 image reads bundle formats **v2-v5**; older images reject
v5, so order matters exactly as for v4: **image first, bundle second**.

1. Merge the PR and cut tag `v0.8.0` first. Wait for the release
   workflow, then confirm the new image deployed against the current
   v4 bundle (the `cricket-deploy` timer checks about every 5 minutes;
   force a check with `systemctl start cricket-deploy.service`, then
   `journalctl -u cricket-deploy.service -n 20`). Health stays
   `m8-pooled-t20-v1` and metadata shows `"whatif_formats":["T20"]` —
   expected until the bundle swap. Do not swap the bundle before this
   intermediate state is confirmed.
2. Unzip the prebuilt v5 bundle zip so you have `serving-bundle/`,
   check `serving-bundle/manifest.json`
   (`bundle_format_version: 5`, `model_version: m12-t20-odi-v1`,
   `odi_dual_bundle: false`, `odi_history_matches: 4069`,
   `odi_history_eligible: 3196`), then upload to a fresh path (remove
   any stale `/tmp/serving-bundle-v5` on the server first — `scp -r`
   into an existing directory nests):

   ```bash
   scp -r serving-bundle sanath@<server>:/tmp/serving-bundle-v5
   ```

3. On the server (`ssh sanath@<server>`, then `sudo -i`), validate,
   keep the old bundle, swap, force-recreate, verify:

   ```bash
   cd /opt/cricket
   test -f /tmp/serving-bundle-v5/manifest.json
   grep -E 'bundle_format_version|model_version|odi_' /tmp/serving-bundle-v5/manifest.json
   rm -rf artifacts/serving-bundle.prev
   cp -r artifacts/serving-bundle artifacts/serving-bundle.prev
   rm -rf artifacts/serving-bundle
   mv /tmp/serving-bundle-v5 artifacts/serving-bundle
   chmod -R a+rX artifacts/serving-bundle
   docker compose up --detach --force-recreate --wait
   curl -s http://127.0.0.1:3400/api/healthz
   # {"status":"ok","model_version":"m12-t20-odi-v1","bundle_loaded":true}
   curl -s "http://127.0.0.1:3400/api/metadata" | grep -o '"whatif_formats":\[[^]]*\]'
   # "whatif_formats":["ODI","T20"]
   curl -s "http://127.0.0.1:3400/api/whatif/matches?format=ODI&limit=1" | head -c 300
   ```

   `--force-recreate` is required (bundle is read only at startup;
   plain `up --wait` does not recreate an unchanged compose service).
   No server `git pull`, compose or Caddy change is needed.
4. Verify https://cricket.sanathupadhya.com — Matchup/Simulator
   competition picker has a Men's ODI / List A group, What-If has a
   Format selector with ~3,196 ODI matches, Model Report has the ODI
   section, and Live shows ODI/List A predictions when a supported
   match is in play (score-only otherwise, with the reason).
5. Rollback (bundle only; the v0.8.0 image reads the v4 bundle, ODI
   screens go unavailable again): restore
   `artifacts/serving-bundle.prev`, `chmod -R a+rX`, and
   `docker compose up --detach --force-recreate --wait`. Never pin a
   pre-v0.8.0 image while the v5 bundle is in place.


### Milestone 13 bundle (format v6, men's Test/first-class) safe sequence

The v0.9.0 image reads bundle formats **v2-v6**; older images reject
v6, so order matters exactly as for v5: **image first, bundle second**.
With automated bundle deploys set up (above), the primary path is:
merge this PR, cut tag `v0.9.0`, upload
`cricket-serving-bundle-v6.zip` as a release asset on `v0.9.0`, then
land the descriptor PR generated with

```bash
python3 deploy/bundle_descriptor.py cricket-serving-bundle-v6.zip \
    --release-tag v0.9.0 --whatif-formats ODI,T20 \
    > deploy/bundle-release.json
```

(what-if stays limited-overs only, so the expected formats remain
`ODI,T20`.) The deployer proves the running image can read v6 before
swapping, so image-first ordering is enforced; verify health shows
`m13-t20-odi-test-v1` afterwards. The manual sequence below is the
fallback if bundle automation is not set up yet.

1. Merge the PR and cut tag `v0.9.0` first. Wait for the release
   workflow, then confirm the new image deployed against the current
   v5 bundle (the `cricket-deploy` timer checks about every 5 minutes;
   force a check with `systemctl start cricket-deploy.service`, then
   `journalctl -u cricket-deploy.service -n 20`). Health stays
   `m12-t20-odi-v1` and metadata shows
   `"whatif_formats":["ODI","T20"]` — expected until the bundle swap.
   Do not swap the bundle before this intermediate state is confirmed.
2. Unzip the prebuilt v6 bundle zip so you have `serving-bundle/`,
   check `serving-bundle/manifest.json`
   (`bundle_format_version: 6`, `model_version: m13-t20-odi-test-v1`,
   `test_dual_bundle: false`,
   `test_weather_enabled: false`), then upload to a fresh
   path (remove any stale `/tmp/serving-bundle-v6` on the server
   first — `scp -r` into an existing directory nests):

   ```bash
   scp -r serving-bundle sanath@<server>:/tmp/serving-bundle-v6
   ```

3. On the server (`ssh sanath@<server>`, then `sudo -i`), validate,
   keep the old bundle, swap, force-recreate, verify:

   ```bash
   cd /opt/cricket
   test -f /tmp/serving-bundle-v6/manifest.json
   grep -E 'bundle_format_version|model_version|test_' /tmp/serving-bundle-v6/manifest.json
   rm -rf artifacts/serving-bundle.prev
   cp -r artifacts/serving-bundle artifacts/serving-bundle.prev
   rm -rf artifacts/serving-bundle
   mv /tmp/serving-bundle-v6 artifacts/serving-bundle
   chmod -R a+rX artifacts/serving-bundle
   docker compose up --detach --force-recreate --wait
   curl -s http://127.0.0.1:3400/api/healthz
   # {"status":"ok","model_version":"m13-t20-odi-test-v1","bundle_loaded":true}
   curl -s "http://127.0.0.1:3400/api/metadata" | grep -o '"whatif_formats":\[[^]]*\]'
   # "whatif_formats":["ODI","T20"]  (what-if stays limited-overs only)
   curl -s http://127.0.0.1:3400/api/model-report | head -c 300
   ```

   `--force-recreate` is required (bundle is read only at startup;
   plain `up --wait` does not recreate an unchanged compose service).
   No server `git pull`, compose or Caddy change is needed.
4. Verify https://cricket.sanathupadhya.com — Matchup/Simulator
   competition picker has a Men's Test / First-Class group, a Test
   simulation shows win/draw/loss, Model Report has the Test section,
   and Live shows Test predictions when a supported match is in play
   via Cricbuzz/ESPNcricinfo (score-only otherwise, with the reason).
5. Rollback (bundle only; the v0.9.0 image reads the v5 bundle, Test
   screens go unavailable again): restore
   `artifacts/serving-bundle.prev`, `chmod -R a+rX`, and
   `docker compose up --detach --force-recreate --wait`. Never pin a
   pre-v0.9.0 image while the v6 bundle is in place.


### Milestone 14 bundle (format v7, model improvements) safe sequence

The v1.1.0 image reads bundle formats **v2-v7**; older images reject
v7, so order matters exactly as for v6: **image first, bundle second**.
Primary path with automated bundle deploys:

1. Merge the Milestone 14 PR, cut tag `v1.1.0` on the merge commit,
   wait for the release workflow to publish the image.
2. Upload `cricket-serving-bundle-v7.zip` as a release asset on
   `v1.1.0` (release edit page, assets box; the uploaded filename and
   size appearing is the success signal). The zip contains
   `serving-bundle/` with `bundle_format_version: 7`,
   `model_version: m14-t20-odi-test-v1`, `odi_weather_enabled: true`,
   T20/ODI `ensemble_seeds` 42-46, Test 42-44, and
   `test_draw_recalibration_enabled: false` (draw tables inert).
3. Land the descriptor PR generated with:

   ```bash
   python3 deploy/bundle_descriptor.py cricket-serving-bundle-v7.zip \
       --release-tag v1.1.0 --whatif-formats ODI,T20 \
       > deploy/bundle-release.json
   ```

   (What-if stays limited-overs only, so expected formats remain
   `ODI,T20`.) The deployer proves the running image can read v7
   before swapping, so image-first ordering is enforced.
4. Verify health shows `m14-t20-odi-test-v1`, metadata formats
   T20/ODI/TEST and `"whatif_formats":["ODI","T20"]`, an ODI manual
   simulation shows the weather attribution (typical/median
   conditions), and the Model Report shows the Milestone 14 numbers.
   Manual fallback is the Milestone 13 sequence with v7 paths;
   `--force-recreate` is required (bundle read only at startup).
5. Rollback: restore the previous descriptor (bundle v6) and/or pin
   the previous image; the v1.1.0 image reads the v6 bundle. Never
   pin a pre-v1.1.0 image while the v7 bundle is in place.

## Rollback

A release that fails its health check rolls back automatically. To roll
back manually to a previous release, pin the image on the server (root via
`sudo -i`):

```bash
cd /opt/cricket
CRICKET_IMAGE=ghcr.io/sanath-upadhya/cricket-predictor:vX.Y.Z \
  docker compose up --detach --force-recreate --wait
curl -s http://127.0.0.1:3400/api/healthz
```

**Warning:** pinning a pre-v0.4.0 image while a v3 bundle is in place
crash-loops (old image cannot read v3) — restore the previous bundle
first or in the same step. Note the timer will re-deploy `:latest` on its next cycle if it differs
from what's running — so a manual rollback only sticks if you also stop
the timer (`systemctl stop cricket-deploy.timer`) or, better, cut a fixed
release. (`cricket-predictor:rollback` also exists locally: it's the image
that was running before the last automatic deploy.)

If a bad bundle is the problem, restore the previous bundle with the
rollback commands in the Milestone 8 sequence above (move the bad one
aside, copy `artifacts/serving-bundle.prev` into place,
`chmod -R a+rX`, `docker compose up --detach --force-recreate --wait`).
To take the site
down entirely without touching the other apps: `docker compose down` in
`/opt/cricket` (Caddy will answer 502 for cricket.* only), and remove the
site file via a `server-edge` PR if it should stay down.

## Troubleshooting

- **Container unhealthy / exits at startup, log says the bundle is missing
  files:** the bundle wasn't copied, or was copied to the wrong place. It
  must be at `/opt/cricket/artifacts/serving-bundle/` containing
  `manifest.json`, `models/` (v3) or `model/` (v2), `state/`, `data/`.
  Re-run step 3's `scp`. A v3 bundle on a pre-v0.4.0 image also fails
  this way — deploy the image first (see the v3 safe sequence above).
  To use a different host path, set `CRICKET_BUNDLE_DIR` for compose.
- **Container crash-loops with `PermissionError` on
  `/bundle/manifest.json`:** the bundle files aren't readable by the
  container's non-root user. Run
  `chmod -R a+rX /opt/cricket/artifacts/serving-bundle` and
  `docker compose up --detach --force-recreate --wait`.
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
- `CRICKET_PARTICLE_FILTER=0` disables the latent-conditions particle
  filter for live predictions (default on; Milestone 10 gate passed).
- `CRICKET_PARTICLE_FILTER_PARTICLES=1024` — particle count.
- What-if (Milestone 11) needs bundle format v4 (historical match
  index); on a v3/v2 bundle the What-If screen and `/api/whatif/*`
  report unavailable and everything else keeps serving. The particle
  filter also conditions what-if branches on the actual balls before
  the branch point.

These have in-code defaults, so no compose change or server `git pull`
is needed for the v0.3.0 release; set them in `docker-compose.yml`
environment only if you want non-defaults (that edit does need a pull).
