#!/usr/bin/env bash
# Pull-based release deployer for the Cricket Predictor.
#
# Run by cricket-deploy.timer every ~5 minutes as:
#   bash /opt/cricket/deploy/auto-deploy.sh
# (invoked through bash because the file arrives via a snapshot push that
# does not preserve the executable bit).
#
# Flow: pull ghcr.io/sanath-upadhya/cricket-predictor:latest; if its image
# ID differs from the running container's, restart onto it, verify the
# health endpoint, and roll back to the previous image on failure. A
# failed image ID is recorded in .deploy-state and skipped on later cycles
# so a bad release is not retried every 5 minutes; pushing a fixed release
# (new image ID) clears the way automatically.
#
# After the image step, deploy/bundle_deploy.py runs on every cycle: the
# desired serving bundle is declared in deploy/bundle-release.json on main
# and published as a GitHub Release asset; it is downloaded, checksum- and
# manifest-verified, proven readable by the target image, swapped in
# (previous bundle kept as artifacts/serving-bundle.prev), force-recreated
# and verified actually serving, with automatic rollback on any failure.
# Bundle-only updates therefore need no tag and no manual server steps:
# publish the asset, merge the descriptor change, wait one cycle.
#
# Deliberately NOT done here: `git pull` of this checkout. Image releases
# are automatic; repo changes (docker-compose.yml, this script, systemd
# units) are pulled manually per DEPLOYMENT.md, so a bad compose change on
# main cannot break the deployer before anyone has looked at it. The
# bundle descriptor is fetched raw from main instead of pulled, and the
# bundle swap itself is verified/rolled-back by bundle_deploy.py.
#
# Switched off on purpose: when App controls on sanathupadhya.com (server-edge's app-switch)
# has this app switched off, it's listed in /var/lib/app-switch/off.json, and this deployer
# does nothing at all, not even a pull. Without this, its stopped container would look like "no
# running release" and the next cycle would start it again within 5 minutes. Switching it on
# again in App controls removes it from that file, and the next cycle deploys any newer
# release as usual.
#
# Environment overrides (used by tests; production uses the defaults):
#   CRICKET_APP_DIR   checkout/compose directory (default /opt/cricket)
#   CRICKET_IMAGE     image to deploy (default GHCR :latest)
#   CRICKET_HEALTH_URL health endpoint (default http://127.0.0.1:3400/api/healthz)
#   CRICKET_SWITCH_OFF_FILE App controls' list of switched-off apps (default /var/lib/app-switch/off.json)

set -uo pipefail

APP_DIR="${CRICKET_APP_DIR:-/opt/cricket}"
IMAGE="${CRICKET_IMAGE:-ghcr.io/sanath-upadhya/cricket-predictor:latest}"
HEALTH_URL="${CRICKET_HEALTH_URL:-http://127.0.0.1:3400/api/healthz}"
ROLLBACK_IMAGE="cricket-predictor:rollback"
STATE_FILE="$APP_DIR/.deploy-state"
# The container healthcheck has a 120s start period; allow generous time
# for compose --wait before declaring failure.
UP_TIMEOUT=360

log() {
  # log LEVEL EVENT MESSAGE -- one JSON line in the same shape as the
  # app's logs, so alerts match on "event" (listed in LOGGING.md).
  local message="$3"
  message="${message//\\/\\\\}"
  message="${message//\"/\\\"}"
  message="${message//[[:cntrl:]]/ }"
  printf '{"ts": "%s", "level": "%s", "service": "cricket-deploy", "event": "%s", "msg": "%s"}\n' \
    "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$1" "$2" "$message"
}

cd "$APP_DIR" || { log ERROR deploy.failed "cannot cd to $APP_DIR"; exit 1; }

# One deploy at a time; a slow pull/restart must not stack up timer runs.
exec 9>"$APP_DIR/.deploy.lock"
if ! flock -n 9; then
  log INFO deploy.already_running "another deploy is already running; skipping this cycle"
  exit 0
fi

# Switched off on purpose with App controls (see the top of this file): leave it off.
SWITCH_OFF_FILE="${CRICKET_SWITCH_OFF_FILE:-/var/lib/app-switch/off.json}"
if [ -f "$SWITCH_OFF_FILE" ] && grep -q '"cricket"' "$SWITCH_OFF_FILE"; then
  exit 0  # quiet: this runs every 5 minutes while the app is off
fi

check_health() {
  local attempt
  for attempt in 1 2 3 4 5 6; do
    if curl -sf --max-time 5 "$HEALTH_URL" >/dev/null; then
      return 0
    fi
    sleep 5
  done
  return 1
}

compose_up() {
  # $1 = image to run. timeout guards against compose --wait hanging past
  # the healthcheck window; the curl check afterwards is the real verdict.
  CRICKET_IMAGE="$1" timeout "$UP_TIMEOUT" \
    docker compose up --detach --wait
}

deploy_bundle() {
  # $1 = ID of the image now running (keys the failed-bundle record, so a
  # bundle the old image could not read is retried once a new image lands).
  # Runs under the same flock as the image step. A missing script (server
  # checkout not pulled since this change) is a quiet skip, not an error.
  if [ ! -f "$APP_DIR/deploy/bundle_deploy.py" ]; then
    return 0
  fi
  CRICKET_APP_DIR="$APP_DIR" CRICKET_IMAGE="$IMAGE" \
    CRICKET_HEALTH_URL="$HEALTH_URL" \
    python3 "$APP_DIR/deploy/bundle_deploy.py" --image-id "$1"
}

if ! docker pull --quiet "$IMAGE" >/dev/null; then
  log ERROR deploy.pull_failed "docker pull $IMAGE failed (registry unreachable or package not public?)"
  exit 1
fi
pulled_id="$(docker image inspect --format '{{.Id}}' "$IMAGE")"

container_id="$(docker compose ps -q cricket 2>/dev/null || true)"
running_id=""
if [ -n "$container_id" ]; then
  running_id="$(docker inspect --format '{{.Image}}' "$container_id" 2>/dev/null || true)"
fi

if [ "$pulled_id" = "$running_id" ]; then
  # Image unchanged; a bundle-only update may still be pending.
  deploy_bundle "$pulled_id"
  exit $?
fi

if [ -f "$STATE_FILE" ]; then
  failed_id="$(head -n 1 "$STATE_FILE")"
  if [ "$pulled_id" = "$failed_id" ]; then
    log WARNING deploy.skipped_failed "skipping $IMAGE ($pulled_id): this image failed a previous deploy; push a fixed release to retry"
    # The running (old) image may still take a bundle update; the bundle
    # deployer's in-image compatibility check guards the format.
    deploy_bundle "$running_id"
    exit $?
  fi
fi

log INFO deploy.started "new release image $pulled_id (running: ${running_id:-none}); deploying"

# Tag the running image for rollback. This can fail when the running
# container's image is no longer in the local store (observed on the first
# real run: the old locally-built image ID had been pruned, docker tag
# errored "No such image", and the script silently continued with no
# rollback tag). Deploying anyway is better than staying on the old
# version forever, but say so loudly and remember that rollback is
# unavailable for this deploy.
rollback_available=0
if [ -n "$running_id" ]; then
  if docker tag "$running_id" "$ROLLBACK_IMAGE" 2>/dev/null; then
    rollback_available=1
  else
    log WARNING deploy.rollback_unavailable "could not tag running image $running_id as $ROLLBACK_IMAGE (image no longer in local store?); rollback will NOT be available for this deploy"
  fi
fi

if compose_up "$IMAGE" && check_health; then
  rm -f "$STATE_FILE"
  log INFO deploy.completed "deploy OK: now running $IMAGE ($pulled_id), health check passed"
  deploy_bundle "$pulled_id"
  exit $?
fi

log ERROR deploy.failed "deploy of $pulled_id failed health check; recording it as failed"
printf '%s\nfailed %s\n' "$pulled_id" "$(date -u +%Y-%m-%dT%H:%M:%SZ)" >"$STATE_FILE"

if [ "$rollback_available" -eq 1 ]; then
  log WARNING deploy.rolling_back "rolling back to previous image $running_id ($ROLLBACK_IMAGE)"
  if compose_up "$ROLLBACK_IMAGE" && check_health; then
    log WARNING deploy.rolled_back "rollback OK: previous version restored and healthy"
  else
    log ERROR deploy.rollback_failed "rollback also failed health check; manual intervention needed (see DEPLOYMENT.md)"
  fi
elif [ -n "$running_id" ]; then
  log ERROR deploy.rollback_failed "no rollback image available (tagging the previous image failed earlier); manual intervention needed (see DEPLOYMENT.md)"
else
  log ERROR deploy.rollback_failed "no previous container to roll back to; manual intervention needed"
fi
exit 1
