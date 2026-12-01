#!/bin/sh
# Entrypoint of the vlm-server container (compose.yaml). Starts llama-server
# with the compose command's arguments, logging to a file, and keeps it
# serving only when, on this boot:
#   - the load log shows every layer offloaded, the weights in a SYCL0
#     buffer and the vision projector on SYCL0 (placement-checks.sh), and
#   - an image request answers, so the projector really runs.
# Otherwise it stops the server and exits non-zero, so a boot that came up
# on the CPU never serves; with `restart: unless-stopped` the container shows
# as Restarting and each attempt logs why. A boot that passes writes
# /tmp/gpu-placement-ok, which the healthcheck requires, so the health of a
# restarted container is decided by its own boot.
#
# VLM_GATE_START_SECONDS (default 1800) bounds how long the server may take
# to listen; the first boot downloads the model.
set -eu
. /gate/placement-checks.sh

log=/tmp/llama-server.log
marker=/tmp/gpu-placement-ok
rm -f "$log" "$marker"
fail() {
  echo "gpu-gate: FAIL: $*" >&2
  kill "$server" 2>/dev/null || true
  wait "$server" 2>/dev/null || true
  exit 1
}

/app/llama-server "$@" --log-file "$log" &
server=$!
trap 'kill "$server" 2>/dev/null; wait "$server"; exit 143' TERM INT

limit=${VLM_GATE_START_SECONDS:-1800}
waited=0
until curl -sf --max-time 5 http://127.0.0.1:8080/health >/dev/null 2>&1; do
  if ! kill -0 "$server" 2>/dev/null; then
    wait "$server" || true
    echo "gpu-gate: FAIL: llama-server exited before it listened" >&2
    exit 1
  fi
  [ "$waited" -lt "$limit" ] || fail "llama-server did not listen within $limit s"
  sleep 2
  waited=$((waited + 2))
done

receipt=$(check_load_log "$log") || fail "placement: see the line above"
probe_image http://127.0.0.1:8080 || fail "the vision projector did not answer"
echo "gpu-gate: ok: $receipt; an image request answered"
touch "$marker"
wait "$server"
