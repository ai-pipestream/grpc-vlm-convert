#!/bin/sh
# Fails unless the llama.cpp VLM server put the whole model on the Intel GPU.
#
#   sh serving/llama-vlm-intel/check-gpu.sh [container]   (default vlm-server)
#
# Reads the load log of the container's latest boot (compose.yaml runs it
# with -lv 4) and requires:
#   - "offloaded N/N layers to GPU" with both numbers equal;
#   - a SYCL0 model buffer (the weights live on the device);
#   - the vision projector on SYCL0 ("CLIP using SYCL0 backend"), never
#     "CLIP using CPU backend".
# Then it sends one short text prompt and one image request and requires a
# reply to both, so a server that loaded on the GPU but cannot run there
# fails too, and it requires the container's own boot gate (gpu-gate.sh) to
# have passed. Exit 0 only when all hold. The log checks live in
# placement-checks.sh, shared with the gate.
set -eu
container=${1:-vlm-server}
log=$(mktemp)
trap 'rm -f "$log"' EXIT
# Only the latest boot counts: read the log from the container's start time.
started=$(docker inspect -f '{{.State.StartedAt}}' "$container")
docker logs --since "$started" "$container" > "$log" 2>&1

fail() { echo "check-gpu: FAIL: $*" >&2; exit 1; }
here=$(cd "$(dirname "$0")" && pwd)
. "$here/placement-checks.sh"
receipt=$(check_load_log "$log") || fail "placement: see the line above"

port=$(docker port "$container" 8080/tcp | head -1 | sed 's/.*://')
reply=$(curl -sf --max-time 120 "http://127.0.0.1:$port/completion" \
  -H 'Content-Type: application/json' -d '{"prompt":"Say ok.","n_predict":4}') ||
  fail "the server did not answer a completion"
echo "$reply" | grep -q '"content"' || fail "completion reply has no content"
probe_image "http://127.0.0.1:$port" || fail "the vision projector did not answer"
[ "$(docker exec "$container" sh -c 'test -f /tmp/gpu-placement-ok && echo yes')" = yes ] ||
  fail "the container's own boot gate (gpu-gate.sh) has not passed"
echo "check-gpu: ok ($receipt; an image request answered; the boot gate passed)"
