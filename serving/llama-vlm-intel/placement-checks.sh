# Placement checks for the llama.cpp VLM server on the Intel GPU, shared by
# gpu-gate.sh (the container's entrypoint, on every boot) and check-gpu.sh
# (by hand, from the host). POSIX sh; source it, do not run it.

# check_load_log <log>: prints the receipt and returns 0 only when the load
# log (written at -lv 4) shows every layer offloaded, the weights in a SYCL0
# buffer and the vision projector on SYCL0. Otherwise prints the reason on
# stderr and returns 1.
check_load_log() {
  _log=$1
  _offload=$(grep -o "offloaded [0-9]*/[0-9]* layers to GPU" "$_log" | tail -1)
  if [ -z "$_offload" ]; then
    echo "no offload line (is -lv 4 set?)" >&2
    return 1
  fi
  _done=$(echo "$_offload" | sed 's/offloaded \([0-9]*\)\/.*/\1/')
  _all=$(echo "$_offload" | sed 's/offloaded [0-9]*\/\([0-9]*\) .*/\1/')
  if [ "$_done" != "$_all" ]; then
    echo "only $_offload" >&2
    return 1
  fi
  if ! grep -q "SYCL0 model buffer size" "$_log"; then
    echo "no SYCL0 model buffer: the weights are not on the GPU" >&2
    return 1
  fi
  if grep -q "CLIP using CPU backend" "$_log"; then
    echo "the vision projector runs on CPU" >&2
    return 1
  fi
  if ! grep -q "CLIP using SYCL0 backend" "$_log"; then
    echo "no line puts the vision projector on SYCL0" >&2
    return 1
  fi
  echo "$_offload, weights and vision projector on SYCL0"
}

# A 64x64 red PNG, for a request that runs the vision projector.
PROBE_IMAGE=iVBORw0KGgoAAAANSUhEUgAAAEAAAABACAIAAAAlC+aJAAAAUElEQVR42u3PQREAAAQAMGTQP5kwUni42xospzs+q3hOQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBAQEBA4N4CQ5MBhMgt2OkAAAAASUVORK5CYII=

# probe_image <base url>: one chat completion with an image, through the
# vision projector. Returns 0 when the server answers with content.
probe_image() {
  _body=$(mktemp)
  _reply=$(mktemp)
  printf '{"messages":[{"role":"user","content":[{"type":"text","text":"What color is this image? One word."},{"type":"image_url","image_url":{"url":"data:image/png;base64,%s"}}]}],"max_tokens":8}' \
    "$PROBE_IMAGE" > "$_body"
  if ! curl -sf --max-time 120 "$1/v1/chat/completions" -H 'Content-Type: application/json' \
      --data-binary "@$_body" > "$_reply"; then
    echo "the server did not answer an image request" >&2
    rm -f "$_body" "$_reply"
    return 1
  fi
  if ! grep -q '"content"' "$_reply"; then
    echo "the image reply has no content" >&2
    rm -f "$_body" "$_reply"
    return 1
  fi
  rm -f "$_body" "$_reply"
}
