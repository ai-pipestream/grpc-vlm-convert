#!/bin/sh
# Checks the boot gate without a GPU or a model:
#   - check_load_log (placement-checks.sh) passes a load log with every layer,
#     the weights and the vision projector on SYCL0, and fails each way a boot
#     can come up off the GPU;
#   - compose.yaml runs gpu-gate.sh as the entrypoint and the healthcheck
#     needs the gate's marker, not just an HTTP answer.
#
#   sh serving/llama-vlm-intel/test-gpu-gate.sh
set -eu
here=$(cd "$(dirname "$0")" && pwd)
. "$here/placement-checks.sh"
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
failed=0
fail() { echo "test-gpu-gate: FAIL: $*" >&2; failed=1; }

good() {
  cat <<'LOG'
0.00.345.090 I load_tensors: offloading 28 repeating layers to GPU
0.00.345.091 I load_tensors: offloaded 29/29 layers to GPU
0.00.345.092 I load_tensors:        SYCL0 model buffer size =  4168.09 MiB
0.00.345.093 I load_tensors:   CPU_Mapped model buffer size =   292.36 MiB
0.03.507.826 I clip_ctx: CLIP using SYCL0 backend
LOG
}

expect() {  # label want(pass|fail) log-text
  printf '%s\n' "$3" > "$work/log"
  if check_load_log "$work/log" > "$work/out" 2>&1; then got=pass; else got=fail; fi
  [ "$got" = "$2" ] || fail "$1: check_load_log gave $got, wanted $2 ($(cat "$work/out"))"
}

expect "everything on SYCL0" pass "$(good)"
expect "partial offload" fail "$(good | sed 's#offloaded 29/29#offloaded 20/29#')"
expect "no offload line" fail "$(good | grep -v 'offloaded')"
expect "weights not on SYCL0" fail "$(good | grep -v 'SYCL0 model buffer')"
expect "projector on CPU" fail "$(good | sed 's#CLIP using SYCL0 backend#CLIP using CPU backend#')"
expect "projector line missing" fail "$(good | grep -v 'CLIP using')"
expect "projector on CPU beside a SYCL0 line" fail "$(good; echo '0.04.000.000 I clip_ctx: CLIP using CPU backend')"

compose="$here/compose.yaml"
grep -qF 'entrypoint: ["/bin/sh", "/gate/gpu-gate.sh"]' "$compose" ||
  fail "compose.yaml does not run gpu-gate.sh as the entrypoint"
grep -qF './gpu-gate.sh:/gate/gpu-gate.sh:ro' "$compose" || fail "compose.yaml does not mount gpu-gate.sh"
grep -qF './placement-checks.sh:/gate/placement-checks.sh:ro' "$compose" ||
  fail "compose.yaml does not mount placement-checks.sh"
grep -q 'test: .*test -f /tmp/gpu-placement-ok' "$compose" ||
  fail "the healthcheck does not require the gate's marker"
sh -n "$here/gpu-gate.sh" || fail "gpu-gate.sh does not parse"

[ "$failed" = 0 ] || exit 1
echo "test-gpu-gate: ok"
