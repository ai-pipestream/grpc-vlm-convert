# Qwen2.5-VL on the Intel GPU (llama.cpp SYCL)

The VLM endpoint grpc-vlm-convert and grpc-enrich call on krick-1 (port
8085). Until now it was a hand-run `docker run` of a floating
`llama.cpp:server-intel` tag with `-ngl 99` and no device pin, so nothing
stopped it from serving on CPU when SYCL found no GPU, and the default log
level hid the offload lines that would show it.

```bash
docker rm -f vlm-server                      # the hand-run container, once
docker compose -f serving/llama-vlm-intel/compose.yaml up -d
sh serving/llama-vlm-intel/check-gpu.sh      # exit 0 only when fully on SYCL0
```

`compose.yaml` pins the image digest (the build krick-1 runs today),
`--device SYCL0` and `-lv 4` (this build prints the offload, buffer and
projector lines only from verbosity 4; at `-lv 3` the check could never
pass).

The container's entrypoint is `gpu-gate.sh`. On every boot, restarts
included, it starts llama-server and keeps it serving only when the load log
shows every layer offloaded, the weights in a SYCL0 buffer and the vision
projector on SYCL0, and an image request answers; otherwise it stops the
server and the container exits, so a boot that came up on the CPU never
serves. The healthcheck requires the gate's marker as well as `/health`.
`check-gpu.sh` runs the same checks (`placement-checks.sh`) from the host,
adds a text completion, and requires the gate to have passed.
`sh serving/llama-vlm-intel/test-gpu-gate.sh` checks the gate's rules on
recorded load logs, without a GPU.

Not yet done: an API key (llama-server reads `LLAMA_API_KEY`; the clients
need to send it first), and a VRAM budget for the B70, which this server
shares with North, the OpenVINO model server, gRParse and grpc-asr (one
`UR_RESULT_ERROR_OUT_OF_RESOURCES` crash in the old container's log points at
contention). The port binds 127.0.0.1 unless `VLM_PUBLISH_ADDRESS` says
otherwise; set it to the tailnet address to keep today's remote callers.

llama.cpp also has an OpenVINO backend (`GGML_OPENVINO`), but no published
server image and no validation for vision models yet, so this stays on SYCL.
