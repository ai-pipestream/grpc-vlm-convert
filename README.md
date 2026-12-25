# grpc-vlm-convert

gRPC collector that parses pages with a vision-language model (VLM) and
maps the result into the pipestream document schema
(`ai.pipestream.document.v1`), as an alternate parse path for gRParse.

This repo is a spec plus a standalone C++ gRPC server. The VLM itself is
a separate server this binary calls
over an OpenAI-compatible HTTP endpoint; no model weights are loaded or
downloaded here.

```mermaid
flowchart LR
    client["gRPC client"] -->|"ConvertPages stream (options + page PNGs)"| server["grpc-vlm-convert :50058"]
    http["HTTP client"] -->|"POST /v1/convert :50059"| server
    server -->|"one chat completion per page"| vlm["VLM server (OpenAI-compatible)"]
    vlm -->|"DocTags / markdown / HTML"| server
    server -->|"PageStarted / PageDocument / PageRaw, then ConvertComplete"| client
```

## Build and test

Requires CMake ≥ 3.20, a C++17 compiler, and `buf` for proto lint.
gRPC, cpp-httplib, and nlohmann/json are fetched by CMake.

```sh
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure   # golden test skips (77) without a VLM endpoint
buf lint
```

The unit and e2e tests fake the VLM HTTP endpoint in-process: no network,
no GPU. The golden test runs one real page against a live endpoint when
provisioned:

```sh
GRPC_VLM_TEST_ENDPOINT=http://localhost:8080 \
GRPC_VLM_TEST_PNG=/path/to/page.png \
  ./build/vlm-golden-test
```

With neither variable below the page goes through the server's default
preset (`granite-docling-v2-500m`). `GRPC_VLM_TEST_PRESET` names another
by its report name, so the endpoint gets that preset's own prompt,
response format, stop strings and token budget; `GRPC_VLM_TEST_PRESET_RAW`
replaces only the model name on the wire, for an endpoint that serves the
model under another name:

```sh
GRPC_VLM_TEST_ENDPOINT=http://localhost:8000 \
GRPC_VLM_TEST_PNG=/path/to/page.png \
GRPC_VLM_TEST_PRESET=granite-docling-v2-2b \
  ./build/vlm-golden-test
```

On a host that is meant to have a VLM server, set
`GRPC_VLM_TEST_REQUIRE_ENDPOINT=1` as well: a missing endpoint or page
raster is then a failure, not a skip, so a suite that ran no real model
cannot come out green there. `GRPC_VLM_TEST_REQUIRE_DEVICE=cuda` (or
`xpu`) also asks the endpoint's `GET /health` which device its model is on
(the `north-micro-vision` server reports it) and fails unless it starts
with that name; the llama.cpp server has no such route, so run
`serving/llama-vlm-intel/check-gpu.sh` before the suite there.

## Run

```sh
GRPC_VLM_ENDPOINT=http://vlm:8080 ./build/grpc-vlm-convert-server
```

Configuration is entirely `GRPC_VLM_*` environment variables:

| Variable | Default | Meaning |
|---|---|---|
| `GRPC_VLM_LISTEN_ADDRESS` | `0.0.0.0:50058` | gRPC listen address |
| `GRPC_VLM_ENDPOINT` | *(empty)* | OpenAI-compatible VLM endpoint, `http://` only: a base (`http://vlm:8080`, an optional path prefix allowed) gets `/v1/chat/completions` appended, an OpenAI-style base ending in `/v1` gets `/chat/completions`, and a full `.../chat/completions` URL (Docling's `ApiVlmOptions.url`) is used as is; a query string rides along. No `user:password@` part. Checked at startup. Logs, errors and `GetServiceInfo` show only its scheme, host and port, never its path or query. Empty is legal at startup; `ConvertPages` then fails `FAILED_PRECONDITION` unless overrides are allowed and the request names an endpoint |
| `GRPC_VLM_API_KEY` | *(empty)* | Bearer key for the configured endpoint, sent as `Authorization: Bearer <key>`. Never logged, returned or echoed, and never sent to an endpoint a request named. It crosses the network in clear text over `http://`: keep the VLM on a trusted network or behind a TLS proxy |
| `GRPC_VLM_ALLOW_ENDPOINT_OVERRIDE` | `false` | `true` lets `ConvertOptions.endpoint` point a stream at another endpoint. Off, a request naming any endpoint other than the configured one fails `PERMISSION_DENIED` (spellings that reach the same URL, such as a trailing slash or an uppercase host, are the configured one): an override lets every caller make this server POST to any host it can reach and read the answer back |
| `GRPC_VLM_LOGPROBS` | `true` | Ask the endpoint for `"logprobs": true` (the page's mean token log-probability). `false` omits the parameter for servers that reject it with a 400; a request for `top_logprobs` then fails `FAILED_PRECONDITION` |
| `GRPC_VLM_PRESETS` | *(all built-ins)* | Comma list of preset names the endpoint claims to serve, reported by `GetServiceInfo`. Built-ins: `smoldocling`, `granite-docling`, `got-ocr-2`, `granite-vision`, `deepseek-ocr`, `nanonets-ocr2`, `glm-ocr`, `lighton-ocr`, `north-micro-vision` (see `serving/north-micro-vision/` for an open-source endpoint that serves the last one on NVIDIA, Intel XPU or CPU) |
| `GRPC_VLM_CONCURRENCY` | `2` | Pages in flight against the VLM per stream (all streams together are capped by `GRPC_VLM_MAX_INFLIGHT`) |
| `GRPC_VLM_MAX_INFLIGHT` | `8` | VLM calls in flight across every stream: the endpoint's capacity is per server, not per stream. A page holds its slot through mapping too, so this also bounds the page rasters decoded for picture crops at once. A call past it waits here, its timeout not yet running |
| `GRPC_VLM_MAX_PAGE_BYTES` | `33554432` | Per-page PNG cap. A larger page fails alone (a `PageRaw` with `PAGE_ERROR_CODE_PAGE_TOO_LARGE`, never sent to the endpoint) and the stream goes on; `abort_on_error` still ends it. gRPC itself refuses a request message over 64 MiB, which ends the stream `RESOURCE_EXHAUSTED` |
| `GRPC_VLM_MAX_PAGES` | `512` | Per-stream page cap (`RESOURCE_EXHAUSTED`) |
| `GRPC_VLM_MAX_PAGE_CROP_BYTES` | `3145728` | Bytes of picture crops one `PageDocument` carries inline, counted as the PNG bytes in `ImageRef.data`, so a picture-heavy page stays under the 4 MiB receive limit gRPC clients default to. (Crops used to ride as base64 `data:` URIs and the cap counted the URI text, so the same number now admits about a third more image.) Once a crop would cross it, that picture and the page's later ones go without an image and the page carries a `PAGE_WARNING_CODE_PICTURE_IMAGES_SKIPPED` warning. At least 1024 |
| `GRPC_VLM_MAX_STREAM_BUFFERED_BYTES` | 4 × `GRPC_VLM_MAX_PAGE_BYTES` | Bytes one stream may hold: page images read but not yet answered, and converted pages the client has not taken. At the cap the server stops reading that stream, so gRPC flow control holds the client back. So read events while uploading: a client that sends a long document first and reads only then waits until its deadline. A page counts as `GRPC_VLM_MAX_PAGE_CROP_BYTES` at least until its answer is there, in a small budget as a sixteenth of the budget (less with a high `GRPC_VLM_CONCURRENCY`). Answers larger than that can take a stream over the cap, each page already let in by its difference (`docs/design.md`, Back-pressure, has numbers). `POST /v1/convert` answers with one body, so there every converted page is held until the last one is done, and only `GRPC_VLM_MAX_PAGES` limits that. At least `GRPC_VLM_MAX_PAGE_BYTES` |
| `GRPC_VLM_MAX_BUFFERED_BYTES` | 16 × `GRPC_VLM_MAX_PAGE_BYTES` | Bytes of page images let in but not yet answered, across every stream on both transports. Converted pages are not counted here, so a client that does not read holds up only its own stream. Nor is the one page each stream may have read that waits for room. At least `GRPC_VLM_MAX_PAGE_BYTES` |
| `GRPC_VLM_VLM_TIMEOUT_SECONDS` | `300` | Wall-clock budget for one page's whole VLM call: every attempt and every retry backoff spend from it, and an endpoint that drips bytes cannot stretch it. A cancelled stream or an expired client deadline ends the call sooner, mid-attempt included |
| `GRPC_VLM_MAX_RETRIES` | `8` | Attempts after the first one, on HTTP 429/500/502/503/504 and when no connection can be made. A reply's `Retry-After` sets the wait before the next one; without it the wait starts at `GRPC_VLM_RETRY_BASE_MS` and doubles up to `GRPC_VLM_RETRY_MAX_MS`, about 45 s in total with the defaults. A 429 whose `Retry-After` does not fit the rest of the page's budget fails the page at once. At most 1000. Once the endpoint is found down (`docs/design.md`, Retries), pages make one attempt each until it answers again |
| `GRPC_VLM_RETRY_BASE_MS` | `500` | The wait before the first retry, in milliseconds. 1 to 3600000 |
| `GRPC_VLM_RETRY_MAX_MS` | `10000` | The longest wait the doubling reaches, in milliseconds (`GRPC_VLM_RETRY_BASE_MS` when that is larger). From `GRPC_VLM_RETRY_BASE_MS` to 3600000 |
| `GRPC_VLM_METRICS_INTERVAL_SECONDS` | `60` | Stdout metrics line interval, 0 disables |
| `GRPC_VLM_HEALTH_PROBE_SECONDS` | `15` | Seconds between health probes of the configured endpoint (a `GET` of its `/v1/models`, with the API key when one is set). gRPC health and `/healthz` report not serving until a probe passes and whenever one fails: nothing answers, a 5xx (a model still loading), or 401/403. `0` turns the probe off; health then says only whether an endpoint is configured |
| `GRPC_VLM_HTTP_PORT` | `50059` | HTTP/JSON front-end port; `0` or empty disables the listener |
| `GRPC_VLM_HTTP_HOST` | `127.0.0.1` | Address the HTTP front end binds. Any non-loopback host (`0.0.0.0` in a container) requires `GRPC_VLM_HTTP_TOKEN`, or the server refuses to start |
| `GRPC_VLM_HTTP_TOKEN` | *(empty)* | Bearer token every HTTP convert request must carry (`Authorization: Bearer <token>`); `/healthz` stays open. Wrong or missing is 401, checked before the body is read. Never logged |
| `GRPC_VLM_HTTP_MAX_BODY_BYTES` | `67108864` | Largest HTTP request body; a larger one is 413 before more than this is read. The front end holds a request several times over (body, JSON, protobuf), so this bounds its memory per request: send big documents over gRPC |

## HTTP API

Alongside gRPC, the same binary serves an HTTP/JSON front end on
`GRPC_VLM_HTTP_HOST`:`GRPC_VLM_HTTP_PORT`, loopback by default (any other
host needs `GRPC_VLM_HTTP_TOKEN`, sent as `Authorization: Bearer
<token>`). It drives the identical ConvertPages pipeline. Every body is a
message of `proto/ai/pipestream/vlm/v1/vlm_convert_http.proto` in
canonical proto3 JSON (camelCase field names, base64 bytes), parsed or
printed whole by one protobuf call (`JsonStringToMessage` /
`MessageToJsonString`): the request is a `ConvertHttpRequest`, the
response a `ConvertHttpResponse`. No JSON is assembled or taken apart by
hand, and a field the request message does not have is refused (400).

`POST /v1/convert` runs a whole conversion and returns every stream event
in order. The server keeps them all in memory until the last page is done;
use `/v1/convert/stream` for long documents, and keep reading it: a client
that takes nothing for five seconds is cut off.

```sh
curl -s http://localhost:50059/v1/convert -d '{
  "options": {"preset": "VLM_PRESET_GOT_OCR_2"},
  "pages": [{"pageNo": 1, "png": "<base64 PNG>"}, {"pageNo": 2, "png": "<base64 PNG>"}]
}'
# → {"events": [{"pageStarted": {"pageNo": 1}}, ..., {"pageDocument": {...}}, ...,
#    {"complete": {"pagesStarted": 2, "pagesOk": 2}}]}
```

Errors keep the gRPC matrix: 400 on `INVALID_ARGUMENT` (bad JSON, page_no
0, non-PNG bytes), 401 on a missing or wrong token, 403 on
`PERMISSION_DENIED` (an endpoint override the server does not allow), 413
on `RESOURCE_EXHAUSTED` or a body over `GRPC_VLM_HTTP_MAX_BODY_BYTES`, 501
on `UNIMPLEMENTED` (PDF input), 503 on `UNAVAILABLE` (no page converted
and every page failed at the VLM endpoint), 500 otherwise. The body still
carries the events collected before the failure plus an `error` object
whose `code` is a `ConvertHttpErrorCode`:

```json
{"events": [...], "error": {"code": "CONVERT_HTTP_ERROR_CODE_ABORTED", "message": "abort_on_error set and 1 page(s) failed"}}
```

`POST /v1/convert/stream` takes the same request body and answers with
chunked NDJSON: one `ConvertPagesResponse` as proto3 JSON per line,
flushed the moment the pipeline produces it, so HTTP callers see the same
live per-page events gRPC clients get, in completion order. A mid-stream
failure ends the body with one `{"error": ...}` line (a
`ConvertHttpResponse` carrying only the error):

```sh
curl -sN http://localhost:50059/v1/convert/stream -d '{"options": {}, "pages": [...]}'
# {"pageStarted":{"pageNo":1}}
# {"pageDocument":{"pageNo":1,"document":{...}}}
# {"complete":{"pagesStarted":1,"pagesOk":1}}
```

A caller that hangs up stops its conversion on either route: queued pages
are skipped and the VLM call in flight is cut, so nothing more is paid for.

`GET /healthz` returns `200 ok` while the VLM endpoint serves and
`503 not serving: <reason>` while it does not.

## gRPC stream

Clients stream `ConvertPagesRequest` (one `ConvertOptions`, then one
`PageImage` PNG per page) and receive `PageStarted` / `PageDocument` /
`PageRaw` events per page in completion order: a page is emitted the
moment its VLM call returns, out-of-order pages are legal and key on
`page_no`. A `PageRaw` says why its page failed as a `PageErrorCode`
(endpoint unreachable, endpoint HTTP error, timeout, malformed response,
unmappable output, invalid page, internal), and for an HTTP error carries
the status and what the endpoint said in `endpoint_error`. A stream on
which no page converted and every page failed at the endpoint ends
`UNAVAILABLE` after its events and its trailer. A `PageDocument` lists anything cut to a server cap as typed
`PageWarning`s beside its fragment (a table past the row, column or cell
caps, ...), and an answer the model did not finish (cut off at
`max_tokens`) as `PAGE_WARNING_CODE_GENERATION_TRUNCATED`. A
`ConvertComplete` trailer closes the stream and counts such pages in
`pages_truncated`. Health
(`grpc.health.v1.Health`) and server reflection are registered. Health
follows the VLM endpoint, not the process: it is `NOT_SERVING` with no
endpoint a stream could use (`GRPC_VLM_ENDPOINT` empty and overrides off),
until the endpoint's model list first answers, and whenever it stops
answering (`GRPC_VLM_HEALTH_PROBE_SECONDS`); each change is logged.
`GetServiceInfo` also carries a `UiInfo` block (title, path,
description) advertising this service's tab to the shared demo shell.

Docker: `docker build -t grpc-vlm-convert .` The build stage runs the
test suite and gates the image; the runtime is diskless (`--read-only`).
The image exposes gRPC (50058) only: the HTTP front end binds loopback
inside the container by default, where nothing outside can reach it. To
serve HTTP from a container, set `GRPC_VLM_HTTP_HOST=0.0.0.0` and
`GRPC_VLM_HTTP_TOKEN`, then publish the port (`-p 50059:50059`).

## Start here (humans and LLMs)

1. [`AGENTS.md`](AGENTS.md): read order, definition of done, git
2. [`docs/architecture.md`](docs/architecture.md): where this sits, language, live stream
3. [`docs/design.md`](docs/design.md): wire API, Document mapping, tests
4. [`docs/guidelines.md`](docs/guidelines.md): fleet rules (streaming, proto, diskless, git)

Copy operational patterns from `/work/main/grpc-services/gRParse`
(Document, page stream). Prompt and response-shape behavior is specified
in `docs/design.md` and pinned by the tests.

## Remotes

- **Forgejo** (`git.rokkon.com/ai-pipestream/grpc-vlm-convert`) is the source of truth. `main` lives here.
- **GitHub** is a public push-mirror of `main`. Do not merge to GitHub `main`.
- GitHub's default branch is `development` so LLM / `gh` work lands there instead of clobbering the mirror.

Push Forgejo first. GitHub `main` updates from the Forgejo push-mirror.
