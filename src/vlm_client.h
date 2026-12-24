#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "retry_policy.h"
#include "secret.h"

namespace vlm {

// What one attempt says about the endpoint.
enum class EndpointSign {
    // Nothing: the attempt was cut short before the endpoint replied.
    kNothing,
    // Nothing was up to answer: 502, 503 or 504.
    kDown,
    // The same without a connection, so nothing can have worked on it.
    kNoConnection,
    // Something was up and did not convert the page: any other status, or a
    // connection that was made and then lost.
    kUp,
    // A 200.
    kAnswered,
};

constexpr bool says_down(EndpointSign sign) {
    return sign == EndpointSign::kDown || sign == EndpointSign::kNoConnection;
}

// One page's call to the VLM endpoint.
struct VlmCall {
    // OpenAI-compatible endpoint in one of three shapes: a base such as
    // "http://vlm:8080" (an optional path prefix is honored), which gets
    // /v1/chat/completions appended; an OpenAI-style base ending in /v1,
    // which gets /chat/completions; or a full chat completions URL ending
    // in /chat/completions (Docling's ApiVlmOptions.url), used as is. A
    // query string rides along on the request.
    std::string endpoint;
    // Model name forwarded verbatim ("model" field on the wire).
    std::string model;
    // Prompt text accompanying the page image.
    std::string prompt;
    // OpenAI "stop" parameter; empty means the parameter is omitted.
    std::vector<std::string> stop;
    // OpenAI "max_tokens" parameter (per-preset in Docling's specs).
    int max_tokens = 4096;
    // OpenAI "top_logprobs": how many alternates per generated token the
    // endpoint should return. Zero omits the parameter and asks for none.
    int top_logprobs = 0;
    // OpenAI "logprobs": true (the page score). False omits the parameter,
    // for endpoints that reject it; top_logprobs > 0 sends it regardless,
    // since alternates need it.
    bool logprobs = true;
    // Sampling settings a model's own protocol asks for (Nemotron Parse's
    // multi-pass stages set them); each unset one is left out of the
    // request, so the endpoint's default applies.
    struct Sampling {
        std::optional<double> temperature;
        std::optional<double> top_p;
        std::optional<int> top_k;
        // vLLM extensions to the OpenAI request.
        std::optional<double> repetition_penalty;
        std::optional<bool> skip_special_tokens;
        std::optional<bool> include_stop_str_in_output;
    };
    Sampling sampling{};
    // The vision route a model with two of them should read the page on:
    // sent as "mm_processor_kwargs": {"fine_route": <value>} (the name
    // Granite Docling v2 500M's processor takes it by; vLLM needs
    // --trust-request-mm-kwargs to pass it on). Unset leaves the key out,
    // so the endpoint decides.
    std::optional<bool> fine_route{};
    // PNG-encoded page raster, viewed rather than copied: the caller keeps
    // the bytes alive for the call (the service's worker owns the one copy
    // of each page).
    std::string_view png;
    // Wall-clock budget for the whole call in seconds: every attempt and
    // every backoff sleep together, not each socket read.
    long timeout_seconds = 300;
    // How often and when a failed attempt is made again within that budget.
    RetryPolicy retry{};
    // Called before and after every attempt, by the thread that makes it.
    // attempt_ended gets what the attempt says about the endpoint; true
    // makes an attempt that found it down the last one. Other failures keep
    // their retries. Either may be empty.
    std::function<void()> attempt_started{};
    std::function<bool(EndpointSign)> attempt_ended{};
    // Sent as "Authorization: Bearer <key>" when set. The service sets it
    // only for the endpoint the operator configured, never for one a
    // request named.
    Secret api_key{};
    // True once the caller no longer wants the answer (its stream was
    // cancelled or is aborting). Polled between attempts and, from a
    // watchdog thread, while an attempt is in flight, so it must be cheap
    // and thread-safe. Empty means the call is never cancelled.
    std::function<bool()> cancelled{};
};

// How much of an endpoint's error reply a VlmResult keeps. An error page
// can be megabytes; the reason it failed fits in a few lines.
inline constexpr size_t kMaxEndpointMessageBytes = 2048;
inline constexpr size_t kMaxEndpointTypeBytes = 128;

// One alternate reading the endpoint offered for a generated token.
struct TokenAlternative {
    // The alternate token, verbatim.
    std::string token;
    // Its log-probability; has_logprob is false when the endpoint sent
    // the alternate without a usable score.
    bool has_logprob = false;
    double logprob = 0.0;
};

// Why a call produced no answer, for a caller that branches on it.
enum class VlmFailure {
    // The call answered (VlmResult::ok).
    kNone,
    // The endpoint string cannot be called. The service validates it
    // before a page is read, so this is a backstop.
    kInvalidEndpoint,
    // The caller's cancel probe cut the call short.
    kCancelled,
    // The call's whole budget ran out, retries included.
    kTimeout,
    // No connection could be made or kept.
    kUnreachable,
    // The endpoint answered with a status other than 200.
    kHttpStatus,
    // A 200 whose body is not a chat completion with message content or
    // tool-call arguments, or whose message is a refusal.
    kMalformedResponse,
};

// The endpoint's answer for one page.
struct VlmResult {
    // True when the endpoint answered 200 with a parseable chat
    // completion; false means failure says why and error says it in words.
    bool ok = false;
    // The model's answer when ok: choices[0].message.content when that
    // string is non-empty, otherwise the first non-empty
    // choices[0].message.tool_calls[i].function.arguments.
    std::string text;
    // Failure detail when !ok.
    std::string error;
    // Why the call failed; kNone when ok.
    VlmFailure failure = VlmFailure::kNone;
    // True when nothing was up to answer the call: its last attempt could
    // not connect, or was answered 502, 503 or 504. An attempt that the end
    // of the budget cut short says nothing, so the one before it counts. Not
    // set for a connection that was made and then lost.
    bool endpoint_down = false;
    // With kHttpStatus: the status of the last reply, and what its body
    // said went wrong. The message is the OpenAI error object's
    // ("error.message") or what other servers send in its place (an
    // "error" or "detail" string, a top-level "message", a plain-text
    // body), cut to kMaxEndpointMessageBytes on a character boundary with
    // endpoint_message_truncated set; the type is "error.type", cut to
    // kMaxEndpointTypeBytes. Both empty when the body carried neither.
    int http_status = 0;
    std::string endpoint_message;
    std::string endpoint_type;
    bool endpoint_message_truncated = false;
    // True when the caller's cancel probe cut the call short: nothing is
    // known about the page, and nobody is waiting for it.
    bool cancelled = false;
    // Mean token log-probability over the whole response, verbatim and
    // unrescaled, when the endpoint reported logprobs; has_logprobs is
    // false when it did not (skipped silently). It is a page-wide
    // statistic, never a per-item one, and it is not exponentiated here:
    // a probability is a claim the response does not support.
    bool has_logprobs = false;
    double mean_logprob = 0.0;
    // How many tokens the mean was taken over, so a three-token page and a
    // three-thousand-token page stay distinguishable.
    uint64_t scored_tokens = 0;
    // Alternates the endpoint offered, flattened in generation order:
    // every alternate of token 1, then every alternate of token 2. Empty
    // unless the call asked for top_logprobs.
    std::vector<TokenAlternative> alternatives;
    // The endpoint's stop reason, verbatim ("stop", "length",
    // "content_filter", ...); empty when it reported none. A "length" stop
    // means the answer was cut at max_tokens and the page is short.
    std::string finish_reason;
    // True when the endpoint also said which stop string or stop token
    // ended the answer: vLLM's choices[0].stop_reason, a string or a token
    // id, null or absent when the model ended on its own end-of-sequence
    // token. It is what tells a "stop" finish on a request's stop string
    // from one on the model's own end.
    bool stop_matched = false;
    // The model the endpoint says answered, which is not always the one
    // the call asked for; empty when it echoed none.
    std::string model;
    // The vision route the endpoint says it read the page on: a top-level
    // "mm_processor_kwargs": {"fine_route": true or false} in its answer.
    // Unset when the answer carried none, which is every endpoint that does
    // not route (plain vLLM echoes nothing).
    std::optional<bool> fine_route;
    // Token usage the endpoint reported; has_usage is false when absent.
    bool has_usage = false;
    uint64_t prompt_tokens = 0;
    uint64_t completion_tokens = 0;
};

// Posts one chat completion to the endpoint (VlmCall::endpoint lists the
// shapes it takes) with the page image inline as a data URL. Blocking;
// meant for the worker pool. Retries HTTP 429/500/502/503/504 and
// connect-level transport failures (vLLM still starting) on
// VlmCall::retry's schedule; other statuses, and 200s that do not parse,
// fail without a retry. A reply's Retry-After replaces the computed wait,
// and one that does not fit what is left of the budget fails the call at
// once for a 429 and is passed over for the others. timeout_seconds bounds
// the whole call, retries and backoff included, and an endpoint that drips
// bytes cannot stretch it. When the caller's probe turns true the call ends
// at once, mid-attempt included (the in-flight socket is shut down), and
// nothing more is sent.
VlmResult generate(const VlmCall& call);

// Test hook: replaces RetryPolicy::base in every call, in milliseconds.
// Tests set this to 0 so persistent-failure cases do not sleep; a negative
// value gives each call its own base back.
void set_retry_backoff_base_ms(long ms);

// Validates an endpoint string enough to fail fast at startup and at RPC
// start: http://host[:port][/path][?query], a host of letters, digits,
// '.', '-', '_' (or a bracketed IPv6 literal), a port from 1 to 65535,
// and no user:password@ part. Empty detail when valid. The detail never
// quotes the endpoint: deployments put tokens in it.
std::string endpoint_error(const std::string& endpoint);

// True when both endpoints parse and a call to either would reach the same
// URL: same host (compared case-blind), same port (an absent one is 80),
// and the same request target once the shapes VlmCall::endpoint lists
// are resolved, so "http://vlm:8080", "http://VLM:8080/" and
// "http://vlm:8080/v1/chat/completions" are one endpoint. A different
// path prefix or query is a different endpoint. False when either does
// not parse.
bool same_endpoint(const std::string& left, const std::string& right);

// One string for all spellings of an endpoint that same_endpoint takes for
// one. For lookups only: it holds the path and the query, which may hold a
// token, so it is never shown. Empty when the endpoint does not parse.
std::string endpoint_key(const std::string& endpoint);

// Where an endpoint lists its models: the route beside its chat
// completions one ("/v1/models" under the same path prefix, the query
// kept, since deployments authenticate with it). The health probe asks
// it. nullopt when the endpoint does not parse.
struct ModelsRoute {
    // "http://host[:port]".
    std::string origin;
    // Path plus query, e.g. "/base/v1/models?tenant=a".
    std::string target;
};
std::optional<ModelsRoute> models_route(const std::string& endpoint);

// The endpoint as it may be shown: scheme, host and port only. Userinfo,
// path, query and fragment are dropped on purpose, because deployments put
// tokens in all of them. Startup logs, GetServiceInfo, error text and the
// GenerationSource a fragment records use this, never the endpoint itself.
// Returns "<invalid endpoint>" when the string does not parse.
std::string endpoint_origin(const std::string& endpoint);

}  // namespace vlm
