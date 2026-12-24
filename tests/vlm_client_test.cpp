// Unit tests for the VLM HTTP client retry policy (8 retries, exponential
// backoff, on 429/500/502/503/504 and connect-level transport failures)
// against an in-process fake server that counts attempts. Backoff is pinned
// to zero where attempt counts are the assertion; verify_retry_schedule
// measures the waits themselves.

#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <tuple>
#include <utility>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "fixture.h"
#include "vlm_client.h"

namespace {

// A scriptable /v1/chat/completions: failures_before_success requests get
// failure_status, then a valid chat completion (or an unparseable 200
// when garbage_200 is set).
struct ScriptableVlm {
    httplib::Server server;
    std::thread thread;
    int port = 0;
    std::atomic<long> attempts{0};
    std::atomic<int> failures_before_success{0};
    std::atomic<int> failure_status{503};
    std::atomic<bool> garbage_200{false};
    // When set, the 200 carries the generation facts an OpenAI-compatible
    // endpoint reports: the answering model, the stop reason, usage.
    std::atomic<bool> report_generation{false};
    // What the reply says ended a "stop" finish, as vLLM reports it beside
    // finish_reason: 0 nothing, 1 a stop string, 2 a stop token id, 3 null.
    std::atomic<int> stop_reason_kind{0};
    // The vision route the reply reports, as an endpoint that picks one
    // does: 0 none, 1 fine, 2 coarse, 3 a value that is not a boolean.
    std::atomic<int> route_kind{0};
    // The last request's mm_processor_kwargs.fine_route: 1 true, 0 false,
    // -1 when the request carried none.
    std::atomic<int> asked_fine_route{-1};
    // The top_logprobs value the last request asked for, -1 when the
    // request omitted the parameter.
    std::atomic<int> asked_top_logprobs{-1};
    // The last request's "logprobs": 1 true, 0 false, -1 omitted.
    std::atomic<int> asked_logprobs{-1};
    // The request target (path and query) of the last call, as it arrived.
    std::mutex target_mutex;
    std::string last_target;
    // Set when a parked /hang call saw its caller hang up.
    std::atomic<bool> hang_saw_disconnect{false};
    // What /refuse answers: a status and a body, as an endpoint that
    // refuses or fails a call sends them.
    std::mutex refusal_mutex;
    int refusal_status = 400;
    std::string refusal_body;
    std::string refusal_type = "application/json";
    // Headers of the failures counted by failures_before_success.
    std::string retry_after;
    std::string date;
    // When set, a 200 carries this body instead of the canned completion,
    // so response-reading cases can send tool calls, refusals, and empty
    // messages.
    std::mutex custom_mutex;
    std::string custom_200;

    void reply_with(std::string body) {
        std::lock_guard<std::mutex> lock(custom_mutex);
        custom_200 = std::move(body);
    }

    void refuse_with(int status, std::string body, std::string type = "application/json") {
        std::lock_guard<std::mutex> lock(refusal_mutex);
        refusal_status = status;
        refusal_body = std::move(body);
        refusal_type = std::move(type);
    }

    void ask_for_retry(std::string after, std::string sent = "") {
        std::lock_guard<std::mutex> lock(refusal_mutex);
        retry_after = std::move(after);
        date = std::move(sent);
    }

    std::string target() {
        std::lock_guard<std::mutex> lock(target_mutex);
        return last_target;
    }

    void start() {
        // The same completions handler under a base path: the client must
        // post to {prefix}/v1/chat/completions for prefixed endpoints, and
        // to {base}/chat/completions for an OpenAI-style base ending in /v1.
        const auto handler = [this](const httplib::Request& request,
                                    httplib::Response& response) {
            attempts++;
            {
                std::lock_guard<std::mutex> lock(target_mutex);
                last_target = request.target;
            }
            const nlohmann::json asked =
                nlohmann::json::parse(request.body, nullptr, false);
            asked_fine_route =
                asked.is_object() && asked.contains("mm_processor_kwargs") &&
                        asked["mm_processor_kwargs"].contains("fine_route")
                    ? (asked["mm_processor_kwargs"]["fine_route"].get<bool>() ? 1 : 0)
                    : -1;
            asked_top_logprobs = asked.is_object() && asked.contains("top_logprobs")
                                     ? asked["top_logprobs"].get<int>()
                                     : -1;
            asked_logprobs = asked.is_object() && asked.contains("logprobs")
                                 ? (asked["logprobs"].get<bool>() ? 1 : 0)
                                 : -1;
            if (failures_before_success.load() > 0) {
                failures_before_success--;
                response.status = failure_status.load();
                response.set_content("{\"error\":\"model overloaded\"}", "application/json");
                std::lock_guard<std::mutex> lock(refusal_mutex);
                if (!retry_after.empty()) {
                    response.set_header("Retry-After", retry_after);
                }
                if (!date.empty()) {
                    response.set_header("Date", date);
                }
                return;
            }
            if (garbage_200.load()) {
                response.set_content("not json at all", "text/plain");
                return;
            }
            {
                std::lock_guard<std::mutex> lock(custom_mutex);
                if (!custom_200.empty()) {
                    response.set_content(custom_200, "application/json");
                    return;
                }
            }
            nlohmann::json reply = {
                {"choices",
                 {{{"message", {{"role", "assistant"}, {"content", "<doctag/>"}}}}}}};
            if (asked_top_logprobs.load() > 0) {
                // What an endpoint returns for "top_logprobs": N — the
                // chosen token first, then the runners-up, per token. The
                // last alternate carries no score, as endpoints do emit.
                reply["choices"][0]["logprobs"]["content"] = {
                    {{"token", "cat"},
                     {"logprob", -0.1},
                     {"top_logprobs",
                      {{{"token", "cat"}, {"logprob", -0.1}},
                       {{"token", "car"}, {"logprob", -2.5}}}}},
                    {{"token", "sat"},
                     {"logprob", -0.3},
                     {"top_logprobs",
                      {{{"token", "sat"}, {"logprob", -0.3}},
                       {{"token", "set"}}}}},
                };
            }
            if (report_generation.load()) {
                reply["model"] = "served-model-b";
                reply["choices"][0]["finish_reason"] = "length";
                reply["usage"] = {{"prompt_tokens", 1200},
                                  {"completion_tokens", 4096},
                                  {"total_tokens", 5296}};
            }
            if (const int kind = stop_reason_kind.load(); kind != 0) {
                reply["choices"][0]["finish_reason"] = "stop";
                if (kind == 1) {
                    reply["choices"][0]["stop_reason"] = "</doclang>";
                } else if (kind == 2) {
                    reply["choices"][0]["stop_reason"] = 100257;
                } else {
                    reply["choices"][0]["stop_reason"] = nullptr;
                }
            }
            if (const int kind = route_kind.load(); kind == 1 || kind == 2) {
                reply["mm_processor_kwargs"] = {{"fine_route", kind == 1}};
            } else if (kind == 3) {
                reply["mm_processor_kwargs"] = {{"fine_route", 1}};
            }
            response.set_content(reply.dump(), "application/json");
        };
        server.Post("/v1/chat/completions", handler);
        server.Post("/base/v1/chat/completions", handler);
        server.Post("/gw/v1/chat/completions", handler);

        // A slow drip: one byte every 100 ms keeps every socket read alive,
        // so only a whole-call budget ends the call.
        server.Post("/drip/v1/chat/completions",
                    [](const httplib::Request&, httplib::Response& response) {
                        auto started = std::make_shared<std::chrono::steady_clock::time_point>(
                            std::chrono::steady_clock::now());
                        response.set_chunked_content_provider(
                            "application/json", [started](size_t, httplib::DataSink& sink) {
                                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                                if (std::chrono::steady_clock::now() - *started >
                                    std::chrono::seconds(20)) {
                                    sink.done();
                                    return true;
                                }
                                return sink.write(" ", 1);
                            });
                    });
        // A model that never answers: the handler parks until the caller
        // hangs up, and records that it saw the connection close.
        server.Post("/hang/v1/chat/completions",
                    [this](const httplib::Request& request, httplib::Response& response) {
                        attempts++;
                        const auto started = std::chrono::steady_clock::now();
                        while (!request.is_connection_closed() &&
                               std::chrono::steady_clock::now() - started <
                                   std::chrono::seconds(20)) {
                            std::this_thread::sleep_for(std::chrono::milliseconds(10));
                        }
                        if (request.is_connection_closed()) {
                            hang_saw_disconnect = true;
                        }
                        response.status = 503;
                    });
        // An endpoint that refuses the call and says why.
        server.Post("/refuse/v1/chat/completions",
                    [this](const httplib::Request&, httplib::Response& response) {
                        attempts++;
                        std::lock_guard<std::mutex> lock(refusal_mutex);
                        response.status = refusal_status;
                        response.set_content(refusal_body, refusal_type);
                    });
        // A busy model: 400 ms per attempt, then 503 (retryable).
        server.Post("/slow503/v1/chat/completions",
                    [this](const httplib::Request&, httplib::Response& response) {
                        attempts++;
                        std::this_thread::sleep_for(std::chrono::milliseconds(400));
                        response.status = 503;
                    });
        port = server.bind_to_any_port("127.0.0.1");
        require(port > 0, "fake VLM bound");
        thread = std::thread([this] { server.listen_after_bind(); });
        server.wait_until_ready();
    }

    void stop() {
        server.stop();
        thread.join();
    }

    std::string endpoint() const { return "http://127.0.0.1:" + std::to_string(port); }
};

vlm::VlmCall call_to(const std::string& endpoint) {
    return {.endpoint = endpoint,
            .model = "test-model",
            .prompt = "prompt",
            .stop = {},
            .max_tokens = 4096,
            .png = "fake-png-bytes",
            .timeout_seconds = 5};
}

bool wait_until(const std::function<bool()>& condition) {
    for (int i = 0; i < 300; i++) {  // 3 s budget, ms-scale in practice
        if (condition()) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
}

std::chrono::milliseconds elapsed_since(std::chrono::steady_clock::time_point started) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started);
}

// A failed call says which way it failed as a value, and an endpoint that
// answered with an error keeps what it said: "image too large" and a GPU
// out of memory are both HTTP errors, and only the body tells them apart.
void verify_failures_are_typed(ScriptableVlm& fake) {
    using vlm::VlmFailure;
    const std::string refuse = fake.endpoint() + "/refuse";

    vlm::VlmResult ok = vlm::generate(call_to(fake.endpoint()));
    require(ok.ok && ok.failure == VlmFailure::kNone && ok.http_status == 0 &&
                ok.endpoint_message.empty(),
            "an answer carries no failure");

    // The OpenAI error object.
    fake.refuse_with(400, R"({"error": {"message": "image too large: 9000x9000 pixels",
                               "type": "invalid_request_error", "param": null, "code": null}})");
    vlm::VlmResult refused = vlm::generate(call_to(refuse));
    require(!refused.ok && refused.failure == VlmFailure::kHttpStatus &&
                refused.http_status == 400,
            "a 400 is an HTTP failure with its status");
    require(refused.endpoint_message == "image too large: 9000x9000 pixels",
            "the endpoint's error message is kept: " + refused.endpoint_message);
    require(refused.endpoint_type == "invalid_request_error", "and its error type");
    require(!refused.endpoint_message_truncated, "a short message is whole");
    require(refused.error.contains("HTTP 400") &&
                refused.error.contains("image too large: 9000x9000 pixels"),
            "the error text names the status and the reason: " + refused.error);

    // llama.cpp spells it the same way, with a numeric code, on a 500 the
    // client retries first.
    fake.attempts = 0;
    fake.refuse_with(500, R"({"error": {"code": 500, "message": "CUDA out of memory",
                               "type": "server_error"}})");
    refused = vlm::generate(call_to(refuse));
    require(refused.failure == VlmFailure::kHttpStatus && refused.http_status == 500 &&
                refused.endpoint_message == "CUDA out of memory" &&
                refused.endpoint_type == "server_error",
            "the last retried reply's body is the one kept: " + refused.endpoint_message);
    require(fake.attempts.load() == 9, "a 500 is still retried eight times");

    // What other servers send in place of the error object.
    struct Shape {
        const char* body;
        const char* type;
        const char* message;
        const char* error_type;
    };
    for (const Shape& shape : {
             Shape{R"({"error": "model overloaded"})", "application/json", "model overloaded", ""},
             Shape{R"({"detail": "request body is above the 1000-byte cap"})",
                   "application/json", "request body is above the 1000-byte cap", ""},
             Shape{R"({"object": "error", "message": "context length exceeded",
                       "type": "BadRequestError", "code": 400})",
                   "application/json", "context length exceeded", "BadRequestError"},
             Shape{"upstream connect error\n", "text/plain", "upstream connect error", ""},
             // Nothing readable: a page of markup, a body that is not what
             // its content type says, an error object with no message.
             Shape{"<html><body>Bad Gateway</body></html>", "text/html", "", ""},
             Shape{"{not json", "application/json", "", ""},
             Shape{R"({"error": {"code": 400}})", "application/json", "", ""},
             Shape{R"([1, 2, 3])", "application/json", "", ""},
             Shape{"", "application/json", "", ""},
         }) {
        fake.refuse_with(400, shape.body, shape.type);
        refused = vlm::generate(call_to(refuse));
        require(refused.failure == VlmFailure::kHttpStatus && refused.http_status == 400,
                std::string("still an HTTP failure: ") + shape.body);
        require(refused.endpoint_message == shape.message && refused.endpoint_type == shape.error_type,
                std::string("message read from ") + shape.body + ": got \"" +
                    refused.endpoint_message + "\" / \"" + refused.endpoint_type + "\"");
        require(refused.error.contains("HTTP 400"), "the status is always in the text");
    }

    // A long message is cut to the cap on a character boundary, and says
    // it was cut. "é" is two bytes, so an odd cut would split one.
    std::string longwinded = "x";
    for (int i = 0; i < 4000; i++) {
        longwinded += "\u00e9";
    }
    fake.refuse_with(400, "{\"error\": {\"message\": \"" + longwinded + "\", \"type\": \"" +
                              std::string(500, 't') + "\"}}");
    refused = vlm::generate(call_to(refuse));
    require(refused.endpoint_message_truncated, "a long message is marked as cut");
    require(refused.endpoint_message.size() <= vlm::kMaxEndpointMessageBytes &&
                refused.endpoint_message.size() >= vlm::kMaxEndpointMessageBytes - 1,
            "the message is cut to the cap");
    require(refused.endpoint_message.ends_with("\xc3\xa9"),
            "the cut falls between characters, never inside one");
    require(refused.endpoint_type.size() == vlm::kMaxEndpointTypeBytes, "the type is capped too");
    require(refused.error.size() < 4096, "the error text stays bounded");

    // A plain-text body that is not valid UTF-8 cannot ride a proto string.
    fake.refuse_with(502, std::string("bad \xff\xfe bytes"), "text/plain");
    refused = vlm::generate(call_to(refuse));
    require(refused.failure == VlmFailure::kHttpStatus && refused.endpoint_message.empty(),
            "bytes that are not text are not kept");

    // The other ways a call fails.
    vlm::VlmResult unreachable = vlm::generate(call_to("http://127.0.0.1:1"));
    require(unreachable.failure == VlmFailure::kUnreachable && unreachable.http_status == 0,
            "nothing listening is unreachable");
    vlm::VlmResult unusable = vlm::generate(call_to("http://127.0.0.1:99999"));
    require(unusable.failure == VlmFailure::kInvalidEndpoint, "a bad port is an invalid endpoint");
    fake.garbage_200 = true;
    vlm::VlmResult garbage = vlm::generate(call_to(fake.endpoint()));
    require(garbage.failure == VlmFailure::kMalformedResponse && garbage.http_status == 0,
            "a 200 that is not a chat completion is malformed");
    fake.garbage_200 = false;
    vlm::VlmCall slow = call_to(fake.endpoint() + "/hang");
    slow.timeout_seconds = 1;
    vlm::VlmResult timed_out = vlm::generate(slow);
    require(timed_out.failure == VlmFailure::kTimeout && !timed_out.cancelled,
            "a call past its budget timed out: " + timed_out.error);
    require(!timed_out.endpoint_down, "an endpoint that took the call is not down");
    vlm::VlmCall cancelled = call_to(fake.endpoint());
    cancelled.cancelled = [] { return true; };
    vlm::VlmResult cut = vlm::generate(cancelled);
    require(cut.failure == VlmFailure::kCancelled && cut.cancelled, "a cancelled call says so");
    fake.attempts = 0;
}

// The timeout is a budget for the whole call and the caller's probe ends
// it at any point: mid-wait on a model that has not answered, mid-drip,
// between retries, or before anything is sent.
void verify_budget_and_cancellation(ScriptableVlm& fake) {
    {
        vlm::VlmCall drip = call_to(fake.endpoint() + "/drip");
        drip.timeout_seconds = 1;
        const auto started = std::chrono::steady_clock::now();
        const vlm::VlmResult dripped = vlm::generate(drip);
        require(!dripped.ok && dripped.error.contains("budget"),
                "a dripping endpoint fails on the budget: " + dripped.error);
        require(elapsed_since(started) < std::chrono::seconds(4),
                "a byte every 100 ms does not stretch the call past its budget");
    }
    {
        fake.attempts = 0;
        vlm::VlmCall slow = call_to(fake.endpoint() + "/slow503");
        slow.timeout_seconds = 1;
        const auto started = std::chrono::steady_clock::now();
        const vlm::VlmResult spent = vlm::generate(slow);
        require(!spent.ok && spent.error.contains("budget"),
                "retries end when the budget does: " + spent.error);
        require(fake.attempts.load() < 6, "the budget, not the retry count, ended the call");
        require(elapsed_since(started) < std::chrono::milliseconds(2500),
                "retries and backoff spend from one budget");
        // The budget ends during a wait here, after a 503.
        vlm::set_retry_backoff_base_ms(-1);
        slow = call_to(fake.endpoint() + "/slow503");
        slow.timeout_seconds = 1;
        slow.retry.base = slow.retry.max = std::chrono::seconds(5);
        const vlm::VlmResult waiting = vlm::generate(slow);
        vlm::set_retry_backoff_base_ms(0);
        require(waiting.failure == vlm::VlmFailure::kTimeout && waiting.endpoint_down &&
                    waiting.error.contains("HTTP 503"),
                "a budget that ends between retries says what they found: " + waiting.error);
    }
    {
        // Parked on a model that has not answered: no bytes move, so only
        // the watchdog can end it, and the endpoint sees the hang-up.
        fake.hang_saw_disconnect = false;
        std::atomic<bool> leave{false};
        vlm::VlmCall hung = call_to(fake.endpoint() + "/hang");
        hung.timeout_seconds = 30;
        hung.cancelled = [&leave] { return leave.load(); };
        std::jthread timer([&leave] {
            std::this_thread::sleep_for(std::chrono::milliseconds(300));
            leave = true;
        });
        const auto started = std::chrono::steady_clock::now();
        const vlm::VlmResult cut = vlm::generate(hung);
        require(!cut.ok && cut.cancelled, "a cancelled call says so: " + cut.error);
        require(elapsed_since(started) < std::chrono::seconds(3),
                "the cancel reaches an attempt parked on the model");
        require(wait_until([&] { return fake.hang_saw_disconnect.load(); }),
                "the endpoint sees the connection close");
    }
    {
        // Cancelled between attempts: no further attempt is made.
        fake.attempts = 0;
        std::atomic<bool> leave{false};
        vlm::VlmCall busy = call_to(fake.endpoint() + "/slow503");
        busy.timeout_seconds = 30;
        busy.cancelled = [&leave] { return leave.load(); };
        std::jthread timer([&] {
            wait_until([&] { return fake.attempts.load() >= 1; });
            leave = true;
        });
        const vlm::VlmResult cut = vlm::generate(busy);
        require(!cut.ok && cut.cancelled, "a cancel between retries ends the call");
        require(fake.attempts.load() <= 2, "no attempt starts after the cancel");
    }
    {
        // A caller that already left gets nothing sent on its behalf.
        fake.attempts = 0;
        vlm::VlmCall gone = call_to(fake.endpoint());
        gone.cancelled = [] { return true; };
        const vlm::VlmResult nothing = vlm::generate(gone);
        require(!nothing.ok && nothing.cancelled, "an already-cancelled call is cancelled");
        require(fake.attempts.load() == 0, "nothing reaches the endpoint");
    }
}

// The waits themselves: an endpoint's Retry-After, one past the budget, and
// the schedule a call uses when the endpoint names none.
void verify_retry_schedule(ScriptableVlm& fake) {
    using std::chrono::milliseconds;
    vlm::set_retry_backoff_base_ms(-1);
    vlm::VlmCall call = call_to(fake.endpoint());
    call.timeout_seconds = 30;
    call.retry = {.max_retries = 8, .base = milliseconds(20), .max = milliseconds(50)};
    const auto run = [&](int failures, const std::string& after, const std::string& date = "") {
        fake.attempts = 0;
        fake.failures_before_success = failures;
        fake.ask_for_retry(after, date);
        const auto started = std::chrono::steady_clock::now();
        const vlm::VlmResult result = vlm::generate(call);
        return std::pair(result, elapsed_since(started));
    };

    // Seconds. Without them these two retries would take 60 ms.
    auto [waited, took] = run(2, "1");
    require(waited.ok && fake.attempts == 3, "a busy endpoint answers the third attempt");
    require(took >= milliseconds(2000), "each retry waited the second the endpoint asked for: " +
                                            std::to_string(took.count()) + " ms");

    // A date, one second after the reply's own clock, which is years off.
    std::tie(waited, took) =
        run(1, "Tue, 01 Jan 2030 00:00:01 GMT", "Tue, 01 Jan 2030 00:00:00 GMT");
    require(waited.ok && fake.attempts == 2 && took >= milliseconds(1000) &&
                took < milliseconds(8000),
            "a date is measured against the reply's own: " + std::to_string(took.count()) + " ms");

    // "Now" and a date gone by still pause; what is neither is ignored.
    for (const char* after : {"0", "Tue, 01 Jan 2030 00:00:00 GMT", "-5", "1.5", "soon", "1 s"}) {
        std::tie(waited, took) = run(2, after, "Tue, 01 Jan 2030 00:00:00 GMT");
        require(waited.ok && fake.attempts == 3 && took >= milliseconds(40),
                std::string("retried on the base delay for \"") + after + "\"");
    }

    // No room for the wait in the budget: one attempt, and at once.
    call.timeout_seconds = 5;
    for (const char* after : {"120", "99999999999999999999999999", "Wed, 02 Jan 2030 00:00:00 GMT"}) {
        fake.failure_status = 429;
        std::tie(waited, took) = run(100, after, "Tue, 01 Jan 2030 00:00:00 GMT");
        fake.failure_status = 503;
        require(!waited.ok && fake.attempts == 1 && took < milliseconds(4000),
                std::string("a wait past the budget is not started: ") + after);
        require(waited.failure == vlm::VlmFailure::kHttpStatus && waited.http_status == 429 &&
                    waited.error.contains("budget"),
                "the page says what the endpoint asked for: " + waited.error);
    }

    // Neither is one that starts "now" with less than the base delay left.
    call.retry.base = call.retry.max = milliseconds(10000);
    fake.failure_status = 429;
    std::tie(waited, took) = run(100, "0");
    fake.failure_status = 503;
    require(waited.failure == vlm::VlmFailure::kHttpStatus && fake.attempts == 1 &&
                took < milliseconds(4000),
            "a pause past the budget is not started: " + waited.error);
    call.retry.base = milliseconds(20);
    call.retry.max = milliseconds(50);

    // A 503 only guesses when it is ready: the schedule goes on without it.
    std::tie(waited, took) = run(2, "120");
    require(waited.ok && fake.attempts == 3 && took < milliseconds(4000),
            "an endpoint that is ready sooner than it said answers: " + waited.error);

    // Told that the endpoint is down, a call leaves it at one attempt, but
    // only when that attempt finds it down.
    call.attempt_ended = [](vlm::EndpointSign) { return true; };
    std::tie(waited, took) = run(2, "");
    require(!waited.ok && fake.attempts == 1 && waited.endpoint_down, "a 503 is not tried again");
    fake.failure_status = 429;
    std::tie(waited, took) = run(2, "");
    fake.failure_status = 503;
    require(waited.ok && fake.attempts == 3, "a 429 is");
    call.attempt_ended = nullptr;

    // The schedule: 20 + 40 + 50 + 50 ms, then the call gives up.
    call.timeout_seconds = 30;
    call.retry.max_retries = 4;
    std::tie(waited, took) = run(100, "");
    require(!waited.ok && fake.attempts == 5, "max_retries + 1 attempts");
    require(took >= milliseconds(160), "the waits add up: " + std::to_string(took.count()));
    call.retry.max_retries = 0;
    std::tie(waited, took) = run(100, "");
    require(!waited.ok && fake.attempts == 1, "no retries when the policy has none");

    const vlm::RetryPolicy defaults;
    milliseconds total{0};
    for (int retry = 1; retry <= defaults.max_retries; retry++) {
        total += vlm::backoff_delay(defaults, retry);
    }
    require(total == milliseconds(45500), "the default schedule outlasts a restart");
    require(vlm::backoff_delay({.max_retries = 1000, .base = milliseconds(3600000),
                                .max = milliseconds(3600000)},
                               1000) == milliseconds(3600000),
            "the longest schedule does not overflow");

    fake.failures_before_success = 0;
    fake.ask_for_retry("");
    fake.attempts = 0;
    vlm::set_retry_backoff_base_ms(0);
}

// Docling #5091: read content, else the first non-empty tool-call
// arguments; a refusal is an error; neither content nor arguments is
// the empty-response failure.
void verify_response_reading(ScriptableVlm& fake) {
    using vlm::VlmFailure;

    fake.reply_with(
        R"({"choices":[{"message":{"role":"assistant","content":"<doctag>page</doctag>"}}]})");
    vlm::VlmResult content = vlm::generate(call_to(fake.endpoint()));
    require(content.ok && content.failure == VlmFailure::kNone &&
                content.text == "<doctag>page</doctag>",
            "normal message.content is the answer: " + content.error);

    fake.reply_with(
        R"({"choices":[{"message":{"role":"assistant","content":"Content answer","tool_calls":[{"function":{"name":"parse","arguments":"{\"text\":\"Tool answer\"}"}}]}}]})");
    vlm::VlmResult both = vlm::generate(call_to(fake.endpoint()));
    require(both.ok && both.text == "Content answer",
            "content wins over tool-call arguments: " + both.error);

    const std::string arguments = R"([{"text": "Extracted text", "type": "Title"}])";
    nlohmann::json tool_reply;
    tool_reply["choices"] = nlohmann::json::array();
    tool_reply["choices"].push_back(
        {{"finish_reason", "tool_calls"},
         {"message",
          {{"role", "assistant"},
           {"content", nullptr},
           {"tool_calls",
            nlohmann::json::array(
                {{{"id", "call_1"},
                  {"type", "function"},
                  {"function",
                   {{"name", "markdown_no_bbox"}, {"arguments", arguments}}}}})}}}});
    fake.reply_with(tool_reply.dump());
    vlm::VlmResult tools = vlm::generate(call_to(fake.endpoint()));
    require(tools.ok && tools.text == arguments,
            "missing content falls back to tool-call arguments: " + tools.error);

    fake.reply_with(
        R"({"choices":[{"message":{"role":"assistant","content":"","tool_calls":[{"function":{"arguments":" "}},{"function":{"arguments":"{\"text\":\"Second call\"}"}}]},"finish_reason":"tool_calls"}]})");
    vlm::VlmResult second = vlm::generate(call_to(fake.endpoint()));
    require(second.ok && second.text == "{\"text\":\"Second call\"}",
            "empty content uses the first non-empty tool-call arguments: " + second.error);

    fake.reply_with(
        R"({"choices":[{"message":{"role":"assistant","content":null,"refusal":"I cannot help with that."}}]})");
    vlm::VlmResult refused = vlm::generate(call_to(fake.endpoint()));
    require(!refused.ok && refused.failure == VlmFailure::kMalformedResponse,
            "a refusal is an inference error: " + refused.error);
    require(refused.error.contains("The model refused:") &&
                refused.error.contains("I cannot help with that."),
            "the refusal error names the refusal text: " + refused.error);
    require(refused.text.empty(), "a refusal yields no page text");

    fake.reply_with(R"({"choices":[{"message":{"role":"assistant","content":""}}]})");
    vlm::VlmResult blank = vlm::generate(call_to(fake.endpoint()));
    require(blank.ok && blank.text.empty(),
            "an empty content string is still an answer: " + blank.error);

    fake.reply_with(R"({"choices":[{"message":{"role":"assistant","content":null}}]})");
    vlm::VlmResult empty = vlm::generate(call_to(fake.endpoint()));
    require(!empty.ok && empty.failure == VlmFailure::kMalformedResponse &&
                empty.error.contains("no message content"),
            "a message with neither content nor tool-call arguments fails: " + empty.error);

    fake.reply_with(
        R"({"choices":[{"message":{"role":"assistant","tool_calls":[{"function":{"arguments":""}}]}}]})");
    vlm::VlmResult no_args = vlm::generate(call_to(fake.endpoint()));
    require(!no_args.ok && no_args.error.contains("no message content"),
            "missing content and empty tool-call arguments fail: " + no_args.error);

    fake.reply_with("");
}

}  // namespace

int main() {
    vlm::set_retry_backoff_base_ms(0);
    ScriptableVlm fake;
    fake.start();
    try {
        // Endpoint validation: plaintext http only, host required, an
        // optional path prefix allowed.
        require(vlm::endpoint_error("http://vlm:8080").empty(), "plain origin validates");
        require(vlm::endpoint_error("http://vlm:8080/base").empty(), "path prefix validates");
        require(vlm::endpoint_error("http://vlm").empty(), "a port is optional");
        require(vlm::endpoint_error("http://[::1]:8080").empty(), "bracketed IPv6 validates");
        require(vlm::endpoint_error("http://vlm:8080/v1/chat/completions?api-version=2").empty(),
                "a full completions URL with a query validates");
        require(!vlm::endpoint_error("https://vlm:8080").empty(), "https is rejected");
        require(!vlm::endpoint_error("http://").empty(), "scheme without a host is rejected");
        require(!vlm::endpoint_error("vlm:8080").empty(), "missing scheme is rejected");
        // What httplib would take apart wrongly (and then dereference a null
        // client for) is refused up front.
        for (const char* broken : {"http://vlm:abc", "http://vlm:0", "http://vlm:99999",
                                   "http://vlm:", "http://[::1", "http://vl m:8080",
                                   "http://vlm:8080/a b", "http://vlm\n:8080"}) {
            require(!vlm::endpoint_error(broken).empty(),
                    std::string("malformed endpoint is rejected: ") + broken);
        }
        // Credentials in the URL are refused, and the reason never repeats
        // them.
        const std::string with_userinfo = "http://alice:hunter2@vlm:8080/v1";
        const std::string userinfo_error = vlm::endpoint_error(with_userinfo);
        require(!userinfo_error.empty(), "userinfo is rejected");
        require(!userinfo_error.contains("hunter2") && !userinfo_error.contains("alice"),
                "the rejection does not echo the credentials: " + userinfo_error);
        require(!vlm::endpoint_error("http://vlm:8080/tenant/SECRET-TOKEN x").contains(
                    "SECRET-TOKEN"),
                "a rejection never quotes the endpoint");

        // Endpoint identity is where a call lands, not how it is spelled:
        // the service lets a request name the configured endpoint in any
        // of these without it counting as an override.
        for (const char* same : {"http://vlm:8080", "http://vlm:8080/", "http://VLM:8080",
                                 "http://vlm:08080", "http://vlm:8080/v1", "http://vlm:8080/v1/",
                                 "http://vlm:8080/v1/chat/completions",
                                 "http://vlm:8080/v1/chat/completions/", "http://vlm:8080#frag"}) {
            require(vlm::same_endpoint("http://vlm:8080", same),
                    std::string("an equivalent spelling is the same endpoint: ") + same);
        }
        require(vlm::same_endpoint("http://vlm", "http://vlm:80"), "an absent port is 80");
        require(vlm::same_endpoint("http://[::ABCD]:8080", "http://[::abcd]:8080/"),
                "IPv6 hex digits compare case-blind");
        require(vlm::same_endpoint("http://vlm:8080/base?t=a", "http://vlm:8080/base/?t=a"),
                "a path prefix and query survive a trailing slash");
        for (const char* other : {"http://vlm2:8080", "http://vlm:8081", "http://vlm",
                                  "http://vlm:8080/base", "http://vlm:8080?tenant=b",
                                  "http://vlm:8080/V1"}) {
            require(!vlm::same_endpoint("http://vlm:8080", other),
                    std::string("a different host, port, path or query is another endpoint: ") +
                        other);
        }
        require(vlm::endpoint_key("http://VLM") == vlm::endpoint_key("http://vlm:080/v1") &&
                    vlm::endpoint_key("http://vlm/a") != vlm::endpoint_key("http://vlm/b") &&
                    vlm::endpoint_key("not-a-url").empty(),
                "the key is one for the spellings of one endpoint");
        require(!vlm::same_endpoint("http://vlm:8080", "https://vlm:8080") &&
                    !vlm::same_endpoint("not-a-url", "not-a-url"),
                "an endpoint that does not parse matches nothing, itself included");

        // A bad port is an error result, not a crash (httplib leaves its
        // client null when the port does not parse).
        vlm::VlmResult bad_port = vlm::generate(call_to("http://127.0.0.1:99999"));
        require(!bad_port.ok && !bad_port.error.empty(), "a bad port fails cleanly");

        // A path-prefixed endpoint posts under the prefix.
        vlm::VlmResult prefixed = vlm::generate(call_to(fake.endpoint() + "/base"));
        require(prefixed.ok, "prefixed endpoint resolves: " + prefixed.error);
        require(prefixed.text == "<doctag/>", "prefixed endpoint answer");
        require(fake.target() == "/base/v1/chat/completions", "prefix gets the whole route");

        // A Docling-style full completions URL is used as is, never with
        // a second /v1/chat/completions on the end.
        vlm::VlmResult full = vlm::generate(call_to(fake.endpoint() + "/v1/chat/completions"));
        require(full.ok, "a full completions URL resolves: " + full.error);
        require(fake.target() == "/v1/chat/completions", "a full URL is not doubled");
        full = vlm::generate(call_to(fake.endpoint() + "/base/v1/chat/completions/"));
        require(full.ok && fake.target() == "/base/v1/chat/completions",
                "a full URL with a prefix and a trailing slash is used as is");

        // An OpenAI-style base (ending in /v1) gets only the rest of the
        // route.
        vlm::VlmResult openai_base = vlm::generate(call_to(fake.endpoint() + "/gw/v1"));
        require(openai_base.ok, "an OpenAI-style base resolves: " + openai_base.error);
        require(fake.target() == "/gw/v1/chat/completions", "a /v1 base is not doubled");

        // A query string rides along on the request.
        vlm::VlmResult queried = vlm::generate(call_to(fake.endpoint() + "/base?tenant=a"));
        require(queried.ok, "an endpoint with a query resolves: " + queried.error);
        require(fake.target() == "/base/v1/chat/completions?tenant=a",
                "the query follows the completions route: " + fake.target());

        // Unreachable endpoints name the origin only: a token in the path
        // or the query never reaches the error text.
        vlm::VlmResult unreachable =
            vlm::generate(call_to("http://127.0.0.1:1/tenant/PATH-TOKEN?key=QUERY-TOKEN"));
        require(!unreachable.ok, "nothing listens on port 1");
        require(!unreachable.error.contains("PATH-TOKEN") &&
                    !unreachable.error.contains("QUERY-TOKEN"),
                "the unreachable error is redacted: " + unreachable.error);
        fake.attempts = 0;

        // Generation facts: the answering model, the stop reason verbatim,
        // and usage all survive the parse. An answer cut at max_tokens is
        // a plain 200 — "length" is the only thing that says so.
        fake.report_generation = true;
        vlm::VlmResult truncated = vlm::generate(call_to(fake.endpoint()));
        require(truncated.ok, "truncated answer is still a 200: " + truncated.error);
        require(truncated.finish_reason == "length", "finish_reason is kept verbatim");
        require(truncated.model == "served-model-b",
                "the model the endpoint says answered, not the one asked for");
        require(truncated.has_usage && truncated.prompt_tokens == 1200 &&
                    truncated.completion_tokens == 4096,
                "token usage is read from the response");
        fake.report_generation = false;

        // An endpoint that reports none of it leaves every field unset
        // rather than guessing.
        vlm::VlmResult silent = vlm::generate(call_to(fake.endpoint()));
        require(silent.ok && silent.finish_reason.empty() && silent.model.empty() &&
                    !silent.has_usage && !silent.stop_matched,
                "absent generation facts stay absent");

        // vLLM's stop_reason: the stop string or stop token id that ended
        // the answer, null when the model ended on its own.
        for (const auto& [kind, matched] : {std::pair{1, true}, {2, true}, {3, false}}) {
            fake.stop_reason_kind = kind;
            const vlm::VlmResult stopped = vlm::generate(call_to(fake.endpoint()));
            require(stopped.ok && stopped.finish_reason == "stop",
                    "a stop finish is read: " + stopped.error);
            require(stopped.stop_matched == matched,
                    "stop_reason kind " + std::to_string(kind) +
                        (matched ? " is a matched stop" : " is the model's own end"));
        }
        fake.stop_reason_kind = 0;

        // The vision route: left out of the request unless the call names
        // one, sent as mm_processor_kwargs.fine_route when it does, and read
        // back from an endpoint that reports the route it took.
        {
            vlm::VlmCall routed = call_to(fake.endpoint());
            vlm::VlmResult answer = vlm::generate(routed);
            require(answer.ok && fake.asked_fine_route == -1 && !answer.fine_route,
                    "no route is sent or read by default: " + answer.error);
            for (const bool fine : {true, false}) {
                routed.fine_route = fine;
                answer = vlm::generate(routed);
                require(answer.ok && fake.asked_fine_route == (fine ? 1 : 0),
                        "the call's route reaches the wire");
                require(!answer.fine_route, "a route the endpoint did not report is not read");
            }
            routed.fine_route.reset();
            for (const auto& [kind, expected] :
                 {std::pair{1, std::optional<bool>(true)}, {2, std::optional<bool>(false)},
                  {3, std::optional<bool>()}}) {
                fake.route_kind = kind;
                answer = vlm::generate(routed);
                require(answer.ok && answer.fine_route == expected,
                        "route kind " + std::to_string(kind) + " is read as the endpoint sent it");
            }
            fake.route_kind = 0;
        }

        // The recorded endpoint drops any path prefix: deployments put
        // tokens there and a fragment must not carry them.
        require(vlm::endpoint_origin("http://vlm:8080/base/secret") == "http://vlm:8080",
                "endpoint origin drops the path");
        require(vlm::endpoint_origin("http://vlm:8080") == "http://vlm:8080",
                "a bare origin is unchanged");
        require(vlm::endpoint_origin("http://vlm:8080?key=secret") == "http://vlm:8080",
                "endpoint origin drops a query that follows the authority directly");
        require(vlm::endpoint_origin("http://vlm:8080/v1#frag") == "http://vlm:8080",
                "endpoint origin drops the fragment");
        // An endpoint that does not parse is never shown as typed.
        require(vlm::endpoint_origin("http://alice:hunter2@vlm:8080") == "<invalid endpoint>",
                "a rejected endpoint is shown as a placeholder, not echoed");
        fake.attempts = 0;

        // Alternates: the parameter is omitted unless asked for, and what
        // comes back is kept verbatim, in generation order.
        vlm::VlmCall plain = call_to(fake.endpoint());
        vlm::VlmResult no_alternates = vlm::generate(plain);
        require(no_alternates.ok && no_alternates.alternatives.empty(),
                "no top_logprobs asked, no alternates carried");
        require(fake.asked_top_logprobs == -1,
                "the parameter is omitted rather than sent as zero");

        vlm::VlmCall nbest = call_to(fake.endpoint());
        nbest.top_logprobs = 2;
        vlm::VlmResult alternates = vlm::generate(nbest);
        require(alternates.ok, "n-best call succeeds: " + alternates.error);
        require(fake.asked_top_logprobs == 2, "top_logprobs reaches the wire");
        require(alternates.alternatives.size() == 4,
                "two alternates for each of two tokens");
        require(alternates.alternatives[0].token == "cat" &&
                    alternates.alternatives[1].token == "car" &&
                    alternates.alternatives[2].token == "sat" &&
                    alternates.alternatives[3].token == "set",
                "alternates keep generation order");
        require(alternates.alternatives[1].has_logprob &&
                    std::fabs(alternates.alternatives[1].logprob + 2.5) < 1e-9,
                "an alternate keeps its own score");
        require(!alternates.alternatives[3].has_logprob,
                "an alternate sent without a score claims none");
        require(alternates.has_logprobs && alternates.scored_tokens == 2,
                "the chosen tokens still drive the page score");
        fake.attempts = 0;

        // logprobs is asked for by default; an operator can leave it off
        // for endpoints that reject it, except where alternates need it.
        require(vlm::generate(call_to(fake.endpoint())).ok && fake.asked_logprobs == 1,
                "logprobs is on by default");
        vlm::VlmCall quiet = call_to(fake.endpoint());
        quiet.logprobs = false;
        require(vlm::generate(quiet).ok && fake.asked_logprobs == -1,
                "logprobs off omits the parameter");
        quiet.top_logprobs = 2;
        require(vlm::generate(quiet).ok && fake.asked_logprobs == 1,
                "alternates bring logprobs back");
        fake.attempts = 0;

        // Transient failure: 503 once, then 200 — the page succeeds.
        fake.failures_before_success = 1;
        vlm::VlmResult result = vlm::generate(call_to(fake.endpoint()));
        require(result.ok, "transient 503 recovers: " + result.error);
        require(result.text == "<doctag/>", "response text after the retry");
        require(fake.attempts == 2, "one retry after the first 503");

        // Persistent 503: the call fails after 1 initial + 8 retries.
        fake.attempts = 0;
        fake.failures_before_success = 100;
        vlm::VlmResult failed = vlm::generate(call_to(fake.endpoint()));
        require(!failed.ok, "persistent 503 fails the call");
        require(failed.error.contains("503"), "the error names HTTP 503");
        require(fake.attempts > 1, "persistent 503 is retried");
        require(fake.attempts == 9, "1 initial attempt + 8 retries");
        require(failed.endpoint_down, "a 503 says the endpoint is down");

        // 429, 500, 502 and 504 are retried too; the first two come from an
        // endpoint that is up.
        for (const int status : {429, 500, 502, 504}) {
            fake.attempts = 0;
            fake.failure_status = status;
            failed = vlm::generate(call_to(fake.endpoint()));
            require(!failed.ok && fake.attempts == 9,
                    "status " + std::to_string(status) + " is retried");
            require(failed.endpoint_down == (status > 500),
                    "whether status " + std::to_string(status) + " means down");
        }
        fake.failure_status = 503;

        // The caller is told a refusal from having no connection at all.
        std::vector<vlm::EndpointSign> signs;
        vlm::VlmCall told = call_to(fake.endpoint());
        told.attempt_ended = [&](vlm::EndpointSign sign) {
            signs.push_back(sign);
            return true;
        };
        failed = vlm::generate(told);
        told.endpoint = "http://127.0.0.1:1";
        failed = vlm::generate(told);
        require(!failed.ok && failed.endpoint_down, "no connection means down too");
        require(signs == std::vector{vlm::EndpointSign::kDown, vlm::EndpointSign::kNoConnection},
                "a 503 is a refusal, a closed port is no connection");

        // Other 4xx: no retry.
        fake.attempts = 0;
        fake.failure_status = 400;
        failed = vlm::generate(call_to(fake.endpoint()));
        require(!failed.ok && !failed.endpoint_down, "400 fails, and the endpoint is up");
        require(fake.attempts == 1, "400 is not retried");
        fake.failure_status = 503;

        // A 200 that does not parse is a failure, not a retry trigger.
        fake.attempts = 0;
        fake.failures_before_success = 0;
        fake.garbage_200 = true;
        failed = vlm::generate(call_to(fake.endpoint()));
        require(!failed.ok, "unparseable 200 fails");
        require(failed.error.contains("non-JSON"), "names the parse failure");
        require(fake.attempts == 1, "unparseable 200 is not retried");
        fake.garbage_200 = false;

        // Connect-level failure (nothing listening, as while vLLM starts):
        // retried, then surfaces as unreachable.
        failed = vlm::generate(call_to("http://127.0.0.1:1"));
        require(!failed.ok, "connection refused fails");
        require(failed.error.contains("unreachable"),
                "connection failure surfaces as unreachable");

        verify_failures_are_typed(fake);
        verify_budget_and_cancellation(fake);
        verify_retry_schedule(fake);
        verify_response_reading(fake);
    } catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        fake.stop();
        return 1;
    }
    fake.stop();
    std::println("vlm-client-test passed");
    return 0;
}
