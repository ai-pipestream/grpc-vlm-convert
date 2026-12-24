// What the ConvertPages tests share: a fake VLM HTTP server, a client that
// drives one stream, and a server on the gRPC loopback.
#pragma once

#include <grpcpp/grpcpp.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "config.h"
#include "fixture.h"
#include "service/vlm_convert_service.h"

namespace vlmv1 = ai::pipestream::vlm::v1;

inline std::string base64_decode(const std::string& encoded) {
    auto value_of = [](char c) -> int {
        if (c >= 'A' && c <= 'Z') return c - 'A';
        if (c >= 'a' && c <= 'z') return c - 'a' + 26;
        if (c >= '0' && c <= '9') return c - '0' + 52;
        if (c == '+') return 62;
        if (c == '/') return 63;
        return -1;
    };
    std::string out;
    int group = 0, bits = 0;
    for (char c : encoded) {
        int value = value_of(c);
        if (value < 0) {
            continue;
        }
        group = (group << 6) | value;
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((group >> bits) & 0xFF));
        }
    }
    return out;
}

// The fake VLM: an OpenAI-compatible /v1/chat/completions that answers
// from markers embedded in the uploaded PNG bytes:
//   FAIL    → HTTP 503
//   DROP    → the connection is lost in the middle of the answer
//   REFUSE  → HTTP 400 with an OpenAI error object saying why
//   GARBAGE → a 200 that is not a chat completion
//   MDPAGE  → canned markdown
//   RAWTEXT → prose without markup (mapping failure for DocTags)
//   PICTURES → canned DocTags with two full-page pictures
//   LONGTEXT → canned DocTags with a paragraph of 100,000 letters
//   DOTSPAGE → canned dots.ocr layout JSON
//   DOTSPROSE → prose where a dots.ocr layout was asked for
//   BLANKREPLY → an empty answer
//   else    → canned DocTags naming the marker
// How the answer stopped follows the marker too: CUTOFF → "length" (cut at
// max_tokens), FILTERED → "content_filter", REPEATED → "repetition" (vLLM's
// repetition detection, docling #5621), else "stop". NOMODEL leaves
// the "model" field out of the reply. An endpoint that picks the vision
// route reports it: ROUTEFINE and ROUTECOARSE answer with that route,
// ROUTEJUNK with a route that is not a boolean.
struct FakeVlm {
    httplib::Server server;
    std::thread thread;
    int port = 0;
    std::atomic<long> calls{0};
    // Answers every page as FAIL does.
    std::atomic<bool> fail_all{false};
    // How long a page takes to fail that way.
    std::atomic<int> fail_after_ms{0};
    // More requests at once than this are answered as FAIL is; 0 is no
    // limit. A HOLD page always gets its place, so that a test does not
    // depend on which of two requests is first.
    std::atomic<int> capacity{0};
    // The most recent request body, for wire-level assertions (stop
    // strings, max_tokens). Guarded: the handler runs on the server
    // thread.
    std::mutex mutex;
    nlohmann::json last_body;
    // The Authorization header of the most recent request ("" when absent).
    std::string last_authorization;
    // HOLD pages: how many are parked now, whether they may go, and how
    // many saw their caller hang up while parked.
    std::atomic<int> holding{0};
    std::atomic<bool> hold_released{false};
    std::atomic<long> held_disconnects{0};
    // A proxy in between answers 504 for a HOLD page after this long; 0 is
    // no limit.
    std::atomic<int> hold_limit_ms{0};
    // Lets no other page be answered before a HOLD page is there.
    std::atomic<bool> hold_first{false};
    // Requests refused for want of room.
    std::atomic<long> refused{0};
    // How long the model works on, and has no room, after the caller of a
    // HOLD page or the proxy gave up on it.
    std::atomic<int> works_on_ms{0};
    std::atomic<std::chrono::steady_clock::time_point> no_room_until{};
    // Requests open right now, and the most that were ever open at once.
    std::atomic<int> inflight{0};
    std::atomic<int> max_inflight{0};
    // Runs as each request arrives, before it is answered (tests set it
    // between streams; guarded by `mutex`).
    std::function<void()> on_request;

    void set_on_request(std::function<void()> hook) {
        std::lock_guard<std::mutex> lock(mutex);
        on_request = std::move(hook);
    }

    nlohmann::json last_request() {
        std::lock_guard<std::mutex> lock(mutex);
        return last_body;
    }

    std::string authorization() {
        std::lock_guard<std::mutex> lock(mutex);
        return last_authorization;
    }

    void start() {
        server.Post("/v1/chat/completions", [this](const httplib::Request& request,
                                                   httplib::Response& response) {
            calls++;
            // Requests open at once, and the most ever seen.
            const int open = ++inflight;
            for (int seen = max_inflight.load();
                 open > seen && !max_inflight.compare_exchange_weak(seen, open);) {
            }
            struct Closer {
                std::atomic<int>& count;
                ~Closer() { count--; }
            } closer{inflight};
            nlohmann::json body = nlohmann::json::parse(request.body, nullptr, false);
            {
                std::lock_guard<std::mutex> lock(mutex);
                last_body = body;
                last_authorization = request.get_header_value("Authorization");
                if (on_request) {
                    on_request();
                }
            }
            std::string url = body["messages"][0]["content"][1]["image_url"]["url"];
            const std::string prefix = "data:image/png;base64,";
            require(url.starts_with(prefix), "image arrives as a data URL");
            const std::string png = base64_decode(url.substr(prefix.size()));

            while (hold_first.load() && !png.contains("HOLD") && holding.load() == 0 &&
                   !hold_released.load() && !request.is_connection_closed()) {
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }

            const auto arrived = std::chrono::steady_clock::now();
            if (!png.contains("HOLD") && ((capacity > 0 && open > capacity) ||
                                          arrived < no_room_until.load())) {
                refused++;
                response.status = 503;
                response.set_header("Retry-After", "3600");
                return;
            }
            if (png.contains("HOLD")) {
                // Parks like a model still generating, until released or
                // until the caller hangs up (which it records).
                holding++;
                const std::chrono::milliseconds limit{hold_limit_ms.load()};
                bool gave_up = false;
                while (!hold_released.load() && !gave_up && !request.is_connection_closed()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                    gave_up = limit.count() > 0 &&
                              std::chrono::steady_clock::now() - arrived >= limit;
                }
                if (!hold_released.load()) {
                    no_room_until = std::chrono::steady_clock::now() +
                                    std::chrono::milliseconds(works_on_ms.load());
                    if (!gave_up) {
                        held_disconnects++;
                    }
                }
                holding--;
                if (gave_up) {
                    response.status = 504;
                    return;
                }
            }
            if (png.contains("SLOW")) {
                std::this_thread::sleep_for(std::chrono::milliseconds(150));
            }
            if (fail_all || png.contains("FAIL")) {
                std::this_thread::sleep_for(std::chrono::milliseconds(fail_after_ms.load()));
                response.status = 503;
                response.set_content("{\"error\":\"model overloaded\"}", "application/json");
                return;
            }
            if (png.contains("DROP")) {
                // Takes the page, then loses the connection mid-answer.
                response.set_content_provider(
                    64, "application/json",
                    [](size_t, size_t, httplib::DataSink&) { return false; });
                return;
            }
            if (png.contains("REFUSE")) {
                response.status = 400;
                response.set_content(
                    R"({"error": {"message": "image too large", "type": "invalid_request_error"}})",
                    "application/json");
                return;
            }
            if (png.contains("GARBAGE")) {
                response.set_content("not json at all", "text/plain");
                return;
            }
            std::string content;
            if (png.contains("MDPAGE")) {
                content = "# Converted Page\n\nA markdown paragraph.\n";
            } else if (png.contains("DOTSPAGE")) {
                content =
                    "[{\"bbox\": [10, 10, 200, 40], \"category\": \"Title\", \"text\": "
                    "\"# Dots Title\"}]";
            } else if (png.contains("DOCLANGCUT")) {
                // A long page cut off at max_tokens: one whole element, then
                // one that breaks off, and no closing tag.
                content =
                    "<doclang><heading level=\"1\"><location value=\"0\"/><location value=\"0\"/>"
                    "<location value=\"256\"/><location value=\"51\"/>Whole Title</heading>"
                    "<text><location value=\"0\"/><location value=\"60\"/>"
                    "<location value=\"256\"/><location value=\"90\"/>A paragraph that br";
            } else if (png.contains("DOCLANGPAGE")) {
                content =
                    "<doclang><default_resolution width=\"512\" height=\"512\"/>"
                    "<heading level=\"1\"><location value=\"0\"/><location value=\"0\"/>"
                    "<location value=\"256\"/><location value=\"51\"/>Granite v2 Title</heading>"
                    "<text>Body paragraph.</text></doclang>";
            } else if (png.contains("DOTSPROSE")) {
                content = "I cannot read this page.";
            } else if (png.contains("BLANKREPLY")) {
                content = "";
            } else if (png.contains("RAWTEXT")) {
                content = "just plain words with no markup";
            } else if (png.contains("PICTURES")) {
                content =
                    "<doctag>"
                    "<picture><loc_0><loc_0><loc_500><loc_500></picture>"
                    "<picture><loc_0><loc_0><loc_500><loc_500></picture>"
                    "</doctag>";
            } else if (png.contains("LONGTEXT")) {
                content = "<doctag><text>" + std::string(100'000, 'x') + "</text></doctag>";
            } else if (png.contains("WIDETABLE")) {
                // A table row past the column cap, as a looping model emits.
                content = "<doctag><otsl>";
                for (int i = 0; i < 300; i++) {
                    content += "<fcel>x";
                }
                content += "<nl></otsl></doctag>";
            } else {
                content =
                    "<doctag>"
                    "<section_header_level_1><loc_50><loc_100><loc_400><loc_150>Fake Heading"
                    "</section_header_level_1>"
                    "<text><loc_50><loc_200><loc_400><loc_260>Fake body text.</text>"
                    "</doctag>";
            }
            // Alternates come back only when the request asked for them,
            // so a fragment carrying them proves the key reached the wire.
            nlohmann::json alternates = nlohmann::json::array();
            if (body.is_object() && body.contains("top_logprobs")) {
                alternates = {{{"token", "a"}, {"logprob", -0.1}},
                              {{"token", "e"}, {"logprob", -3.0}}};
            }
            nlohmann::json reply = {
                {"model", "served-granite"},
                {"usage", {{"prompt_tokens", 1200}, {"completion_tokens", 512}}},
                {"choices",
                 {{{"message", {{"role", "assistant"}, {"content", content}}},
                   {"finish_reason", png.contains("CUTOFF")     ? "length"
                                     : png.contains("FILTERED") ? "content_filter"
                                     : png.contains("REPEATED") ? "repetition"
                                                                : "stop"},
                   {"logprobs",
                    {{"content",
                      {{{"token", "a"}, {"logprob", -0.1}, {"top_logprobs", alternates}},
                       {{"token", "b"}, {"logprob", -0.2}}}}}}}}},
            };
            if (png.contains("NOMODEL")) {
                reply.erase("model");
            }
            // vLLM names what ended a "stop" finish beside it: the stop
            // string, a stop token id, or null for the model's own end.
            if (png.contains("STOPSTRING")) {
                reply["choices"][0]["stop_reason"] = "</doclang>";
            } else if (png.contains("STOPTOKEN")) {
                reply["choices"][0]["stop_reason"] = 100257;
            } else if (png.contains("STOPNULL")) {
                reply["choices"][0]["stop_reason"] = nullptr;
            }
            if (png.contains("ROUTEFINE")) {
                reply["mm_processor_kwargs"] = {{"fine_route", true}};
            } else if (png.contains("ROUTECOARSE")) {
                reply["mm_processor_kwargs"] = {{"fine_route", false}};
            } else if (png.contains("ROUTEJUNK")) {
                reply["mm_processor_kwargs"] = {{"fine_route", "fine"}};
            }
            response.set_content(reply.dump(), "application/json");
        });
        port = server.bind_to_any_port("127.0.0.1");
        require(port > 0, "fake VLM bound");
        thread = std::thread([this] { server.listen_after_bind(); });
        server.wait_until_ready();
    }

    void stop() {
        hold_released = true;  // never park a held page on the teardown path
        server.stop();
        thread.join();
    }

    // A failed check leaves without stop(), and a thread that is still
    // joinable would end the process before the check is reported.
    ~FakeVlm() {
        if (thread.joinable()) {
            stop();
        }
    }

    std::string endpoint() const { return "http://127.0.0.1:" + std::to_string(port); }
};

// Waits for something that is ms-scale in practice. More `seconds` for real
// work, which a loaded machine or a sanitizer slows down.
inline bool wait_until(const std::function<bool()>& condition, int seconds = 3) {
    for (int i = 0; i < seconds * 100; i++) {
        if (condition()) {
            return true;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return false;
}

struct Collected {
    std::vector<uint32_t> started;
    std::vector<vlmv1::PageDocument> documents;
    std::vector<vlmv1::PageRaw> raws;
    bool got_complete = false;
    bool complete_last = true;
    vlmv1::ConvertComplete complete;
    // Set when a PageDocument arrived before the upload finished — the
    // wire-level proof the server is not batching.
    bool document_before_upload_done = false;
    grpc::Status status;
};

inline void consume(Collected& out, const vlmv1::ConvertPagesResponse& event, bool upload_done) {
    if (out.got_complete) {
        out.complete_last = false;  // something followed the trailer
    }
    switch (event.event_case()) {
        case vlmv1::ConvertPagesResponse::kPageStarted:
            out.started.push_back(event.page_started().page_no());
            break;
        case vlmv1::ConvertPagesResponse::kPageDocument:
            if (!upload_done) {
                out.document_before_upload_done = true;
            }
            out.documents.push_back(event.page_document());
            break;
        case vlmv1::ConvertPagesResponse::kPageRaw:
            out.raws.push_back(event.page_raw());
            break;
        case vlmv1::ConvertPagesResponse::kComplete:
            out.got_complete = true;
            out.complete = event.complete();
            break;
        default:
            break;
    }
}

inline vlmv1::ConvertOptions doctags_options() {
    vlmv1::ConvertOptions options;
    options.set_preset(vlmv1::VLM_PRESET_GRANITE_DOCLING);
    return options;
}

// Drives one ConvertPages stream. hold_back > 0 withholds that many tail
// pages until a PageDocument (or stream end) has been observed, proving
// conversion runs during the upload.
inline Collected convert(const std::shared_ptr<grpc::Channel>& channel,
                         const vlmv1::ConvertOptions& options,
                         const std::vector<vlmv1::PageImage>& pages, size_t hold_back = 0,
                         bool skip_options = false) {
    Collected out;
    auto stub = vlmv1::VlmConvertService::NewStub(channel);
    grpc::ClientContext context;
    auto stream = stub->ConvertPages(&context);

    vlmv1::ConvertPagesRequest request;
    if (!skip_options) {
        *request.mutable_options() = options;
        stream->Write(request);
    }
    size_t send_now = pages.size() > hold_back ? pages.size() - hold_back : 0;
    for (size_t i = 0; i < send_now; i++) {
        request.Clear();
        *request.mutable_page_image() = pages[i];
        if (!stream->Write(request)) {
            break;
        }
    }

    vlmv1::ConvertPagesResponse event;
    if (hold_back > 0) {
        // Read until the server proves it converts what it already has.
        // Whoever turns ConvertPages back into a batch deadlocks this
        // loop, visibly, under the ctest timeout.
        while (!out.document_before_upload_done && !out.raws.size() && stream->Read(&event)) {
            consume(out, event, /*upload_done=*/false);
        }
        for (size_t i = send_now; i < pages.size(); i++) {
            request.Clear();
            *request.mutable_page_image() = pages[i];
            stream->Write(request);
        }
    }
    stream->WritesDone();
    while (stream->Read(&event)) {
        consume(out, event, /*upload_done=*/true);
    }
    out.status = stream->Finish();
    return out;
}

inline vlmv1::PageImage page(uint32_t page_no, const std::string& marker) {
    vlmv1::PageImage image;
    image.set_page_no(page_no);
    image.set_png(make_png(marker));
    image.set_width(1000);
    image.set_height(1000);
    return image;
}

struct TestServer {
    vlm::Config config;
    std::unique_ptr<vlm::VlmConvertServiceImpl> service;
    std::unique_ptr<grpc::Server> server;
    std::shared_ptr<grpc::Channel> channel;

    explicit TestServer(vlm::Config cfg) : config(std::move(cfg)) {
        service = std::make_unique<vlm::VlmConvertServiceImpl>(config);
        int port = 0;
        grpc::ServerBuilder builder;
        builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
        builder.RegisterService(service.get());
        server = builder.BuildAndStart();
        require(server != nullptr, "gRPC server started");
        channel = grpc::CreateChannel("127.0.0.1:" + std::to_string(port),
                                      grpc::InsecureChannelCredentials());
    }

    void stop() { server->Shutdown(); }
};
