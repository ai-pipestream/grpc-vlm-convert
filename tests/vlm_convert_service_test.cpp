// End-to-end over gRPC loopback with an in-process fake VLM HTTP server:
// canned DocTags/markdown responses, the live-stream proof (a page's
// events arrive while the upload is still open), page-failure isolation,
// abort_on_error, FAILED_PRECONDITION with no endpoint, the caps and the
// input error matrix, and GetServiceInfo.

#include <grpcpp/grpcpp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "config.h"
#include "fixture.h"
#include "golden_request.h"
#include "presets.h"
#include "mapping/image_crop.h"
#include "service/vlm_convert_service.h"
#include "vlm_client.h"

namespace docv1 = ai::pipestream::document::v1;
namespace vlmv1 = ai::pipestream::vlm::v1;

namespace {

std::string base64_decode(const std::string& encoded) {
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
//   REFUSE  → HTTP 400 with an OpenAI error object saying why
//   GARBAGE → a 200 that is not a chat completion
//   MDPAGE  → canned markdown
//   RAWTEXT → prose without markup (mapping failure for DocTags)
//   PICTURES → canned DocTags with two full-page pictures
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

            if (png.contains("HOLD")) {
                // Parks like a model still generating, until released or
                // until the caller hangs up (which it records).
                holding++;
                while (!hold_released.load() && !request.is_connection_closed()) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                }
                if (!hold_released.load()) {
                    held_disconnects++;
                }
                holding--;
            }
            if (png.contains("SLOW")) {
                std::this_thread::sleep_for(std::chrono::milliseconds(150));
            }
            if (png.contains("FAIL")) {
                response.status = 503;
                response.set_content("{\"error\":\"model overloaded\"}", "application/json");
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

    std::string endpoint() const { return "http://127.0.0.1:" + std::to_string(port); }
};

bool wait_until(const std::function<bool()>& condition) {
    for (int i = 0; i < 300; i++) {  // 3 s budget, ms-scale in practice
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

void consume(Collected& out, const vlmv1::ConvertPagesResponse& event, bool upload_done) {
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

vlmv1::ConvertOptions doctags_options() {
    vlmv1::ConvertOptions options;
    options.set_preset(vlmv1::VLM_PRESET_GRANITE_DOCLING);
    return options;
}

// Drives one ConvertPages stream. hold_back > 0 withholds that many tail
// pages until a PageDocument (or stream end) has been observed, proving
// conversion runs during the upload.
Collected convert(const std::shared_ptr<grpc::Channel>& channel,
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

vlmv1::PageImage page(uint32_t page_no, const std::string& marker) {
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

// A stream driven the way a real client drives it: the upload runs on its
// own thread (a server applying back-pressure blocks it) and the events are
// collected on another, so a test can look at what has arrived while the
// stream is still running. upload() may be called in steps.
struct LiveStream {
    std::unique_ptr<vlmv1::VlmConvertService::Stub> stub;
    grpc::ClientContext context;
    std::unique_ptr<grpc::ClientReaderWriter<vlmv1::ConvertPagesRequest,
                                             vlmv1::ConvertPagesResponse>>
        stream;
    std::mutex mutex;
    std::vector<uint32_t> started;
    int documents = 0;
    int raws = 0;
    std::jthread uploader;
    std::jthread reader;

    LiveStream(const std::shared_ptr<grpc::Channel>& channel, const vlmv1::ConvertOptions& options)
        : stub(vlmv1::VlmConvertService::NewStub(channel)) {
        stream = stub->ConvertPages(&context);
        vlmv1::ConvertPagesRequest request;
        *request.mutable_options() = options;
        stream->Write(request);
        reader = std::jthread([this] {
            vlmv1::ConvertPagesResponse event;
            while (stream->Read(&event)) {
                std::lock_guard<std::mutex> lock(mutex);
                if (event.has_page_started()) {
                    started.push_back(event.page_started().page_no());
                } else if (event.has_page_document()) {
                    documents++;
                } else if (event.has_page_raw()) {
                    raws++;
                }
            }
        });
    }

    // Sends the pages on the uploader thread (after any earlier upload),
    // then half-closes when `last` is set.
    void upload(std::vector<vlmv1::PageImage> pages, bool last) {
        if (uploader.joinable()) {
            uploader.join();
        }
        uploader = std::jthread([this, pages = std::move(pages), last] {
            vlmv1::ConvertPagesRequest request;
            for (const vlmv1::PageImage& image : pages) {
                request.Clear();
                *request.mutable_page_image() = image;
                if (!stream->Write(request)) {
                    return;
                }
            }
            if (last) {
                stream->WritesDone();
            }
        });
    }

    size_t started_count() {
        std::lock_guard<std::mutex> lock(mutex);
        return started.size();
    }

    grpc::Status finish() {
        if (uploader.joinable()) {
            uploader.join();
        }
        reader.join();
        return stream->Finish();
    }
};

void verify_streaming_and_failure_isolation(const std::shared_ptr<grpc::Channel>& channel) {
    vlmv1::ConvertOptions options = doctags_options();
    options.set_concurrency(2);
    std::vector<vlmv1::PageImage> pages = {page(1, "PAGE1"), page(2, "FAIL2"), page(3, "PAGE3")};
    Collected out = convert(channel, options, pages, /*hold_back=*/2);

    require(out.document_before_upload_done,
            "a PageDocument must arrive before the upload is finished");
    require(out.status.ok(), "stream with one failed page still completes OK: " +
                                 out.status.error_message());
    require(out.documents.size() == 2, "pages 1 and 3 convert");
    require(out.raws.size() == 1, "page 2 reports a failure event");
    require(out.raws[0].page_no() == 2, "the failed event is page 2");
    require(!out.raws[0].error().empty(), "the failure event carries the endpoint error");
    require(out.raws[0].error().contains("503"), "the error names HTTP 503");
    for (const vlmv1::PageDocument& document : out.documents) {
        require(document.page_no() == 1 || document.page_no() == 3, "converted pages are 1, 3");
        require(document.document().texts_size() == 2, "canned DocTags maps to two items");
        const auto& base = document.document().texts(0).section_header().base();
        require(base.text() == "Fake Heading", "mapped heading text");
        require(base.prov(0).bbox().coord_origin() == ai::pipestream::document::v1::
                    COORD_ORIGIN_TOPLEFT,
                "DocTags boxes are TOPLEFT");
        require(base.source(0).collector().collector() == "vlm-convert", "collector tagged");
        require(base.source(0).collector().model() == "ibm-granite/granite-docling-258M",
                "preset model tagged");
        require(!base.source(0).collector().version().empty(),
                "the collector stamps its own version");
        // The page-mean logprob is a raw score with its kind named, not a
        // per-item confidence claim: the same number on every item of the
        // page would say a heading and a hallucination scored alike.
        require(!base.source(0).collector().has_confidence(),
                "no per-item confidence is claimed from a page-wide mean");
        require(base.source(0).collector().has_raw_score() &&
                    std::fabs(base.source(0).collector().raw_score() + 0.15) < 1e-9,
                "the raw mean token logprob rides the source unrescaled");
        require(base.source(0).collector().raw_score_kind() == "page_mean_token_logprob",
                "the raw score names its statistic and its scope");
        require(base.source(0).collector().raw_score_samples() == 2,
                "the sample count says how many tokens the mean covers");
        // Generation provenance next to the collector source: the item
        // says which model answered, from where, how the answer stopped,
        // and what it cost.
        require(base.source_size() == 2 && base.source(1).has_generation(),
                "every item carries a GenerationSource beside the collector source");
        const auto& generation = base.source(1).generation();
        require(generation.model() == "served-granite",
                "the endpoint's own model name wins over the requested one");
        require(generation.endpoint().starts_with("http://127.0.0.1:"),
                "the answering endpoint is recorded");
        require(generation.finish_reason() == "stop",
                "the endpoint's stop reason rides the item verbatim");
        require(generation.stop_reason() == docv1::VLM_STOP_REASON_END_OF_SEQUENCE &&
                    !generation.has_truncation(),
                "an answer that ended on its own is typed as one");
        require(generation.prompt_tokens() == 1200 && generation.completion_tokens() == 512,
                "token usage rides the fragment");
    }
    require(out.started.size() == 3, "PageStarted for every page");
    require(out.got_complete && out.complete_last, "ConvertComplete is the last event");
    require(out.complete.pages_started() == 3 && out.complete.pages_ok() == 2 &&
                out.complete.pages_failed() == 1,
            "trailer counts ok and failed pages");
}

void verify_markdown_and_raw_fallback(const std::shared_ptr<grpc::Channel>& channel) {
    vlmv1::ConvertOptions options;
    options.set_preset(vlmv1::VLM_PRESET_DEEPSEEK_OCR);  // markdown default
    Collected markdown = convert(channel, options, {page(1, "MDPAGE1")});
    require(markdown.status.ok(), "markdown page OK: " + markdown.status.error_message());
    require(markdown.documents.size() == 1, "markdown page converts");
    const auto& doc = markdown.documents[0].document();
    require(doc.texts_size() == 2, "heading + paragraph");
    require(doc.texts(0).has_section_header(), "markdown heading label");
    // Markdown provenance is the full page only — never invented boxes.
    const auto& box = doc.texts(0).section_header().base().prov(0).bbox();
    require(box.l() == 0 && box.t() == 0 && box.r() == 1000 && box.b() == 1000,
            "markdown provenance is the full page");

    // The model answering outside its declared format yields PageRaw with
    // the text, not a stream failure.
    vlmv1::ConvertOptions doctags = doctags_options();
    Collected raw = convert(channel, doctags, {page(1, "RAWTEXT1")});
    require(raw.status.ok(), "mapping failure is not a stream failure");
    require(raw.documents.empty() && raw.raws.size() == 1, "PageRaw fallback");
    require(raw.raws[0].text().contains("plain words"),
            "PageRaw keeps the model text");
    require(!raw.raws[0].error().empty(), "PageRaw names the mapping failure");
    require(raw.complete.pages_failed() == 1, "trailer counts the failed page");
}

// docling's string spelling selects the format (response_format_raw);
// with response_format set both must agree; an unknown name and MinerU2
// fail before a page is paid for.
void verify_response_format_raw(const std::shared_ptr<grpc::Channel>& channel, FakeVlm* fake) {
    vlmv1::ConvertOptions raw;
    raw.set_response_format_raw("dots_json");
    Collected out = convert(channel, raw, {page(1, "DOTSPAGE1")});
    require(out.status.ok(), "response_format_raw dots_json OK: " + out.status.error_message());
    require(out.documents.size() == 1 && out.documents[0].document().texts_size() == 1 &&
                out.documents[0].document().texts(0).has_title(),
            "response_format_raw selects the dots.ocr mapper");

    vlmv1::ConvertOptions agree;
    agree.set_response_format(vlmv1::RESPONSE_FORMAT_DOTS_JSON);
    agree.set_response_format_raw("dots_json");
    out = convert(channel, agree, {page(1, "DOTSPAGE1")});
    require(out.status.ok() && out.documents.size() == 1,
            "matching response_format and response_format_raw are accepted");

    const long calls_before = fake->calls.load();
    vlmv1::ConvertOptions conflict;
    conflict.set_response_format(vlmv1::RESPONSE_FORMAT_MARKDOWN);
    conflict.set_response_format_raw("dots_json");
    out = convert(channel, conflict, {page(1, "DOTSPAGE1")});
    require(out.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT &&
                out.status.error_message().contains("conflicts"),
            "conflicting response_format_raw is INVALID_ARGUMENT");

    vlmv1::ConvertOptions unknown;
    unknown.set_response_format_raw("DOTS_JSON");
    out = convert(channel, unknown, {page(1, "DOTSPAGE1")});
    require(out.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT,
            "response_format_raw matches docling's lowercase values exactly");

    vlmv1::ConvertOptions mineru;
    mineru.set_response_format(vlmv1::RESPONSE_FORMAT_MINERU2);
    out = convert(channel, mineru, {page(1, "PAGE1")});
    require(out.status.error_code() == grpc::StatusCode::UNIMPLEMENTED,
            "MINERU2 is UNIMPLEMENTED");
    vlmv1::ConvertOptions mineru_raw;
    mineru_raw.set_response_format_raw("mineru2");
    out = convert(channel, mineru_raw, {page(1, "PAGE1")});
    require(out.status.error_code() == grpc::StatusCode::UNIMPLEMENTED,
            "mineru2 by its raw name is UNIMPLEMENTED");

    vlmv1::ConvertOptions surya_html;
    surya_html.set_response_format(vlmv1::RESPONSE_FORMAT_SURYA_HTML);
    out = convert(channel, surya_html, {page(1, "PAGE1")});
    require(out.status.error_code() == grpc::StatusCode::UNIMPLEMENTED,
            "SURYA_HTML is UNIMPLEMENTED");
    vlmv1::ConvertOptions surya_raw;
    surya_raw.set_response_format_raw("surya_html");
    out = convert(channel, surya_raw, {page(1, "PAGE1")});
    require(out.status.error_code() == grpc::StatusCode::UNIMPLEMENTED,
            "surya_html by its raw name is UNIMPLEMENTED");

    vlmv1::ConvertOptions lighton;
    lighton.set_response_format(vlmv1::RESPONSE_FORMAT_LIGHTONOCR_MARKDOWN);
    out = convert(channel, lighton, {page(1, "PAGE1")});
    require(out.status.error_code() == grpc::StatusCode::UNIMPLEMENTED,
            "LIGHTONOCR_MARKDOWN is UNIMPLEMENTED");
    vlmv1::ConvertOptions lighton_raw;
    lighton_raw.set_response_format_raw("lightonocr_markdown");
    out = convert(channel, lighton_raw, {page(1, "PAGE1")});
    require(out.status.error_code() == grpc::StatusCode::UNIMPLEMENTED,
            "lightonocr_markdown by its raw name is UNIMPLEMENTED");

    vlmv1::ConvertOptions unlimited2;
    unlimited2.set_response_format(vlmv1::RESPONSE_FORMAT_UNLIMITED_OCR2);
    out = convert(channel, unlimited2, {page(1, "PAGE1")});
    require(out.status.error_code() == grpc::StatusCode::UNIMPLEMENTED,
            "UNLIMITED_OCR2 is UNIMPLEMENTED");
    vlmv1::ConvertOptions unlimited2_raw;
    unlimited2_raw.set_response_format_raw("unlimited_ocr2");
    out = convert(channel, unlimited2_raw, {page(1, "PAGE1")});
    require(out.status.error_code() == grpc::StatusCode::UNIMPLEMENTED,
            "unlimited_ocr2 by its raw name is UNIMPLEMENTED");
    require(fake->calls.load() == calls_before, "rejected streams never call the model");

    for (const char* name : {"doctags", "markdown", "html", "otsl", "plaintext", "doclang",
                             "deepseekocr_markdown", "unlimited_ocr_markdown", "chandra_html",
                             "dots_json", "nemotron_parse_v2", "nemotron_parse_v3_5",
                             "mineru2", "surya_html", "lightonocr_markdown",
                             "unlimited_ocr2"}) {
        const auto format = vlm::response_format_from_docling(name);
        require(format.has_value() && vlm::docling_response_format_name(*format) == name,
                std::string("docling name round-trips: ") + name);
    }
}

// Per-preset generation parameters reach the wire: granite-docling and
// smoldocling carry their docling stop strings and token budgets;
// presets without stop strings omit the parameter.
void verify_stop_and_max_tokens(const std::shared_ptr<grpc::Channel>& channel, FakeVlm* fake) {
    vlmv1::ConvertOptions granite = doctags_options();
    Collected out = convert(channel, granite, {page(1, "PAGE1")});
    require(out.status.ok(), "granite page OK: " + out.status.error_message());
    nlohmann::json body = fake->last_request();
    require(body["max_tokens"] == 8192, "granite-docling max_tokens is 8192");
    require(body["stop"].is_array() && body["stop"].size() == 2 &&
                body["stop"][0] == "</doctag>" && body["stop"][1] == "<|end_of_text|>",
            "granite-docling stop strings on the wire");

    vlmv1::ConvertOptions smol;
    smol.set_preset(vlmv1::VLM_PRESET_SMOLDOCLING);
    out = convert(channel, smol, {page(1, "PAGE1")});
    require(out.status.ok(), "smoldocling page OK: " + out.status.error_message());
    body = fake->last_request();
    require(body["max_tokens"] == 4096, "smoldocling max_tokens is 4096");
    require(body["stop"].is_array() && body["stop"].size() == 2 &&
                body["stop"][0] == "</doctag>" && body["stop"][1] == "<end_of_utterance>",
            "smoldocling stop strings on the wire");

    vlmv1::ConvertOptions markdown;
    markdown.set_preset(vlmv1::VLM_PRESET_DEEPSEEK_OCR);
    out = convert(channel, markdown, {page(1, "MDPAGE1")});
    require(out.status.ok(), "markdown page OK: " + out.status.error_message());
    body = fake->last_request();
    require(body["max_tokens"] == 4096, "markdown presets keep the 4096 default");
    require(!body.contains("stop"), "presets without stop strings omit the parameter");
}

void verify_granite_v2_and_doclang_tasks(const std::shared_ptr<grpc::Channel>& channel,
                                         FakeVlm* fake) {
    // Default (UNSPECIFIED) and typed presets 11 and 12: repo ids, stop strings,
    // max_tokens, and sampling.
    for (const auto& [preset, repo, tokens] : {
             std::tuple{vlmv1::VLM_PRESET_UNSPECIFIED,
                        "ibm-granite/granite-docling-v2-500m", 8192},
             std::tuple{vlmv1::VLM_PRESET_GRANITE_DOCLING_V2_500M,
                        "ibm-granite/granite-docling-v2-500m", 8192},
             std::tuple{vlmv1::VLM_PRESET_GRANITE_DOCLING_V2_2B,
                        "ibm-granite/granite-docling-v2-2b", 16384},
         }) {
        vlmv1::ConvertOptions opts;
        if (preset != vlmv1::VLM_PRESET_UNSPECIFIED) {
            opts.set_preset(preset);
        }
        Collected out = convert(channel, opts, {page(1, "DOCLANGPAGE")});
        require(out.status.ok() && out.documents.size() == 1,
                std::string(repo) + " converts: " + out.status.error_message());
        require(out.documents[0].document().texts_size() == 2 &&
                    out.documents[0].document().texts(0).has_title(),
                std::string(repo) + " maps DocLang items");
        const nlohmann::json body = fake->last_request();
        require(body["model"] == repo, "preset sends repo id");
        require(body["messages"][0]["content"][0]["text"] == "<doclang>",
                "full-page prompt is <doclang>");
        require(body["max_tokens"] == tokens, "preset max_tokens");
        require(body["stop"].is_array() && body["stop"].size() == 2 &&
                    body["stop"][0] == "</doclang>" && body["stop"][1] == "<|end_of_text|>",
                "preset stop strings");
        require(body["temperature"] == 0.0 && body["skip_special_tokens"] == false &&
                    body["include_stop_str_in_output"] == true,
                "preset Granite Docling v2 generation settings");
    }

    // A raw repo id that names a Granite Docling v2 model is that model:
    // with no response_format of its own the request takes the typed
    // preset's prompt, stops and budget, and the answer maps as DocLang.
    // Read as DocTags it mapped to page-sized text and counted as converted
    // (#44).
    for (const auto& [repo, tokens] : {
             std::pair{"ibm-granite/granite-docling-v2-500m", 8192},
             std::pair{"ibm-granite/granite-docling-v2-2b", 16384},
         }) {
        vlmv1::ConvertOptions raw;
        raw.set_preset(vlmv1::VLM_PRESET_RAW);
        raw.set_preset_raw(repo);
        Collected out = convert(channel, raw, {page(1, "DOCLANGPAGE")});
        require(out.status.ok() && out.documents.size() == 1 && out.raws.empty(),
                std::string("raw ") + repo + " converts: " + out.status.error_message());
        const docv1::Document& document = out.documents[0].document();
        require(document.texts_size() == 2 && document.texts(0).has_title() &&
                    document.texts(0).title().base().text() == "Granite v2 Title",
                std::string("raw ") + repo + " maps its answer as DocLang, got " +
                    std::to_string(document.texts_size()) + " text items");
        // The fake's heading sits on (0,0)-(256,51) of the 512 grid.
        const docv1::BoundingBox& box = document.texts(0).title().base().prov(0).bbox();
        require(box.r() < 600 && box.b() < 200,
                std::string("raw ") + repo + " keeps the model's locations, not the page");
        const nlohmann::json body = fake->last_request();
        require(body["model"] == repo &&
                    body["messages"][0]["content"][0]["text"] == "<doclang>" &&
                    body["max_tokens"] == tokens && body["stop"].is_array() &&
                    body["stop"].size() == 2 && body["stop"][0] == "</doclang>" &&
                    body["stop"][1] == "<|end_of_text|>" && body["temperature"] == 0.0 &&
                    body["skip_special_tokens"] == false &&
                    body["include_stop_str_in_output"] == true,
                std::string("raw ") + repo + " sends the typed preset's request");

        // Typed DocLang tasks are valid on it for the same reason.
        raw.mutable_doclang()->mutable_doclang_tasks()->add_values(vlmv1::DOC_LANG_TASK_TABLE);
        out = convert(channel, raw, {page(1, "DOCLANGPAGE")});
        require(out.status.ok() && out.documents.size() == 1,
                std::string("raw ") + repo +
                    " takes typed doclang tasks: " + out.status.error_message());
        require(fake->last_request()["messages"][0]["content"][0]["text"] ==
                    "<doclang> [<table>]",
                std::string("raw ") + repo + " builds the task prompt");
    }

    // Any other raw model keeps the DocTags defaults.
    {
        vlmv1::ConvertOptions other;
        other.set_preset(vlmv1::VLM_PRESET_RAW);
        other.set_preset_raw("ibm-granite/granite-docling-v2-500m-mirror");
        Collected out = convert(channel, other, {page(1, "PLAIN")});
        require(out.status.ok() && out.documents.size() == 1,
                "another raw model converts: " + out.status.error_message());
        const nlohmann::json body = fake->last_request();
        require(body["messages"][0]["content"][0]["text"] == "Convert this page to DocTags." &&
                    body["max_tokens"] == 4096 && !body.contains("stop"),
                "a raw model that is not a v2 repository keeps the DocTags request");
    }

    // Raw repo id with RESPONSE_FORMAT_DOCLANG receives the same generation settings.
    {
        vlmv1::ConvertOptions raw;
        raw.set_preset(vlmv1::VLM_PRESET_RAW);
        raw.set_preset_raw("ibm-granite/granite-docling-v2-500m");
        raw.set_response_format(vlmv1::RESPONSE_FORMAT_DOCLANG);
        Collected out = convert(channel, raw, {page(1, "DOCLANGPAGE")});
        require(out.status.ok() && out.documents.size() == 1,
                "raw Granite v2 repo converts: " + out.status.error_message());
        const nlohmann::json body = fake->last_request();
        require(body["model"] == "ibm-granite/granite-docling-v2-500m" &&
                    body["max_tokens"] == 8192 && body["skip_special_tokens"] == false &&
                    body["include_stop_str_in_output"] == true &&
                    body["stop"][0] == "</doclang>",
                "raw Granite v2 repo carries stop strings and token budget");
    }

    // Typed DocLang task list: duplicates collapsed, formatted as <doclang> [<task>, ...].
    {
        vlmv1::ConvertOptions tasks_opts;
        tasks_opts.set_preset(vlmv1::VLM_PRESET_GRANITE_DOCLING_V2_500M);
        auto* sel = tasks_opts.mutable_doclang()->mutable_doclang_tasks();
        sel->add_values(vlmv1::DOC_LANG_TASK_OCR);
        sel->add_values(vlmv1::DOC_LANG_TASK_TABLE);
        sel->add_values(vlmv1::DOC_LANG_TASK_OCR);
        Collected out = convert(channel, tasks_opts, {page(1, "DOCLANGPAGE")});
        require(out.status.ok() && out.documents.size() == 1,
                "typed doclang tasks convert: " + out.status.error_message());
        require(fake->last_request()["messages"][0]["content"][0]["text"] ==
                    "<doclang> [<ocr>, <table>]",
                "typed doclang tasks build the deduplicated prompt");
    }

    // Raw task names and omitted doclang_tasks (None = full page).
    {
        vlmv1::ConvertOptions raw_tasks;
        raw_tasks.set_preset(vlmv1::VLM_PRESET_GRANITE_DOCLING_V2_2B);
        auto* sel = raw_tasks.mutable_doclang()->mutable_doclang_tasks();
        sel->add_values_raw("section_header");
        sel->add_values_raw("table");
        Collected out = convert(channel, raw_tasks, {page(1, "DOCLANGPAGE")});
        require(out.status.ok(), "raw doclang tasks convert");
        require(fake->last_request()["messages"][0]["content"][0]["text"] ==
                    "<doclang> [<section_header>, <table>]",
                "raw doclang tasks build the prompt");

        vlmv1::ConvertOptions full_page;
        full_page.set_preset(vlmv1::VLM_PRESET_GRANITE_DOCLING_V2_500M);
        full_page.mutable_doclang();  // doclang_tasks omitted -> None (full page)
        out = convert(channel, full_page, {page(1, "DOCLANGPAGE")});
        require(out.status.ok(), "omitted doclang_tasks converts full page");
        require(fake->last_request()["messages"][0]["content"][0]["text"] == "<doclang>",
                "omitted doclang_tasks keeps <doclang>");
    }

    // Rejections never call the model.
    const long calls_before = fake->calls.load();
    {
        vlmv1::ConvertOptions empty_list;
        empty_list.set_preset(vlmv1::VLM_PRESET_GRANITE_DOCLING_V2_500M);
        empty_list.mutable_doclang()->mutable_doclang_tasks();
        require(convert(channel, empty_list, {page(1, "DOCLANGPAGE")}).status.error_code() ==
                    grpc::StatusCode::INVALID_ARGUMENT,
                "empty doclang_tasks is INVALID_ARGUMENT");

        vlmv1::ConvertOptions mixed;
        mixed.set_preset(vlmv1::VLM_PRESET_GRANITE_DOCLING_V2_500M);
        mixed.mutable_doclang()->mutable_doclang_tasks()->add_values(vlmv1::DOC_LANG_TASK_OCR);
        mixed.mutable_doclang()->mutable_doclang_tasks()->add_values_raw("table");
        require(convert(channel, mixed, {page(1, "DOCLANGPAGE")}).status.error_code() ==
                    grpc::StatusCode::INVALID_ARGUMENT,
                "mixed values and values_raw is INVALID_ARGUMENT");

        vlmv1::ConvertOptions unspecified;
        unspecified.set_preset(vlmv1::VLM_PRESET_GRANITE_DOCLING_V2_500M);
        unspecified.mutable_doclang()->mutable_doclang_tasks()->add_values(
            vlmv1::DOC_LANG_TASK_UNSPECIFIED);
        require(convert(channel, unspecified, {page(1, "DOCLANGPAGE")}).status.error_code() ==
                    grpc::StatusCode::INVALID_ARGUMENT,
                "DOC_LANG_TASK_UNSPECIFIED is INVALID_ARGUMENT");

        vlmv1::ConvertOptions unknown_raw;
        unknown_raw.set_preset(vlmv1::VLM_PRESET_GRANITE_DOCLING_V2_500M);
        unknown_raw.mutable_doclang()->mutable_doclang_tasks()->add_values_raw("not_a_task");
        require(convert(channel, unknown_raw, {page(1, "DOCLANGPAGE")}).status.error_code() ==
                    grpc::StatusCode::INVALID_ARGUMENT,
                "unknown raw task name is INVALID_ARGUMENT");

        vlmv1::ConvertOptions wrong_format;
        wrong_format.set_preset(vlmv1::VLM_PRESET_DEEPSEEK_OCR);
        wrong_format.mutable_doclang()->mutable_doclang_tasks()->add_values(
            vlmv1::DOC_LANG_TASK_OCR);
        require(convert(channel, wrong_format, {page(1, "MDPAGE1")}).status.error_code() ==
                    grpc::StatusCode::INVALID_ARGUMENT,
                "doclang tasks on non-DOCLANG format is INVALID_ARGUMENT");
    }
    require(fake->calls.load() == calls_before, "rejected doclang options never call the model");
}

// vLLM ends a generation on a request's stop string with finish_reason
// "stop" and names the string in stop_reason; the model's own end is
// "stop" with stop_reason null. The Granite Docling v2 presets send
// </doclang> as a stop string, so every page ends on it (#48).
void verify_stop_reason_names_a_matched_stop(const std::shared_ptr<grpc::Channel>& channel) {
    vlmv1::ConvertOptions options;
    options.set_preset(vlmv1::VLM_PRESET_GRANITE_DOCLING_V2_2B);
    for (const auto& [marker, expected] : {
             std::pair{"DOCLANGPAGE STOPSTRING", docv1::VLM_STOP_REASON_STOP_SEQUENCE},
             std::pair{"DOCLANGPAGE STOPTOKEN", docv1::VLM_STOP_REASON_STOP_SEQUENCE},
             std::pair{"DOCLANGPAGE STOPNULL", docv1::VLM_STOP_REASON_END_OF_SEQUENCE},
             std::pair{"DOCLANGPAGE", docv1::VLM_STOP_REASON_END_OF_SEQUENCE},
         }) {
        Collected out = convert(channel, options, {page(1, marker)});
        require(out.status.ok() && out.documents.size() == 1,
                std::string(marker) + " converts: " + out.status.error_message());
        const docv1::GenerationSource& generation = out.documents[0].generation();
        require(generation.finish_reason() == "stop",
                std::string(marker) + ": the provider's spelling is kept");
        require(generation.stop_reason() == expected,
                std::string(marker) + ": typed stop reason is " +
                    docv1::VlmStopReason_Name(generation.stop_reason()) + ", expected " +
                    docv1::VlmStopReason_Name(expected));
        require(!generation.has_truncation(),
                std::string(marker) + ": a stop string is a finished answer");
    }
}

// Granite Docling v2 500M reads a page on one of two vision routes, and
// behind vLLM the request has to name it: with no mm_processor_kwargs every
// page takes the coarse route, dense pages included. The request sends the
// route a caller asks for, leaves it out otherwise, and every page says
// which route it was read on or warns that nobody said (#47).
void verify_density_route(const std::shared_ptr<grpc::Channel>& channel, FakeVlm* fake) {
    const auto count = [](const vlmv1::PageDocument& document, vlmv1::PageWarningCode code) {
        int found = 0;
        for (const vlmv1::PageWarning& warning : document.warnings()) {
            found += warning.code() == code ? 1 : 0;
        }
        return found;
    };
    const auto with_route = [](vlmv1::ConvertOptions options, vlmv1::DocLangDensityRoute route) {
        options.mutable_doclang()->set_density_route(route);
        return options;
    };
    vlmv1::ConvertOptions preset_500m;
    preset_500m.set_preset(vlmv1::VLM_PRESET_GRANITE_DOCLING_V2_500M);
    vlmv1::ConvertOptions preset_2b;
    preset_2b.set_preset(vlmv1::VLM_PRESET_GRANITE_DOCLING_V2_2B);
    vlmv1::ConvertOptions raw_500m;
    raw_500m.set_preset(vlmv1::VLM_PRESET_RAW);
    raw_500m.set_preset_raw("ibm-granite/granite-docling-v2-500m");
    vlmv1::ConvertOptions raw_2b;
    raw_2b.set_preset(vlmv1::VLM_PRESET_RAW);
    raw_2b.set_preset_raw("ibm-granite/granite-docling-v2-2b");
    vlmv1::ConvertOptions raw_other;
    raw_other.set_preset(vlmv1::VLM_PRESET_RAW);
    raw_other.set_preset_raw("acme/doclang-two-route");
    raw_other.set_response_format(vlmv1::RESPONSE_FORMAT_DOCLANG);

    // No route asked for, none reported: nothing is sent, nothing is
    // recorded, and the page says so. The default preset is the 500M.
    for (const auto& [name, options] : {std::pair{"default preset", vlmv1::ConvertOptions()},
                                        std::pair{"500M preset", preset_500m},
                                        std::pair{"500M repository", raw_500m}}) {
        Collected out = convert(channel, options, {page(1, "DOCLANGPAGE")});
        require(out.status.ok() && out.documents.size() == 1,
                std::string(name) + " converts: " + out.status.error_message());
        require(!fake->last_request().contains("mm_processor_kwargs"),
                std::string(name) + ": no route is sent when the endpoint decides");
        require(!out.documents[0].has_density_route(),
                std::string(name) + ": a route nobody named is not recorded");
        require(count(out.documents[0], vlmv1::PAGE_WARNING_CODE_DENSITY_ROUTE_UNREPORTED) == 1,
                std::string(name) + ": a route nobody named is a warning");
    }
    {
        // An answer whose route is not a boolean names no route.
        Collected out = convert(channel, preset_500m, {page(1, "DOCLANGPAGE ROUTEJUNK")});
        require(out.status.ok() && out.documents.size() == 1 &&
                    !out.documents[0].has_density_route() &&
                    count(out.documents[0], vlmv1::PAGE_WARNING_CODE_DENSITY_ROUTE_UNREPORTED) ==
                        1,
                "a route that is not a boolean is not a route");
    }

    // A route the caller asks for reaches the wire under the key vLLM hands
    // to the model's processor, and rides the page as the request's word.
    for (const auto& [route, fine] : {std::pair{vlmv1::DOC_LANG_DENSITY_ROUTE_FINE, true},
                                      std::pair{vlmv1::DOC_LANG_DENSITY_ROUTE_COARSE, false}}) {
        for (const vlmv1::ConvertOptions& base :
             {vlmv1::ConvertOptions(), preset_500m, raw_500m, raw_other}) {
            Collected out = convert(channel, with_route(base, route), {page(1, "DOCLANGPAGE")});
            const std::string name = vlmv1::DocLangDensityRoute_Name(route);
            require(out.status.ok() && out.documents.size() == 1,
                    name + " converts: " + out.status.error_message());
            const nlohmann::json body = fake->last_request();
            require(body.contains("mm_processor_kwargs") &&
                        body["mm_processor_kwargs"] == nlohmann::json{{"fine_route", fine}},
                    name + " is sent as mm_processor_kwargs.fine_route: " + body.dump());
            const vlmv1::PageDocument& document = out.documents[0];
            require(document.density_route().route() == route &&
                        document.density_route().source() == vlmv1::DENSITY_ROUTE_SOURCE_REQUEST,
                    name + " rides the page as the request's route");
            require(count(document, vlmv1::PAGE_WARNING_CODE_DENSITY_ROUTE_UNREPORTED) == 0 &&
                        count(document, vlmv1::PAGE_WARNING_CODE_DENSITY_ROUTE_NOT_HONORED) == 0,
                    name + " raises no route warning");
        }
    }

    // An endpoint that runs the router says which route it took, and its
    // word is the one recorded.
    for (const auto& [marker, route] :
         {std::pair{"DOCLANGPAGE ROUTEFINE", vlmv1::DOC_LANG_DENSITY_ROUTE_FINE},
          std::pair{"DOCLANGPAGE ROUTECOARSE", vlmv1::DOC_LANG_DENSITY_ROUTE_COARSE}}) {
        Collected out = convert(channel, vlmv1::ConvertOptions(), {page(1, marker)});
        require(out.status.ok() && out.documents.size() == 1,
                std::string(marker) + " converts: " + out.status.error_message());
        const vlmv1::PageDocument& document = out.documents[0];
        require(!fake->last_request().contains("mm_processor_kwargs"),
                std::string(marker) + ": the request still names no route");
        require(document.density_route().route() == route &&
                    document.density_route().source() == vlmv1::DENSITY_ROUTE_SOURCE_ENDPOINT,
                std::string(marker) + ": the endpoint's route is recorded");
        require(count(document, vlmv1::PAGE_WARNING_CODE_DENSITY_ROUTE_UNREPORTED) == 0,
                std::string(marker) + ": a reported route is no warning");
    }
    {
        // Asked for fine, read coarse: the page carries what happened and
        // says the request was not honoured.
        Collected out =
            convert(channel, with_route(preset_500m, vlmv1::DOC_LANG_DENSITY_ROUTE_FINE),
                    {page(1, "DOCLANGPAGE ROUTECOARSE")});
        require(out.status.ok() && out.documents.size() == 1, "a refused route still converts");
        const vlmv1::PageDocument& document = out.documents[0];
        require(document.density_route().route() == vlmv1::DOC_LANG_DENSITY_ROUTE_COARSE &&
                    document.density_route().source() == vlmv1::DENSITY_ROUTE_SOURCE_ENDPOINT,
                "the endpoint's route wins over the one asked for");
        require(count(document, vlmv1::PAGE_WARNING_CODE_DENSITY_ROUTE_NOT_HONORED) == 1,
                "a route the endpoint did not take is a warning");
    }
    {
        // An answer that does not map keeps its route beside the raw text.
        Collected out =
            convert(channel, with_route(preset_500m, vlmv1::DOC_LANG_DENSITY_ROUTE_FINE),
                    {page(1, "RAWTEXT")});
        require(out.raws.size() == 1 &&
                    out.raws[0].error_code() == vlmv1::PAGE_ERROR_CODE_UNMAPPABLE_OUTPUT,
                "prose where DocLang was asked for is a PageRaw");
        require(out.raws[0].density_route().route() == vlmv1::DOC_LANG_DENSITY_ROUTE_FINE &&
                    out.raws[0].density_route().source() == vlmv1::DENSITY_ROUTE_SOURCE_REQUEST,
                "a PageRaw keeps the route its answer was read on");
        // A page the endpoint failed has no route to report.
        out = convert(channel, with_route(preset_500m, vlmv1::DOC_LANG_DENSITY_ROUTE_FINE),
                      {page(1, "REFUSE")});
        require(out.raws.size() == 1 && !out.raws[0].has_density_route(),
                "a failed call reports no route");
    }

    // Models with one route: nothing is sent, nothing is warned about, and
    // asking for a route is refused before a page is read.
    for (const vlmv1::ConvertOptions& options : {preset_2b, raw_2b}) {
        Collected out = convert(channel, options, {page(1, "DOCLANGPAGE")});
        require(out.status.ok() && out.documents.size() == 1 &&
                    !out.documents[0].has_density_route() &&
                    count(out.documents[0], vlmv1::PAGE_WARNING_CODE_DENSITY_ROUTE_UNREPORTED) ==
                        0,
                "the 2B has one route and raises no route warning");
        require(!fake->last_request().contains("mm_processor_kwargs"), "the 2B is sent no route");
        const long before = fake->calls.load();
        out = convert(channel, with_route(options, vlmv1::DOC_LANG_DENSITY_ROUTE_FINE),
                      {page(1, "DOCLANGPAGE")});
        require(out.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT &&
                    out.status.error_message().contains("density_route"),
                "a route for the 2B is INVALID_ARGUMENT: " + out.status.error_message());
        require(fake->calls.load() == before, "a refused route sends nothing");
    }
    {
        Collected out = convert(channel, doctags_options(), {page(1, "plain")});
        require(out.status.ok() && out.documents.size() == 1 &&
                    !out.documents[0].has_density_route() &&
                    out.documents[0].warnings_size() == 0,
                "a DocTags model raises no route warning");
        out = convert(channel, with_route(doctags_options(), vlmv1::DOC_LANG_DENSITY_ROUTE_COARSE),
                      {page(1, "plain")});
        require(out.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT &&
                    out.status.error_message().contains("RESPONSE_FORMAT_DOCLANG"),
                "a route with a format other than DocLang is INVALID_ARGUMENT: " +
                    out.status.error_message());
        out = convert(channel,
                      with_route(preset_500m, static_cast<vlmv1::DocLangDensityRoute>(7)),
                      {page(1, "DOCLANGPAGE")});
        require(out.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT,
                "a route outside the enum is INVALID_ARGUMENT");
    }
}

// The golden test's first message, as golden_request.h builds it from
// GRPC_VLM_TEST_PRESET and GRPC_VLM_TEST_PRESET_RAW, sent to the fake: what
// a real endpoint is asked for each preset is pinned here (#43).
void verify_golden_request(const std::shared_ptr<grpc::Channel>& channel, FakeVlm* fake) {
    struct Sent {
        grpc::Status status;
        int documents = 0;
        int raws = 0;
    };
    auto send = [&](const vlmv1::ConvertPagesRequest& first, const std::string& marker) {
        auto stub = vlmv1::VlmConvertService::NewStub(channel);
        grpc::ClientContext context;
        auto stream = stub->ConvertPages(&context);
        stream->Write(first);
        vlmv1::ConvertPagesRequest request;
        *request.mutable_page_image() = page(1, marker);
        stream->Write(request);
        stream->WritesDone();
        Sent sent;
        vlmv1::ConvertPagesResponse event;
        while (stream->Read(&event)) {
            sent.documents += event.has_page_document() ? 1 : 0;
            sent.raws += event.has_page_raw() ? 1 : 0;
        }
        sent.status = stream->Finish();
        return sent;
    };
    vlmv1::ConvertPagesRequest first;
    std::string error;

    // No variable set: the documented invocation. The message still carries
    // options, so the stream runs, on the server's default preset.
    require(golden_first_message(nullptr, nullptr, &first, &error) && first.has_options(),
            "golden: the first message always carries options");
    Sent sent = send(first, "DOCLANGPAGE");
    require(sent.status.ok() && sent.documents == 1 && sent.raws == 0,
            "golden: the default invocation converts its page: " + sent.status.error_message());
    nlohmann::json body = fake->last_request();
    require(body["model"] == "ibm-granite/granite-docling-v2-500m" &&
                body["messages"][0]["content"][0]["text"] == "<doclang>" &&
                body["max_tokens"] == 8192,
            "golden: no preset named is the server's default preset on the wire");

    // The 2B by name gets its own budget, not the default preset's.
    require(golden_first_message("granite-docling-v2-2b", nullptr, &first, &error),
            "golden: granite-docling-v2-2b is a preset name: " + error);
    sent = send(first, "DOCLANGPAGE");
    require(sent.status.ok() && sent.documents == 1,
            "golden: the 2B preset converts: " + sent.status.error_message());
    body = fake->last_request();
    require(body["model"] == "ibm-granite/granite-docling-v2-2b" &&
                body["messages"][0]["content"][0]["text"] == "<doclang>" &&
                body["max_tokens"] == 16384 && body["stop"][0] == "</doclang>" &&
                body["temperature"] == 0.0,
            "golden: the 2B preset sends its own prompt, stops and 16384 tokens");

    // A DocTags preset stays a DocTags request whatever the default is, and
    // preset_raw swaps only the served model name.
    require(golden_first_message("granite-docling", "served/granite-258m", &first, &error),
            "golden: granite-docling is a preset name: " + error);
    sent = send(first, "PLAIN");
    require(sent.status.ok() && sent.documents == 1,
            "golden: the DocTags preset converts: " + sent.status.error_message());
    body = fake->last_request();
    require(body["model"] == "served/granite-258m" &&
                body["messages"][0]["content"][0]["text"] == "Convert this page to DocTags." &&
                body["max_tokens"] == 8192 && body["stop"][0] == "</doctag>" &&
                !body.contains("skip_special_tokens"),
            "golden: the DocTags preset keeps its own request under another model name");

    // An unknown name is refused before anything is sent, with the names
    // that exist.
    require(!golden_first_message("granite-docling-v3", nullptr, &first, &error) &&
                error.contains("granite-docling-v3") && error.contains("granite-docling-v2-2b"),
            "golden: an unknown preset name is an error that lists the known ones: " + error);
}

// Alternate readings: one JSON key out, hypotheses back on the fragment's
// body group. Nothing asks for them by default, and nothing carries them
// when nothing asked.
void verify_alternatives(const std::shared_ptr<grpc::Channel>& channel, FakeVlm* fake) {
    vlmv1::ConvertOptions silent = doctags_options();
    Collected out = convert(channel, silent, {page(1, "PAGE1")});
    require(out.status.ok(), "default page OK: " + out.status.error_message());
    require(!fake->last_request().contains("top_logprobs"),
            "no alternates are asked for by default");
    require(!out.documents[0].document().body().meta().has_alternatives(),
            "a page nobody asked alternates for carries none");

    vlmv1::ConvertOptions nbest = doctags_options();
    nbest.set_top_logprobs(2);
    out = convert(channel, nbest, {page(1, "PAGE1")});
    require(out.status.ok(), "n-best page OK: " + out.status.error_message());
    require(fake->last_request()["top_logprobs"] == 2, "top_logprobs reaches the wire");
    const auto& alternatives = out.documents[0].document().body().meta().alternatives();
    require(alternatives.hypotheses_size() == 2, "both alternates ride the fragment");
    require(alternatives.created_by() == "served-granite",
            "the alternates name the model that offered them");
    require(alternatives.hypotheses(0).text() == "a" &&
                alternatives.hypotheses(1).text() == "e",
            "alternates keep generation order");
    require(alternatives.hypotheses(1).raw_score_kind() == "token_logprob" &&
                std::fabs(alternatives.hypotheses(1).raw_score() + 3.0) < 1e-9,
            "an alternate carries its unrescaled score with the kind named");
    require(!alternatives.hypotheses(0).has_range(),
            "no range is claimed: nothing maps a token back to an item");
    // Page-scoped data stays on the page container, off the items.
    require(!out.documents[0]
                 .document()
                 .texts(0)
                 .section_header()
                 .base()
                 .meta()
                 .has_alternatives(),
            "items do not each claim the page's alternates");

    // Above the endpoint ceiling the RPC fails before a page is paid for.
    vlmv1::ConvertOptions too_many;
    too_many.set_top_logprobs(21);
    out = convert(channel, too_many, {page(1, "PAGE1")});
    require(out.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT,
            "top_logprobs above 20 is INVALID_ARGUMENT");
}

// What the mapper cut to a cap rides beside the fragment on the wire; a
// page with nothing cut carries no warning.
void verify_page_warnings(const std::shared_ptr<grpc::Channel>& channel) {
    vlmv1::ConvertOptions options = doctags_options();
    Collected out = convert(channel, options, {page(1, "WIDETABLE1"), page(2, "PAGE2")});
    require(out.status.ok() && out.documents.size() == 2, "both pages convert: " +
                                                            out.status.error_message());
    for (const vlmv1::PageDocument& document : out.documents) {
        if (document.page_no() == 2) {
            require(document.warnings_size() == 0, "an uncut page carries no warning");
            continue;
        }
        require(document.warnings_size() == 1, "the cut table is reported");
        const vlmv1::PageWarning& warning = document.warnings(0);
        require(warning.code() == vlmv1::PAGE_WARNING_CODE_TABLE_TRUNCATED &&
                    warning.ref() == "#/tables/0",
                "the warning names the code and the table");
        require(document.document().tables(0).data().num_cols() == 250,
                "the table keeps the columns within the cap");
    }
}

// A layout answer the mapper builds nothing from is never a converted blank
// page. Prose where a layout was asked for comes back as PageRaw with the
// model's text; an empty answer is an empty fragment that says so. Both name
// the generation, since neither has an item to carry it.
void verify_unusable_layout_answers(const std::shared_ptr<grpc::Channel>& channel) {
    vlmv1::ConvertOptions options;
    options.set_response_format(vlmv1::RESPONSE_FORMAT_DOTS_JSON);
    Collected out = convert(channel, options,
                            {page(1, "DOTSPROSE1-CUTOFF"), page(2, "BLANKREPLY2"),
                             page(3, "DOTSPAGE3")});
    require(out.status.ok(), "the stream ends OK: " + out.status.error_message());
    require(out.raws.size() == 1 && out.documents.size() == 2,
            "prose is a PageRaw, the blank answer and the layout are PageDocuments: raws=" +
                std::to_string(out.raws.size()) +
                " documents=" + std::to_string(out.documents.size()));

    const vlmv1::PageRaw& raw = out.raws[0];
    require(raw.page_no() == 1 && raw.text() == "I cannot read this page.",
            "the PageRaw keeps the model's text");
    require(!raw.error().empty(), "the PageRaw says why the answer did not map");
    require(raw.has_generation() && raw.generation().model() == "served-granite" &&
                raw.generation().stop_reason() == docv1::VLM_STOP_REASON_LENGTH,
            "the PageRaw names the generation and how it stopped");

    for (const vlmv1::PageDocument& document : out.documents) {
        require(document.has_generation() &&
                    document.generation().model() == "served-granite" &&
                    document.generation().finish_reason() == "stop",
                "every PageDocument names its generation");
        if (document.page_no() == 3) {
            require(document.document().texts_size() == 1 && document.warnings_size() == 0,
                    "a mapped layout carries its item and no warning");
            continue;
        }
        require(document.page_no() == 2, "the blank answer is page 2");
        require(document.document().texts_size() == 0 &&
                    document.document().pictures_size() == 0 &&
                    document.document().tables_size() == 0,
                "a blank answer has no items");
        require(document.warnings_size() == 1 &&
                    document.warnings(0).code() == vlmv1::PAGE_WARNING_CODE_EMPTY_RESPONSE,
                "a blank answer carries the empty-response warning");
    }
    require(out.complete.pages_ok() == 2 && out.complete.pages_failed() == 1,
            "the trailer counts the PageRaw as failed");
}

// A page whose answer was cut off (max_tokens, the content filter) still
// maps, from the part that arrived. It must say so where a caller looks:
// a typed warning beside the fragment and a count in the trailer, not only
// a stop reason inside each item's source list.
void verify_truncated_generation(const std::shared_ptr<grpc::Channel>& channel) {
    vlmv1::ConvertOptions options = doctags_options();
    Collected out = convert(channel, options,
                            {page(1, "PAGE1-CUTOFF"), page(2, "PAGE2"), page(3, "PAGE3-FILTERED"),
                             page(4, "RAWTEXT4-CUTOFF")});
    require(out.status.ok(), "the stream ends OK: " + out.status.error_message());
    require(out.documents.size() == 3 && out.raws.size() == 1,
            "three pages map and the prose page is a PageRaw");
    for (const vlmv1::PageDocument& document : out.documents) {
        if (document.page_no() == 2) {
            require(document.warnings_size() == 0, "a page that ended on its own has no warning");
            continue;
        }
        require(document.warnings_size() == 1 &&
                    document.warnings(0).code() ==
                        vlmv1::PAGE_WARNING_CODE_GENERATION_TRUNCATED &&
                    document.warnings(0).ref().empty(),
                "page " + std::to_string(document.page_no()) +
                    " carries the truncated-generation warning for the whole page");
        require(document.generation().stop_reason() ==
                    (document.page_no() == 1 ? docv1::VLM_STOP_REASON_LENGTH
                                             : docv1::VLM_STOP_REASON_CONTENT_FILTERED),
                "the page's generation says which way it was cut");
        require(document.warnings(0).message().contains(document.generation().finish_reason()),
                "the warning message quotes the endpoint's stop reason");
    }
    require(out.raws[0].page_no() == 4 &&
                out.raws[0].generation().stop_reason() == docv1::VLM_STOP_REASON_LENGTH,
            "the PageRaw of a cut answer names the stop reason");
    require(out.complete.pages_ok() == 3 && out.complete.pages_failed() == 1,
            "the trailer counts documents and raws as before");
    require(out.complete.pages_truncated() == 3,
            "the trailer counts every page whose answer was cut off: " +
                std::to_string(out.complete.pages_truncated()));

    Collected whole = convert(channel, options, {page(1, "PAGE1"), page(2, "PAGE2")});
    require(whole.status.ok() && whole.complete.pages_truncated() == 0,
            "a stream of whole answers counts no truncated page");
}

// vLLM ends a generation that keeps repeating with finish_reason
// "repetition" (docling #5621). docling reports that page as a partial
// conversion, like a length or content-filter stop, so here it is a short
// page: typed stop reason REPETITION, the truncated-generation warning, and
// a count in the trailer. The verbatim finish_reason stays beside it.
void verify_repetition_stop_is_short_page(const std::shared_ptr<grpc::Channel>& channel) {
    vlmv1::ConvertOptions options = doctags_options();
    Collected out = convert(channel, options, {page(1, "PAGE1-REPEATED"), page(2, "PAGE2")});
    require(out.status.ok(), "the stream ends OK: " + out.status.error_message());
    require(out.documents.size() == 2 && out.raws.empty(), "both pages map");
    for (const vlmv1::PageDocument& document : out.documents) {
        if (document.page_no() == 2) {
            require(document.warnings_size() == 0 &&
                        document.generation().stop_reason() ==
                            docv1::VLM_STOP_REASON_END_OF_SEQUENCE,
                    "a page that ended on its own has no warning");
            continue;
        }
        require(document.generation().finish_reason() == "repetition",
                "the verbatim finish_reason is kept: " + document.generation().finish_reason());
        require(document.generation().stop_reason() == docv1::VLM_STOP_REASON_REPETITION,
                "finish_reason \"repetition\" is typed as VLM_STOP_REASON_REPETITION");
        require(!document.generation().has_truncation(),
                "the endpoint's repetition stop is not the streaming GenerationTruncation flag");
        require(document.warnings_size() == 1 &&
                    document.warnings(0).code() == vlmv1::PAGE_WARNING_CODE_GENERATION_TRUNCATED &&
                    document.warnings(0).message().contains("repetition"),
                "a repetition stop carries the truncated-generation warning");
    }
    require(out.complete.pages_ok() == 2 && out.complete.pages_truncated() == 1,
            "the trailer counts the repetition stop as a truncated page: " +
                std::to_string(out.complete.pages_truncated()));
}

// A DocLang answer cut off at max_tokens has no closing tag. It is still a
// page: the elements that finished and the part of the last one that
// arrived, with the cut said twice, once for the answer and once for the
// item it landed in (#53). It used to be a PageRaw with nothing mapped.
void verify_cut_doclang_answer_still_maps(const std::shared_ptr<grpc::Channel>& channel) {
    vlmv1::ConvertOptions options;
    options.set_preset(vlmv1::VLM_PRESET_GRANITE_DOCLING_V2_2B);
    Collected out = convert(channel, options, {page(1, "DOCLANGCUT-CUTOFF")});
    require(out.status.ok(), "a cut DocLang answer ends the stream OK: " +
                                 out.status.error_message());
    require(out.documents.size() == 1 && out.raws.empty(),
            "a cut DocLang answer is a PageDocument, not a PageRaw" +
                (out.raws.empty() ? std::string() : ": " + out.raws[0].error()));
    const vlmv1::PageDocument& document = out.documents[0];
    require(document.document().texts_size() == 2 &&
                document.document().texts(0).has_title() &&
                document.document().texts(1).text().base().text() == "A paragraph that br",
            "the whole element and the words of the cut one are kept");
    bool generation_cut = false;
    std::string incomplete_ref = "none";
    for (const vlmv1::PageWarning& warning : document.warnings()) {
        generation_cut |= warning.code() == vlmv1::PAGE_WARNING_CODE_GENERATION_TRUNCATED;
        if (warning.code() == vlmv1::PAGE_WARNING_CODE_ELEMENT_INCOMPLETE) {
            incomplete_ref = warning.ref();
        }
    }
    require(generation_cut, "the page says its answer was cut off");
    require(incomplete_ref == "#/texts/1",
            "the page names the item the cut landed in, got " + incomplete_ref);
    require(out.complete.pages_ok() == 1 && out.complete.pages_failed() == 0 &&
                out.complete.pages_truncated() == 1,
            "the trailer counts a converted, truncated page");
}

// GenerationSource.model is the model that answered. An endpoint that does
// not say which model that was leaves it unset: the requested name is a
// request, already recorded in the collector source, and an endpoint that
// serves one model whatever it is asked for would otherwise have its
// answers recorded under a name it never ran.
void verify_unreported_model_is_not_invented(const std::shared_ptr<grpc::Channel>& channel) {
    vlmv1::ConvertOptions options = doctags_options();
    options.set_top_logprobs(2);
    Collected out = convert(channel, options, {page(1, "PAGE1-NOMODEL"), page(2, "PAGE2")});
    require(out.status.ok() && out.documents.size() == 2, "both pages convert: " +
                                                            out.status.error_message());
    for (const vlmv1::PageDocument& document : out.documents) {
        const auto& base = document.document().texts(0).section_header().base();
        const auto& generation = base.source(1).generation();
        require(base.source(0).collector().model() == "ibm-granite/granite-docling-258M",
                "the collector source names the model that was asked for");
        if (document.page_no() == 2) {
            require(generation.model() == "served-granite" &&
                        document.generation().model() == "served-granite",
                    "an endpoint that names its model has it recorded");
            continue;
        }
        require(generation.model().empty() && document.generation().model().empty(),
                "an endpoint that names no model leaves the generation's model unset, got <" +
                    generation.model() + ">");
        require(generation.endpoint().starts_with("http://127.0.0.1:") &&
                    generation.finish_reason() == "stop",
                "the rest of the generation is still recorded");
        const auto& alternatives = document.document().body().meta().alternatives();
        require(alternatives.hypotheses_size() > 0 && !alternatives.has_created_by(),
                "the page's alternates claim no model either");
    }
}

// With logprobs off (an endpoint that rejects them), calls omit the
// parameter, and a request for alternates, which need them, fails before a
// page is paid for.
// A failed page says why as a value a caller can branch on, and an HTTP
// error keeps what the endpoint said: matching the English in `error` is
// not how a caller should tell a dead endpoint from a model that answered
// in the wrong format.
void verify_page_errors_are_typed(const std::shared_ptr<grpc::Channel>& channel) {
    vlmv1::ConvertOptions options = doctags_options();
    vlmv1::PageImage sizeless = page(6, "NOSIZE6");
    sizeless.set_width(0);
    sizeless.set_height(0);
    Collected out = convert(channel, options,
                            {page(1, "PAGE1"), page(2, "FAIL2"), page(3, "REFUSE3"),
                             page(4, "GARBAGE4"), page(5, "RAWTEXT5"), sizeless});
    require(out.status.ok(), "a stream with a converted page ends OK: " +
                                 out.status.error_message());
    require(out.documents.size() == 1 && out.raws.size() == 5, "one page converts, five fail");
    auto raw_of = [&](uint32_t page_no) -> const vlmv1::PageRaw& {
        for (const vlmv1::PageRaw& raw : out.raws) {
            if (raw.page_no() == page_no) {
                return raw;
            }
        }
        throw std::runtime_error("FAIL: no PageRaw for page " + std::to_string(page_no));
    };
    const vlmv1::PageRaw& overloaded = raw_of(2);
    require(overloaded.error_code() == vlmv1::PAGE_ERROR_CODE_ENDPOINT_HTTP_ERROR,
            "a 503 is an endpoint HTTP error");
    require(overloaded.has_endpoint_error() && overloaded.endpoint_error().http_status() == 503 &&
                overloaded.endpoint_error().message() == "model overloaded",
            "the 503 carries its status and what the endpoint said");
    const vlmv1::PageRaw& refused = raw_of(3);
    require(refused.error_code() == vlmv1::PAGE_ERROR_CODE_ENDPOINT_HTTP_ERROR &&
                refused.endpoint_error().http_status() == 400 &&
                refused.endpoint_error().message() == "image too large" &&
                refused.endpoint_error().type() == "invalid_request_error" &&
                !refused.endpoint_error().message_truncated(),
            "a 400 carries the endpoint's reason and its type");
    require(refused.error().contains("HTTP 400") && refused.error().contains("image too large"),
            "and the text says the same: " + refused.error());
    const vlmv1::PageRaw& garbage = raw_of(4);
    require(garbage.error_code() == vlmv1::PAGE_ERROR_CODE_MALFORMED_RESPONSE &&
                !garbage.has_endpoint_error(),
            "a 200 that is not a chat completion is a malformed response");
    const vlmv1::PageRaw& unmapped = raw_of(5);
    require(unmapped.error_code() == vlmv1::PAGE_ERROR_CODE_UNMAPPABLE_OUTPUT &&
                !unmapped.text().empty() && !unmapped.has_endpoint_error(),
            "an answer in the wrong format is unmappable output, with its text");
    const vlmv1::PageRaw& bad_page = raw_of(6);
    require(bad_page.error_code() == vlmv1::PAGE_ERROR_CODE_INVALID_PAGE,
            "a page with no size anywhere is an invalid page");
}

// A stream on which the endpoint served nothing must not end OK, nor
// count as converted: every page is still reported, the trailer still
// arrives, and then the status is UNAVAILABLE.
void verify_endpoint_failure_is_not_success(FakeVlm* fake) {
    vlmv1::ConvertOptions options;
    {
        vlm::Config config;
        config.endpoint = fake->endpoint();
        TestServer server(config);
        Collected out = convert(server.channel, options, {page(1, "FAIL1"), page(2, "FAIL2")});
        require(out.status.error_code() == grpc::StatusCode::UNAVAILABLE,
                "every page failing at the endpoint is UNAVAILABLE, got " +
                    std::to_string(out.status.error_code()) + ": " + out.status.error_message());
        require(out.status.error_message().contains("2 page") &&
                    out.status.error_message().contains("HTTP 503"),
                "the status says how many pages and why: " + out.status.error_message());
        require(out.raws.size() == 2 && out.got_complete && out.complete_last,
                "the page failures and the trailer still arrive first");
        require(out.complete.pages_ok() == 0 && out.complete.pages_failed() == 2,
                "the trailer counts them");
        require(server.service->unavailable.load() == 1 && server.service->converted.load() == 0,
                "the stream is counted as unavailable, not as converted");
        require(server.service->pages_failed.load() == 2, "its pages are still counted");

        // The model answering, however badly, is not the endpoint being
        // down: these streams end OK with their failures reported.
        Collected mixed = convert(server.channel, options, {page(1, "FAIL1"), page(2, "RAWTEXT2")});
        require(mixed.status.ok() && mixed.raws.size() == 2 && mixed.complete.pages_ok() == 0,
                "one endpoint failure beside one unmappable answer ends OK: " +
                    mixed.status.error_message());
        Collected garbage = convert(server.channel, options, {page(1, "GARBAGE1")});
        require(garbage.status.ok() && garbage.raws.size() == 1,
                "a malformed answer ends OK: " + garbage.status.error_message());
        require(server.service->unavailable.load() == 1 && server.service->converted.load() == 2,
                "those two count as converted streams");

        // A refusal of every page (HTTP 400) is the endpoint not serving
        // them either.
        Collected refused = convert(server.channel, options, {page(1, "REFUSE1")});
        require(refused.status.error_code() == grpc::StatusCode::UNAVAILABLE &&
                    refused.status.error_message().contains("image too large"),
                "a stream refused whole is UNAVAILABLE and says why: " +
                    refused.status.error_message());
        server.stop();
    }
    {
        // Nothing listening at all.
        vlm::Config config;
        config.endpoint = "http://127.0.0.1:1";
        TestServer server(config);
        Collected out = convert(server.channel, options, {page(1, "PAGE1")});
        require(out.status.error_code() == grpc::StatusCode::UNAVAILABLE,
                "an unreachable endpoint is UNAVAILABLE");
        require(out.raws.size() == 1 &&
                    out.raws[0].error_code() == vlmv1::PAGE_ERROR_CODE_ENDPOINT_UNREACHABLE &&
                    !out.raws[0].has_endpoint_error(),
                "the page says the endpoint was unreachable");
        require(out.got_complete && out.complete.pages_failed() == 1, "the trailer arrives");
        server.stop();
    }
    {
        // A model that never answers within the page budget.
        vlm::Config config;
        config.endpoint = fake->endpoint();
        config.vlm_timeout_seconds = 1;
        TestServer server(config);
        fake->hold_released = false;
        Collected out = convert(server.channel, options, {page(1, "HOLD1")});
        fake->hold_released = true;
        require(out.raws.size() == 1 &&
                    out.raws[0].error_code() == vlmv1::PAGE_ERROR_CODE_TIMEOUT,
                "a page past its budget timed out: " +
                    (out.raws.empty() ? std::string("no PageRaw") : out.raws[0].error()));
        require(out.status.error_code() == grpc::StatusCode::UNAVAILABLE,
                "a stream that only timed out is UNAVAILABLE");
        server.stop();
    }
}

void verify_logprobs_off(FakeVlm* fake) {
    vlm::Config config;
    config.endpoint = fake->endpoint();
    config.request_logprobs = false;
    TestServer server(config);
    Collected out = convert(server.channel, doctags_options(), {page(1, "PAGE1")});
    require(out.status.ok(), "a page converts without logprobs: " + out.status.error_message());
    require(!fake->last_request().contains("logprobs"), "the parameter is omitted");

    vlmv1::ConvertOptions nbest;
    nbest.set_top_logprobs(2);
    const long calls_before = fake->calls.load();
    out = convert(server.channel, nbest, {page(1, "PAGE1")});
    require(out.status.error_code() == grpc::StatusCode::FAILED_PRECONDITION,
            "alternates without logprobs is FAILED_PRECONDITION");
    require(fake->calls.load() == calls_before, "no page was paid for");
    server.stop();
}

void verify_abort_on_error(const std::shared_ptr<grpc::Channel>& channel) {
    vlmv1::ConvertOptions options = doctags_options();
    options.set_abort_on_error(true);
    Collected out = convert(channel, options, {page(1, "PAGE1"), page(2, "FAIL2")});
    require(out.status.error_code() == grpc::StatusCode::ABORTED,
            "abort_on_error turns a page failure into ABORTED");
}

void verify_error_matrix(const std::shared_ptr<grpc::Channel>& channel) {
    vlmv1::ConvertOptions options;

    Collected out = convert(channel, options, {page(1, "PAGE1")}, 0, /*skip_options=*/true);
    require(out.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT,
            "missing options is INVALID_ARGUMENT");

    vlmv1::PageImage bad = page(0, "PAGE1");
    out = convert(channel, options, {bad});
    require(out.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT,
            "page_no 0 is INVALID_ARGUMENT");

    vlmv1::PageImage not_png = page(1, "whatever");
    not_png.set_png("plain bytes, not a png");
    out = convert(channel, options, {not_png});
    require(out.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT,
            "non-PNG page bytes are INVALID_ARGUMENT");

    // Overrides are off by default: even a malformed one is refused for
    // being an override (verify_api_key_and_overrides covers the opt-in).
    vlmv1::ConvertOptions bad_endpoint;
    bad_endpoint.set_endpoint("not-a-url");
    out = convert(channel, bad_endpoint, {page(1, "PAGE1")});
    require(out.status.error_code() == grpc::StatusCode::PERMISSION_DENIED,
            "an endpoint override without the operator opt-in is PERMISSION_DENIED");

    // Repeated options and PDF input, driven by hand.
    auto stub = vlmv1::VlmConvertService::NewStub(channel);
    {
        grpc::ClientContext context;
        auto stream = stub->ConvertPages(&context);
        vlmv1::ConvertPagesRequest request;
        *request.mutable_options() = options;
        stream->Write(request);
        stream->Write(request);  // options again
        stream->WritesDone();
        vlmv1::ConvertPagesResponse event;
        while (stream->Read(&event)) {
        }
        require(stream->Finish().error_code() == grpc::StatusCode::INVALID_ARGUMENT,
                "repeated options is INVALID_ARGUMENT");
    }
    {
        grpc::ClientContext context;
        auto stream = stub->ConvertPages(&context);
        vlmv1::ConvertPagesRequest request;
        *request.mutable_options() = options;
        stream->Write(request);
        request.Clear();
        request.mutable_pdf_chunk()->set_data("%PDF-1.4 fake");
        stream->Write(request);
        stream->WritesDone();
        vlmv1::ConvertPagesResponse event;
        while (stream->Read(&event)) {
        }
        require(stream->Finish().error_code() == grpc::StatusCode::UNIMPLEMENTED,
                "PDF input without a rasterizer is UNIMPLEMENTED");
    }
}

// The operator's API key reaches the operator's endpoint and nothing else;
// a request naming another endpoint is refused unless the operator opted
// in, and even then never carries the key.
void verify_api_key_and_overrides(FakeVlm* fake) {
    const std::string key = "vlm-key-5f2a9c";
    vlm::Config config;
    config.endpoint = fake->endpoint();
    config.vlm_api_key = vlm::Secret(key);
    {
        TestServer server(config);
        vlmv1::ConvertOptions options = doctags_options();
        Collected out = convert(server.channel, options, {page(1, "PAGE1")});
        require(out.status.ok() && out.documents.size() == 1,
                "keyed endpoint converts: " + out.status.error_message());
        require(fake->authorization() == "Bearer " + key,
                "the configured endpoint gets the bearer key");

        // Naming the configured endpoint is not an override, in any
        // spelling that reaches the same URL.
        for (const std::string& same :
             {fake->endpoint(), fake->endpoint() + "/", fake->endpoint() + "/v1",
              fake->endpoint() + "/v1/chat/completions"}) {
            options.set_endpoint(same);
            out = convert(server.channel, options, {page(1, "PAGE1")});
            require(out.status.ok(), "naming the configured endpoint as " + same +
                                         " is allowed: " + out.status.error_message());
            require(fake->authorization() == "Bearer " + key,
                    "the key still goes to the configured endpoint");
        }

        // Any other endpoint is an override, refused before a call is made:
        // another port, another host, the same server under another query.
        const long calls_before = fake->calls.load();
        for (const std::string& other :
             {std::string("http://127.0.0.1:1"),
              "http://127.0.0.2:" + std::to_string(fake->port),
              fake->endpoint() + "?tenant=b"}) {
            options.set_endpoint(other);
            out = convert(server.channel, options, {page(1, "PAGE1")});
            require(out.status.error_code() == grpc::StatusCode::PERMISSION_DENIED,
                    "an override without the opt-in is PERMISSION_DENIED: " + other);
            require(out.status.error_message().contains("GRPC_VLM_ALLOW_ENDPOINT_OVERRIDE"),
                    "the refusal names the opt-in");
        }
        require(fake->calls.load() == calls_before, "a refused override reaches no endpoint");

        // GetServiceInfo never carries the key.
        auto stub = vlmv1::VlmConvertService::NewStub(server.channel);
        grpc::ClientContext context;
        vlmv1::GetServiceInfoResponse info;
        require(stub->GetServiceInfo(&context, vlmv1::GetServiceInfoRequest(), &info).ok(),
                "GetServiceInfo OK");
        require(!info.DebugString().contains(key), "GetServiceInfo does not carry the key");
        server.stop();
    }

    config.allow_endpoint_override = true;
    {
        TestServer server(config);
        // Same server, different URL (a query the fake ignores): an
        // override, so no key.
        vlmv1::ConvertOptions options = doctags_options();
        options.set_endpoint(fake->endpoint() + "?tenant=b");
        Collected out = convert(server.channel, options, {page(1, "PAGE1")});
        require(out.status.ok(), "an allowed override converts: " + out.status.error_message());
        require(fake->authorization().empty(), "an override never receives the operator's key");

        vlmv1::ConvertOptions malformed;
        malformed.set_endpoint("not-a-url");
        out = convert(server.channel, malformed, {page(1, "PAGE1")});
        require(out.status.error_code() == grpc::StatusCode::INVALID_ARGUMENT,
                "a malformed allowed override is INVALID_ARGUMENT");
        server.stop();
    }
}

// A client that cancels (or whose deadline passes) while its page is still
// in the model gets the VLM call cut: the endpoint sees the hang-up and the
// RPC thread is released, instead of waiting out the call and its retries.
void verify_cancel_reaches_inflight_call(FakeVlm* fake) {
    vlm::Config config;
    config.endpoint = fake->endpoint();
    config.concurrency = 1;
    config.vlm_timeout_seconds = 60;
    TestServer server(config);
    fake->hold_released = false;
    const long disconnects_before = fake->held_disconnects.load();

    auto stub = vlmv1::VlmConvertService::NewStub(server.channel);
    grpc::ClientContext context;
    auto stream = stub->ConvertPages(&context);
    vlmv1::ConvertPagesRequest request;
    *request.mutable_options() = vlmv1::ConvertOptions();
    stream->Write(request);
    request.Clear();
    *request.mutable_page_image() = page(1, "HOLD-1");
    stream->Write(request);
    const bool parked = wait_until([&] { return fake->holding.load() > 0; });

    context.TryCancel();
    vlmv1::ConvertPagesResponse event;
    while (stream->Read(&event)) {
    }
    const grpc::Status status = stream->Finish();
    const bool cut = wait_until([&] { return fake->held_disconnects.load() > disconnects_before; });
    // Release before any assertion can throw, so a failure never leaves
    // the server waiting on a parked page.
    fake->hold_released = true;
    require(parked, "the page reached the model");
    require(status.error_code() == grpc::StatusCode::CANCELLED, "the stream is cancelled");
    require(cut, "the cancel reached the VLM call in flight");
    server.stop();
}

// Pages of one fixed size, so a byte budget translates into a page count.
std::vector<vlmv1::PageImage> sized_pages(uint32_t first, uint32_t count,
                                          const std::string& first_marker) {
    std::vector<vlmv1::PageImage> pages;
    for (uint32_t i = 0; i < count; i++) {
        const uint32_t page_no = first + i;
        std::string marker = i == 0 ? first_marker : "PAGE-";
        marker += std::to_string(page_no % 10);
        pages.push_back(page(page_no, marker));
    }
    return pages;
}

// One stream holds at most max_stream_buffered_bytes of pages read but not
// yet answered. With a page parked in the model and room for two, the
// server admits two and reads nothing more until the budget frees, however
// much the client has sent; then every page still converts.
void verify_stream_backpressure(FakeVlm* fake) {
    const std::vector<vlmv1::PageImage> pages = sized_pages(1, 6, "HOLD-");
    vlm::Config config;
    config.endpoint = fake->endpoint();
    config.concurrency = 1;
    config.max_stream_buffered_bytes = 2 * pages[0].png().size();
    TestServer server(config);
    fake->hold_released = false;

    LiveStream live(server.channel, doctags_options());
    live.upload(pages, /*last=*/true);
    const bool parked = wait_until([&] { return fake->holding.load() > 0; });
    // Two fit; then give an unbounded reader room to run ahead.
    wait_until([&] { return live.started_count() >= 2; });
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const size_t started_while_parked = live.started_count();
    fake->hold_released = true;
    const grpc::Status status = live.finish();

    require(parked, "page 1 reached the model");
    require(started_while_parked == 2,
            "the stream admits only what its budget holds while page 1 is parked: " +
                std::to_string(started_while_parked) + " started");
    require(status.ok() && live.documents == 6, "every page converts once the budget frees: " +
                                                    status.error_message());
    require(server.service->buffered_bytes().in_use() == 0,
            "every page's bytes are back in the process budget");
    server.stop();
}

// The process-wide budget holds across streams: with a parked stream
// filling it, a second stream's first page waits, then converts.
void verify_process_backpressure(FakeVlm* fake) {
    const std::vector<vlmv1::PageImage> first = sized_pages(1, 3, "HOLD-");
    const std::vector<vlmv1::PageImage> second = sized_pages(11, 2, "PAGE-");
    vlm::Config config;
    config.endpoint = fake->endpoint();
    config.concurrency = 1;
    config.max_buffered_bytes = 2 * first[0].png().size();
    TestServer server(config);
    fake->hold_released = false;

    LiveStream a(server.channel, doctags_options());
    a.upload(first, /*last=*/true);
    const bool parked = wait_until([&] { return fake->holding.load() > 0; });
    wait_until([&] { return a.started_count() >= 2; });
    LiveStream b(server.channel, doctags_options());
    b.upload(second, /*last=*/true);
    std::this_thread::sleep_for(std::chrono::milliseconds(300));
    const size_t a_started = a.started_count();
    const size_t b_started = b.started_count();
    fake->hold_released = true;
    const grpc::Status a_status = a.finish();
    const grpc::Status b_status = b.finish();

    require(parked, "stream A's first page reached the model");
    require(a_started == 2, "stream A fills the process budget: " + std::to_string(a_started));
    require(b_started == 0, "stream B waits for the process budget: " +
                                std::to_string(b_started));
    require(a_status.ok() && a.documents == 3, "stream A converts: " + a_status.error_message());
    require(b_status.ok() && b.documents == 2, "stream B converts: " + b_status.error_message());
    require(server.service->buffered_bytes().in_use() == 0, "the process budget drains");
    server.stop();
}

// GRPC_VLM_MAX_INFLIGHT bounds the calls every stream together has open on
// the endpoint, whatever each stream's own concurrency.
void verify_process_inflight_cap(FakeVlm* fake) {
    vlm::Config config;
    config.endpoint = fake->endpoint();
    config.concurrency = 2;
    config.max_inflight = 1;
    TestServer server(config);
    fake->max_inflight = 0;

    vlmv1::ConvertOptions options = doctags_options();
    options.set_concurrency(2);
    LiveStream a(server.channel, options);
    LiveStream b(server.channel, options);
    a.upload({page(1, "SLOW-1"), page(2, "SLOW-2")}, /*last=*/true);
    b.upload({page(1, "SLOW-3"), page(2, "SLOW-4")}, /*last=*/true);
    const grpc::Status a_status = a.finish();
    const grpc::Status b_status = b.finish();

    require(a_status.ok() && a.documents == 2, "stream A converts: " + a_status.error_message());
    require(b_status.ok() && b.documents == 2, "stream B converts: " + b_status.error_message());
    require(fake->max_inflight.load() == 1, "never more than one call open on the endpoint: " +
                                                std::to_string(fake->max_inflight.load()));
    require(server.service->vlm_slots().in_use() == 0, "every slot is given back");
    server.stop();
}

// The in-flight slot covers mapping as well as the call: a page's answer
// is mapped (a picture page decodes and crops its whole raster) before the
// next call may take the slot, so GRPC_VLM_MAX_INFLIGHT also bounds the
// rasters being decoded at once.
void verify_inflight_slot_covers_mapping(FakeVlm* fake) {
    vlm::Config config;
    config.endpoint = fake->endpoint();
    config.concurrency = 2;
    config.max_inflight = 1;
    TestServer server(config);
    std::mutex mutex;
    std::vector<long> finished_at_arrival;
    fake->set_on_request([&] {
        std::lock_guard<std::mutex> lock(mutex);
        finished_at_arrival.push_back(server.service->pages_finished.load());
    });

    vlmv1::PageImage pictures;
    pictures.set_page_no(1);
    pictures.set_png(gray_png(1500, 1500) + "PICTURES");
    pictures.set_width(1500);
    pictures.set_height(1500);
    vlmv1::ConvertOptions options = doctags_options();
    options.set_concurrency(2);
    Collected out = convert(server.channel, options, {pictures, page(2, "PAGE-2"),
                                                      page(3, "PAGE-3")});
    fake->set_on_request(nullptr);

    require(out.status.ok() && out.documents.size() == 3,
            "the pages convert: " + out.status.error_message());
    const auto picture_page =
        std::ranges::find_if(out.documents, [](const vlmv1::PageDocument& document) {
            return document.page_no() == 1;
        });
    require(picture_page != out.documents.end() &&
                picture_page->document().pictures_size() == 2 &&
                picture_page->document().pictures(0).has_image(),
            "the picture page was cropped from its decoded raster");
    std::lock_guard<std::mutex> lock(mutex);
    require(finished_at_arrival == std::vector<long>({0, 1, 2}),
            "each call starts only once the page before it was mapped");
    require(server.service->vlm_slots().in_use() == 0, "every slot is given back");
    server.stop();
}

// Once a stream is going to fail, pages nobody will receive are not paid
// for: abort_on_error stops dispatching after the first failed page, and a
// bad page mid-stream cuts the call in flight and skips the queue.
void verify_failure_stops_dispatch(FakeVlm* fake) {
    vlm::Config config;
    config.endpoint = fake->endpoint();
    config.concurrency = 1;
    TestServer server(config);

    vlmv1::ConvertOptions abort_options;
    abort_options.set_abort_on_error(true);
    long calls_before = fake->calls.load();
    Collected out = convert(server.channel, abort_options,
                            {page(1, "FAIL-1"), page(2, "PAGE-2"), page(3, "PAGE-3"),
                             page(4, "PAGE-4")});
    require(out.status.error_code() == grpc::StatusCode::ABORTED, "the stream aborts");
    require(fake->calls.load() - calls_before == 6,
            "only the failed page's 6 attempts reach the endpoint: " +
                std::to_string(fake->calls.load() - calls_before));

    fake->hold_released = false;
    const long disconnects_before = fake->held_disconnects.load();
    calls_before = fake->calls.load();
    LiveStream live(server.channel, vlmv1::ConvertOptions());
    live.upload({page(1, "HOLD-1"), page(2, "PAGE-2"), page(3, "PAGE-3")}, /*last=*/false);
    const bool parked = wait_until([&] { return fake->holding.load() > 0; });
    vlmv1::PageImage not_png = page(4, "PAGE-4");
    not_png.set_png("plain bytes, not a png");
    live.upload({not_png}, /*last=*/true);
    const grpc::Status status = live.finish();
    const bool cut = wait_until([&] { return fake->held_disconnects.load() > disconnects_before; });
    fake->hold_released = true;
    require(parked, "page 1 reached the model");
    require(status.error_code() == grpc::StatusCode::INVALID_ARGUMENT, "the bad page fails it");
    require(cut, "the call in flight is cut");
    require(fake->calls.load() - calls_before == 1, "queued pages never reach the endpoint: " +
                                                        std::to_string(fake->calls.load() -
                                                                       calls_before));
    server.stop();
}

void verify_no_endpoint() {
    vlm::Config config;
    config.endpoint = "";
    TestServer server(config);
    vlmv1::ConvertOptions options;
    Collected out = convert(server.channel, options, {page(1, "PAGE1")});
    require(out.status.error_code() == grpc::StatusCode::FAILED_PRECONDITION,
            "no endpoint configured is FAILED_PRECONDITION");
    server.stop();
}

// A page above the byte cap fails alone (#55): it is started, answered
// with a typed PageRaw, never sent to the endpoint, and the pages around
// it still convert. abort_on_error still ends the stream on it.
void verify_page_byte_cap(FakeVlm* fake) {
    vlm::Config config;
    config.max_page_bytes = 16;  // "PAGE1" fits, the long marker does not
    config.endpoint = fake->endpoint();
    TestServer server(config);
    const vlmv1::PageImage big = page(2, "PAGE2-WELL-OVER-THE-CAP");
    require(big.png().size() > config.max_page_bytes &&
                page(1, "PAGE1").png().size() <= config.max_page_bytes,
            "the fixture pages straddle the cap");

    const long calls_before = fake->calls.load();
    Collected out =
        convert(server.channel, doctags_options(), {page(1, "PAGE1"), big, page(3, "PAGE3")});
    require(out.status.ok(), "an over-cap page does not end the stream: " +
                                 out.status.error_message());
    require(out.documents.size() == 2, "the pages around the over-cap page convert");
    require(out.raws.size() == 1 && out.raws[0].page_no() == 2,
            "the over-cap page gets a PageRaw");
    const vlmv1::PageRaw& raw = out.raws[0];
    require(raw.error_code() == vlmv1::PAGE_ERROR_CODE_PAGE_TOO_LARGE,
            "the over-cap page's failure is typed");
    require(raw.error().contains(std::to_string(big.png().size()) + " bytes") &&
                raw.error().contains("16 byte cap"),
            "the error names the page's size and the cap: " + raw.error());
    require(raw.text().empty() && !raw.has_generation() && !raw.has_endpoint_error(),
            "no model answer stands behind the over-cap page");
    require(std::ranges::count(out.started, 2u) == 1, "the over-cap page is started once");
    require(out.got_complete && out.complete_last, "the trailer closes the stream");
    require(out.complete.pages_started() == 3 && out.complete.pages_ok() == 2 &&
                out.complete.pages_failed() == 1,
            "the trailer counts the over-cap page as started and failed");
    require(fake->calls.load() - calls_before == 2, "the over-cap page never reached the model");

    vlmv1::ConvertOptions abort_options = doctags_options();
    abort_options.set_abort_on_error(true);
    out = convert(server.channel, abort_options, {big, page(3, "PAGE3")});
    require(out.status.error_code() == grpc::StatusCode::ABORTED,
            "abort_on_error ends the stream on an over-cap page");
    require(out.raws.size() == 1 &&
                out.raws[0].error_code() == vlmv1::PAGE_ERROR_CODE_PAGE_TOO_LARGE,
            "the aborted stream still names the over-cap page");

    // An over-cap page cannot slip past the page-count cap.
    config.max_pages = 1;
    TestServer capped(config);
    out = convert(capped.channel, doctags_options(), {page(1, "PAGE1"), big});
    require(out.status.error_code() == grpc::StatusCode::RESOURCE_EXHAUSTED,
            "an over-cap page past the page-count cap is RESOURCE_EXHAUSTED");
    capped.stop();
    server.stop();
}

// The operator's inline crop cap reaches the mapper: a page whose crops
// would outgrow it keeps its pictures, attaches what fits, and says what
// it skipped, instead of sending a PageDocument the client cannot receive.
void verify_page_crop_byte_cap(FakeVlm* fake) {
    // A real 4x3 grayscale PNG (stb decodes it for the crops) with the
    // fake's marker after IEND, where decoders stop reading.
    const std::string gray = base64_decode(
        "iVBORw0KGgoAAAANSUhEUgAAAAQAAAADCAAAAACRn/EaAAAAF0lEQVR4nGNg4BKRY9AwsnFjCIhKyQMADI8C"
        "lWcdFq8AAAAASUVORK5CYII=");
    docv1::ImageRef full_page;
    require(vlm::mapping::crop_png_image(gray, 0, 0, 4, 3, 4, 3, &full_page),
            "the fixture raster crops");
    vlm::Config config;
    config.endpoint = fake->endpoint();
    require(full_page.has_data() && !full_page.data().empty(), "the fixture crop has bytes");
    config.max_page_crop_bytes = full_page.data().size();  // one full-page crop fits
    TestServer server(config);
    vlmv1::PageImage image;
    image.set_page_no(1);
    image.set_png(gray + "PICTURES");
    image.set_width(4);
    image.set_height(3);
    Collected out = convert(server.channel, doctags_options(), {image});
    require(out.status.ok() && out.documents.size() == 1,
            "the page converts: " + out.status.error_message());
    const vlmv1::PageDocument& document = out.documents[0];
    require(document.document().pictures_size() == 2, "both pictures are kept");
    require(document.document().pictures(0).has_image() &&
                !document.document().pictures(1).has_image(),
            "only the crop within the configured cap is attached");
    require(document.document().pictures(0).image().data() == full_page.data() &&
                document.document().pictures(0).image().uri().empty(),
            "the attached crop reaches the client as PNG bytes, not as a data: URI");
    require(document.warnings_size() == 1 &&
                document.warnings(0).code() == vlmv1::PAGE_WARNING_CODE_PICTURE_IMAGES_SKIPPED,
            "the skipped crop is reported as a typed warning");
    server.stop();
}

void verify_service_info(const std::shared_ptr<grpc::Channel>& channel,
                         const std::string& endpoint) {
    auto stub = vlmv1::VlmConvertService::NewStub(channel);
    grpc::ClientContext context;
    vlmv1::GetServiceInfoRequest request;
    vlmv1::GetServiceInfoResponse info;
    require(stub->GetServiceInfo(&context, request, &info).ok(), "GetServiceInfo OK");
    require(!info.version().empty(), "version reported");
    require(info.endpoint() == endpoint, "endpoint reported");
    require(info.presets_size() == 11, "all built-in presets reported by default");
    require(info.response_formats_size() == 12 &&
                info.response_formats(0) == vlmv1::RESPONSE_FORMAT_DOCTAGS &&
                info.response_formats(11) == vlmv1::RESPONSE_FORMAT_NEMOTRON_PARSE_V3_5,
            "response_formats lists DOCTAGS..NEMOTRON_PARSE_V3_5 in enum order");
    for (const auto format : info.response_formats()) {
        require(format != vlmv1::RESPONSE_FORMAT_MINERU2, "MINERU2 is not advertised");
    }
    require(info.concurrency() > 0 && info.max_page_bytes() > 0 && info.max_pages() > 0,
            "limits reported");
    require(info.ui().title() == "VLM Convert" && info.ui().path() == "/ui/vlm-convert" &&
                info.ui().description() == "Calls an external VLM server for document conversion",
            "shared-shell ui advertisement reported");

    // A configured preset list maps known names to enums and forwards the
    // rest as raw names.
    vlm::Config config;
    config.endpoint = endpoint;
    config.presets = {"granite-docling", "unlimited-ocr"};
    TestServer server(config);
    auto stub2 = vlmv1::VlmConvertService::NewStub(server.channel);
    grpc::ClientContext context2;
    vlmv1::GetServiceInfoResponse info2;
    require(stub2->GetServiceInfo(&context2, request, &info2).ok(), "GetServiceInfo OK (2)");
    require(info2.presets_size() == 1 &&
                info2.presets(0) == vlmv1::VLM_PRESET_GRANITE_DOCLING,
            "known preset name maps to the enum");
    require(info2.raw_presets_size() == 1 && info2.raw_presets(0) == "unlimited-ocr",
            "unknown preset names are reported raw");
    server.stop();

    // The RPC is unauthenticated: an endpoint whose path and query carry a
    // tenant token is reported as scheme, host and port only.
    vlm::Config secret_path;
    secret_path.endpoint = endpoint + "/tenant/PATH-SECRET?key=QUERY-SECRET";
    TestServer server3(secret_path);
    auto stub3 = vlmv1::VlmConvertService::NewStub(server3.channel);
    grpc::ClientContext context3;
    vlmv1::GetServiceInfoResponse info3;
    require(stub3->GetServiceInfo(&context3, request, &info3).ok(), "GetServiceInfo OK (3)");
    require(info3.endpoint() == endpoint, "the reported endpoint is the origin: " +
                                              info3.endpoint());
    require(!info3.DebugString().contains("SECRET"), "no part of the token is reported");
    server3.stop();
}

}  // namespace

int main() {
    // The FAIL pages now retry per docling's policy; pin the backoff base
    // to zero so persistent-failure tests don't sleep ~3s per page.
    vlm::set_retry_backoff_base_ms(0);
    FakeVlm fake;
    fake.start();
    try {
        vlm::Config config;
        config.endpoint = fake.endpoint();
        config.concurrency = 2;
        config.vlm_timeout_seconds = 30;
        TestServer server(config);

        const long calls_before = fake.calls.load();
        verify_streaming_and_failure_isolation(server.channel);
        require(fake.calls.load() - calls_before > 3,
                "the persistently-503 page was retried: more calls than pages");
        verify_markdown_and_raw_fallback(server.channel);
        verify_response_format_raw(server.channel, &fake);
        verify_stop_and_max_tokens(server.channel, &fake);
        verify_granite_v2_and_doclang_tasks(server.channel, &fake);
        verify_stop_reason_names_a_matched_stop(server.channel);
        verify_density_route(server.channel, &fake);
        verify_cut_doclang_answer_still_maps(server.channel);
        verify_golden_request(server.channel, &fake);
        verify_alternatives(server.channel, &fake);
        verify_page_warnings(server.channel);
        verify_truncated_generation(server.channel);
        verify_repetition_stop_is_short_page(server.channel);
        verify_unreported_model_is_not_invented(server.channel);
        verify_unusable_layout_answers(server.channel);
        verify_page_errors_are_typed(server.channel);
        verify_endpoint_failure_is_not_success(&fake);
        verify_logprobs_off(&fake);
        verify_abort_on_error(server.channel);
        verify_error_matrix(server.channel);
        verify_api_key_and_overrides(&fake);
        verify_cancel_reaches_inflight_call(&fake);
        verify_stream_backpressure(&fake);
        verify_process_backpressure(&fake);
        verify_process_inflight_cap(&fake);
        verify_inflight_slot_covers_mapping(&fake);
        verify_failure_stops_dispatch(&fake);
        verify_no_endpoint();
        verify_page_byte_cap(&fake);
        verify_page_crop_byte_cap(&fake);
        verify_service_info(server.channel, fake.endpoint());

        require(server.service->converted.load() > 0, "converted counter moved");
        require(server.service->rejected.load() > 0, "rejected counter moved");
        require(server.service->pages_ok.load() > 0 && server.service->pages_failed.load() > 0,
                "page counters moved");
        server.stop();
    } catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        fake.stop();
        return 1;
    }
    fake.stop();
    std::println("vlm-convert-service-test passed");
    return 0;
}
