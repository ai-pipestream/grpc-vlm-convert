#include "vlm_convert_service.h"

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <limits>
#include <mutex>
#include <optional>
#include <print>
#include <string>
#include <string_view>
#include <thread>
#include <tuple>
#include <vector>

#include "endpoint_watch.h"
#include "mapping/image_crop.h"
#include "mapping/mapper.h"
#include "nemotron_passes.h"
#include "presets.h"
#include "vlm_client.h"

namespace vlm {

namespace {

namespace docv1 = ai::pipestream::document::v1;
namespace vlmv1 = ai::pipestream::vlm::v1;

// Closed FIFO: producers push, the consumer pops until closed and drained.
template <typename T>
class Channel {
  public:
    void push(T value) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            queue_.push_back(std::move(value));
        }
        ready_.notify_one();
    }

    void close() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            closed_ = true;
        }
        ready_.notify_all();
    }

    // False only once closed and drained.
    bool pop(T* value) {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [&] { return closed_ || !queue_.empty(); });
        if (queue_.empty()) {
            return false;
        }
        *value = std::move(queue_.front());
        queue_.pop_front();
        return true;
    }

    enum class Popped { kValue, kClosed, kTimeout };

    // pop() that gives up after `timeout`, so the caller can look around.
    Popped pop_for(T* value, std::chrono::milliseconds timeout) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (!ready_.wait_for(lock, timeout, [&] { return closed_ || !queue_.empty(); })) {
            return Popped::kTimeout;
        }
        if (queue_.empty()) {
            return Popped::kClosed;
        }
        *value = std::move(queue_.front());
        queue_.pop_front();
        return Popped::kValue;
    }

  private:
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<T> queue_;
    bool closed_ = false;
};

// How often a stream asks its transport whether the client is still there.
constexpr auto kCancelPollInterval = std::chrono::milliseconds(50);

// The alternates-per-token ceiling OpenAI-compatible endpoints impose.
// Asking for more is a 400 from the endpoint, so it fails here first,
// before a page is paid for.
constexpr uint32_t kMaxTopLogprobs = 20;

// The typed reason a page failed for the way its VLM call failed.
vlmv1::PageErrorCode page_error_code(VlmFailure failure) {
    switch (failure) {
        case VlmFailure::kUnreachable:
            return vlmv1::PAGE_ERROR_CODE_ENDPOINT_UNREACHABLE;
        case VlmFailure::kHttpStatus:
            return vlmv1::PAGE_ERROR_CODE_ENDPOINT_HTTP_ERROR;
        case VlmFailure::kTimeout:
            return vlmv1::PAGE_ERROR_CODE_TIMEOUT;
        case VlmFailure::kMalformedResponse:
            return vlmv1::PAGE_ERROR_CODE_MALFORMED_RESPONSE;
        // The endpoint is validated before a page is read, a cancelled
        // call emits no event, and a call that answered did not fail: none
        // of these reaches a PageRaw unless something in this server is
        // wrong.
        case VlmFailure::kInvalidEndpoint:
        case VlmFailure::kCancelled:
        case VlmFailure::kNone:
            return vlmv1::PAGE_ERROR_CODE_INTERNAL;
    }
    return vlmv1::PAGE_ERROR_CODE_INTERNAL;
}

// True for the failures where the endpoint never answered the page.
bool endpoint_failure(vlmv1::PageErrorCode code) {
    return code == vlmv1::PAGE_ERROR_CODE_ENDPOINT_UNREACHABLE ||
           code == vlmv1::PAGE_ERROR_CODE_ENDPOINT_HTTP_ERROR ||
           code == vlmv1::PAGE_ERROR_CODE_TIMEOUT;
}

// True for the stop reasons that mean the model did not finish its answer:
// cut at max_tokens, ended by the endpoint's content filter, stopped by the
// engine's repetition detection (docling #5621), or ended by an inference
// error. An answer with any of these is a short page.
bool generation_cut_short(docv1::VlmStopReason reason) {
    return reason == docv1::VLM_STOP_REASON_LENGTH ||
           reason == docv1::VLM_STOP_REASON_CONTENT_FILTERED ||
           reason == docv1::VLM_STOP_REASON_REPETITION ||
           reason == docv1::VLM_STOP_REASON_INFERENCE_ERROR;
}

// PNG signature: 8 bytes, 89 50 4E 47 0D 0A 1A 0A.
bool is_png(const std::string& bytes) {
    static constexpr char kMagic[8] = {'\x89', 'P', 'N', 'G', '\x0d', '\x0a', '\x1a', '\x0a'};
    return bytes.starts_with(std::string_view(kMagic, sizeof(kMagic)));
}

// One page through the model queue: the image plus everything the worker
// needs to build the call and stamp the fragment.
struct PageJob {
    vlmv1::PageImage image;
    VlmCall call;
    vlmv1::ResponseFormat format;
    std::string model;
    // Set for a Nemotron Parse double or triple pass.
    std::optional<NemotronPasses> nemotron;
    // The model has a density router (Granite Docling v2 500M), so a page
    // nobody names a route for is reported.
    bool density_router = false;
    // The page's share of the stream's and the process's buffer budgets,
    // given back when the job is destroyed: once its answer is mapped, or
    // when a halted stream skips it.
    Lease stream_bytes;
    Lease process_bytes;
};

}  // namespace

VlmConvertServiceImpl::VlmConvertServiceImpl(const Config& config)
    : config_(config),
      buffered_bytes_(config.max_buffered_bytes),
      vlm_slots_(config.max_inflight) {}

grpc::Status VlmConvertServiceImpl::ConvertPages(
    grpc::ServerContext* context,
    grpc::ServerReaderWriter<vlmv1::ConvertPagesResponse, vlmv1::ConvertPagesRequest>* stream) {
    return ConvertPagesCore(
        [&](vlmv1::ConvertPagesRequest* request) { return stream->Read(request); },
        [&](const vlmv1::ConvertPagesResponse& event) { return stream->Write(event); },
        [&] { return context->IsCancelled(); });
}

grpc::Status VlmConvertServiceImpl::ConvertPagesCore(
    const ConvertRead& read, const ConvertWrite& write,
    const std::function<bool()>& cancelled) {
    auto is_cancelled = [&] { return cancelled != nullptr && cancelled(); };
    auto client_error = [&](grpc::StatusCode code, const std::string& message) {
        rejected++;
        return grpc::Status(code, message);
    };

    // First message is the options; it chooses the input style.
    vlmv1::ConvertPagesRequest request;
    if (!read(&request) || !request.has_options()) {
        return client_error(grpc::StatusCode::INVALID_ARGUMENT,
                            "first stream message must be ConvertOptions");
    }
    const vlmv1::ConvertOptions options = request.options();

    // A request naming the configured endpoint, in any spelling that
    // reaches the same URL, is not an override. Any other endpoint is, and
    // is refused unless the operator opted in: it would let every caller
    // make this process POST page images to any http host it can reach
    // and read the answer back (SSRF).
    const bool endpoint_override = !options.endpoint().empty() &&
                                   !same_endpoint(options.endpoint(), config_.endpoint);
    if (endpoint_override && !config_.allow_endpoint_override) {
        return client_error(grpc::StatusCode::PERMISSION_DENIED,
                            "per-request endpoint overrides are disabled on this server (the "
                            "operator enables them with GRPC_VLM_ALLOW_ENDPOINT_OVERRIDE=true)");
    }
    const std::string endpoint = endpoint_override ? options.endpoint() : config_.endpoint;
    if (endpoint.empty()) {
        return client_error(grpc::StatusCode::FAILED_PRECONDITION,
                            config_.allow_endpoint_override
                                ? "no VLM endpoint configured (GRPC_VLM_ENDPOINT) and no "
                                  "per-request endpoint override"
                                : "no VLM endpoint configured (GRPC_VLM_ENDPOINT)");
    }
    if (const std::string problem = endpoint_error(endpoint); !problem.empty()) {
        return client_error(grpc::StatusCode::INVALID_ARGUMENT, problem);
    }

    std::string model, prompt;
    std::vector<std::string> stop;
    int max_tokens = 4096;
    vlmv1::ResponseFormat format;
    if (!resolve_request(options, &model, &prompt, &format, &stop, &max_tokens)) {
        return client_error(grpc::StatusCode::INVALID_ARGUMENT,
                            "preset resolves to no model name (set preset or preset_raw)");
    }
    // Proto3 keeps unknown enum ints; an unresolvable format would surface
    // as a per-page mapping failure only after paying for the VLM call.
    if (!vlmv1::ResponseFormat_IsValid(format)) {
        return client_error(grpc::StatusCode::INVALID_ARGUMENT,
                            "unknown response_format value: " +
                                std::to_string(static_cast<int>(format)));
    }
    // docling's string spelling, for clients forwarding docling options.
    if (!options.response_format_raw().empty()) {
        const auto raw = response_format_from_docling(options.response_format_raw());
        if (!raw) {
            return client_error(grpc::StatusCode::INVALID_ARGUMENT,
                                "response_format_raw names no docling response format: \"" +
                                    options.response_format_raw() + "\"");
        }
        if (options.response_format() != vlmv1::RESPONSE_FORMAT_UNSPECIFIED &&
            options.response_format() != *raw) {
            return client_error(grpc::StatusCode::INVALID_ARGUMENT,
                                "response_format " +
                                    vlmv1::ResponseFormat_Name(options.response_format()) +
                                    " conflicts with response_format_raw \"" +
                                    options.response_format_raw() + "\"");
        }
        format = *raw;
    }
    // MinerU2 answers in two passes (layout, then per-region content);
    // this service makes one call per page, so it fails before a page is
    // read rather than mapping half a protocol.
    if (!response_format_served(format)) {
        const std::string detail =
            format == vlmv1::RESPONSE_FORMAT_MINERU2
                ? " (MinerU2's two-pass protocol is not implemented)"
                : "";
        return client_error(grpc::StatusCode::UNIMPLEMENTED,
                            "response_format " + vlmv1::ResponseFormat_Name(format) +
                                " is not served by this server" + detail);
    }
    if (options.top_logprobs() > kMaxTopLogprobs) {
        return client_error(grpc::StatusCode::INVALID_ARGUMENT,
                            "top_logprobs must be 0.." +
                                std::to_string(kMaxTopLogprobs) + ", got " +
                                std::to_string(options.top_logprobs()));
    }
    // Alternates ride on logprobs; an endpoint the operator keeps them off
    // for would answer 400, so fail before a page is paid for.
    if (options.top_logprobs() > 0 && !config_.request_logprobs) {
        return client_error(grpc::StatusCode::FAILED_PRECONDITION,
                            "top_logprobs needs logprobs, which this server does not request "
                            "from its endpoint (GRPC_VLM_LOGPROBS=false)");
    }
    std::string nemotron_error;
    const std::optional<NemotronPasses> nemotron =
        nemotron_passes_for(options, format, &nemotron_error);
    if (!nemotron_error.empty()) {
        return client_error(grpc::StatusCode::INVALID_ARGUMENT, nemotron_error);
    }
    std::string doclang_prompt;
    if (options.has_doclang()) {
        std::string doclang_error;
        if (!resolve_doclang_prompt(options.doclang(), format, &doclang_prompt, &doclang_error)) {
            return client_error(grpc::StatusCode::INVALID_ARGUMENT, doclang_error);
        }
        if (!doclang_prompt.empty() && options.prompt().empty()) {
            prompt = doclang_prompt;
        }
    }
    std::optional<bool> fine_route;
    if (std::string route_error;
        !resolve_density_route(options, format, model, &fine_route, &route_error)) {
        return client_error(grpc::StatusCode::INVALID_ARGUMENT, route_error);
    }
    // The warning for a route nobody named points at density_route, so it
    // is raised only where that option is accepted: a DocLang answer.
    const bool density_router =
        format == vlmv1::RESPONSE_FORMAT_DOCLANG && has_density_router(options, model);
    const size_t concurrency =
        options.concurrency() == 0
            ? config_.concurrency
            : std::min<size_t>(config_.concurrency, options.concurrency());

    // The page pipeline: reader → jobs → workers → events → writer.
    //
    // Pages are bounded by bytes: the read loop admits a page only when it
    // fits this stream's budget and the process-wide one, and holds it
    // (reading nothing more) until it does. The job queue is therefore
    // bounded by the leases its jobs carry. The event queue is not bounded
    // on purpose: a client that uploads every page before it reads a single
    // event (gRParse does) would otherwise deadlock against a full event
    // queue. Its count is capped at two events per page for at most
    // max_pages pages, but its bytes are not: the budgets count input PNG
    // bytes only and are given back once a page is mapped, so finished
    // PageDocuments (text, tables, picture crops) pile up here for as long
    // as the client does not read. Clients must read events while they
    // upload. Bounding this queue (say, a page keeps its stream lease until
    // the writer hands its event to Write) is the follow-up once gRParse
    // reads concurrently; doing it now would deadlock gRParse.
    Budget stream_bytes(config_.max_stream_buffered_bytes);
    Channel<PageJob> jobs;
    Channel<vlmv1::ConvertPagesResponse> events;
    std::atomic<uint32_t> started{0};
    std::atomic<uint32_t> ok{0};
    std::atomic<uint32_t> page_failed{0};
    // The failed pages the endpoint never answered (unreachable, timed
    // out, an HTTP error), and what the first and the last of them reported.
    std::mutex endpoint_failure_mutex;
    uint32_t endpoint_failed = 0;
    std::string first_endpoint_failure;
    std::string last_endpoint_failure;
    // Keeps a dead endpoint from costing every page its whole schedule.
    EndpointWatch endpoint_watch(std::max(config_.retry.base, config_.retry.max));
    // Pages whose answer the model did not finish, whether they then mapped
    // or not.
    std::atomic<uint32_t> page_truncated{0};
    // Set once nobody wants this stream's answers any more: the client
    // cancelled, its deadline passed, the consumer stopped taking events,
    // the input turned out bad, or abort_on_error met a failed page.
    // Workers then skip queued pages, and every VLM call in flight is cut
    // short (it is each call's cancel probe).
    std::atomic<bool> halt{false};
    std::atomic<bool> client_gone{false};
    auto halted = [&] { return halt.load(); };

    std::thread writer([&] {
        // The writer is the one thread that asks the transport whether the
        // client is still there. IsCancelled plucks the call's completion
        // queue, which tolerates only a handful of concurrent pluckers (a
        // pluck turned away can fail a real Read), so the workers and the
        // watchdogs of their VLM calls read `halt` instead.
        auto next_check = std::chrono::steady_clock::now();
        vlmv1::ConvertPagesResponse event;
        for (;;) {
            if (cancelled != nullptr && std::chrono::steady_clock::now() >= next_check) {
                if (cancelled()) {
                    client_gone = true;
                    halt = true;
                    return;
                }
                next_check = std::chrono::steady_clock::now() + kCancelPollInterval;
            }
            const auto popped = events.pop_for(&event, kCancelPollInterval);
            if (popped == Channel<vlmv1::ConvertPagesResponse>::Popped::kClosed) {
                return;
            }
            if (popped == Channel<vlmv1::ConvertPagesResponse>::Popped::kValue &&
                !write(event)) {
                client_gone = true;  // consumer gone
                halt = true;
                return;
            }
        }
    });

    // One page through the model and the mapper. False when the page
    // emits nothing: the stream stopped while its call was in flight.
    // `endpoint` says what the page learned about the endpoint.
    auto convert_page = [&](PageJob& job, vlmv1::ConvertPagesResponse* event,
                            EndpointWatch::Outcome* endpoint) {
        mapping::PageContext page;
        page.page_no = job.image.page_no();
        page.width = job.image.width();
        page.height = job.image.height();
        // Every box is scaled to the page size, so a page sent without one
        // takes it from its PNG header; one whose header is unreadable
        // fails here instead of mapping into items with empty boxes.
        if (page.width == 0 || page.height == 0) {
            const auto size = mapping::raster_size(job.image.png());
            if (!size) {
                auto* raw = event->mutable_page_raw();
                raw->set_page_no(job.image.page_no());
                raw->set_error_code(vlmv1::PAGE_ERROR_CODE_INVALID_PAGE);
                raw->set_error("page has no width or height, and its PNG header does not "
                               "give one");
                return true;
            }
            std::tie(page.width, page.height) = *size;
        }
        // The one copy of the raster: the call reads it in place, and the
        // DocTags mapper crops pictures out of it afterwards.
        page.png = std::move(*job.image.mutable_png());
        page.crops.max_inline_bytes = config_.max_page_crop_bytes;
        page.source.set_collector("vlm-convert");
        page.source.set_model(job.model);
        page.source.set_version(GRPC_VLM_VERSION);
        job.call.png = page.png;
        job.call.cancelled = halted;
        VlmResult result;
        std::string shortfall;
        std::vector<vlmv1::PageWarning> pass_warnings;
        if (job.nemotron) {
            NemotronPassResult passed = run_nemotron_passes(
                job.call, *job.nemotron,
                [&](const std::vector<VlmCall>& calls) {
                    return run_within_slots(calls, vlm_slots_);
                });
            result = std::move(passed.result);
            shortfall = std::move(passed.shortfall);
            pass_warnings = std::move(passed.warnings);
        } else {
            result = generate(job.call);
        }
        if (result.endpoint_down) {
            *endpoint = EndpointWatch::Outcome::kDown;
            std::lock_guard<std::mutex> lock(endpoint_failure_mutex);
            last_endpoint_failure = result.error;
        } else {
            *endpoint = EndpointWatch::Outcome::kNotDown;
        }
        if (result.cancelled) {
            return false;  // cut short because nobody is waiting for it
        }
        if (result.has_logprobs) {
            // The response's mean token log-probability is a page-wide
            // statistic. It rides the source as the raw uncalibrated score
            // it is, with its kind naming the statistic and its scope, and
            // never as `confidence`: one number copied onto every item
            // would report a crisp heading and a hallucinated table as
            // equally trustworthy. Per-item confidence needs per-item token
            // spans, which the response does not carry.
            page.source.set_raw_score(result.mean_logprob);
            page.source.set_raw_score_kind("page_mean_token_logprob");
            page.source.set_raw_score_samples(result.scored_tokens);
        }
        // Generation provenance rides every item next to the collector
        // source: the model that actually answered (not only the one asked
        // for), the endpoint origin, the stop reason verbatim, and the
        // token cost. Without the stop reason a page cut off at max_tokens
        // is indistinguishable from a page that simply ended there.
        page.has_generation = true;
        // `model` is the model that answered. An endpoint that does not
        // say leaves it unset: the name asked for is already in the
        // collector source, and repeating it here would record an answer
        // under a model that may never have run (some servers answer with
        // their one model whatever name the request carries).
        page.generation.set_model(result.model);
        page.generation.set_endpoint(endpoint_origin(job.call.endpoint));
        if (!result.finish_reason.empty()) {
            page.generation.set_finish_reason(result.finish_reason);
            // Keep the provider spelling and expose the shared typed reason.
            const auto& reason = result.finish_reason;
            if (reason == "length") {
                page.generation.set_stop_reason(docv1::VLM_STOP_REASON_LENGTH);
            } else if (reason == "stop_sequence" || (reason == "stop" && result.stop_matched)) {
                // vLLM spells both endings "stop" and names the stop string
                // or token that matched beside it.
                page.generation.set_stop_reason(docv1::VLM_STOP_REASON_STOP_SEQUENCE);
            } else if (reason == "stop" || reason == "end_of_sequence") {
                page.generation.set_stop_reason(docv1::VLM_STOP_REASON_END_OF_SEQUENCE);
            } else if (reason == "content_filter") {
                page.generation.set_stop_reason(docv1::VLM_STOP_REASON_CONTENT_FILTERED);
            } else if (reason == "repetition") {
                // vLLM ends a generation that keeps repeating with
                // finish_reason "repetition" (docling #5621).
                page.generation.set_stop_reason(docv1::VLM_STOP_REASON_REPETITION);
            } else if (reason == "inference_error") {
                page.generation.set_stop_reason(docv1::VLM_STOP_REASON_INFERENCE_ERROR);
            }
        }
        // An answer the model did not finish is a short page however well
        // the part that arrived maps. It is counted here, before mapping,
        // so a cut answer that no longer parses is counted too.
        const bool truncated = result.ok && generation_cut_short(page.generation.stop_reason());
        if (truncated) {
            page_truncated++;
        }
        if (result.has_usage) {
            page.generation.set_prompt_tokens(result.prompt_tokens);
            page.generation.set_completion_tokens(result.completion_tokens);
        }
        if (!result.alternatives.empty()) {
            // The readings the model weighed and did not take, verbatim and
            // in generation order. They describe the page, not any one
            // item: nothing in the response maps a token back to the item
            // it ended up in.
            page.has_alternatives = true;
            if (!result.model.empty()) {
                page.alternatives.set_created_by(result.model);
            }
            for (const TokenAlternative& alternate : result.alternatives) {
                auto* hypothesis = page.alternatives.add_hypotheses();
                hypothesis->set_text(alternate.token);
                if (alternate.has_logprob) {
                    hypothesis->set_raw_score(alternate.logprob);
                    hypothesis->set_raw_score_kind("token_logprob");
                }
            }
        }
        // The vision route the page was read on: the endpoint's word when it
        // gave one, else the route the request sent. Neither means nobody
        // knows, and nothing is recorded.
        std::optional<vlmv1::DensityRouteUsed> density_route;
        if (result.ok && (result.fine_route || job.call.fine_route)) {
            density_route.emplace();
            const bool fine = result.fine_route ? *result.fine_route : *job.call.fine_route;
            density_route->set_route(fine ? vlmv1::DOC_LANG_DENSITY_ROUTE_FINE
                                          : vlmv1::DOC_LANG_DENSITY_ROUTE_COARSE);
            density_route->set_source(result.fine_route ? vlmv1::DENSITY_ROUTE_SOURCE_ENDPOINT
                                                        : vlmv1::DENSITY_ROUTE_SOURCE_REQUEST);
        }
        if (!result.ok) {
            auto* raw = event->mutable_page_raw();
            raw->set_page_no(page.page_no);
            raw->set_error_code(page_error_code(result.failure));
            raw->set_error(result.error);
            if (result.failure == VlmFailure::kHttpStatus) {
                // What the endpoint said, kept as it said it: the status
                // alone does not tell a refused page from a server out of
                // memory.
                auto* said = raw->mutable_endpoint_error();
                said->set_http_status(static_cast<uint32_t>(result.http_status));
                said->set_message(result.endpoint_message);
                said->set_type(result.endpoint_type);
                said->set_message_truncated(result.endpoint_message_truncated);
            }
            return true;
        }
        std::string map_error;
        docv1::Document fragment;
        std::vector<vlmv1::PageWarning> warnings = std::move(pass_warnings);
        if (mapping::map_response(job.format, result.text, page, &fragment, &map_error,
                                  &warnings)) {
            auto* document = event->mutable_page_document();
            document->set_page_no(page.page_no);
            *document->mutable_document() = std::move(fragment);
            // Items carry the generation in their source lists; a fragment
            // with no items has nowhere else to say how its answer ended.
            *document->mutable_generation() = page.generation;
            if (density_route) {
                *document->mutable_density_route() = *density_route;
            }
            // A dense page read on the coarse route is a worse page that
            // looks like any other, so a route nobody named is said aloud,
            // and so is an endpoint that took the route it was not asked
            // for.
            if (job.density_router && !density_route) {
                vlmv1::PageWarning& warning = warnings.emplace_back();
                warning.set_code(vlmv1::PAGE_WARNING_CODE_DENSITY_ROUTE_UNREPORTED);
                warning.set_message(
                    "the request named no vision route and the endpoint did not report one; an "
                    "endpoint that does not run the density router reads every page on the "
                    "coarse route (64 image tokens per tile), dense pages included");
            } else if (job.call.fine_route && result.fine_route &&
                       *job.call.fine_route != *result.fine_route) {
                vlmv1::PageWarning& warning = warnings.emplace_back();
                warning.set_code(vlmv1::PAGE_WARNING_CODE_DENSITY_ROUTE_NOT_HONORED);
                warning.set_message(
                    std::string("the request asked for the ") +
                    (*job.call.fine_route ? "fine" : "coarse") +
                    " vision route and the endpoint reported the " +
                    (*result.fine_route ? "fine" : "coarse") + " one");
            }
            // What the mapper cut to a server cap rides beside the
            // fragment, so a short table never passes for a complete one.
            // The same goes for an answer the model did not finish: the
            // stop reason in each item's source list is easy to miss, and
            // a fragment with no items has none.
            if (truncated) {
                vlmv1::PageWarning& warning = warnings.emplace_back();
                warning.set_code(vlmv1::PAGE_WARNING_CODE_GENERATION_TRUNCATED);
                warning.set_message(
                    "the model's answer ended early (finish reason \"" + result.finish_reason +
                    "\", " + std::to_string(result.completion_tokens) + " completion tokens, " +
                    "max_tokens " + std::to_string(job.call.max_tokens) +
                    "); the page holds only what the answer covered");
            }
            if (!shortfall.empty()) {
                vlmv1::PageWarning& warning = warnings.emplace_back();
                warning.set_code(vlmv1::PAGE_WARNING_CODE_NEMOTRON_PASS_INCOMPLETE);
                warning.set_message(shortfall);
            }
            for (vlmv1::PageWarning& warning : warnings) {
                *document->add_warnings() = std::move(warning);
            }
        } else {
            // The model answered but not in its declared format: keep the
            // raw text, tag the reason.
            auto* raw = event->mutable_page_raw();
            raw->set_page_no(page.page_no);
            raw->set_text(result.text);
            raw->set_error_code(vlmv1::PAGE_ERROR_CODE_UNMAPPABLE_OUTPUT);
            raw->set_error(map_error);
            // An answer cut off at max_tokens is the usual reason it no
            // longer parses; the stop reason is what tells the caller so.
            *raw->mutable_generation() = page.generation;
            if (density_route) {
                *raw->mutable_density_route() = *density_route;
            }
        }
        return true;
    };

    // The event of a page that is not tried because the endpoint is down.
    auto untried_page = [&](uint32_t page_no) {
        vlmv1::ConvertPagesResponse event;
        auto* raw = event.mutable_page_raw();
        raw->set_page_no(page_no);
        raw->set_error_code(vlmv1::PAGE_ERROR_CODE_ENDPOINT_UNREACHABLE);
        std::lock_guard<std::mutex> lock(endpoint_failure_mutex);
        raw->set_error("not tried, because the endpoint was down for the pages before (last: " +
                       last_endpoint_failure + ")");
        endpoint_failed++;
        return event;
    };

    // Counts a finished page and queues its event.
    auto push_page = [&](vlmv1::ConvertPagesResponse event) {
        const bool failed_page = event.has_page_raw();
        if (failed_page) {
            page_failed++;
        } else {
            ok++;
        }
        pages_finished++;
        events.push(std::move(event));
        if (failed_page && options.abort_on_error()) {
            // The stream fails ABORTED now whatever happens to the rest, so
            // stop paying for pages nobody will receive.
            halt = true;
        }
    };

    // Gets a page a slot and its turn at the endpoint. The slot comes first,
    // so that a page that waits for one counts neither as in flight nor as
    // having looked at the endpoint, and is given back while the page waits
    // for others to tell whether the endpoint is down.
    auto admit = [&](Lease* slot) -> EndpointWatch::Ticket {
        for (;;) {
            const EndpointWatch::Turn turn = endpoint_watch.await_turn(halted);
            if (turn == EndpointWatch::Turn::kHalted || turn == EndpointWatch::Turn::kSkip) {
                return {turn};
            }
            *slot = vlm_slots_.acquire(1, halted);
            if (!*slot) {
                return {EndpointWatch::Turn::kHalted};
            }
            const EndpointWatch::Ticket ticket = endpoint_watch.enter();
            if (ticket.admitted()) {
                return ticket;
            }
            slot->reset();
        }
    };

    std::vector<std::thread> workers;
    workers.reserve(concurrency);
    for (size_t i = 0; i < concurrency; i++) {
        workers.emplace_back([&] {
            for (;;) {
                // A fresh job per page: its budget leases and its raster
                // are given back the moment the page is done or skipped,
                // not when the next page arrives.
                PageJob job;
                if (!jobs.pop(&job)) {
                    return;
                }
                if (halted()) {
                    continue;  // nobody wants this page any more
                }
                // Every page holds one of the process's in-flight slots
                // from its VLM call until its event is queued, so all
                // streams together never have more than
                // GRPC_VLM_MAX_INFLIGHT requests open on the endpoint nor
                // more than that many answers being mapped. Mapping is the
                // expensive half for memory: a DocTags page with pictures
                // decodes its whole raster (up to 4 bytes per pixel, about
                // 160 MB at the raster pixel cap) to crop from it.
                Lease slot;
                const EndpointWatch::Ticket ticket = admit(&slot);
                if (ticket.turn == EndpointWatch::Turn::kSkip) {
                    push_page(untried_page(job.image.page_no()));
                }
                if (!ticket.admitted()) {
                    continue;  // or the stream stopped while the page waited
                }
                if (ticket.turn == EndpointWatch::Turn::kTryOnce) {
                    // One attempt is for the first call only: when that is
                    // answered the endpoint is up.
                    if (job.nemotron) {
                        job.nemotron->later_retry = job.call.retry;
                    }
                    job.call.retry.max_retries = 0;
                }
                auto endpoint_outcome = EndpointWatch::Outcome::kNoCall;
                vlmv1::ConvertPagesResponse event;
                try {
                    if (!convert_page(job, &event, &endpoint_outcome)) {
                        endpoint_watch.leave(ticket, endpoint_outcome);
                        continue;
                    }
                } catch (const std::exception& error) {
                    // A throw out of this thread would end the process; it
                    // fails this page instead.
                    event.Clear();
                    auto* raw = event.mutable_page_raw();
                    raw->set_page_no(job.image.page_no());
                    raw->set_error_code(vlmv1::PAGE_ERROR_CODE_INTERNAL);
                    raw->set_error(std::string("internal error converting the page: ") +
                                   error.what());
                }
                if (event.has_page_raw() && endpoint_failure(event.page_raw().error_code())) {
                    // One line per page the endpoint failed: the event goes
                    // to the caller, and the operator of this server needs
                    // the reason too.
                    const vlmv1::PageRaw& raw = event.page_raw();
                    std::println(stderr, "grpc-vlm-convert: page {} failed at the endpoint: {}",
                                 raw.page_no(), raw.error());
                    std::lock_guard<std::mutex> lock(endpoint_failure_mutex);
                    if (endpoint_failed++ == 0) {
                        first_endpoint_failure = raw.error();
                    }
                }
                push_page(std::move(event));
                // After the event is queued, so that the page that finds the
                // endpoint down comes before the ones that are not tried for
                // it, and before the slot goes to a page that must know.
                endpoint_watch.leave(ticket, endpoint_outcome);
                slot.reset();
            }
        });
    }

    // Read loop: pages are queued the moment they are admitted, so page 1's
    // events reach the client while later pages are still uploading.
    grpc::Status status = grpc::Status::OK;
    bool saw_input = false;
    while (!halted() && read(&request)) {
        if (request.has_options()) {
            status = client_error(grpc::StatusCode::INVALID_ARGUMENT,
                                  "ConvertOptions must not repeat on the stream");
            break;
        }
        if (request.has_pdf_chunk()) {
            // Rasterizing PDFs is the fallback path; v1 ships no
            // rasterizer — send PNG pages instead (the coordinator's CV
            // path already renders them).
            status = client_error(grpc::StatusCode::UNIMPLEMENTED,
                                  "PDF input needs a rasterizer this build does not carry; send "
                                  "PageImage PNGs instead");
            break;
        }
        if (!request.has_page_image()) {
            continue;  // payload-less message: ignore, keep the stream alive
        }
        saw_input = true;
        const vlmv1::PageImage& image = request.page_image();
        if (image.page_no() == 0) {
            status = client_error(grpc::StatusCode::INVALID_ARGUMENT,
                                  "page_no is 1-based; got 0");
            break;
        }
        // Provenance and the Document's pages map key pages as int32: a
        // larger page_no would come out negative.
        if (image.page_no() > static_cast<uint32_t>(std::numeric_limits<int32_t>::max())) {
            status = client_error(grpc::StatusCode::INVALID_ARGUMENT,
                                  "page_no above 2147483647: " + std::to_string(image.page_no()));
            break;
        }
        if (started.load() >= config_.max_pages) {
            status = client_error(grpc::StatusCode::RESOURCE_EXHAUSTED,
                                  "stream above the " + std::to_string(config_.max_pages) +
                                      " page cap");
            break;
        }
        if (image.png().size() > config_.max_page_bytes) {
            // A page above the byte cap fails alone: it is started and
            // answered with a typed PageRaw, the endpoint never sees it,
            // and the stream reads on, so one large scan does not take the
            // document's other pages down. abort_on_error still ends the
            // stream on it.
            started++;
            vlmv1::ConvertPagesResponse started_event;
            started_event.mutable_page_started()->set_page_no(image.page_no());
            events.push(std::move(started_event));
            vlmv1::ConvertPagesResponse failed_event;
            auto* raw = failed_event.mutable_page_raw();
            raw->set_page_no(image.page_no());
            raw->set_error_code(vlmv1::PAGE_ERROR_CODE_PAGE_TOO_LARGE);
            raw->set_error("page PNG of " + std::to_string(image.png().size()) +
                           " bytes is above the " + std::to_string(config_.max_page_bytes) +
                           " byte cap (GRPC_VLM_MAX_PAGE_BYTES); send a smaller raster");
            page_failed++;
            pages_finished++;
            events.push(std::move(failed_event));
            if (options.abort_on_error()) {
                halt = true;
            }
            continue;
        }
        if (!is_png(image.png())) {
            status = client_error(grpc::StatusCode::INVALID_ARGUMENT,
                                  "page bytes are not a PNG");
            break;
        }

        // Admission: the page waits here, off the queue, until its bytes
        // fit this stream's budget and then the process's. While it waits
        // nothing more is read, so the transport's flow control holds the
        // client back.
        const size_t bytes = image.png().size();
        Lease stream_lease = stream_bytes.acquire(bytes, halted);
        Lease process_lease = stream_lease ? buffered_bytes_.acquire(bytes, halted) : Lease();
        if (!process_lease) {
            break;  // the stream stopped while the page waited
        }

        started++;
        vlmv1::ConvertPagesResponse event;
        event.mutable_page_started()->set_page_no(image.page_no());
        events.push(std::move(event));

        VlmCall call{.endpoint = endpoint,
                     .model = model,
                     .prompt = prompt,
                     .stop = stop,
                     .max_tokens = max_tokens,
                     .top_logprobs = static_cast<int>(options.top_logprobs()),
                     .logprobs = config_.request_logprobs,
                     .sampling = {},
                     .png = {},
                     .timeout_seconds = static_cast<long>(config_.vlm_timeout_seconds),
                     .retry = config_.retry,
                     // The operator's key goes to the operator's endpoint
                     // only, never to one a request named.
                     .api_key = endpoint_override ? Secret() : config_.vlm_api_key,
                     .cancelled = {}};
        if (format == vlmv1::RESPONSE_FORMAT_NEMOTRON_PARSE_V3_5) {
            apply_nemotron_page_settings(&call, !options.prompt().empty());
        }
        apply_granite_docling_v2_settings(options,
                                          !options.prompt().empty() || !doclang_prompt.empty(),
                                          &call);
        call.fine_route = fine_route;
        jobs.push(PageJob{
            .image = std::move(*request.mutable_page_image()),
            .call = std::move(call),
            .format = format,
            .model = model,
            .nemotron = nemotron,
            .density_router = density_router,
            .stream_bytes = std::move(stream_lease),
            .process_bytes = std::move(process_lease),
        });
    }
    if (!status.ok()) {
        // A bad page fails the whole stream: pages already queued would be
        // paid for and thrown away, and calls in flight answer nobody.
        halt = true;
    }
    jobs.close();
    for (std::thread& worker : workers) {
        worker.join();
    }
    events.close();
    writer.join();

    if (!status.ok()) {
        return status;
    }
    if (client_gone.load() || is_cancelled()) {
        return grpc::Status(grpc::StatusCode::CANCELLED, "client cancelled the stream");
    }
    if (!saw_input) {
        return client_error(grpc::StatusCode::INVALID_ARGUMENT, "stream carried no pages");
    }
    if (options.abort_on_error() && page_failed.load() > 0) {
        failed++;
        return grpc::Status(grpc::StatusCode::ABORTED,
                            "abort_on_error set and " + std::to_string(page_failed.load()) +
                                " page(s) failed");
    }

    // The writer is joined; the trailer goes out on this thread, last.
    vlmv1::ConvertPagesResponse complete;
    auto* trailer = complete.mutable_complete();
    trailer->set_pages_started(started.load());
    trailer->set_pages_ok(ok.load());
    trailer->set_pages_failed(page_failed.load());
    trailer->set_pages_truncated(page_truncated.load());
    pages_ok += ok.load();
    pages_failed += page_failed.load();
    pages_truncated += page_truncated.load();
    if (!write(complete)) {
        // The consumer left before the trailer: nobody was told how the
        // stream ended, so it is not a converted one.
        return grpc::Status(grpc::StatusCode::CANCELLED, "client cancelled the stream");
    }
    // Every worker is joined, so the endpoint failure count is final.
    if (ok.load() == 0 && page_failed.load() > 0 && endpoint_failed == page_failed.load()) {
        // The endpoint served nothing. The page failures and the trailer
        // are already out; an OK on top of them would count a dead
        // endpoint as a conversion.
        unavailable++;
        return grpc::Status(grpc::StatusCode::UNAVAILABLE,
                            "no page converted: all " + std::to_string(page_failed.load()) +
                                " page(s) failed at the VLM endpoint (first: " +
                                first_endpoint_failure + ")");
    }
    converted++;
    return grpc::Status::OK;
}

grpc::Status VlmConvertServiceImpl::GetServiceInfo(
    grpc::ServerContext* /*context*/, const vlmv1::GetServiceInfoRequest* /*request*/,
    vlmv1::GetServiceInfoResponse* response) {
    response->set_version(GRPC_VLM_VERSION);
    // Scheme, host and port only: this RPC is unauthenticated, and
    // deployments put tokens in the endpoint's path and query.
    if (!config_.endpoint.empty()) {
        response->set_endpoint(endpoint_origin(config_.endpoint));
    }
    // Report what the configured endpoint claims to serve; with no
    // endpoint nothing claims anything.
    if (!config_.endpoint.empty()) {
        if (config_.presets.empty()) {
            for (const PresetSpec& spec : all_presets()) {
                response->add_presets(spec.preset);
            }
        } else {
            for (const std::string& name : config_.presets) {
                const PresetSpec* spec = find_preset_by_name(name);
                if (spec != nullptr) {
                    response->add_presets(spec->preset);
                } else {
                    response->add_raw_presets(name);
                }
            }
        }
    }
    for (int value = vlmv1::ResponseFormat_MIN; value <= vlmv1::ResponseFormat_MAX; value++) {
        const auto format = static_cast<vlmv1::ResponseFormat>(value);
        if (response_format_served(format)) {
            response->add_response_formats(format);
        }
    }
    response->set_concurrency(static_cast<uint32_t>(config_.concurrency));
    response->set_max_page_bytes(config_.max_page_bytes);
    response->set_max_pages(static_cast<uint32_t>(config_.max_pages));
    // Shared-shell frontend advertisement; the values are fixed for this
    // service, not configuration.
    auto* ui = response->mutable_ui();
    ui->set_title("VLM Convert");
    ui->set_path("/ui/vlm-convert");
    ui->set_description("Calls an external VLM server for document conversion");
    return grpc::Status::OK;
}

}  // namespace vlm
