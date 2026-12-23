// A stream against a VLM endpoint that is down, end to end over gRPC
// loopback: it stops after its first pages instead of paying every page's
// retries, and one page the endpoint answers keeps it going.

#include <exception>
#include <print>
#include <string>
#include <vector>

#include "convert_harness.h"
#include "fixture.h"
#include "vlm_client.h"

namespace {

// A dead endpoint is found out by the first pages, one per worker: the rest
// of a long document must not repeat every page's retries against it. One
// page the endpoint answers, in any way, turns that off.
void verify_dead_endpoint_stops_the_stream(FakeVlm* fake) {
    const auto pages = [](const std::string& marker) {
        std::vector<vlmv1::PageImage> all;
        for (int i = 1; i <= 10; i++) {
            all.push_back(page(i, marker + std::to_string(i)));
        }
        return all;
    };
    vlm::Config config;
    config.endpoint = fake->endpoint();
    config.concurrency = 2;
    config.retry.max_retries = 3;
    TestServer server(config);

    fake->calls = 0;
    Collected out = convert(server.channel, doctags_options(), pages("FAIL"));
    require(out.status.error_code() == grpc::StatusCode::UNAVAILABLE &&
                out.status.error_message().contains("is down") &&
                out.status.error_message().contains("HTTP 503"),
            "a dead endpoint ends the stream UNAVAILABLE: " + out.status.error_message());
    // Two pages settle it; the other worker's next page may have started.
    require(out.raws.size() >= 2 && out.raws.size() <= 3, "only the first pages were paid for: " +
                                                              std::to_string(out.raws.size()));
    require(fake->calls.load() <= 3 * 4, "and only their attempts reached the endpoint: " +
                                             std::to_string(fake->calls.load()));
    require(out.got_complete && out.complete_last && out.complete.pages_ok() == 0 &&
                out.complete.pages_failed() == out.raws.size(),
            "the trailer counts the pages that were tried");
    require(server.service->unavailable.load() == 1 && server.service->converted.load() == 0,
            "the stream counts as unavailable");

    // A page that was refused, or answered in the wrong format, reached a
    // model: the 503s beside it fail their own pages only.
    for (const char* answered : {"PAGE1", "REFUSE1", "RAWTEXT1", "GARBAGE1"}) {
        std::vector<vlmv1::PageImage> mixed = pages("FAIL");
        mixed[0] = page(1, answered);
        // Page 1 is answered before any page can fail all its attempts.
        vlm::Config one = config;
        one.concurrency = 1;
        TestServer single(one);
        out = convert(single.channel, doctags_options(), mixed);
        require(out.got_complete && out.complete.pages_started() == 10 &&
                    out.documents.size() + out.raws.size() == 10,
                std::string("every page is tried after ") + answered);
        single.stop();
    }

    // abort_on_error keeps its own meaning.
    vlmv1::ConvertOptions abort = doctags_options();
    abort.set_abort_on_error(true);
    out = convert(server.channel, abort, pages("FAIL"));
    require(out.status.error_code() == grpc::StatusCode::ABORTED,
            "abort_on_error still ends ABORTED: " + out.status.error_message());
    server.stop();

    // Nothing listening is the same as a 503.
    config.endpoint = "http://127.0.0.1:1";
    TestServer unreachable(config);
    out = convert(unreachable.channel, doctags_options(), pages("PAGE"));
    require(out.status.error_code() == grpc::StatusCode::UNAVAILABLE && out.raws.size() <= 3,
            "an unreachable endpoint stops the stream too: " + out.status.error_message());
    unreachable.stop();
}

}  // namespace

int main() {
    // Retries without a pause: the attempts are what this test counts.
    vlm::set_retry_backoff_base_ms(0);
    FakeVlm fake;
    fake.start();
    try {
        verify_dead_endpoint_stops_the_stream(&fake);
    } catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        fake.stop();
        return 1;
    }
    fake.stop();
    return 0;
}
