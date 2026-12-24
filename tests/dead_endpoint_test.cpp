// A stream against a VLM endpoint that is down, end to end over gRPC
// loopback: its first pages find that out, the rest make one attempt each,
// and an endpoint that is busy, refuses one page or comes back is not taken
// for a dead one.

#include <chrono>
#include <exception>
#include <optional>
#include <print>
#include <string>
#include <thread>
#include <vector>

#include "convert_harness.h"
#include "fixture.h"
#include "service/endpoint_watch.h"
#include "vlm_client.h"

namespace {

using vlm::EndpointWatch;

vlm::Config config_for(const std::string& endpoint, size_t concurrency) {
    vlm::Config config;
    config.endpoint = endpoint;
    config.concurrency = concurrency;
    config.retry.max_retries = 3;
    return config;
}

std::vector<vlmv1::PageImage> ten_pages(const std::string& marker) {
    std::vector<vlmv1::PageImage> all;
    for (int i = 1; i <= 10; i++) {
        all.push_back(page(i, marker + std::to_string(i)));
    }
    return all;
}

// The first pages find a dead endpoint; the rest make one attempt each, so
// that a long document does not repeat every page's retries.
void verify_dead_endpoint_is_found_once(FakeVlm* fake) {
    TestServer server(config_for(fake->endpoint(), 2));
    fake->calls = 0;
    Collected out = convert(server.channel, doctags_options(), ten_pages("FAIL"));
    require(out.status.error_code() == grpc::StatusCode::UNAVAILABLE &&
                out.status.error_message().contains("HTTP 503"),
            "a dead endpoint ends the stream UNAVAILABLE: " + out.status.error_message());
    // A third page may start between the ends of the first two.
    require(fake->calls.load() >= 2 * 4 + 8 && fake->calls.load() <= 3 * 4 + 7,
            "only the first pages were tried again: " + std::to_string(fake->calls.load()));
    require(out.raws.size() == 10 && out.got_complete && out.complete_last &&
                out.complete.pages_started() == 10 && out.complete.pages_failed() == 10,
            "every page is answered and counted");
    require(server.service->unavailable.load() == 1 && server.service->converted.load() == 0,
            "the stream counts as unavailable");

    // abort_on_error keeps its own meaning.
    vlmv1::ConvertOptions abort = doctags_options();
    abort.set_abort_on_error(true);
    out = convert(server.channel, abort, ten_pages("FAIL"));
    require(out.status.error_code() == grpc::StatusCode::ABORTED,
            "abort_on_error still ends ABORTED: " + out.status.error_message());
    server.stop();

    // Nothing listening is the same as a 503. With the retries of every
    // page this would take 10 * 1.5 s.
    vlm::Config config = config_for("http://127.0.0.1:1", 1);
    vlm::set_retry_backoff_base_ms(500);
    config.retry.max = std::chrono::milliseconds(500);
    TestServer unreachable(config);
    const auto started = std::chrono::steady_clock::now();
    out = convert(unreachable.channel, doctags_options(), ten_pages("PAGE"));
    vlm::set_retry_backoff_base_ms(0);
    require(out.status.error_code() == grpc::StatusCode::UNAVAILABLE && out.raws.size() == 10 &&
                std::chrono::steady_clock::now() - started < std::chrono::seconds(8),
            "an unreachable endpoint is found once too: " + out.status.error_message());
    unreachable.stop();
}

// A page that the endpoint always refuses costs only itself, wherever it is
// and however few pages go out at once.
void verify_a_bad_page_costs_only_itself(FakeVlm* fake) {
    struct Case {
        size_t concurrency;
        std::vector<int> bad;
    };
    for (const Case& c : {Case{1, {1}}, Case{1, {5}}, Case{2, {1, 2}}, Case{1, {3, 4, 5}}}) {
        TestServer server(config_for(fake->endpoint(), c.concurrency));
        std::vector<vlmv1::PageImage> pages = ten_pages("PAGE");
        for (const int number : c.bad) {
            pages[static_cast<size_t>(number) - 1] = page(number, "FAIL");
        }
        const Collected out = convert(server.channel, doctags_options(), pages);
        require(out.status.ok() && out.raws.size() == c.bad.size() &&
                    out.documents.size() == 10 - c.bad.size(),
                "the other pages convert: " + std::to_string(out.documents.size()));
        server.stop();
    }
}

// A page with any other result says that the endpoint is up, so the pages
// after it are all tried. A connection that was made and lost is one.
void verify_any_other_result_keeps_the_stream_going(FakeVlm* fake) {
    TestServer server(config_for(fake->endpoint(), 1));
    for (const char* first : {"DROP1", "REFUSE1", "RAWTEXT1", "GARBAGE1"}) {
        std::vector<vlmv1::PageImage> pages = ten_pages("PAGE");
        pages[0] = page(1, first);
        const Collected out = convert(server.channel, doctags_options(), pages);
        require(out.status.ok() && out.raws.size() == 1 && out.documents.size() == 9,
                std::string("nine pages convert after ") + first + ": " +
                    std::to_string(out.documents.size()));
    }
    server.stop();
}

// An endpoint that generates one page may refuse another. The page in
// flight is not cut, and the pages after it are tried.
void verify_a_busy_endpoint_is_not_dead() {
    FakeVlm fake;
    fake.start();
    // Pages 2 and 3 take longer to fail than an answer takes.
    vlm::set_retry_backoff_base_ms(50);
    TestServer server(config_for(fake.endpoint(), 2));
    std::vector<vlmv1::PageImage> pages = ten_pages("PAGE");
    pages[0] = page(1, "HOLD1");
    pages[1] = page(2, "FAIL2");
    pages[2] = page(3, "FAIL3");
    std::jthread release([&] {
        // Page 1 is held long after page 2 has made all its attempts.
        wait_until([&] { return fake.calls.load() >= 5; });
        std::this_thread::sleep_for(std::chrono::seconds(1));
        fake.hold_released = true;
    });
    const Collected out = convert(server.channel, doctags_options(), pages);
    require(out.status.ok() && out.documents.size() == 8 && out.raws.size() == 2,
            "all pages but the two refused ones convert: " +
                std::to_string(out.documents.size()) + ", " + out.status.error_message());
    require(fake.held_disconnects.load() == 0, "the page in flight was not cut");
    release.join();
    server.stop();
    fake.stop();
    vlm::set_retry_backoff_base_ms(0);
}

// An endpoint that has no room for one stream because it works for another
// is up. The second stream's first page uses up its retries, and the pages
// after it must keep theirs.
void verify_an_endpoint_busy_with_another_stream_is_not_dead() {
    FakeVlm fake;
    fake.capacity = 1;
    fake.start();
    vlm::set_retry_backoff_base_ms(50);
    vlm::Config config = config_for(fake.endpoint(), 1);
    config.retry.max_retries = 5;
    config.retry.max = std::chrono::milliseconds(500);
    TestServer server(config);
    std::jthread other([&] {
        const Collected out = convert(server.channel, doctags_options(), {page(1, "HOLD")});
        require(out.documents.size() == 1, "the page that kept the endpoint busy converts");
    });
    wait_until([&] { return fake.holding.load() == 1; });
    std::this_thread::sleep_for(EndpointWatch::kOlder + std::chrono::milliseconds(100));
    std::jthread release([&] {
        // The page of the other stream, page 1 with all its attempts, and
        // two attempts of page 2.
        wait_until([&] { return fake.calls.load() >= 1 + 6 + 2; });
        fake.hold_released = true;
    });
    const Collected out = convert(server.channel, doctags_options(), ten_pages("PAGE"));
    release.join();
    other.join();
    require(out.status.ok() && out.documents.size() == 9 && out.raws.size() == 1,
            "only the page that found no room fails: " + std::to_string(out.documents.size()) +
                ", " + out.status.error_message());
    server.stop();
    fake.stop();
    vlm::set_retry_backoff_base_ms(0);
}

// A client that keeps its side open gets an answer for every page, and an
// endpoint that comes back is found again by the next page.
void verify_open_stream_and_recovery(FakeVlm* fake) {
    TestServer server(config_for(fake->endpoint(), 1));
    auto stub = vlmv1::VlmConvertService::NewStub(server.channel);
    grpc::ClientContext context;
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(20));
    auto stream = stub->ConvertPages(&context);
    vlmv1::ConvertPagesRequest request;
    *request.mutable_options() = doctags_options();
    stream->Write(request);
    Collected out;
    vlmv1::ConvertPagesResponse event;
    // The attempts that one more page costs.
    const auto attempts = [&](int number, const char* marker) {
        fake->calls = 0;
        request.Clear();
        *request.mutable_page_image() = page(number, marker);
        require(stream->Write(request), "the stream takes a page");
        while (out.raws.size() + out.documents.size() < static_cast<size_t>(number) &&
               stream->Read(&event)) {
            consume(out, event, /*upload_done=*/false);
        }
        require(out.raws.size() + out.documents.size() == static_cast<size_t>(number),
                "a page is answered while the client may send more");
        return fake->calls.load();
    };
    require(attempts(1, "FAIL") == 4, "the first page makes all its attempts");
    require(attempts(2, "FAIL") == 1, "the next one makes one");
    require(attempts(3, "PAGE") == 1 && out.documents.size() == 1, "the endpoint is back");
    // Pages would now be missing from a document, so it takes four in a row.
    for (int number = 4; number < 8; number++) {
        require(attempts(number, "FAIL") == 4, "a stream with an answer is patient");
    }
    require(attempts(8, "FAIL") == 1, "but not for ever");
    require(attempts(9, "PAGE") == 1 && attempts(10, "FAIL") == 4, "and it is up again");
    stream->WritesDone();
    while (stream->Read(&event)) {
        consume(out, event, /*upload_done=*/true);
    }
    require(stream->Finish().ok() && out.documents.size() == 2 && out.complete.pages_failed() == 8,
            "the pages after the endpoint came back convert");
    server.stop();
}

// The watch on its own, where the order of events is exact.
void verify_endpoint_watch() {
    using std::chrono::milliseconds;
    const auto start = EndpointWatch::Clock::now();
    vlm::EndpointActivities activities;
    {
        EndpointWatch watch(activities.of("a"), 2);
        const auto first = watch.begin(start);
        const auto second = watch.begin(start + milliseconds(10));
        watch.end(second, true);
        require(!watch.is_down(), "one of two pages is not enough");
        watch.end(first, true);
        require(watch.is_down(), "calls that started together count, in any order");
        const auto third = watch.begin(start);
        watch.end(third, std::nullopt);
        require(watch.is_down(), "a cancelled call says nothing");
        watch.end(watch.begin(start), false);
        require(!watch.is_down(), "any other result says that it is up");
    }
    {
        EndpointWatch watch(activities.of("a"), 1);
        EndpointWatch other(activities.of("a"), 1);
        EndpointWatch elsewhere(activities.of("b"), 1);
        const auto older = other.begin(start);
        const auto refused = watch.begin(start + EndpointWatch::kOlder);
        watch.end(refused, true);
        require(!watch.is_down(), "the endpoint may be busy with an older call");
        const auto during = watch.begin(start);
        other.end(older, false);
        watch.end(during, true);
        require(!watch.is_down(), "it answered another stream during the call");
        watch.end(watch.begin(start), true);
        elsewhere.end(elsewhere.begin(start), false);
        require(watch.is_down(), "another endpoint's answer says nothing");
        other.end(other.begin(start), false);
        require(!watch.is_down(), "another stream's answer brings the retries back");
    }
}

}  // namespace

int main() {
    // Retries without a pause: the attempts are what most of this counts.
    vlm::set_retry_backoff_base_ms(0);
    FakeVlm fake;
    fake.start();
    try {
        verify_endpoint_watch();
        verify_dead_endpoint_is_found_once(&fake);
        verify_a_bad_page_costs_only_itself(&fake);
        verify_any_other_result_keeps_the_stream_going(&fake);
        verify_a_busy_endpoint_is_not_dead();
        verify_an_endpoint_busy_with_another_stream_is_not_dead();
        verify_open_stream_and_recovery(&fake);
    } catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        fake.stop();
        return 1;
    }
    fake.stop();
    return 0;
}
