// A stream against a VLM endpoint that is down, end to end over gRPC
// loopback: its first pages find that out, the rest is answered without a
// call, and an endpoint that is busy or comes back is not taken for a dead
// one.

#include <atomic>
#include <chrono>
#include <exception>
#include <functional>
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

// The first pages find a dead endpoint; the rest are answered without a
// call, so that a long document does not repeat every page's retries.
void verify_dead_endpoint_is_found_once(FakeVlm* fake) {
    TestServer server(config_for(fake->endpoint(), 2));
    fake->calls = 0;
    Collected out = convert(server.channel, doctags_options(), ten_pages("FAIL"));
    require(out.status.error_code() == grpc::StatusCode::UNAVAILABLE &&
                out.status.error_message().contains("HTTP 503"),
            "a dead endpoint ends the stream UNAVAILABLE: " + out.status.error_message());
    require(fake->calls.load() <= 2 * 4,
            "only the first pages reached the endpoint: " + std::to_string(fake->calls.load()));
    require(out.raws.size() == 10 && out.got_complete && out.complete_last &&
                out.complete.pages_started() == 10 && out.complete.pages_failed() == 10,
            "every page is answered and counted");
    require(out.raws.back().error_code() == vlmv1::PAGE_ERROR_CODE_ENDPOINT_UNREACHABLE &&
                out.raws.back().error().contains("not tried") &&
                out.raws.back().error().contains("HTTP 503"),
            "a page that was not tried says so: " + out.raws.back().error());
    require(server.service->unavailable.load() == 1 && server.service->converted.load() == 0,
            "the stream counts as unavailable");

    // abort_on_error keeps its own meaning.
    vlmv1::ConvertOptions abort = doctags_options();
    abort.set_abort_on_error(true);
    out = convert(server.channel, abort, ten_pages("FAIL"));
    require(out.status.error_code() == grpc::StatusCode::ABORTED,
            "abort_on_error still ends ABORTED: " + out.status.error_message());
    server.stop();

    // Nothing listening is the same as a 503.
    TestServer unreachable(config_for("http://127.0.0.1:1", 2));
    out = convert(unreachable.channel, doctags_options(), ten_pages("PAGE"));
    require(out.status.error_code() == grpc::StatusCode::UNAVAILABLE && out.raws.size() == 10 &&
                out.raws.back().error().contains("not tried"),
            "an unreachable endpoint is found once too: " + out.status.error_message());
    unreachable.stop();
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

// A client that keeps its side open gets an answer for every page, and an
// endpoint that comes back is found again.
void verify_open_stream_and_recovery(FakeVlm* fake) {
    vlm::Config config = config_for(fake->endpoint(), 1);
    config.retry.base = std::chrono::milliseconds(1);
    config.retry.max = std::chrono::milliseconds(200);
    TestServer server(config);
    auto stub = vlmv1::VlmConvertService::NewStub(server.channel);
    grpc::ClientContext context;
    context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(20));
    auto stream = stub->ConvertPages(&context);
    vlmv1::ConvertPagesRequest request;
    *request.mutable_options() = doctags_options();
    stream->Write(request);
    const auto send = [&](const vlmv1::PageImage& image) {
        request.Clear();
        *request.mutable_page_image() = image;
        require(stream->Write(request), "the stream takes a page");
    };
    Collected out;
    vlmv1::ConvertPagesResponse event;
    const auto read_until = [&](size_t answers) {
        while (out.raws.size() + out.documents.size() < answers && stream->Read(&event)) {
            consume(out, event, /*upload_done=*/false);
        }
        require(out.raws.size() + out.documents.size() == answers,
                std::to_string(answers) + " pages are answered while the client may send more");
    };
    fake->calls = 0;
    send(page(1, "FAIL1"));
    send(page(2, "FAIL2"));
    read_until(2);
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    send(page(3, "FAIL3"));
    read_until(3);
    require(fake->calls.load() == 4 + 1, "a page that looks again makes one attempt: " +
                                             std::to_string(fake->calls.load()));
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    send(page(4, "PAGE4"));
    send(page(5, "PAGE5"));
    read_until(5);
    stream->WritesDone();
    while (stream->Read(&event)) {
        consume(out, event, /*upload_done=*/true);
    }
    require(stream->Finish().ok() && out.documents.size() == 2 && out.complete.pages_failed() == 3,
            "the pages after the endpoint came back convert");
    server.stop();
}

// Pages that wait for an in-flight slot learn what the page before them
// found: they are not on their way to the endpoint yet.
void verify_pages_that_wait_for_a_slot_are_not_tried(FakeVlm* fake) {
    vlm::Config config = config_for(fake->endpoint(), 4);
    config.max_inflight = 1;
    TestServer server(config);
    std::vector<vlmv1::PageImage> pages = ten_pages("FAIL");
    fake->calls = 0;
    Collected out = convert(server.channel, doctags_options(), pages);
    require(fake->calls.load() == 4 && out.raws.size() == 10,
            "one page finds the endpoint down for all: " + std::to_string(fake->calls.load()));

    // Any one page may be the first to get the slot. The endpoint goes down
    // after its answer.
    std::atomic<bool> answered{false};
    FakeVlm dies;
    dies.start();
    config.endpoint = dies.endpoint();
    TestServer second(config);
    dies.set_on_request([&] { dies.fail_all = answered.exchange(true); });
    out = convert(second.channel, doctags_options(), ten_pages("PAGE"));
    require(dies.calls.load() == 1 + 4 && out.documents.size() == 1 && out.raws.size() == 9,
            "one page finds the endpoint down after an answer: " +
                std::to_string(dies.calls.load()));
    second.stop();
    dies.stop();
    server.stop();
}

// The watch on its own, where the order of events is exact.
EndpointWatch::Ticket enter(EndpointWatch& watch, const std::function<bool()>& halted) {
    for (;;) {
        const EndpointWatch::Turn turn = watch.await_turn(halted);
        if (turn == EndpointWatch::Turn::kHalted || turn == EndpointWatch::Turn::kSkip) {
            return {turn};
        }
        const EndpointWatch::Ticket ticket = watch.enter();
        if (ticket.admitted()) {
            return ticket;
        }
    }
}

void verify_endpoint_watch() {
    using Turn = EndpointWatch::Turn;
    using Outcome = EndpointWatch::Outcome;
    const auto running = [] { return false; };
    const auto stopped = [] { return true; };
    {
        EndpointWatch watch(std::chrono::hours(1));
        const auto first = enter(watch, running);
        const auto second = enter(watch, running);
        require(first.turn == Turn::kTry && second.turn == Turn::kTry, "the first pages are tried");
        watch.leave(first, Outcome::kDown);
        // Waits for the second page, which finds the endpoint up.
        EndpointWatch::Ticket third;
        std::jthread waiter([&] { third = enter(watch, running); });
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        watch.leave(second, Outcome::kNotDown);
        waiter.join();
        require(third.turn == Turn::kTry, "a page in flight can show that the endpoint is up");
        const auto fourth = enter(watch, running);
        watch.leave(third, Outcome::kNotDown);
        watch.leave(fourth, Outcome::kDown);
        const auto fifth = enter(watch, running);
        require(fifth.turn == Turn::kTry, "a result from the same time says the endpoint was up");
        watch.leave(fifth, Outcome::kDown);
        require(enter(watch, running).turn == Turn::kSkip, "then it goes down");
        require(enter(watch, stopped).turn == Turn::kHalted, "a stopped stream tries nothing");
    }
    {
        EndpointWatch watch(std::chrono::milliseconds(0));
        const auto first = enter(watch, running);
        const auto second = enter(watch, running);
        watch.leave(first, Outcome::kDown);
        watch.leave(second, Outcome::kNoCall);
        const auto probe = enter(watch, running);
        require(probe.turn == Turn::kTryOnce, "one page looks if the endpoint is back");
        watch.leave(probe, Outcome::kNotDown);
        require(enter(watch, running).turn == Turn::kTry, "and then all are tried again");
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
        verify_pages_that_wait_for_a_slot_are_not_tried(&fake);
        verify_any_other_result_keeps_the_stream_going(&fake);
        verify_a_busy_endpoint_is_not_dead();
        verify_open_stream_and_recovery(&fake);
    } catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        fake.stop();
        return 1;
    }
    fake.stop();
    return 0;
}
