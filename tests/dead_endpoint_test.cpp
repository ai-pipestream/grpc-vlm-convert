// A stream against a VLM endpoint that is down, end to end over gRPC
// loopback: its first pages find that out, the rest make one attempt each,
// and an endpoint that is busy, refuses one page or comes back is not taken
// for a dead one.

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <deque>
#include <exception>
#include <optional>
#include <print>
#include <stop_token>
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
    // The second page is on its way when the first has made all its attempts,
    // and a page refused while an older attempt is in flight tries once more.
    require(fake->calls.load() >= 4 + 9 && fake->calls.load() < 30,
            "only the first pages were tried again: " + std::to_string(fake->calls.load()));
    require(out.raws.size() == 10 && out.got_complete && out.complete_last &&
                out.complete.pages_started() == 10 && out.complete.pages_failed() == 10,
            "every page is answered and counted");
    require(server.service->unavailable.load() == 1 && server.service->converted.load() == 0,
            "the stream counts as unavailable");

    // One page at a time, the count is exact.
    TestServer single(config_for(fake->endpoint(), 1));
    fake->calls = 0;
    convert(single.channel, doctags_options(), ten_pages("FAIL"));
    require(fake->calls.load() == 4 + 9,
            "only the first page was tried again: " + std::to_string(fake->calls.load()));
    single.stop();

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

// An endpoint with room for one page works on page 1 and refuses the others.
// Pages 2 to 4 use up their retries meanwhile. The page in flight is not cut,
// and the pages after them keep their retries.
void verify_a_busy_endpoint_is_not_dead() {
    FakeVlm fake;
    fake.capacity = 1;
    fake.hold_first = true;
    fake.start();
    vlm::set_retry_backoff_base_ms(50);
    TestServer server(config_for(fake.endpoint(), 2));
    std::vector<vlmv1::PageImage> pages = ten_pages("PAGE");
    pages[0] = page(1, "HOLD1");
    std::jthread release([&] {
        // Three pages with all their attempts, and one of the page after them.
        wait_until([&] { return fake.refused.load() >= 3 * 4 + 1; });
        fake.hold_released = true;
    });
    const Collected out = convert(server.channel, doctags_options(), pages);
    release.join();
    require(out.status.ok() && out.documents.size() == 7 && out.raws.size() == 3,
            "only the pages that found no room fail: " + std::to_string(out.documents.size()) +
                ", " + out.status.error_message());
    require(fake.held_disconnects.load() == 0, "the page in flight was not cut");
    server.stop();
    fake.stop();
    vlm::set_retry_backoff_base_ms(0);
}

// The page that a busy endpoint works on never ends, so its call is cut when
// its budget runs out. The endpoint takes a moment to notice and refuses the
// others until then. They must not be given up in that moment.
void verify_a_busy_endpoint_is_not_dead_when_its_page_never_ends() {
    FakeVlm fake;
    fake.capacity = 1;
    fake.start();
    vlm::set_retry_backoff_base_ms(50);
    vlm::Config config = config_for(fake.endpoint(), 2);
    config.vlm_timeout_seconds = 2;
    config.retry.max_retries = 5;
    config.retry.max = std::chrono::milliseconds(500);
    TestServer server(config);
    std::vector<vlmv1::PageImage> pages = ten_pages("PAGE");
    pages[0] = page(1, "HOLDSLOW1");
    const Collected out = convert(server.channel, doctags_options(), pages);
    require(fake.held_disconnects.load() == 1, "page 1 is cut");
    // Page 1, and the one that made all its attempts beside it.
    require(out.status.ok() && out.raws.size() <= 2 && out.documents.size() >= 8,
            "the pages after the one that never ended convert: " +
                std::to_string(out.documents.size()));
    server.stop();
    fake.stop();
    vlm::set_retry_backoff_base_ms(0);
}

// The same behind a proxy that gives up on a page sooner than its budget: the
// page gets 504, and the endpoint has no room for a moment more. A 504 that
// took so long is a sign that the endpoint works, not that it is down.
void verify_a_busy_endpoint_is_not_dead_behind_a_proxy() {
    FakeVlm fake;
    fake.capacity = 1;
    fake.hold_limit_ms = 2500;
    fake.works_on_ms = 400;
    fake.start();
    vlm::set_retry_backoff_base_ms(50);
    vlm::Config config = config_for(fake.endpoint(), 1);
    config.vlm_timeout_seconds = 3;
    config.retry.max_retries = 5;
    config.retry.max = std::chrono::milliseconds(500);
    TestServer server(config);
    std::vector<vlmv1::PageImage> pages = ten_pages("PAGE");
    pages[0] = page(1, "HOLD");
    const Collected out = convert(server.channel, doctags_options(), pages);
    require(out.status.ok() && out.documents.size() == 9 &&
                out.raws.at(0).error().contains("HTTP 504"),
            "the pages after the one that got 504 convert: " +
                std::to_string(out.documents.size()));
    server.stop();
    fake.stop();
    vlm::set_retry_backoff_base_ms(0);
}

// The way to a fake endpoint that takes one connection at a time. Its port is
// closed while the endpoint works or has no room, so that a new connection is
// refused, as by a service whose only server is not ready.
class OneAtATime {
  public:
    explicit OneAtATime(FakeVlm& fake) : fake_(fake) {
        open();
        thread_ = std::jthread([this](const std::stop_token& stop) { run(stop); });
    }

    ~OneAtATime() {
        thread_.request_stop();
        thread_.join();
        close(listener_);
    }

    OneAtATime(const OneAtATime&) = delete;
    OneAtATime& operator=(const OneAtATime&) = delete;

    std::string endpoint() const { return "http://127.0.0.1:" + std::to_string(port_); }

  private:
    static sockaddr_in loopback(int port) {
        sockaddr_in address{};
        address.sin_family = AF_INET;
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        address.sin_port = htons(static_cast<uint16_t>(port));
        return address;
    }

    // Listens on a free port the first time, and on the same one after that.
    void open() {
        listener_ = socket(AF_INET, SOCK_STREAM, 0);
        const int on = 1;
        setsockopt(listener_, SOL_SOCKET, SO_REUSEADDR, &on, sizeof(on));
        sockaddr_in address = loopback(port_);
        socklen_t size = sizeof(address);
        require(bind(listener_, reinterpret_cast<sockaddr*>(&address), size) == 0 &&
                    listen(listener_, 1) == 0 &&
                    getsockname(listener_, reinterpret_cast<sockaddr*>(&address), &size) == 0,
                "the way to the endpoint opens");
        port_ = ntohs(address.sin_port);
    }

    static bool readable(int fd) {
        pollfd waiting{.fd = fd, .events = POLLIN, .revents = 0};
        return poll(&waiting, 1, 10) == 1;
    }

    static bool send_all(int to, const std::string& bytes) {
        return send(to, bytes.data(), bytes.size(), MSG_NOSIGNAL) ==
               static_cast<ssize_t>(bytes.size());
    }

    void run(const std::stop_token& stop) {
        while (!stop.stop_requested()) {
            if (!readable(listener_)) {
                continue;
            }
            const int client = accept(listener_, nullptr, nullptr);
            close(listener_);
            const std::string reply = exchange(stop, client);
            // The port is open again before a page's caller knows that there
            // is room, and after a moment when there is none.
            const auto closed_until = fake_.no_room_until.load();
            const bool room = std::chrono::steady_clock::now() >= closed_until;
            if (room) {
                open();
            }
            send_all(client, reply);
            close(client);
            if (!room) {
                std::this_thread::sleep_until(closed_until);
                open();
            }
        }
    }

    // Passes the request on, and returns the reply once it is complete.
    std::string exchange(const std::stop_token& stop, int client) {
        const int server = socket(AF_INET, SOCK_STREAM, 0);
        const sockaddr_in address = loopback(fake_.port);
        std::string reply;
        bool open = connect(server, reinterpret_cast<const sockaddr*>(&address),
                            sizeof(address)) == 0;
        std::array<char, 16384> bytes;
        while (open && !stop.stop_requested()) {
            if (readable(client)) {
                const ssize_t got = recv(client, bytes.data(), bytes.size(), 0);
                open = got > 0 && send_all(server, std::string(bytes.data(), got));
            }
            while (open && readable(server)) {
                const ssize_t got = recv(server, bytes.data(), bytes.size(), 0);
                open = got > 0;
                reply.append(bytes.data(), open ? got : 0);
            }
        }
        close(server);
        return reply;
    }

    FakeVlm& fake_;
    int listener_ = -1;
    int port_ = 0;
    std::jthread thread_;
};

// An endpoint that does not even take a connection while it is busy. The
// refused connections are the only quick refusals, and show that the 504 for
// the page that never ends came after work.
void verify_a_busy_endpoint_that_refuses_connections_is_not_dead() {
    FakeVlm fake;
    fake.hold_limit_ms = 2500;
    // Longer than what is left of page 1's budget after its 504.
    fake.works_on_ms = 1000;
    fake.start();
    OneAtATime way(fake);
    vlm::set_retry_backoff_base_ms(50);
    vlm::Config config = config_for(way.endpoint(), 1);
    config.vlm_timeout_seconds = 3;
    config.retry.max_retries = 5;
    config.retry.max = std::chrono::milliseconds(500);
    TestServer server(config);
    std::vector<vlmv1::PageImage> pages = ten_pages("PAGE");
    pages[0] = page(1, "HOLD");
    const Collected out = convert(server.channel, doctags_options(), pages);
    require(out.status.ok() && out.documents.size() == 9 && out.raws.size() == 1,
            "the pages after the one that got 504 convert: " +
                std::to_string(out.documents.size()) + ", " + out.status.error_message());
    require(fake.refused.load() == 0, "it refused connections, not requests");
    server.stop();
    vlm::set_retry_backoff_base_ms(0);
}

// An endpoint that has no room for one stream because it works for another
// is up. The second stream's first pages use up their retries, and the pages
// after them must keep theirs.
void verify_an_endpoint_busy_with_another_stream_is_not_dead(size_t concurrency) {
    FakeVlm fake;
    fake.capacity = 1;
    fake.start();
    vlm::set_retry_backoff_base_ms(50);
    vlm::Config config = config_for(fake.endpoint(), concurrency);
    config.retry.max_retries = 5;
    config.retry.max = std::chrono::milliseconds(500);
    TestServer server(config);
    std::jthread other([&] {
        const Collected out = convert(server.channel, doctags_options(), {page(1, "HOLD")});
        require(out.documents.size() == 1, "the page that kept the endpoint busy converts");
    });
    require(wait_until([&] { return fake.holding.load() == 1; }), "the other page is held");
    std::jthread release([&] {
        // The page of the other stream, the first pages with all their
        // attempts, and two more of each page after them.
        wait_until([&] { return fake.calls.load() >= static_cast<long>(1 + concurrency * 8); });
        fake.hold_released = true;
    });
    const Collected out = convert(server.channel, doctags_options(), ten_pages("PAGE"));
    release.join();
    other.join();
    require(out.status.ok() && out.raws.size() == concurrency &&
                out.documents.size() == 10 - concurrency,
            "only the pages that found no room fail: " + std::to_string(out.documents.size()) +
                ", " + out.status.error_message());
    server.stop();
    fake.stop();
    vlm::set_retry_backoff_base_ms(0);
}

// A page that one endpoint works on says nothing about another endpoint.
void verify_a_busy_endpoint_does_not_hide_a_dead_one() {
    FakeVlm busy;
    busy.start();
    FakeVlm dead;
    dead.fail_all = true;
    dead.start();
    vlm::Config config = config_for(busy.endpoint(), 1);
    config.allow_endpoint_override = true;
    TestServer server(config);
    std::jthread other([&] {
        const Collected out = convert(server.channel, doctags_options(), {page(1, "HOLD")});
        require(out.documents.size() == 1, "the held page converts");
    });
    require(wait_until([&] { return busy.holding.load() == 1; }), "the page is held");
    vlmv1::ConvertOptions options = doctags_options();
    options.set_endpoint(dead.endpoint());
    const Collected out = convert(server.channel, options, ten_pages("PAGE"));
    busy.hold_released = true;
    other.join();
    require(out.raws.size() == 10 && dead.calls.load() == 4 + 9,
            "only the first page was tried again: " + std::to_string(dead.calls.load()));
    server.stop();
    busy.stop();
    dead.stop();
}

// An endpoint that was found dead comes back with room for one page. While
// it works on that one, the pages it refuses have their retries again. The
// one whose attempt began just before may be refused first, and is lost.
void verify_an_endpoint_that_comes_back_busy() {
    FakeVlm fake;
    fake.capacity = 1;
    fake.start();
    vlm::set_retry_backoff_base_ms(50);
    vlm::Config config = config_for(fake.endpoint(), 2);
    config.retry.max_retries = 5;
    TestServer server(config);
    std::vector<vlmv1::PageImage> pages = ten_pages("PAGE");
    pages[0] = page(1, "FAIL");
    pages[1] = page(2, "FAIL");
    pages[2] = page(3, "HOLD");
    std::jthread release([&] {
        wait_until([&] { return fake.holding.load() == 1; });
        const long before = fake.calls.load();
        wait_until([&] { return fake.calls.load() >= before + 3; });
        fake.hold_released = true;
    });
    const Collected out = convert(server.channel, doctags_options(), pages);
    release.join();
    require(out.status.ok() && out.documents.size() >= 7 && out.raws.size() <= 3,
            "the pages refused while it works on another convert: " +
                std::to_string(out.documents.size()));
    server.stop();
    fake.stop();
    vlm::set_retry_backoff_base_ms(0);
}

// A call that the end of its budget cuts short says nothing by itself, and
// does not hide what the endpoint said before.
void verify_a_page_out_of_time_does_not_hide_a_dead_endpoint() {
    {
        // A proxy that takes its time to say 504, or here 503.
        FakeVlm fake;
        fake.fail_after_ms = 800;
        fake.start();
        vlm::Config config = config_for(fake.endpoint(), 1);
        config.vlm_timeout_seconds = 2;
        TestServer server(config);
        std::vector<vlmv1::PageImage> pages = ten_pages("FAIL");
        pages.resize(4);
        const Collected out = convert(server.channel, doctags_options(), pages);
        require(out.status.error_code() == grpc::StatusCode::UNAVAILABLE && out.raws.size() == 4 &&
                    out.raws[0].error().contains("budget") &&
                    out.raws[0].error().contains("HTTP 503"),
                "page 1 runs out of time and says why: " + out.raws.at(0).error());
        require(fake.calls.load() <= 3 + 3,
                "the pages after it make one attempt: " + std::to_string(fake.calls.load()));
        server.stop();
        fake.stop();
    }
    {
        // Page 1 is never answered and the others are refused. The endpoint
        // may be busy with page 1, and is not when the next pages fail too.
        FakeVlm fake;
        fake.start();
        vlm::set_retry_backoff_base_ms(50);
        vlm::Config config = config_for(fake.endpoint(), 2);
        config.vlm_timeout_seconds = 3;
        config.retry.max_retries = 5;
        config.retry.max = std::chrono::milliseconds(500);
        TestServer server(config);
        std::vector<vlmv1::PageImage> pages = ten_pages("FAIL");
        pages[0] = page(1, "HOLD");
        const Collected out = convert(server.channel, doctags_options(), pages);
        require(out.status.error_code() == grpc::StatusCode::UNAVAILABLE && out.raws.size() == 10,
                "nothing converts: " + out.status.error_message());
        // Pages 2 to 6 with all their attempts, and one each of the others;
        // two of those in flight together may cost a few more.
        require(fake.calls.load() <= 1 + 5 * 6 + 4 + 6,
                "the retries end soon after page 1: " + std::to_string(fake.calls.load()));
        server.stop();
        fake.stop();
        vlm::set_retry_backoff_base_ms(0);
    }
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
    using vlm::EndpointSign;
    using Call = EndpointWatch::Call;
    vlm::EndpointActivities activities;
    // One attempt, and whether the call should leave it at that.
    const auto attempt = [](Call& call, EndpointSign sign) {
        call.attempt_started();
        return call.attempt_ended(sign);
    };
    // One that the endpoint holds for this many seconds.
    const auto held = [](Call& call, EndpointSign sign, double seconds) {
        const EndpointWatch::Clock::time_point start{};
        call.attempt_started(start);
        return call.attempt_ended(
            sign, start + std::chrono::milliseconds(static_cast<long>(seconds * 1000)));
    };
    const auto fail = [&](EndpointWatch& watch) {
        Call call(watch);
        attempt(call, EndpointSign::kDown);
        call.failed();
    };
    // A call that fails after one attempt held for this many seconds.
    const auto fail_after = [&](EndpointWatch& watch, double seconds) {
        Call call(watch);
        held(call, EndpointSign::kDown, seconds);
        call.failed();
    };
    const auto down = [&](EndpointWatch& watch) {
        Call call(watch);
        return attempt(call, EndpointSign::kDown);
    };
    {
        EndpointWatch watch(activities.of("a"));
        require(!down(watch), "one refusal is not enough");
        fail(watch);
        require(down(watch), "a call that is out of retries is");
        Call other(watch);
        require(!held(other, EndpointSign::kNothing, 0.9) && down(watch),
                "an attempt that was cut short says nothing");
        held(other, EndpointSign::kNothing, 1.1);
        require(!down(watch), "one that was held far longer than a refusal says it is up");
        fail(watch);
        require(down(watch), "and then it was down again");
        require(!attempt(other, EndpointSign::kUp) && !down(watch), "any reply says it is up");
        fail(watch);
        require(down(watch), "a stream without a 200 stays impatient");
        attempt(other, EndpointSign::kAnswered);
        for (int i = 0; i < 3; i++) {
            fail(watch);
        }
        require(!down(watch), "one with a 200 is patient");
        fail(watch);
        require(down(watch), "but not for ever");
    }
    {
        // A page that the model never finishes, behind a proxy that says 504
        // for it, while the endpoint refuses the other pages at once.
        EndpointWatch watch(activities.of("a"));
        Call stuck(watch);
        attempt(stuck, EndpointSign::kAnswered);
        for (int i = 0; i < 4; i++) {
            fail(watch);
        }
        require(down(watch), "down, as far as the refusals say");
        require(!held(stuck, EndpointSign::kDown, 120) && !down(watch),
                "a 504 that took 120 s says that the endpoint worked");
        fail(watch);
        require(!down(watch), "the stream is patient again");
        for (int i = 0; i < 3; i++) {
            fail(watch);
        }
        require(down(watch), "one 504 counts once");
    }
    {
        // The slow one first: nothing tells it from a dead proxy until the
        // endpoint refuses another page at once.
        EndpointWatch watch(activities.of("a"));
        fail_after(watch, 60);
        {
            Call next(watch);
            require(held(next, EndpointSign::kDown, 60), "a proxy that has nothing behind it");
            require(!held(next, EndpointSign::kNothing, 50) &&
                        held(next, EndpointSign::kDown, 60),
                    "an attempt cut before the usual refusal says nothing");
        }
        require(!down(watch), "a quick refusal shows that the slow ones were worked on");
        fail(watch);
        require(down(watch), "and that counts once");
    }
    {
        // The same behind a proxy: it says 502 at once while the server shuts
        // down, and 504 after a while once its host is gone. The first slow
        // one looks like work, and after it only slow ones count.
        EndpointWatch watch(activities.of("a"));
        Call page(watch);
        held(page, EndpointSign::kDown, 0);
        held(page, EndpointSign::kDown, 10);
        fail_after(watch, 10);
        for (int i = 0; i < 3; i++) {
            Call next(watch);
            require(held(next, EndpointSign::kDown, 10), "a proxy that only says 504 is dead");
        }
    }
    {
        // A server that is shut down refuses connections at once, and later
        // its host is gone too and a connection times out.
        EndpointWatch watch(activities.of("a"));
        Call page(watch);
        held(page, EndpointSign::kNoConnection, 0);
        page.failed();
        Call next(watch);
        for (int i = 0; i < 3; i++) {
            require(held(next, EndpointSign::kNoConnection, 10),
                    "a connect that times out was not worked on");
        }
    }
    {
        // A busy endpoint that refuses connections while it works on a page
        // that gets 504 in the end. The refusals come before that or after it.
        EndpointWatch watch(activities.of("a"));
        Call page(watch);
        held(page, EndpointSign::kNoConnection, 0);
        page.failed();
        require(down(watch), "down, as far as the refusals say");
        Call stuck(watch);
        require(!held(stuck, EndpointSign::kDown, 120), "the 504 shows that it worked");
        stuck.failed();
        require(!down(watch), "and the calls that failed beside it are forgotten");
        fail(watch);
        require(down(watch), "once");
    }
    {
        EndpointWatch watch(activities.of("a"));
        fail_after(watch, 120);
        Call next(watch);
        require(held(next, EndpointSign::kDown, 120), "a slow 504 alone says nothing");
        require(held(next, EndpointSign::kNoConnection, 13),
                "nor with a connect that is not much quicker");
        require(!held(next, EndpointSign::kNoConnection, 0),
                "a connection refused at once shows that it was work");
    }
    {
        // How long an attempt was held before the last reply does not matter.
        EndpointWatch watch(activities.of("a"));
        Call page(watch);
        held(page, EndpointSign::kDown, 60);
        attempt(page, EndpointSign::kUp);
        fail(watch);
        require(down(watch), "the slow refusal was before the reply");
    }
    {
        // Refusals of a dead proxy that take 3 to 9 s, in any order.
        EndpointWatch watch(activities.of("a"));
        for (const double seconds : {9.0, 3.0, 6.0, 9.0}) {
            Call call(watch);
            held(call, EndpointSign::kDown, seconds);
            call.failed();
        }
        Call next(watch);
        require(held(next, EndpointSign::kDown, 9), "slow refusals alone are not work");
    }
    {
        // How quickly it refused before the last reply does not matter.
        EndpointWatch watch(activities.of("a"));
        Call page(watch);
        attempt(page, EndpointSign::kDown);
        attempt(page, EndpointSign::kUp);
        fail_after(watch, 60);
        require(held(page, EndpointSign::kDown, 60), "a slow proxy after a quick one");
    }
    {
        // Eight calls side by side wait through the same time, so a stream
        // with a 200 needs four such rounds.
        EndpointWatch watch(activities.of("a"));
        {
            Call page(watch);
            attempt(page, EndpointSign::kAnswered);
        }
        for (int round = 0; round < 4; round++) {
            require(!down(watch), "patient after rounds: " + std::to_string(round));
            std::deque<Call> crops;
            for (int i = 0; i < 8; i++) {
                attempt(crops.emplace_back(watch), EndpointSign::kDown);
            }
            for (Call& crop : crops) {
                crop.failed();
            }
        }
        require(down(watch), "down after four rounds");
    }
    {
        EndpointWatch watch(activities.of("a"));
        EndpointWatch other(activities.of("a"));
        EndpointWatch elsewhere(activities.of("b"));
        Call busy(other);
        busy.attempt_started();
        fail(watch);
        require(!down(watch), "the endpoint may be working on another call");
        {
            Call during(watch);
            attempt(during, EndpointSign::kDown);
            busy.attempt_ended(EndpointSign::kAnswered);
            during.failed();
        }
        require(!down(watch), "it answered another stream during the call");
        busy.attempt_started();
        fail(watch);
        busy.attempt_ended(EndpointSign::kDown);
        require(down(watch), "the other call was refused too");
        busy.attempt_started();
        require(!down(watch), "it may be back, and busy with an older attempt");
        busy.attempt_ended(EndpointSign::kDown);
        require(down(watch), "it was not");
        Call(elsewhere).attempt_ended(EndpointSign::kAnswered);
        require(down(watch), "another endpoint's answer says nothing");
        attempt(busy, EndpointSign::kAnswered);
        require(!down(watch), "another stream's answer brings the retries back");
    }
    {
        // A call that ends by an exception leaves no attempt behind.
        EndpointWatch watch(activities.of("a"));
        Call(watch).attempt_started();
        fail(watch);
        require(down(watch), "nothing is in flight");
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
        verify_a_busy_endpoint_is_not_dead_when_its_page_never_ends();
        verify_a_busy_endpoint_is_not_dead_behind_a_proxy();
        verify_a_busy_endpoint_that_refuses_connections_is_not_dead();
        verify_an_endpoint_busy_with_another_stream_is_not_dead(1);
        verify_an_endpoint_busy_with_another_stream_is_not_dead(2);
        verify_a_busy_endpoint_does_not_hide_a_dead_one();
        verify_an_endpoint_that_comes_back_busy();
        verify_a_page_out_of_time_does_not_hide_a_dead_endpoint();
        verify_open_stream_and_recovery(&fake);
    } catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        fake.stop();
        return 1;
    }
    fake.stop();
    return 0;
}
