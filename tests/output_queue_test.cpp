// What a client that does not read its converted pages costs: its own
// stream stops at its budget, other streams go on, and nothing is lost once
// it reads. ConvertPagesCore is driven directly, so that a test decides when
// a write returns; over a connection the transport takes some events first.

#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <exception>
#include <mutex>
#include <print>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "convert_harness.h"
#include "fixture.h"
#include "service/budget.h"

namespace {

constexpr int kPages = 60;

// One stream whose client takes no answer until read() is called. It does take
// the events before that, so the first answer is on its way out to it.
class UnreadStream {
  public:
    UnreadStream(vlm::VlmConvertServiceImpl& service, std::vector<vlmv1::PageImage> pages,
                 const vlmv1::ConvertOptions& options = doctags_options())
        : pages_(std::move(pages)) {
        thread_ = std::jthread([this, &service, options] {
            status_ = service.ConvertPagesCore(
                [this, options](vlmv1::ConvertPagesRequest* request) {
                    return next(options, request);
                },
                [this](const vlmv1::ConvertPagesResponse& event) { return take(event); },
                [] { return false; });
        });
    }

    ~UnreadStream() { leave(); }

    // The pages the server has asked for, and so holds or has held.
    size_t uploaded() {
        std::lock_guard<std::mutex> lock(mutex_);
        return uploaded_;
    }

    // Reads everything from now on, and gives the stream's status.
    grpc::Status read() { return go(Client::kReads); }

    // Goes away.
    grpc::Status leave() { return go(Client::kGone); }

    // After read() or leave().
    const Collected& collected() const { return out_; }
    size_t largest_answer() const { return largest_answer_; }

  private:
    enum class Client { kWaits, kReads, kGone };

    grpc::Status go(Client client) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            client_ = client;
        }
        changed_.notify_all();
        if (thread_.joinable()) {
            thread_.join();
        }
        return status_;
    }

    bool next(const vlmv1::ConvertOptions& options, vlmv1::ConvertPagesRequest* request) {
        std::lock_guard<std::mutex> lock(mutex_);
        request->Clear();
        if (!options_sent_) {
            options_sent_ = true;
            *request->mutable_options() = options;
            return true;
        }
        if (uploaded_ == pages_.size()) {
            return false;
        }
        *request->mutable_page_image() = pages_[uploaded_++];
        return true;
    }

    bool take(const vlmv1::ConvertPagesResponse& event) {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [&] {
            return client_ != Client::kWaits || event.has_page_started();
        });
        if (client_ == Client::kGone) {
            return false;
        }
        largest_answer_ = std::max(largest_answer_, event.SpaceUsedLong());
        consume(out_, event, /*upload_done=*/true);
        return true;
    }

    std::vector<vlmv1::PageImage> pages_;
    std::mutex mutex_;
    std::condition_variable changed_;
    Client client_ = Client::kWaits;
    bool options_sent_ = false;
    size_t uploaded_ = 0;
    size_t largest_answer_ = 0;
    Collected out_;
    grpc::Status status_;
    std::jthread thread_;
};

std::vector<vlmv1::PageImage> pages_with(const std::string& marker, int count) {
    std::vector<vlmv1::PageImage> pages;
    for (int number = 1; number <= count; number++) {
        pages.push_back(page(number, marker));
    }
    return pages;
}

// Waits until the endpoint has had no call for half a second.
long calls_at_rest(FakeVlm& fake) {
    long seen = -1;
    while (seen != fake.calls.load()) {
        seen = fake.calls.load();
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    return seen;
}

// Small images with large answers: what waits for the client stays within
// the stream's budget, and it all arrives once the client reads.
void verify_unread_answers_stop_their_stream(FakeVlm* fake) {
    vlm::Config config;
    config.endpoint = fake->endpoint();
    config.concurrency = 2;
    config.max_stream_buffered_bytes = 4 << 20;
    vlm::VlmConvertServiceImpl service(config);
    fake->calls = 0;

    UnreadStream client(service, pages_with("LONGTEXT", kPages));
    const long converted = calls_at_rest(*fake);
    const size_t uploaded = client.uploaded();
    require(service.buffered_bytes().in_use() == 0,
            "unread answers hold nothing of the process budget");
    const grpc::Status status = client.read();

    require(converted >= 2, "pages convert before the client reads: " +
                                std::to_string(converted));
    require(uploaded == static_cast<size_t>(converted) + 1,
            "the server holds one page that found no room and asks for no more: " +
                std::to_string(uploaded) + " of " + std::to_string(converted) + " converted");
    require(static_cast<size_t>(converted) * client.largest_answer() <=
                config.max_stream_buffered_bytes + 2 * client.largest_answer(),
            "unread answers stay within the budget: " + std::to_string(converted) + " of " +
                std::to_string(client.largest_answer()) + " bytes");
    require(status.ok() && client.collected().documents.size() == kPages &&
                client.collected().complete_last &&
                client.collected().complete.pages_ok() == kPages,
            "every page arrives once the client reads: " + status.error_message());
}

// Streams whose clients do not read do not keep another one waiting, even
// with a process budget that has room for one page at a time.
void verify_unread_answers_stop_no_other_stream(FakeVlm* fake) {
    vlm::Config config;
    config.endpoint = fake->endpoint();
    config.concurrency = 2;
    config.max_stream_buffered_bytes = 1 << 20;
    config.max_buffered_bytes = 1;
    vlm::VlmConvertServiceImpl service(config);
    fake->calls = 0;

    UnreadStream first(service, pages_with("LONGTEXT", kPages));
    UnreadStream second(service, pages_with("LONGTEXT", kPages));
    calls_at_rest(*fake);
    require(first.uploaded() < kPages && second.uploaded() < kPages, "both streams stopped");

    UnreadStream reader(service, pages_with("PAGE", 5));
    const grpc::Status status = reader.read();
    require(status.ok() && reader.collected().documents.size() == 5,
            "a client that reads is served: " + status.error_message());

    require(first.leave().error_code() == grpc::StatusCode::CANCELLED,
            "a stopped stream ends when its client goes");
    require(second.read().ok(), "and goes on when its client reads");
    require(service.buffered_bytes().in_use() == 0, "the process budget drains");
}

// Answers smaller than their images give the difference back, so a client
// that is behind by many small answers is not stopped.
void verify_small_answers_take_little(FakeVlm* fake) {
    vlm::Config config;
    config.endpoint = fake->endpoint();
    config.concurrency = 2;
    config.max_stream_buffered_bytes = 1 << 20;
    vlm::VlmConvertServiceImpl service(config);
    fake->calls = 0;

    const std::string padding(100'000, ' ');
    UnreadStream client(service, pages_with("PAGE" + padding, kPages));
    wait_until([&] { return service.pages_finished.load() == kPages; }, 60);
    require(service.pages_finished.load() == kPages,
            "pages of 6 MB with small answers all convert unread: " +
                std::to_string(service.pages_finished.load()));
    require(client.read().ok(), "and arrive");
}

// An answer keeps its share until its write has returned: one that fills the
// budget lets no other page in while it is on its way out.
void verify_an_answer_counts_until_it_is_written(FakeVlm* fake) {
    vlm::Config config;
    config.endpoint = fake->endpoint();
    config.concurrency = 2;
    config.max_stream_buffered_bytes = 100'000;
    vlm::VlmConvertServiceImpl service(config);
    fake->calls = 0;

    // The images fill the budget too, so that one page is let in at a time.
    UnreadStream client(service, pages_with("LONGTEXT" + std::string(100'000, ' '), 5));
    const long converted = calls_at_rest(*fake);
    require(converted == 1,
            "no page is let in before the write returns: " + std::to_string(converted));
    require(client.read().ok() && client.collected().documents.size() == 5,
            "and all come once it does");
}

// In a small budget every worker still has a page to work on.
void verify_a_small_budget_keeps_every_worker_busy() {
    constexpr int kWorkers = 32;
    FakeVlm fake;
    // Its own default depends on the machine, and may hold fewer calls.
    fake.server.new_task_queue = [] { return new httplib::ThreadPool(2 * kWorkers); };
    fake.start();
    vlm::Config config;
    config.endpoint = fake.endpoint();
    config.concurrency = kWorkers;
    config.max_inflight = kWorkers;
    config.max_stream_buffered_bytes = 1 << 20;
    vlm::VlmConvertServiceImpl service(config);

    UnreadStream client(service, pages_with("HOLD", 2 * kWorkers));
    wait_until([&] { return fake.holding.load() == kWorkers; }, 60);
    const int holding = fake.holding.load();
    fake.hold_released = true;
    require(holding == kWorkers, "every worker has a page: " + std::to_string(holding));
    require(client.read().ok(), "and they all convert");
}

// A lease that changes its size: past the capacity without waiting, and
// others wait until that is given back.
void verify_a_lease_can_be_resized() {
    vlm::Budget budget(100);
    vlm::Lease lease = budget.acquire(60, nullptr);
    lease.resize(10);
    require(budget.in_use() == 10, "a lease can shrink");
    vlm::Lease other = budget.try_acquire(90);
    require(static_cast<bool>(other), "what it gave back can be taken");
    lease.resize(150);
    require(budget.in_use() == 240, "a lease can grow past the capacity");
    other.reset();
    require(!budget.try_acquire(1), "nobody gets in while the budget is over");
    lease.reset();
    require(budget.in_use() == 0, "it gives back what it grew to");
    lease.resize(5);
    require(budget.in_use() == 0, "an empty lease stays empty");
}

}  // namespace

int main() {
    FakeVlm fake;
    fake.start();
    try {
        verify_a_lease_can_be_resized();
        verify_unread_answers_stop_their_stream(&fake);
        verify_unread_answers_stop_no_other_stream(&fake);
        verify_small_answers_take_little(&fake);
        verify_an_answer_counts_until_it_is_written(&fake);
        verify_a_small_budget_keeps_every_worker_busy();
    } catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        fake.stop();
        return 1;
    }
    fake.stop();
    return 0;
}
