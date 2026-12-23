#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <mutex>

namespace vlm {

// What one stream has learned about its VLM endpoint, so that a dead one
// does not cost every page its whole retry schedule.
//
// Pages are tried with all their retries until one finds the endpoint down.
// The next page then waits for the ones still in flight, because an endpoint
// that is busy generating one page may well refuse another. If any of them
// gets another result, the endpoint is up. If none does, it counts as down:
// pages are answered without a call, except that one page per probe interval
// makes a single attempt, so an endpoint that comes back is found again. No
// call that is in flight is ever cut short.
class EndpointWatch {
  public:
    using Clock = std::chrono::steady_clock;

    enum class Turn {
        kTry,      // Call the endpoint, with every retry.
        kTryOnce,  // Call it once, to see if it is back.
        kSkip,     // It is down: do not call it.
        kHalted,   // The stream stopped while the page waited.
    };

    enum class Outcome {
        kDown,     // It could not be reached, or it said it is not up.
        kNotDown,  // It gave any other result.
        kNoCall,   // The page never got as far as a call.
    };

    // What enter() gave a page, for its leave().
    struct Ticket {
        Turn turn = Turn::kHalted;
        uint64_t not_down_before = 0;
    };

    explicit EndpointWatch(std::chrono::milliseconds probe_interval)
        : probe_interval_(probe_interval) {}

    // A page's turn. leave() must follow kTry and kTryOnce, and only those.
    // `halted` is polled, since nothing signals it.
    Ticket enter(const std::function<bool()>& halted) {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            if (halted()) {
                return {Turn::kHalted, not_down_};
            }
            if (!failing_) {
                in_flight_++;
                return {Turn::kTry, not_down_};
            }
            if (in_flight_ == 0) {
                if (Clock::now() < next_probe_) {
                    return {Turn::kSkip, not_down_};
                }
                in_flight_++;
                return {Turn::kTryOnce, not_down_};
            }
            changed_.wait_for(lock, kPollInterval);
        }
    }

    void leave(const Ticket& ticket, Outcome outcome) {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            in_flight_--;
            if (outcome == Outcome::kNotDown) {
                not_down_++;
                failing_ = false;
            } else if (outcome == Outcome::kDown && ticket.not_down_before == not_down_) {
                // Another page's result from the same time says more: the
                // endpoint was up, and only had no room for this page.
                failing_ = true;
                next_probe_ = Clock::now() + probe_interval_;
            }
        }
        changed_.notify_all();
    }

  private:
    static constexpr auto kPollInterval = std::chrono::milliseconds(50);

    const std::chrono::milliseconds probe_interval_;
    std::mutex mutex_;
    std::condition_variable changed_;
    size_t in_flight_ = 0;
    // How many pages got a result other than that the endpoint is down.
    uint64_t not_down_ = 0;
    // The last result was that the endpoint is down.
    bool failing_ = false;
    Clock::time_point next_probe_{};
};

}  // namespace vlm
