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
        kWait,     // It may be down: a page in flight will tell.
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

        // The page may call the endpoint, and must leave().
        bool admitted() const { return turn == Turn::kTry || turn == Turn::kTryOnce; }
    };

    explicit EndpointWatch(std::chrono::milliseconds probe_interval)
        : probe_interval_(probe_interval) {}

    // Waits while a page in flight may still tell whether the endpoint is
    // down, and returns what the page can do then. It takes no part in the
    // watch yet, so it can still wait for a slot to call with. `halted` is
    // polled, since nothing signals it.
    Turn await_turn(const std::function<bool()>& halted) {
        std::unique_lock<std::mutex> lock(mutex_);
        for (;;) {
            if (halted()) {
                return Turn::kHalted;
            }
            const Turn turn = turn_now();
            if (turn != Turn::kWait) {
                return turn;
            }
            changed_.wait_for(lock, kPollInterval);
        }
    }

    // Admits a page that is ready to call, unless what is known by now says
    // that it should not. Never waits.
    Ticket enter() {
        std::lock_guard<std::mutex> lock(mutex_);
        const Ticket ticket{turn_now(), not_down_};
        if (ticket.admitted()) {
            in_flight_++;
        }
        return ticket;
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
    Turn turn_now() const {
        if (!failing_) {
            return Turn::kTry;
        }
        if (in_flight_ > 0) {
            return Turn::kWait;
        }
        return Clock::now() < next_probe_ ? Turn::kSkip : Turn::kTryOnce;
    }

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
