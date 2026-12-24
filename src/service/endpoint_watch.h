#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <utility>

#include "vlm_client.h"

namespace vlm {

// The attempts that every stream of this process makes at one endpoint. An
// endpoint that answers one stream is up, also for a stream it has no room
// for.
struct EndpointActivity {
    std::mutex mutex;
    // The attempts in flight. They are numbered in the order they start.
    std::set<uint64_t> running;
    uint64_t next_attempt = 0;
    // Attempts that found the endpoint up.
    uint64_t answers = 0;
    // Since the endpoint was last seen up: the quickest refusal, a refused
    // connection too, and the longest that an attempt with a connection was
    // held before it was refused or cut.
    std::optional<std::chrono::steady_clock::duration> quickest_refusal;
    std::chrono::steady_clock::duration longest_held{};
};

// One activity per endpoint, for as long as a stream uses it.
class EndpointActivities {
  public:
    std::shared_ptr<EndpointActivity> of(const std::string& endpoint) {
        std::lock_guard<std::mutex> lock(mutex_);
        std::erase_if(known_, [](const auto& entry) { return entry.second.expired(); });
        std::shared_ptr<EndpointActivity> activity = known_[endpoint].lock();
        if (!activity) {
            activity = std::make_shared<EndpointActivity>();
            known_[endpoint] = activity;
        }
        return activity;
    }

  private:
    std::mutex mutex_;
    std::map<std::string, std::weak_ptr<EndpointActivity>> known_;
};

// Tells one stream when to stop repeating the whole retry schedule against a
// dead endpoint.
//
// Every page calls the endpoint. Once a call has found it down after all its
// retries, the others make no more retries while it is down, so each costs
// one refused attempt. The first sign that it is up, of any stream, brings
// the retries back.
//
// An endpoint with no room refuses calls just as a dead one does, and what
// tells them apart is the attempt it is working on. So no call gives up while
// an attempt older than its own is still in flight, and when that one gets an
// answer, the calls that failed beside it are forgotten.
//
// Not every attempt that is worked on gets an answer: its caller cuts it when
// the page's time is up, or a proxy in between says 504. What gives it away is
// that it was held far longer than a refusal takes, and that is as good as an
// answer. The quick refusal may come before it or after it. When this is
// wrong, the calls make all their retries, as if there were no watch; the
// other mistake would lose pages.
//
// An attempt that found no connection was not worked on, however long that
// took. It is still a refusal, and a quick one shows that a slow 504 was work:
// a busy endpoint may refuse the connection itself.
//
// A stream that has had a 200 waits kPatience times as long: its pages would
// be missing from a document that otherwise converted, and an endpoint that
// was up is likely to be restarting. That is a time, so it takes kPatience
// failed calls that began one after the other. Calls that ran side by side,
// pages or the crops of one page, waited through the same stretch of it and
// count as one.
class EndpointWatch {
  public:
    static constexpr size_t kPatience = 4;
    // An attempt was worked on when it was held for more than this many times
    // the quickest refusal, and this much more.
    static constexpr int kWorkedOnFactor = 10;
    static constexpr std::chrono::seconds kWorkedOnMargin{1};

    using Clock = std::chrono::steady_clock;

    explicit EndpointWatch(std::shared_ptr<EndpointActivity> activity)
        : activity_(std::move(activity)) {}

    // One call, from its first attempt to its result. Used by one thread.
    class Call {
      public:
        explicit Call(EndpointWatch& watch) : watch_(watch) {
            std::lock_guard<std::mutex> lock(watch_.activity_->mutex);
            answers_before_ = watch_.activity_->answers;
            round_ = watch_.round_;
        }

        ~Call() {
            std::lock_guard<std::mutex> lock(watch_.activity_->mutex);
            leave();
        }

        Call(const Call&) = delete;
        Call& operator=(const Call&) = delete;

        void attempt_started(Clock::time_point now = Clock::now()) {
            std::lock_guard<std::mutex> lock(watch_.activity_->mutex);
            leave();
            attempt_ = watch_.activity_->next_attempt++;
            started_ = now;
            watch_.activity_->running.insert(*attempt_);
        }

        // Whether a call whose attempt found the endpoint down should leave
        // it at that.
        bool attempt_ended(EndpointSign sign, Clock::time_point now = Clock::now()) {
            EndpointActivity& activity = *watch_.activity_;
            std::lock_guard<std::mutex> lock(activity.mutex);
            const bool started = attempt_.has_value();
            const bool oldest = started && *activity.running.begin() == *attempt_;
            leave();
            if (sign == EndpointSign::kUp || sign == EndpointSign::kAnswered) {
                activity.answers++;
                activity.quickest_refusal.reset();
                activity.longest_held = {};
                watch_.answered_ = watch_.answered_ || sign == EndpointSign::kAnswered;
            } else if (started) {
                watch_.no_answer(now - started_, sign);
            }
            return says_down(sign) && oldest && watch_.is_down();
        }

        // The call found the endpoint down and has no retries left.
        void failed() {
            EndpointActivity& activity = *watch_.activity_;
            std::lock_guard<std::mutex> lock(activity.mutex);
            watch_.forget_failures_before_an_answer();
            // An answer since the call began means that the endpoint was up,
            // and only had no room for it.
            if (answers_before_ == activity.answers && round_ == watch_.round_) {
                watch_.round_++;
                watch_.failures_++;
            }
        }

      private:
        void leave() {
            if (attempt_) {
                watch_.activity_->running.erase(*attempt_);
                attempt_.reset();
            }
        }

        EndpointWatch& watch_;
        uint64_t answers_before_ = 0;
        uint64_t round_ = 0;
        std::optional<uint64_t> attempt_;
        Clock::time_point started_;
    };

  private:
    // The callers of these hold the activity's mutex.

    // An attempt took this long and got no answer.
    void no_answer(Clock::duration time, EndpointSign sign) {
        EndpointActivity& activity = *activity_;
        if (sign != EndpointSign::kNoConnection) {
            activity.longest_held = std::max(activity.longest_held, time);
        }
        if (says_down(sign)) {
            activity.quickest_refusal =
                std::min(activity.quickest_refusal.value_or(time), time);
        }
        const Clock::duration refusal = activity.quickest_refusal.value_or(Clock::duration{});
        if (activity.longest_held > kWorkedOnFactor * refusal + kWorkedOnMargin) {
            activity.answers++;
            activity.quickest_refusal.reset();
            activity.longest_held = {};
        }
    }

    bool is_down() {
        forget_failures_before_an_answer();
        return failures_ >= (answered_ ? kPatience : 1);
    }

    void forget_failures_before_an_answer() {
        if (seen_answers_ != activity_->answers) {
            seen_answers_ = activity_->answers;
            failures_ = 0;
        }
    }

    const std::shared_ptr<EndpointActivity> activity_;
    // The rest is guarded by the activity's mutex.
    bool answered_ = false;
    uint64_t seen_answers_ = 0;
    // Failed calls since the endpoint was last seen up, of those that began
    // after the one counted before them had ended.
    size_t failures_ = 0;
    // Failed calls ever counted; a call remembers how many there were when it
    // began.
    uint64_t round_ = 0;
};

}  // namespace vlm
