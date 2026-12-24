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
    // The longest that the endpoint took to refuse an attempt.
    std::chrono::steady_clock::duration longest_refusal{};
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
// An attempt that its caller cuts short got no answer. When the endpoint had
// it for longer than it has ever taken to refuse one, it was working on it,
// which is as good as an answer. A shorter one says nothing.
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

        void attempt_started() {
            std::lock_guard<std::mutex> lock(watch_.activity_->mutex);
            leave();
            attempt_ = watch_.activity_->next_attempt++;
            started_ = std::chrono::steady_clock::now();
            watch_.activity_->running.insert(*attempt_);
        }

        // Whether a call whose attempt found the endpoint down should leave
        // it at that.
        bool attempt_ended(EndpointSign sign) {
            EndpointActivity& activity = *watch_.activity_;
            std::lock_guard<std::mutex> lock(activity.mutex);
            const bool oldest = attempt_ && *activity.running.begin() == *attempt_;
            const bool started = attempt_.has_value();
            leave();
            const auto took = std::chrono::steady_clock::now() - started_;
            if (sign == EndpointSign::kDown) {
                activity.longest_refusal = std::max(activity.longest_refusal, took);
            }
            if (sign == EndpointSign::kUp || sign == EndpointSign::kAnswered ||
                (sign == EndpointSign::kNothing && started && took > activity.longest_refusal)) {
                activity.answers++;
                watch_.answered_ = watch_.answered_ || sign == EndpointSign::kAnswered;
            }
            return sign == EndpointSign::kDown && oldest && watch_.is_down();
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
        std::chrono::steady_clock::time_point started_;
    };

  private:
    // The callers of these hold the activity's mutex.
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
