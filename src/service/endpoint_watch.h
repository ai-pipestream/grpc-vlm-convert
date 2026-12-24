#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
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
// Every page calls the endpoint. Once enough calls in a row have found it
// down after all their retries, the others make no more retries while it is
// down, so each costs one refused attempt. The first sign that it is up, of
// any stream, brings the retries back.
//
// An endpoint with no room refuses calls just as a dead one does, and what
// tells them apart is the attempt it is working on. So a failed call counts
// only when every attempt that was in flight as it failed is over and none
// of them found the endpoint up, and no call gives up while an attempt older
// than its own is still in flight.
//
// Enough is one call per page the stream converts at once. A stream that has
// had a 200 waits kPatience times as long: its pages would be missing from a
// document that otherwise converted, and an endpoint that was up is likely
// to be restarting.
class EndpointWatch {
  public:
    static constexpr size_t kPatience = 4;

    EndpointWatch(std::shared_ptr<EndpointActivity> activity, size_t pages_at_once)
        : activity_(std::move(activity)), wave_(pages_at_once) {}

    // One call, from its first attempt to its result. Used by one thread.
    class Call {
      public:
        explicit Call(EndpointWatch& watch) : watch_(watch) {
            std::lock_guard<std::mutex> lock(watch_.activity_->mutex);
            answers_before_ = watch_.activity_->answers;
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
            watch_.activity_->running.insert(*attempt_);
        }

        // Whether a call whose attempt found the endpoint down should leave
        // it at that.
        bool attempt_ended(EndpointSign sign) {
            EndpointActivity& activity = *watch_.activity_;
            std::lock_guard<std::mutex> lock(activity.mutex);
            const bool oldest = attempt_ && *activity.running.begin() == *attempt_;
            leave();
            if (sign == EndpointSign::kUp || sign == EndpointSign::kAnswered) {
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
            if (answers_before_ == activity.answers) {
                watch_.unsettled_.push_back(activity.next_attempt);
            }  // else it was up, and only had no room for this call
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
        std::optional<uint64_t> attempt_;
    };

  private:
    // The callers of these hold the activity's mutex.
    bool is_down() {
        forget_failures_before_an_answer();
        const std::set<uint64_t>& running = activity_->running;
        while (!unsettled_.empty() &&
               (running.empty() || *running.begin() >= unsettled_.front())) {
            unsettled_.pop_front();
            failures_++;
        }
        return failures_ >= (answered_ ? kPatience : 1) * wave_;
    }

    void forget_failures_before_an_answer() {
        if (seen_answers_ != activity_->answers) {
            seen_answers_ = activity_->answers;
            failures_ = 0;
            unsettled_.clear();
        }
    }

    const std::shared_ptr<EndpointActivity> activity_;
    const size_t wave_;
    // The rest is guarded by the activity's mutex.
    bool answered_ = false;
    uint64_t seen_answers_ = 0;
    // Failed calls since the endpoint was last seen up: those that count,
    // and for each other one the first attempt that started after it.
    size_t failures_ = 0;
    std::deque<uint64_t> unsettled_;
};

}  // namespace vlm
