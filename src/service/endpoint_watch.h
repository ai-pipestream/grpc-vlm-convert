#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <utility>

namespace vlm {

// The calls that every stream of this process makes to one endpoint. An
// endpoint that answers one stream is up, also for a stream it has no room
// for.
struct EndpointActivity {
    using Clock = std::chrono::steady_clock;

    std::mutex mutex;
    // The calls in flight, by number, and when each started.
    std::map<uint64_t, Clock::time_point> running;
    uint64_t next_call = 0;
    // Calls that ended in anything but the endpoint being down.
    uint64_t answers = 0;
};

// One activity per endpoint, for as long as a stream uses it.
class EndpointActivities {
  public:
    std::shared_ptr<EndpointActivity> of(const std::string& origin) {
        std::lock_guard<std::mutex> lock(mutex_);
        std::erase_if(known_, [](const auto& entry) { return entry.second.expired(); });
        std::shared_ptr<EndpointActivity> activity = known_[origin].lock();
        if (!activity) {
            activity = std::make_shared<EndpointActivity>();
            known_[origin] = activity;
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
// down, so each costs one refused attempt. The first other result, of any
// stream, brings the retries back.
//
// Enough is one call per page the stream converts at once. A stream that has
// had an answer waits kPatience times as long: its pages would be missing
// from a document that otherwise converted, and an endpoint that was up is
// likely to be restarting.
class EndpointWatch {
  public:
    using Clock = EndpointActivity::Clock;

    static constexpr size_t kPatience = 4;
    // How much longer than a failed call another one must have been in
    // flight to be taken for one that the endpoint is working on. Calls that
    // fail together also start together.
    static constexpr auto kOlder = std::chrono::seconds(1);

    struct Call {
        uint64_t number = 0;
        uint64_t answers_before = 0;
    };

    EndpointWatch(std::shared_ptr<EndpointActivity> activity, size_t pages_at_once)
        : activity_(std::move(activity)), wave_(pages_at_once) {}

    Call begin(Clock::time_point now = Clock::now()) {
        std::lock_guard<std::mutex> lock(activity_->mutex);
        const Call call{activity_->next_call++, activity_->answers};
        activity_->running.emplace(call.number, now);
        return call;
    }

    // `down` is empty for a call that says nothing about the endpoint, such
    // as one that was cancelled.
    void end(const Call& call, std::optional<bool> down) {
        std::lock_guard<std::mutex> lock(activity_->mutex);
        const auto ended = activity_->running.extract(call.number);
        if (!down) {
            return;
        }
        if (!*down) {
            activity_->answers++;
            answered_ = true;
            return;
        }
        forget_failures_before_an_answer();
        if (call.answers_before != activity_->answers) {
            return;  // It was up, and only had no room for this call.
        }
        if (!activity_->running.empty() &&
            activity_->running.begin()->second + kOlder <= ended.mapped()) {
            return;  // It may be busy with the older one.
        }
        failures_++;
    }

    // Whether a call that has just found the endpoint down should leave it at
    // that.
    bool is_down() {
        std::lock_guard<std::mutex> lock(activity_->mutex);
        forget_failures_before_an_answer();
        return failures_ >= (answered_ ? kPatience : 1) * wave_;
    }

  private:
    void forget_failures_before_an_answer() {
        if (seen_answers_ != activity_->answers) {
            seen_answers_ = activity_->answers;
            failures_ = 0;
        }
    }

    const std::shared_ptr<EndpointActivity> activity_;
    const size_t wave_;
    // The rest is guarded by the activity's mutex.
    bool answered_ = false;
    uint64_t seen_answers_ = 0;
    // Calls since the last answer that found the endpoint down.
    size_t failures_ = 0;
};

}  // namespace vlm
