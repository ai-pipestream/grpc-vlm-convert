#pragma once

#include <chrono>
#include <optional>
#include <string_view>

namespace vlm {

// When a VLM call is tried again, and how often. The defaults wait about
// 45 seconds in total, so a page outlives a restart of the endpoint; the
// call's own budget (VlmCall::timeout_seconds) still bounds all of it.
struct RetryPolicy {
    // Attempts after the first one.
    int max_retries = 8;
    // The wait before the first retry; it doubles for each one after that.
    std::chrono::milliseconds base{500};
    // The longest the doubling goes. An endpoint's Retry-After may be
    // longer.
    std::chrono::milliseconds max{10000};
};

// The wait before retry number `retry` (1-based) when the endpoint named
// none: base, 2 * base, 4 * base, ... up to max.
std::chrono::milliseconds backoff_delay(const RetryPolicy& policy, int retry);

// How long a reply's Retry-After header asks the caller to wait: a number
// of seconds, or an HTTP date (the IMF-fixdate form). `date` is the reply's
// own Date header; a date is measured against it, so a difference between
// the two machines' clocks does not matter, and against `now` when it does
// not parse. A date in the past is zero. nullopt when the header is absent
// or is neither.
std::optional<std::chrono::seconds> retry_after_delay(std::string_view retry_after,
                                                      std::string_view date,
                                                      std::chrono::system_clock::time_point now);

}  // namespace vlm
