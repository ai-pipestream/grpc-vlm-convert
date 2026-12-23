#include "retry_policy.h"

#include <algorithm>
#include <charconv>
#include <locale>
#include <sstream>
#include <string>
#include <system_error>

namespace vlm {

namespace {

// Longer than any call's budget; it keeps the arithmetic from overflowing.
constexpr std::chrono::seconds kLongestDelay = std::chrono::hours(24 * 365);

std::string_view without_blanks(std::string_view text) {
    const size_t first = text.find_first_not_of(" \t");
    if (first == std::string_view::npos) {
        return {};
    }
    return text.substr(first, text.find_last_not_of(" \t") - first + 1);
}

std::optional<std::chrono::sys_seconds> http_date(std::string_view text) {
    std::istringstream in{std::string(without_blanks(text))};
    in.imbue(std::locale::classic());
    std::chrono::sys_seconds when;
    in >> std::chrono::parse("%a, %d %b %Y %H:%M:%S GMT", when);
    if (in.fail() || in.peek() != std::istringstream::traits_type::eof()) {
        return std::nullopt;
    }
    return when;
}

}  // namespace

std::chrono::milliseconds backoff_delay(const RetryPolicy& policy, int retry) {
    std::chrono::milliseconds delay = std::min(policy.base, policy.max);
    for (int i = 1; i < retry && delay < policy.max; i++) {
        delay = std::min(delay * 2, policy.max);
        if (delay.count() == 0) {
            break;
        }
    }
    return delay;
}

std::optional<std::chrono::seconds> retry_after_delay(std::string_view retry_after,
                                                      std::string_view date,
                                                      std::chrono::system_clock::time_point now) {
    const std::string_view text = without_blanks(retry_after);
    if (text.empty()) {
        return std::nullopt;
    }
    if (text.find_first_not_of("0123456789") == std::string_view::npos) {
        long long seconds = 0;
        const auto [end, failure] =
            std::from_chars(text.data(), text.data() + text.size(), seconds);
        if (failure == std::errc::result_out_of_range) {
            return kLongestDelay;
        }
        return std::chrono::seconds(
            std::min<long long>(seconds, std::chrono::seconds(kLongestDelay).count()));
    }
    const auto when = http_date(text);
    if (!when) {
        return std::nullopt;
    }
    const auto from =
        http_date(date).value_or(std::chrono::time_point_cast<std::chrono::seconds>(now));
    return std::clamp(*when - from, std::chrono::seconds(0), kLongestDelay);
}

}  // namespace vlm
