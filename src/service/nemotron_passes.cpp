#include "nemotron_passes.h"

#include <algorithm>
#include <cstdint>
#include <exception>
#include <mutex>
#include <optional>
#include <string_view>
#include <thread>

#include "mapping/builder.h"
#include "mapping/nemotron_multipass.h"
#include "mapping/region_image.h"

namespace vlm {
namespace {

namespace vlmv1 = ai::pipestream::vlm::v1;

enum class Stage { kPage, kDetection, kCrop };

// docling's max_new_tokens for Nemotron Parse 3.5.
constexpr int kNemotronMaxTokens = 8744;

// docling's per-stage generation settings (_nemotron_inputs).
VlmCall stage_call(const VlmCall& page, Stage stage) {
    VlmCall call = page;
    call.max_tokens = stage == Stage::kDetection ? 4096 : kNemotronMaxTokens;
    call.sampling = {
        .temperature = stage == Stage::kCrop ? 0.1 : 0.2,
        .top_p = 1.0,
        .top_k = 50,
        .repetition_penalty = stage == Stage::kCrop ? 1.0 : 1.05,
        .skip_special_tokens = false,
        .include_stop_str_in_output = std::nullopt,
    };
    // The merged page drops them, so no stage asks for them.
    call.logprobs = false;
    call.top_logprobs = 0;
    if (stage == Stage::kDetection) {
        call.prompt = std::string(mapping::kNemotronDetectPrompt);
    }
    return call;
}

// docling's _nemotron_complete: an answer that ended on its own and says
// something.
bool complete(const VlmResult& result) {
    constexpr std::string_view kEnded[] = {"", "stop", "eos", "end_of_sequence", "unspecified"};
    return result.ok && std::ranges::find(kEnded, result.finish_reason) != std::end(kEnded) &&
           !mapping::trim(result.text).empty();
}

void add_usage(VlmResult* total, const VlmResult& part) {
    if (part.has_usage) {
        total->has_usage = true;
        total->prompt_tokens += part.prompt_tokens;
        total->completion_tokens += part.completion_tokens;
    }
}

NemotronPassResult finished(VlmResult result, std::string shortfall = {},
                            std::vector<vlmv1::PageWarning> warnings = {}) {
    result.has_logprobs = false;
    result.mean_logprob = 0.0;
    result.scored_tokens = 0;
    result.alternatives.clear();
    return {std::move(result), std::move(shortfall), std::move(warnings)};
}

NemotronPassResult cancelled() {
    VlmResult result;
    result.cancelled = true;
    result.error = "VLM call cancelled";
    return {std::move(result), {}, {}};
}

}  // namespace

void apply_nemotron_page_settings(VlmCall* call, bool prompt_given) {
    if (!prompt_given) {
        call->prompt = std::string(mapping::kNemotronPagePrompt);
    }
    call->max_tokens = kNemotronMaxTokens;
    call->sampling = {
        .temperature = 0.0,
        .top_p = std::nullopt,
        .top_k = 1,
        .repetition_penalty = 1.1,
        .skip_special_tokens = false,
        .include_stop_str_in_output = std::nullopt,
    };
}

std::optional<NemotronPasses> nemotron_passes_for(const vlmv1::ConvertOptions& options,
                                                  vlmv1::ResponseFormat format,
                                                  std::string* error) {
    const vlmv1::NemotronParseOptions& asked = options.nemotron_parse();
    if (!vlmv1::NemotronParsePasses_IsValid(asked.passes())) {
        *error = "unknown nemotron_parse.passes value: " + std::to_string(asked.passes());
        return std::nullopt;
    }
    if (!vlmv1::NemotronParseTripleRegions_IsValid(asked.triple_regions())) {
        *error = "unknown nemotron_parse.triple_regions value: " +
                 std::to_string(asked.triple_regions());
        return std::nullopt;
    }
    const bool triple = asked.passes() == vlmv1::NEMOTRON_PARSE_PASSES_TRIPLE;
    if (!triple && asked.passes() != vlmv1::NEMOTRON_PARSE_PASSES_DOUBLE) {
        return std::nullopt;
    }
    const std::string name = vlmv1::NemotronParsePasses_Name(asked.passes());
    if (format != vlmv1::RESPONSE_FORMAT_NEMOTRON_PARSE_V3_5) {
        *error = "nemotron_parse.passes " + name + " needs response format " +
                 "RESPONSE_FORMAT_NEMOTRON_PARSE_V3_5, not " + vlmv1::ResponseFormat_Name(format);
        return std::nullopt;
    }
    if (options.top_logprobs() > 0) {
        *error = "nemotron_parse.passes " + name +
                 " cannot be combined with top_logprobs: the merged page text is not text the "
                 "model generated, so it has no token alternates";
        return std::nullopt;
    }
    return NemotronPasses{
        .triple = triple,
        .union_regions =
            asked.triple_regions() != vlmv1::NEMOTRON_PARSE_TRIPLE_REGIONS_DETECTOR,
        // More than one batch per crop would change nothing.
        .crop_batch_size = asked.crop_batch_size() == 0
                               ? 8
                               : std::min<size_t>(asked.crop_batch_size(),
                                                  mapping::kMaxNemotronCrops),
    };
}

NemotronPassResult run_nemotron_passes(const VlmCall& page, const NemotronPasses& passes,
                                       const CallBatch& run) {
    VlmResult result = run({stage_call(page, Stage::kPage)}).at(0);
    if (result.cancelled) {
        return cancelled();
    }
    if (!complete(result)) {
        // Nothing to crop from. The later passes were asked for and did
        // not run, so a page call that did answer says so; one that failed
        // is a failed page and has nothing to fall short of.
        std::string shortfall;
        if (result.ok) {
            shortfall = mapping::trim(result.text).empty()
                            ? "the page call returned no text"
                            : "the page call did not finish (finish reason " +
                                  result.finish_reason + ")";
            shortfall += "; no region was cropped";
        }
        return finished(std::move(result), std::move(shortfall));
    }

    const auto later_call = [&](Stage stage) {
        VlmCall call = stage_call(page, stage);
        call.retry = passes.later_retry.value_or(page.retry);
        return call;
    };
    const auto note_endpoint = [&result](const VlmResult& answer) {
        if (answer.endpoint_down && !result.endpoint_down) {
            result.endpoint_down = true;
            result.error = answer.error;
        }
    };
    std::optional<std::string> detection;
    if (passes.triple) {
        const VlmResult detected = run({later_call(Stage::kDetection)}).at(0);
        if (detected.cancelled) {
            return cancelled();
        }
        add_usage(&result, detected);
        note_endpoint(detected);
        // A failed detector must not turn the triple pass into a double.
        if (!complete(detected)) {
            return finished(std::move(result), "the detection call failed (" +
                                                   (detected.ok ? "finish reason " +
                                                                      detected.finish_reason
                                                                : detected.error) +
                                                   "); no region was cropped");
        }
        detection = detected.text;
    }

    const mapping::RegionImages raster(page.png);
    if (!raster.decoded()) {
        return finished(std::move(result),
                        "the page raster could not be decoded; no region was cropped");
    }
    size_t over_cap = 0;
    const std::vector<mapping::NemotronCrop> crops = mapping::plan_nemotron_crops(
        raster.width(), raster.height(), result.text, detection ? &*detection : nullptr,
        passes.union_regions, &over_cap);

    std::vector<mapping::NemotronBlock> candidates;
    size_t failed = 0;
    const size_t batch_size = std::max<size_t>(passes.crop_batch_size, 1);
    for (size_t start = 0; start < crops.size(); start += batch_size) {
        const size_t end = std::min(crops.size(), start + batch_size);
        // The calls view these images, so they live until the batch ends.
        std::vector<std::string> images;
        for (size_t i = start; i < end; i++) {
            const mapping::NemotronCrop& crop = crops[i];
            images.push_back(raster.crop(crop.left, crop.top, crop.right, crop.bottom));
        }
        std::vector<VlmCall> calls;
        std::vector<size_t> sent;
        for (size_t i = 0; i < images.size(); i++) {
            if (images[i].empty()) {
                failed++;
                continue;
            }
            VlmCall call = later_call(Stage::kCrop);
            call.png = images[i];
            calls.push_back(std::move(call));
            sent.push_back(start + i);
        }
        if (calls.empty()) {
            continue;
        }
        const std::vector<VlmResult> answers = run(calls);
        for (size_t i = 0; i < answers.size(); i++) {
            const VlmResult& answer = answers[i];
            if (answer.cancelled) {
                return cancelled();
            }
            add_usage(&result, answer);
            note_endpoint(answer);
            if (!complete(answer)) {
                failed++;
                continue;
            }
            for (mapping::NemotronBlock& block :
                 mapping::remap_nemotron_crop(answer.text, crops[sent[i]])) {
                candidates.push_back(std::move(block));
            }
        }
        if (result.endpoint_down) {
            failed += crops.size() - end;  // Not tried.
            break;
        }
    }
    std::string merged = mapping::merge_nemotron_crops(result.text, candidates);
    // A merge rebuilds the text from the page call's well-formed blocks.
    // What that call wrote outside them would be gone before the mapper
    // could report it, so it is reported here.
    std::vector<vlmv1::PageWarning> warnings;
    if (merged != result.text) {
        mapping::NemotronUnread unread;
        mapping::nemotron_v35_blocks(result.text, &unread);
        mapping::report_nemotron_unread(unread, &warnings);
    }
    result.text = std::move(merged);
    std::string shortfall;
    if (failed > 0) {
        shortfall = std::to_string(failed) + " of " + std::to_string(crops.size()) +
                    " region crops failed; those regions keep the page pass text";
        if (result.endpoint_down) {
            shortfall += " (the endpoint was down: " + result.error + ")";
        }
    }
    if (over_cap > 0) {
        if (!shortfall.empty()) {
            shortfall += "; ";
        }
        shortfall += std::to_string(over_cap) + " region(s) above the " +
                     std::to_string(mapping::kMaxNemotronCrops) +
                     " crop cap were not cropped and keep the page pass text";
    }
    return finished(std::move(result), std::move(shortfall), std::move(warnings));
}

std::vector<VlmResult> run_within_slots(const std::vector<VlmCall>& calls, Budget& slots) {
    std::vector<VlmResult> results(calls.size());
    std::vector<Lease> extra;
    while (extra.size() + 1 < calls.size()) {
        Lease slot = slots.try_acquire(1);
        if (!slot) {
            break;
        }
        extra.push_back(std::move(slot));
    }
    std::mutex mutex;
    size_t next = 0;
    // As in EndpointWatch: a call that finds the endpoint down is right,
    // unless another one got a different result in the meantime.
    uint64_t not_down = 0;
    bool down = false;
    auto drain = [&] {
        for (;;) {
            size_t i = 0;
            uint64_t not_down_before = 0;
            {
                std::lock_guard<std::mutex> lock(mutex);
                if (down || next == calls.size()) {
                    return;
                }
                i = next++;
                not_down_before = not_down;
            }
            try {
                results[i] = generate(calls[i]);
            } catch (const std::exception& error) {
                // A throw out of a helper thread would end the process.
                results[i].error = std::string("VLM call failed: ") + error.what();
            }
            std::lock_guard<std::mutex> lock(mutex);
            if (!results[i].endpoint_down) {
                not_down++;
                down = false;
            } else if (not_down_before == not_down) {
                down = true;
            }
        }
    };
    std::vector<std::thread> helpers;
    helpers.reserve(extra.size());
    for (size_t i = 0; i < extra.size(); i++) {
        helpers.emplace_back(drain);
    }
    drain();
    for (std::thread& helper : helpers) {
        helper.join();
    }
    if (!down) {
        // One that was refused by a busy endpoint says nothing about it.
        for (VlmResult& result : results) {
            result.endpoint_down = false;
        }
    }
    for (size_t i = next; i < calls.size(); i++) {
        results[i].endpoint_down = true;
        results[i].failure = VlmFailure::kUnreachable;
        results[i].error = "not tried, because the endpoint was down for the calls before";
    }
    return results;
}

}  // namespace vlm
