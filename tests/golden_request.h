#pragma once

// The first stream message of the golden test, built in one place so the
// hermetic suite can assert what a real endpoint is sent for each preset
// (vlm_convert_service_test), and a change of the server's default preset
// cannot silently change what the golden test asks a model.

#include <string>

#include "ai/pipestream/vlm/v1/vlm_convert.pb.h"
#include "presets.h"

// Fills `request` with the options message that opens the golden stream.
//
// `preset` is a built-in preset's report name ("granite-docling-v2-2b",
// "granite-docling", "smoldocling", ...), from GRPC_VLM_TEST_PRESET: the
// endpoint then gets that preset's own prompt, response format, stop
// strings and token budget. Null or empty leaves the preset unset, which
// is the server's default preset.
//
// `preset_raw`, from GRPC_VLM_TEST_PRESET_RAW, replaces only the model
// name on the wire (an endpoint serving the model under another name).
//
// The options are always present, also when both are unset: a first
// message without them is not a ConvertPages stream. Returns false with
// `error` set when `preset` names no built-in preset.
inline bool golden_first_message(const char* preset, const char* preset_raw,
                                 ai::pipestream::vlm::v1::ConvertPagesRequest* request,
                                 std::string* error) {
    request->Clear();
    ai::pipestream::vlm::v1::ConvertOptions* options = request->mutable_options();
    if (preset != nullptr && *preset != '\0') {
        const vlm::PresetSpec* spec = vlm::find_preset_by_name(preset);
        if (spec == nullptr) {
            std::string known;
            for (const vlm::PresetSpec& each : vlm::all_presets()) {
                known += known.empty() ? "" : ", ";
                known += each.name;
            }
            *error = "GRPC_VLM_TEST_PRESET names no built-in preset: \"" + std::string(preset) +
                     "\" (known: " + known + ")";
            return false;
        }
        options->set_preset(spec->preset);
    }
    if (preset_raw != nullptr && *preset_raw != '\0') {
        options->set_preset_raw(preset_raw);
    }
    return true;
}
