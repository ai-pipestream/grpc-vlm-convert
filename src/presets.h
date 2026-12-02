#pragma once

#include <optional>
#include <string>
#include <vector>

#include "ai/pipestream/vlm/v1/vlm_convert.pb.h"
#include "vlm_client.h"

namespace vlm {

// One model preset: the name the endpoint knows the model by, the default
// prompt, the default response format, and the generation caps. Prompts,
// formats, stop strings, and token budgets follow Docling's VlmPipeline
// presets (docling/datamodel/stage_model_specs.py); the model itself is
// never loaded here — the name is just forwarded on the wire.
struct PresetSpec {
    ai::pipestream::vlm::v1::VlmPreset preset;
    const char* name;  // reported to clients and matched in GRPC_VLM_PRESETS
    const char* model;  // forwarded as "model" to the endpoint
    const char* prompt;  // default when ConvertOptions.prompt is empty
    ai::pipestream::vlm::v1::ResponseFormat format;
    // OpenAI "stop" parameter; empty means the parameter is omitted.
    std::vector<const char*> stop;
    // OpenAI "max_tokens" parameter.
    int max_tokens;
};

// All built-in presets, in enum order (UNSPECIFIED and RAW excluded).
const std::vector<PresetSpec>& all_presets();

// Looks up a built-in preset; nullptr for UNSPECIFIED / RAW / unknown.
const PresetSpec* find_preset(ai::pipestream::vlm::v1::VlmPreset preset);

// Looks up a preset by its report name ("granite-docling", ...); nullptr
// when the name is outside the built-in vocabulary.
const PresetSpec* find_preset_by_name(const std::string& name);

// Resolves the effective model name, prompt, response format, stop strings,
// and max_tokens for one request. preset_raw wins when preset is
// VLM_PRESET_RAW: its defaults are the DocTags ones, or the typed preset's
// when preset_raw is a Granite Docling v2 repository. Explicit request
// fields (prompt, response_format) override preset defaults. Returns false
// when no model name can be resolved.
bool resolve_request(const ai::pipestream::vlm::v1::ConvertOptions& options,
                     std::string* model, std::string* prompt,
                     ai::pipestream::vlm::v1::ResponseFormat* format,
                     std::vector<std::string>* stop, int* max_tokens);

// docling's ResponseFormat string value ("dots_json") to the enum: the
// enum name without its RESPONSE_FORMAT_ prefix, lowercased. Exact match,
// as docling's str enum is; nullopt for anything else.
std::optional<ai::pipestream::vlm::v1::ResponseFormat> response_format_from_docling(
    const std::string& value);

// The docling string value of a format ("" for UNSPECIFIED or unknown).
std::string docling_response_format_name(ai::pipestream::vlm::v1::ResponseFormat format);

// Whether this server maps the format into Document items. Every docling
// format except MINERU2 (a two-pass protocol this one-call-per-page
// service does not drive).
bool response_format_served(ai::pipestream::vlm::v1::ResponseFormat format);

// Validates ConvertOptions.doclang against `format` and builds docling's
// "<doclang> [<task>, ...]" prompt when doclang_tasks is present. Leaves
// `prompt_override` empty when doclang or doclang_tasks is unset (full page).
// Returns false and populates `error` on invalid options.
bool resolve_doclang_prompt(const ai::pipestream::vlm::v1::DocLangOptions& doclang,
                            ai::pipestream::vlm::v1::ResponseFormat format,
                            std::string* prompt_override, std::string* error);

// Whether the request's model is Granite Docling v2 500M, the one model
// here with two vision routes and a density router: the default preset, the
// typed one, or VLM_PRESET_RAW naming its repository. `model` is the name
// resolve_request resolved.
bool has_density_router(const ai::pipestream::vlm::v1::ConvertOptions& options,
                        const std::string& model);

// Validates ConvertOptions.doclang.density_route against `format` and the
// model, and turns it into the request's fine_route: unset when the request
// leaves the route to the endpoint. Returns false and populates `error` for
// a value outside the enum, a format other than DocLang, or Granite Docling
// v2 2B, which has one route.
bool resolve_density_route(const ai::pipestream::vlm::v1::ConvertOptions& options,
                           ai::pipestream::vlm::v1::ResponseFormat format,
                           const std::string& model, std::optional<bool>* fine_route,
                           std::string* error);

// Applies docling's Granite Docling v2 generation settings (stop strings
// "</doclang>" and "<|end_of_text|>", temperature 0.0, skip_special_tokens
// false, include_stop_str_in_output true, and 8192/16384 max_tokens) when
// the preset or model repository names Granite Docling v2.
void apply_granite_docling_v2_settings(const ai::pipestream::vlm::v1::ConvertOptions& options,
                                       bool prompt_given, VlmCall* call);

}  // namespace vlm
