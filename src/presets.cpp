#include "presets.h"

#include <algorithm>
#include <cctype>
#include <string_view>

namespace vlm {

namespace {

namespace vlmv1 = ai::pipestream::vlm::v1;

constexpr const char* kDocLangPagePrompt = "<doclang>";
constexpr const char* kGraniteV2Repo500m = "ibm-granite/granite-docling-v2-500m";
constexpr const char* kGraniteV2Repo2b = "ibm-granite/granite-docling-v2-2b";

struct NamedDocLangTask {
    std::string_view name;
    vlmv1::DocLangTask task;
};

constexpr NamedDocLangTask kDocLangTasks[] = {
    {"ocr", vlmv1::DOC_LANG_TASK_OCR},
    {"layout", vlmv1::DOC_LANG_TASK_LAYOUT},
    {"table", vlmv1::DOC_LANG_TASK_TABLE},
    {"picture", vlmv1::DOC_LANG_TASK_PICTURE},
    {"detailed", vlmv1::DOC_LANG_TASK_DETAILED},
    {"formula", vlmv1::DOC_LANG_TASK_FORMULA},
    {"code", vlmv1::DOC_LANG_TASK_CODE},
    {"caption", vlmv1::DOC_LANG_TASK_CAPTION},
    {"section_header", vlmv1::DOC_LANG_TASK_SECTION_HEADER},
    {"list", vlmv1::DOC_LANG_TASK_LIST},
    {"footnote", vlmv1::DOC_LANG_TASK_FOOTNOTE},
    {"page_header", vlmv1::DOC_LANG_TASK_PAGE_HEADER},
    {"page_footer", vlmv1::DOC_LANG_TASK_PAGE_FOOTER},
    {"smiles", vlmv1::DOC_LANG_TASK_SMILES},
    {"classification", vlmv1::DOC_LANG_TASK_CLASSIFICATION},
    {"description", vlmv1::DOC_LANG_TASK_DESCRIPTION},
};

std::optional<std::string_view> doclang_task_name(vlmv1::DocLangTask task) {
    for (const auto& entry : kDocLangTasks) {
        if (entry.task == task) {
            return entry.name;
        }
    }
    return std::nullopt;
}

std::optional<vlmv1::DocLangTask> doclang_task_from_name(std::string_view name) {
    for (const auto& entry : kDocLangTasks) {
        if (entry.name == name) {
            return entry.task;
        }
    }
    return std::nullopt;
}

const std::vector<PresetSpec> kPresets = {
    {vlmv1::VLM_PRESET_SMOLDOCLING, "smoldocling", "HuggingFaceTB/SmolDocling-256M-preview",
     "Convert this page to docling.", vlmv1::RESPONSE_FORMAT_DOCTAGS,
     {"</doctag>", "<end_of_utterance>"}, 4096},
    {vlmv1::VLM_PRESET_GRANITE_DOCLING, "granite-docling", "ibm-granite/granite-docling-258M",
     "Convert this page to DocTags.", vlmv1::RESPONSE_FORMAT_DOCTAGS,
     {"</doctag>", "<|end_of_text|>"}, 8192},
    {vlmv1::VLM_PRESET_GOT_OCR_2, "got-ocr-2", "stepfun-ai/GOT-OCR-2.0-hf",
     "Convert this page to markdown.", vlmv1::RESPONSE_FORMAT_MARKDOWN, {}, 4096},
    {vlmv1::VLM_PRESET_GRANITE_VISION, "granite-vision", "ibm-granite/granite-vision-3.2-2b",
     "Convert this page to markdown.", vlmv1::RESPONSE_FORMAT_MARKDOWN, {}, 4096},
    {vlmv1::VLM_PRESET_DEEPSEEK_OCR, "deepseek-ocr", "deepseek-ai/DeepSeek-OCR",
     "Convert this document to markdown.", vlmv1::RESPONSE_FORMAT_MARKDOWN, {}, 4096},
    {vlmv1::VLM_PRESET_NANONETS_OCR2, "nanonets-ocr2", "nanonets/Nanonets-OCR2-3B",
     "Extract the text from the above document as if you were reading it naturally.",
     vlmv1::RESPONSE_FORMAT_MARKDOWN, {}, 4096},
    {vlmv1::VLM_PRESET_GLM_OCR, "glm-ocr", "zai-org/GLM-OCR",
     "Convert this page to markdown.", vlmv1::RESPONSE_FORMAT_MARKDOWN, {}, 4096},
    {vlmv1::VLM_PRESET_LIGHTON_OCR, "lighton-ocr", "lightonai/LightOnOCR-1B",
     "Convert this page to markdown.", vlmv1::RESPONSE_FORMAT_MARKDOWN, {}, 4096},
    // A general VLM rather than an OCR fine-tune, so the prompt says what
    // a page conversion must keep; its multimodal context is 8k tokens.
    {vlmv1::VLM_PRESET_NORTH_MICRO_VISION, "north-micro-vision",
     "CohereLabs/North-Micro-Vision-Instruct",
     "Convert this page to markdown. Keep the reading order, every heading, "
     "paragraph, list and table (tables as markdown tables), and transcribe "
     "the text exactly; do not summarize or describe.",
     vlmv1::RESPONSE_FORMAT_MARKDOWN, {}, 8192},
    {vlmv1::VLM_PRESET_GRANITE_DOCLING_V2_500M, "granite-docling-v2-500m", kGraniteV2Repo500m,
     kDocLangPagePrompt, vlmv1::RESPONSE_FORMAT_DOCLANG, {"</doclang>", "<|end_of_text|>"}, 8192},
    {vlmv1::VLM_PRESET_GRANITE_DOCLING_V2_2B, "granite-docling-v2-2b", kGraniteV2Repo2b,
     kDocLangPagePrompt, vlmv1::RESPONSE_FORMAT_DOCLANG, {"</doclang>", "<|end_of_text|>"}, 16384},
};

// The Granite Docling v2 preset a raw model name is the repository of, or
// nullptr. A request that names one of these repositories through
// VLM_PRESET_RAW asks for the same model the typed preset names.
const PresetSpec* granite_docling_v2_by_repo(const std::string& model) {
    for (const PresetSpec& spec : kPresets) {
        if ((spec.preset == vlmv1::VLM_PRESET_GRANITE_DOCLING_V2_500M ||
             spec.preset == vlmv1::VLM_PRESET_GRANITE_DOCLING_V2_2B) &&
            model == spec.model) {
            return &spec;
        }
    }
    return nullptr;
}

}  // namespace

const std::vector<PresetSpec>& all_presets() {
    return kPresets;
}

const PresetSpec* find_preset(vlmv1::VlmPreset preset) {
    const auto spec = std::ranges::find(kPresets, preset, &PresetSpec::preset);
    return spec != kPresets.end() ? &*spec : nullptr;
}

const PresetSpec* find_preset_by_name(const std::string& name) {
    const auto spec = std::ranges::find(kPresets, name, &PresetSpec::name);
    return spec != kPresets.end() ? &*spec : nullptr;
}

bool resolve_request(const vlmv1::ConvertOptions& options, std::string* model,
                     std::string* prompt, vlmv1::ResponseFormat* format,
                     std::vector<std::string>* stop, int* max_tokens) {
    const PresetSpec* spec = nullptr;
    if (options.preset() == vlmv1::VLM_PRESET_RAW) {
        *model = options.preset_raw();
        if (model->empty()) {
            return false;
        }
        if (const PresetSpec* v2 = granite_docling_v2_by_repo(*model)) {
            // The answer of a Granite Docling v2 model is DocLang whichever
            // way the request named it. Read as DocTags it maps to page-sized
            // text items and an empty table, and the page counts as converted.
            *prompt = v2->prompt;
            *format = v2->format;
            stop->assign(v2->stop.begin(), v2->stop.end());
            *max_tokens = v2->max_tokens;
        } else {
            *prompt = "Convert this page to DocTags.";
            *format = vlmv1::RESPONSE_FORMAT_DOCTAGS;
            stop->clear();
            *max_tokens = 4096;
        }
    } else {
        vlmv1::VlmPreset preset = options.preset() == vlmv1::VLM_PRESET_UNSPECIFIED
                                      ? vlmv1::VLM_PRESET_GRANITE_DOCLING_V2_500M
                                      : options.preset();
        spec = find_preset(preset);
        if (spec == nullptr) {
            return false;
        }
        *model = spec->model;
        *prompt = spec->prompt;
        *format = spec->format;
        stop->assign(spec->stop.begin(), spec->stop.end());
        *max_tokens = spec->max_tokens;
    }
    // preset_raw on a non-RAW preset overrides the model name on the wire.
    if (!options.preset_raw().empty() && options.preset() != vlmv1::VLM_PRESET_RAW) {
        *model = options.preset_raw();
    }
    if (!options.prompt().empty()) {
        *prompt = options.prompt();
    }
    if (options.response_format() != vlmv1::RESPONSE_FORMAT_UNSPECIFIED) {
        *format = options.response_format();
    }
    return true;
}

std::optional<vlmv1::ResponseFormat> response_format_from_docling(const std::string& value) {
    if (value.empty()) {
        return std::nullopt;
    }
    std::string name = "RESPONSE_FORMAT_";
    for (const char c : value) {
        if (std::isupper(static_cast<unsigned char>(c)) != 0) {
            return std::nullopt;
        }
        name += static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    }
    vlmv1::ResponseFormat format = vlmv1::RESPONSE_FORMAT_UNSPECIFIED;
    if (!vlmv1::ResponseFormat_Parse(name, &format) ||
        format == vlmv1::RESPONSE_FORMAT_UNSPECIFIED) {
        return std::nullopt;
    }
    return format;
}

std::string docling_response_format_name(vlmv1::ResponseFormat format) {
    if (format == vlmv1::RESPONSE_FORMAT_UNSPECIFIED || !vlmv1::ResponseFormat_IsValid(format)) {
        return "";
    }
    std::string name = vlmv1::ResponseFormat_Name(format).substr(16);
    for (char& c : name) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return name;
}

bool response_format_served(vlmv1::ResponseFormat format) {
    return vlmv1::ResponseFormat_IsValid(format) &&
           format != vlmv1::RESPONSE_FORMAT_UNSPECIFIED &&
           format != vlmv1::RESPONSE_FORMAT_MINERU2 &&
           format != vlmv1::RESPONSE_FORMAT_SURYA_HTML &&
           format != vlmv1::RESPONSE_FORMAT_LIGHTONOCR_MARKDOWN &&
           format != vlmv1::RESPONSE_FORMAT_UNLIMITED_OCR2;
}

bool resolve_doclang_prompt(const vlmv1::DocLangOptions& doclang, vlmv1::ResponseFormat format,
                            std::string* prompt_override, std::string* error) {
    prompt_override->clear();
    if (!doclang.has_doclang_tasks()) {
        return true;
    }
    const vlmv1::DocLangTaskSelection& tasks = doclang.doclang_tasks();
    if (tasks.values_size() > 0 && tasks.values_raw_size() > 0) {
        *error = "doclang.doclang_tasks.values and values_raw are mutually exclusive";
        return false;
    }
    if (tasks.values_size() == 0 && tasks.values_raw_size() == 0) {
        *error =
            "doclang.doclang_tasks must name at least one task; omit doclang_tasks to convert "
            "the full page";
        return false;
    }
    std::vector<vlmv1::DocLangTask> unique;
    auto push_unique = [&unique](vlmv1::DocLangTask task) {
        if (std::ranges::find(unique, task) == unique.end()) {
            unique.push_back(task);
        }
    };
    for (int i = 0; i < tasks.values_size(); ++i) {
        const auto value = tasks.values(i);
        if (!doclang_task_name(value).has_value()) {
            *error = "unknown doclang.doclang_tasks.values[" + std::to_string(i) +
                     "] value: " + std::to_string(static_cast<int>(value));
            return false;
        }
        push_unique(value);
    }
    for (int i = 0; i < tasks.values_raw_size(); ++i) {
        const auto parsed = doclang_task_from_name(tasks.values_raw(i));
        if (!parsed.has_value()) {
            *error = "unknown doclang.doclang_tasks.values_raw[" + std::to_string(i) +
                     "] value: \"" + tasks.values_raw(i) + "\"";
            return false;
        }
        push_unique(*parsed);
    }
    if (format != vlmv1::RESPONSE_FORMAT_DOCLANG) {
        *error = "doclang.doclang_tasks needs response format RESPONSE_FORMAT_DOCLANG, not " +
                 vlmv1::ResponseFormat_Name(format);
        return false;
    }
    std::string built = std::string(kDocLangPagePrompt) + " [";
    for (size_t i = 0; i < unique.size(); ++i) {
        if (i > 0) {
            built += ", ";
        }
        built += "<";
        built += *doclang_task_name(unique[i]);
        built += ">";
    }
    built += "]";
    *prompt_override = std::move(built);
    return true;
}

bool has_density_router(const vlmv1::ConvertOptions& options, const std::string& model) {
    return options.preset() == vlmv1::VLM_PRESET_UNSPECIFIED ||
           options.preset() == vlmv1::VLM_PRESET_GRANITE_DOCLING_V2_500M ||
           (options.preset() == vlmv1::VLM_PRESET_RAW && model == kGraniteV2Repo500m);
}

bool resolve_density_route(const vlmv1::ConvertOptions& options, vlmv1::ResponseFormat format,
                           const std::string& model, std::optional<bool>* fine_route,
                           std::string* error) {
    fine_route->reset();
    const vlmv1::DocLangDensityRoute route = options.doclang().density_route();
    if (route == vlmv1::DOC_LANG_DENSITY_ROUTE_UNSPECIFIED) {
        return true;
    }
    if (route != vlmv1::DOC_LANG_DENSITY_ROUTE_COARSE &&
        route != vlmv1::DOC_LANG_DENSITY_ROUTE_FINE) {
        *error = "unknown doclang.density_route value: " + std::to_string(static_cast<int>(route));
        return false;
    }
    if (format != vlmv1::RESPONSE_FORMAT_DOCLANG) {
        *error = "doclang.density_route needs response format RESPONSE_FORMAT_DOCLANG, not " +
                 vlmv1::ResponseFormat_Name(format);
        return false;
    }
    if (options.preset() == vlmv1::VLM_PRESET_GRANITE_DOCLING_V2_2B ||
        (options.preset() == vlmv1::VLM_PRESET_RAW && model == kGraniteV2Repo2b)) {
        *error = "doclang.density_route does not apply to Granite Docling v2 2B: it has one "
                 "vision route and no density router";
        return false;
    }
    *fine_route = route == vlmv1::DOC_LANG_DENSITY_ROUTE_FINE;
    return true;
}

void apply_granite_docling_v2_settings(const vlmv1::ConvertOptions& options, bool prompt_given,
                                       VlmCall* call) {
    const bool preset_500m = has_density_router(options, call->model);
    const bool preset_2b =
        options.preset() == vlmv1::VLM_PRESET_GRANITE_DOCLING_V2_2B ||
        (options.preset() == vlmv1::VLM_PRESET_RAW && call->model == kGraniteV2Repo2b);
    if (!preset_500m && !preset_2b) {
        return;
    }
    if (options.preset() == vlmv1::VLM_PRESET_RAW) {
        if (!prompt_given) {
            call->prompt = kDocLangPagePrompt;
        }
        if (call->stop.empty()) {
            call->stop = {"</doclang>", "<|end_of_text|>"};
        }
        call->max_tokens = preset_2b ? 16384 : 8192;
    }
    call->sampling.temperature = 0.0;
    call->sampling.skip_special_tokens = false;
    call->sampling.include_stop_str_in_output = true;
}

}  // namespace vlm
