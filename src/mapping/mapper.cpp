#include "builder.h"
#include "mapper.h"

namespace vlm::mapping {

bool map_plaintext(const std::string& text, const PageContext& page, docv1::Document* out,
                   std::string* error) {
    std::string body = trim(text);
    if (body.empty()) {
        *error = "empty plaintext response";
        return false;
    }
    // Plaintext carries no structure at all: exactly one TextItem per page.
    add_text(out, page, docv1::DOC_ITEM_LABEL_TEXT, page_prov(page), body);
    finalize_document(out, page);
    return true;
}

bool map_response(vlmv1::ResponseFormat format, const std::string& text,
                  const PageContext& page, docv1::Document* out, std::string* error,
                  std::vector<vlmv1::PageWarning>* warnings) {
    switch (format) {
        case vlmv1::RESPONSE_FORMAT_DOCTAGS:
            return map_doctags(text, page, out, error, warnings);
        case vlmv1::RESPONSE_FORMAT_MARKDOWN:
            return map_markdown(text, page, out, error, warnings);
        case vlmv1::RESPONSE_FORMAT_HTML:
            return map_html(text, page, out, error, warnings);
        case vlmv1::RESPONSE_FORMAT_OTSL:
            return map_otsl(text, page, out, error, warnings);
        case vlmv1::RESPONSE_FORMAT_PLAINTEXT:
            return map_plaintext(text, page, out, error);
        case vlmv1::RESPONSE_FORMAT_DOCLANG:
            return map_doclang(text, page, out, error, warnings);
        case vlmv1::RESPONSE_FORMAT_DEEPSEEKOCR_MARKDOWN:
            return map_deepseek_ocr(text, page, out, error, warnings);
        case vlmv1::RESPONSE_FORMAT_UNLIMITED_OCR_MARKDOWN:
            return map_unlimited_ocr(text, page, out, error, warnings);
        case vlmv1::RESPONSE_FORMAT_CHANDRA_HTML:
            return map_chandra_html(text, page, out, error, warnings);
        case vlmv1::RESPONSE_FORMAT_DOTS_JSON:
            return map_dots_json(text, page, out, error, warnings);
        case vlmv1::RESPONSE_FORMAT_NEMOTRON_PARSE_V2:
            return map_nemotron_parse_v2(text, page, out, error, warnings);
        case vlmv1::RESPONSE_FORMAT_NEMOTRON_PARSE_V3_5:
            return map_nemotron_parse_v3_5(text, page, out, error, warnings);
        case vlmv1::RESPONSE_FORMAT_MINERU2:
            *error = "MinerU2 responses are not supported";
            return false;
        case vlmv1::RESPONSE_FORMAT_SURYA_HTML:
            *error = "surya_html responses are not supported";
            return false;
        case vlmv1::RESPONSE_FORMAT_LIGHTONOCR_MARKDOWN:
            *error = "lightonocr_markdown responses are not supported";
            return false;
        case vlmv1::RESPONSE_FORMAT_UNLIMITED_OCR2:
            *error = "unlimited_ocr2 responses are not supported";
            return false;
        default:
            *error = "unresolved response format";
            return false;
    }
}

}  // namespace vlm::mapping
