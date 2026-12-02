// Unit tests for the docling 2.142.1 response formats 6-13 through
// map_response: each case is a model answer shaped like docling's own
// tests and fixtures (tests/test_*_vlm.py, tests/data/{md_deepseek,
// html_chandra,json_dots}), checked for the items docling builds from it.

#include <cmath>

#include "fixture.h"
#include "mapping/layout.h"
#include "mapping/mapper.h"

namespace docv1 = ai::pipestream::document::v1;
namespace vlmv1 = ai::pipestream::vlm::v1;

namespace {

vlm::mapping::PageContext page_context(uint32_t width = 1000, uint32_t height = 1000) {
    vlm::mapping::PageContext page;
    page.page_no = 1;
    page.width = width;
    page.height = height;
    page.source.set_collector("vlm-convert");
    return page;
}

docv1::Document map_or_fail(vlmv1::ResponseFormat format, const std::string& text,
                            const vlm::mapping::PageContext& page = page_context()) {
    docv1::Document doc;
    std::string error;
    require(vlm::mapping::map_response(format, text, page, &doc, &error),
            vlmv1::ResponseFormat_Name(format) + " maps: " + error);
    return doc;
}

// Code items are flat (no TextItemBase); callers read item.code() directly.
const docv1::TextItemBase& base(const docv1::BaseTextItem& item) {
    static const docv1::TextItemBase kNone;
    switch (item.item_case()) {
        case docv1::BaseTextItem::kTitle:
            return item.title().base();
        case docv1::BaseTextItem::kSectionHeader:
            return item.section_header().base();
        case docv1::BaseTextItem::kListItem:
            return item.list_item().base();
        case docv1::BaseTextItem::kCode:
            return kNone;
        case docv1::BaseTextItem::kFormula:
            return item.formula().base();
        case docv1::BaseTextItem::kFieldHeading:
            return item.field_heading().base();
        case docv1::BaseTextItem::kFieldValue:
            return item.field_value().base();
        default:
            return item.text().base();
    }
}

const docv1::TextItemBase* find_text(const docv1::Document& doc, const std::string& needle) {
    for (const auto& item : doc.texts()) {
        if (base(item).text().find(needle) != std::string::npos) {
            return &base(item);
        }
    }
    return nullptr;
}

bool near(double a, double b) { return std::abs(a - b) < 0.01; }

const docv1::TableCell* cell_at(const docv1::TableData& data, int row, int col) {
    for (const auto& cell : data.table_cells()) {
        if (static_cast<int>(cell.start_row_offset_idx()) == row &&
            static_cast<int>(cell.start_col_offset_idx()) == col) {
            return &cell;
        }
    }
    return nullptr;
}

// tests/data/md_deepseek/sources/deepseek_simple.md, shortened: the
// unlabeled lead paragraph is dropped, sub_title blocks are headings.
void verify_deepseekocr_markdown() {
    const docv1::Document doc = map_or_fail(
        vlmv1::RESPONSE_FORMAT_DEEPSEEKOCR_MARKDOWN,
        "order to compute the TED score.  \n\n"
        "<|ref|>sub_title<|/ref|><|det|>[[217, 209, 520, 225]]<|/det|>\n"
        "### 5.1 Hyper Parameter Optimization  \n\n"
        "<|ref|>text<|/ref|><|det|>[[217, 230, 785, 321]]<|/det|>\n"
        "We have chosen the PubTabNet data set to perform HPO.  \n\n"
        "<|ref|>sub_title<|/ref|><|det|>[[217, 636, 432, 652]]<|/det|>\n"
        "### 5.2 Quantitative Results  \n");
    require(doc.texts_size() == 3, "deepseek: two headings and one text (lead text dropped)");
    require(doc.texts(0).has_section_header() &&
                base(doc.texts(0)).text() == "5.1 Hyper Parameter Optimization",
            "deepseek: sub_title is a section header");
    require(find_text(doc, "order to compute") == nullptr, "deepseek: unlabeled text dropped");
    const docv1::BoundingBox& box = base(doc.texts(1)).prov(0).bbox();
    require(near(box.l(), 217.0 / 999 * 1000) || near(box.l(), 217),
            "deepseek: box scaled to the page");
}

// test_unlimited_ocr_markdown.py::test_parse_builds_document_with_heading_and_table
void verify_unlimited_ocr_markdown() {
    require(vlm::mapping::normalize_unlimited_ocr(
                "<|det|>title [52, 40, 816, 63]<|/det|>Reconciliation report No. 1481") ==
                "<|ref|>title<|/ref|><|det|>[[52, 40, 816, 63]]<|/det|>\n"
                "Reconciliation report No. 1481",
            "unlimited: annotation moves to ref onto its own line");
    const std::string shaped =
        "<|ref|>title<|/ref|><|det|>[[52, 40, 816, 63]]<|/det|>\nAlready normalized";
    require(vlm::mapping::normalize_unlimited_ocr(shaped) == shaped,
            "unlimited: deepseek-shaped content untouched");
    const docv1::Document doc = map_or_fail(
        vlmv1::RESPONSE_FORMAT_UNLIMITED_OCR_MARKDOWN,
        "<|det|>title [52, 40, 816, 63]<|/det|>Reconciliation report No. 1481\n"
        "<|det|>text [52, 71, 411, 87]<|/det|>Period: 01.04.2026 to 30.06.2026\n"
        "<|det|>table [51, 216, 601, 420]<|/det|>"
        "<table><tr><td>Date</td><td>Debit</td></tr>"
        "<tr><td>05.04.2026</td><td>184 320.00</td></tr></table>",
        page_context(880, 1200));
    require(doc.tables_size() == 1, "unlimited: one table");
    require(find_text(doc, "Reconciliation report No. 1481") != nullptr, "unlimited: title text");
    const docv1::TableCell* debit = cell_at(doc.tables(0).data(), 1, 1);
    require(debit != nullptr && debit->text() == "184 320.00", "unlimited: table cell text");
}

// tests/data/html_chandra/sources/chandra_simple.html, shortened.
void verify_chandra_html() {
    const docv1::Document doc = map_or_fail(
        vlmv1::RESPONSE_FORMAT_CHANDRA_HTML,
        "<div data-bbox=\"312 115 786 128\" data-label=\"Page-Header\">Optimized Table "
        "Tokenization 9</div>\n"
        "<div data-bbox=\"215 210 521 225\" data-label=\"Section-Header\">\n"
        "<h3>5.1 Hyper Parameter Optimization</h3>\n</div>\n"
        "<div data-bbox=\"215 230 788 320\" data-label=\"Text\">\n"
        "<p>OTSL yields a <i>2x speed up</i> over HTML.</p>\n</div>\n"
        "<div data-bbox=\"225 422 770 590\" data-label=\"Table\">\n"
        "<table border=\"1\"><thead><tr><th colspan=\"2\">TEDs</th></tr></thead>"
        "<tbody><tr><td>0.965</td><td>0.934</td></tr></tbody></table>\n</div>");
    const docv1::TextItemBase* header = find_text(doc, "Optimized Table");
    require(header != nullptr && header->label() == docv1::DOC_ITEM_LABEL_PAGE_HEADER &&
                header->content_layer() == docv1::CONTENT_LAYER_FURNITURE,
            "chandra: page header is furniture");
    const docv1::TextItemBase* heading = find_text(doc, "5.1 Hyper");
    require(heading != nullptr && heading->label() == docv1::DOC_ITEM_LABEL_SECTION_HEADER,
            "chandra: section header");
    bool italic = false;
    for (const auto& item : doc.texts()) {
        italic = italic || (base(item).text() == "2x speed up" && base(item).formatting().italic());
    }
    require(italic, "chandra: <i> run keeps italic formatting");
    require(doc.tables_size() == 1, "chandra: one table");
    const docv1::TableData& data = doc.tables(0).data();
    require(data.num_rows() == 2 && data.num_cols() == 2, "chandra: table shape");
    const docv1::TableCell* teds = cell_at(data, 0, 0);
    require(teds != nullptr && teds->col_span() == 2 && teds->column_header(),
            "chandra: colspan header cell");
}

// tests/data/json_dots/sources/dots_simple.json, shortened, and
// test_dots_parser.py's caption association.
void verify_dots_json() {
    const docv1::Document doc = map_or_fail(
        vlmv1::RESPONSE_FORMAT_DOTS_JSON,
        "[{\"bbox\": [211, 161, 1021, 243], \"category\": \"Title\", \"text\": \"# DocLayNet: "
        "A Dataset\"}, {\"bbox\": [104, 495, 228, 520], \"category\": \"Section-header\", "
        "\"text\": \"## ABSTRACT\"}, {\"bbox\": [636, 495, 1127, 1065], \"category\": "
        "\"Picture\"}, {\"bbox\": [635, 1083, 1130, 1131], \"category\": \"Caption\", \"text\": "
        "\"Figure 1: Four examples\"}, {\"bbox\": [103, 1274, 596, 1426], \"category\": "
        "\"List-item\", \"text\": \"- first point\"}]",
        page_context(1224, 1584));
    require(doc.texts_size() >= 4, "dots: title, heading, caption, list item");
    require(doc.texts(0).has_title() && base(doc.texts(0)).text() == "DocLayNet: A Dataset",
            "dots: title strips the markdown marker");
    require(doc.texts(0).title().base().orig() == "# DocLayNet: A Dataset",
            "dots: title keeps orig");
    const docv1::TextItemBase* abstract = find_text(doc, "ABSTRACT");
    require(abstract != nullptr && abstract->label() == docv1::DOC_ITEM_LABEL_SECTION_HEADER,
            "dots: section header");
    require(doc.pictures_size() == 1 && doc.pictures(0).captions_size() == 1,
            "dots: caption below the picture links to it");
    const docv1::TextItemBase* item = find_text(doc, "first point");
    require(item != nullptr && item->label() == docv1::DOC_ITEM_LABEL_LIST_ITEM,
            "dots: list item");
    docv1::Document empty;
    std::string error;
    require(vlm::mapping::map_response(vlmv1::RESPONSE_FORMAT_DOTS_JSON, "[]", page_context(),
                                       &empty, &error),
            "dots: an empty layout is an empty page: " + error);
}

// A layout answer that maps to no items is never a converted blank page
// unless the model said the page is blank. The text of an answer the
// mapper could not use goes back as PageRaw, so nothing the model wrote is
// thrown away behind an OK.
void verify_an_unusable_layout_answer_is_a_mapping_failure() {
    struct Case {
        vlmv1::ResponseFormat format;
        std::string text;
    };
    const std::vector<Case> unusable = {
        // Prose or a refusal instead of the layout.
        {vlmv1::RESPONSE_FORMAT_DOTS_JSON, "I cannot read this page."},
        // JSON cut off beyond repair, as an answer stopped at max_tokens is.
        {vlmv1::RESPONSE_FORMAT_DOTS_JSON, "[{\"bbox\": [1, 2"},
        // Valid JSON that is not a layout.
        {vlmv1::RESPONSE_FORMAT_DOTS_JSON, "{\"a\": 1}"},
        // A layout whose only element is one the mapper has no item for.
        {vlmv1::RESPONSE_FORMAT_DOTS_JSON, "[{\"category\": \"Picture\"}]"},
        {vlmv1::RESPONSE_FORMAT_NEMOTRON_PARSE_V2, "Sorry, I cannot help with that."},
        {vlmv1::RESPONSE_FORMAT_NEMOTRON_PARSE_V3_5, "Sorry, I cannot help with that."},
        {vlmv1::RESPONSE_FORMAT_DOCLANG, "<doclang>stray words</doclang>"},
        {vlmv1::RESPONSE_FORMAT_DOCLANG, "<doclang><mystery>lost words</mystery></doclang>"},
    };
    for (const Case& c : unusable) {
        docv1::Document doc;
        std::string error;
        std::vector<vlmv1::PageWarning> warnings;
        const std::string name = vlmv1::ResponseFormat_Name(c.format) + " <" + c.text + ">";
        require(!vlm::mapping::map_response(c.format, c.text, page_context(), &doc, &error,
                                            &warnings),
                name + ": an answer that maps to no items is a mapping failure");
        require(!error.empty(), name + ": the failure says why");
    }

    // The model returned nothing at all: an empty fragment, and a typed
    // warning saying so.
    for (const vlmv1::ResponseFormat format :
         {vlmv1::RESPONSE_FORMAT_DOTS_JSON, vlmv1::RESPONSE_FORMAT_NEMOTRON_PARSE_V2,
          vlmv1::RESPONSE_FORMAT_NEMOTRON_PARSE_V3_5, vlmv1::RESPONSE_FORMAT_CHANDRA_HTML}) {
        for (const std::string& blank : {std::string(), std::string("  \n")}) {
            docv1::Document doc;
            std::string error;
            std::vector<vlmv1::PageWarning> warnings;
            const std::string name = vlmv1::ResponseFormat_Name(format);
            require(vlm::mapping::map_response(format, blank, page_context(), &doc, &error,
                                               &warnings),
                    name + ": a blank answer is an empty page: " + error);
            require(doc.texts_size() == 0 && doc.pictures_size() == 0 && doc.tables_size() == 0,
                    name + ": a blank answer has no items");
            require(warnings.size() == 1 &&
                        warnings[0].code() == vlmv1::PAGE_WARNING_CODE_EMPTY_RESPONSE &&
                        warnings[0].ref().empty(),
                    name + ": a blank answer carries the empty-response warning");
        }
    }

    // The model declared the page empty in its format's own terms: an
    // empty fragment and nothing to warn about.
    const std::vector<Case> declared_empty = {
        {vlmv1::RESPONSE_FORMAT_DOTS_JSON, "[]"},
        {vlmv1::RESPONSE_FORMAT_DOTS_JSON, "```json\n[]\n```"},
        {vlmv1::RESPONSE_FORMAT_DOCLANG, "<doclang></doclang>"},
        {vlmv1::RESPONSE_FORMAT_DOCLANG, "<doclang>\n</doclang>"},
        {vlmv1::RESPONSE_FORMAT_CHANDRA_HTML, "<div data-label=\"Blank-Page\"></div>"},
    };
    for (const Case& c : declared_empty) {
        docv1::Document doc;
        std::string error;
        std::vector<vlmv1::PageWarning> warnings;
        const std::string name = vlmv1::ResponseFormat_Name(c.format) + " <" + c.text + ">";
        require(vlm::mapping::map_response(c.format, c.text, page_context(), &doc, &error,
                                           &warnings),
                name + ": a declared empty layout is an empty page: " + error);
        require(doc.texts_size() == 0 && warnings.empty(),
                name + ": a declared empty layout has no items and no warning");
    }
}

// test_nemotron_parse_v2.py::test_extract_nemotron_parse_v2_multiline_regions
void verify_nemotron_parse_v2() {
    const docv1::Document doc = map_or_fail(
        vlmv1::RESPONSE_FORMAT_NEMOTRON_PARSE_V2,
        "<x_0.1><y_0.2># A title\non two lines<x_0.8><y_0.3><class_Title>\n\n"
        "<x_0.2><y_0.4><x_0.5><y_0.7><class_Picture>\n\n"
        "<x_0.1><y_0.8>Body text<x_0.9><y_0.9><class_Text>");
    require(doc.pictures_size() == 1, "nemotron v2: picture region");
    const docv1::TextItemBase* title = find_text(doc, "A title");
    require(title != nullptr && title->label() == docv1::DOC_ITEM_LABEL_TITLE,
            "nemotron v2: multi-line title region");
    require(find_text(doc, "Body text") != nullptr, "nemotron v2: text region");
}

std::string v35_block(const std::string& label, const std::string& body,
                      const std::string& x1 = "0.1", const std::string& y1 = "0.1",
                      const std::string& x2 = "0.9", const std::string& y2 = "0.2") {
    return "<x_" + x1 + "><y_" + y1 + ">" + body + "<x_" + x2 + "><y_" + y2 + "><class_" + label +
           ">\n\n";
}

// The warnings of one code among `warnings`.
std::vector<vlmv1::PageWarning> warnings_of(const std::vector<vlmv1::PageWarning>& warnings,
                                            vlmv1::PageWarningCode code) {
    std::vector<vlmv1::PageWarning> out;
    for (const vlmv1::PageWarning& warning : warnings) {
        if (warning.code() == code) {
            out.push_back(warning);
        }
    }
    return out;
}

// What a mapper reads past without building an item from it is reported
// beside the fragment as a typed warning: an answer that breaks off inside
// its own layout, an element the mapper could not read, a location it
// could not read. A page with none of these carries no such warning.
void verify_dropped_content_is_reported() {
    const auto map = [](vlmv1::ResponseFormat format, const std::string& text,
                        std::vector<vlmv1::PageWarning>* warnings) {
        docv1::Document doc;
        std::string error;
        require(vlm::mapping::map_response(format, text, page_context(), &doc, &error, warnings),
                vlmv1::ResponseFormat_Name(format) + " maps: " + error);
        return doc;
    };
    const std::string kDotsTitle =
        "{\"bbox\": [10, 10, 200, 40], \"category\": \"Title\", \"text\": \"# Kept\"}";

    {
        // dots.ocr: the array breaks off inside its second element.
        std::vector<vlmv1::PageWarning> warnings;
        const docv1::Document doc =
            map(vlmv1::RESPONSE_FORMAT_DOTS_JSON,
                "[" + kDotsTitle + ", {\"bbox\": [10, 50, 200, 90], \"category\": \"Text\", "
                "\"text\": \"words the answer never fin",
                &warnings);
        require(doc.texts_size() == 1 && base(doc.texts(0)).text() == "Kept",
                "dots: the complete element of a cut array is kept");
        require(warnings.size() == 1 &&
                    warnings[0].code() == vlmv1::PAGE_WARNING_CODE_OUTPUT_TRUNCATED &&
                    warnings[0].ref().empty() && !warnings[0].message().empty(),
                "dots: a cut array reports the tail it dropped");
    }
    {
        // dots.ocr: a closed array, and one cut cleanly between elements,
        // dropped nothing.
        for (const std::string& text :
             {"[" + kDotsTitle + "]", "```json\n[" + kDotsTitle + "]\n```",
              "[" + kDotsTitle + ",\n"}) {
            std::vector<vlmv1::PageWarning> warnings;
            map(vlmv1::RESPONSE_FORMAT_DOTS_JSON, text, &warnings);
            require(warnings.empty(), "dots: nothing dropped, nothing reported <" + text + ">");
        }
    }
    {
        // dots.ocr: an element with text and no usable box keeps its text
        // on the full-page box; entries the mapper builds nothing from are
        // counted.
        std::vector<vlmv1::PageWarning> warnings;
        const docv1::Document doc =
            map(vlmv1::RESPONSE_FORMAT_DOTS_JSON,
                "[" + kDotsTitle +
                    ", {\"category\": \"Text\", \"text\": \"no box at all\"}"
                    ", {\"bbox\": [1, 2, 3], \"category\": \"Section-header\", "
                    "\"text\": \"## three numbers\"}"
                    ", \"a stray string\""
                    ", {\"bbox\": [\"x\", 2, 3, 4], \"category\": \"Picture\"}]",
                &warnings);
        require(doc.texts_size() == 3, "dots: both box-less elements keep their text: " +
                                           std::to_string(doc.texts_size()));
        const docv1::TextItemBase* unplaced = find_text(doc, "no box at all");
        require(unplaced != nullptr && near(unplaced->prov(0).bbox().l(), 0) &&
                    near(unplaced->prov(0).bbox().r(), 1000) &&
                    near(unplaced->prov(0).bbox().b(), 1000),
                "dots: a box-less element sits on the full-page box");
        require(find_text(doc, "three numbers") != nullptr,
                "dots: a heading with a three-number box keeps its text");
        const auto unreadable =
            warnings_of(warnings, vlmv1::PAGE_WARNING_CODE_LOCATION_UNREADABLE);
        require(unreadable.size() == 1 && unreadable[0].message().starts_with("2 "),
                "dots: two elements kept without a readable location");
        const auto skipped = warnings_of(warnings, vlmv1::PAGE_WARNING_CODE_ELEMENTS_SKIPPED);
        require(skipped.size() == 1 && skipped[0].message().starts_with("2 "),
                "dots: the stray string and the box-less picture are counted as skipped");
        require(warnings.size() == 2, "dots: exactly those two warnings");
    }
    {
        // Nemotron Parse 3.5: a block with text and no corners, and text
        // after the last class token (a block the answer broke off in).
        std::vector<vlmv1::PageWarning> warnings;
        const docv1::Document doc =
            map(vlmv1::RESPONSE_FORMAT_NEMOTRON_PARSE_V3_5,
                v35_block("Text", "kept") + "words with no corners<class_Text>\n\n" +
                    "<x_0.1><y_0.5>a block the answer never clo",
                &warnings);
        require(doc.texts_size() == 1 && base(doc.texts(0)).text() == "kept",
                "nemotron v3.5: the well-formed block maps");
        const auto skipped = warnings_of(warnings, vlmv1::PAGE_WARNING_CODE_ELEMENTS_SKIPPED);
        require(skipped.size() == 1 && skipped[0].message().starts_with("1 "),
                "nemotron v3.5: the block without corners is counted");
        const auto cut = warnings_of(warnings, vlmv1::PAGE_WARNING_CODE_OUTPUT_TRUNCATED);
        require(cut.size() == 1, "nemotron v3.5: the unfinished last block is reported");
        require(warnings.size() == 2, "nemotron v3.5: exactly those two warnings");

        std::vector<vlmv1::PageWarning> clean;
        map(vlmv1::RESPONSE_FORMAT_NEMOTRON_PARSE_V3_5,
            "</s>" + v35_block("Text", "kept") + "<x_0.5><y_0.5><class_Text>\n", &clean);
        require(clean.empty(), "nemotron v3.5: a stray class token with no text loses nothing");
    }
    {
        // Nemotron Parse 2.0: the last region opens and never closes.
        std::vector<vlmv1::PageWarning> warnings;
        const docv1::Document doc =
            map(vlmv1::RESPONSE_FORMAT_NEMOTRON_PARSE_V2,
                "<x_0.1><y_0.1>kept<x_0.9><y_0.2><class_Text><x_0.1><y_0.3>cut off mid regi",
                &warnings);
        require(doc.texts_size() == 1 && base(doc.texts(0)).text() == "kept",
                "nemotron v2: the closed region maps");
        require(warnings.size() == 1 &&
                    warnings[0].code() == vlmv1::PAGE_WARNING_CODE_OUTPUT_TRUNCATED,
                "nemotron v2: the unterminated last region is reported");

        std::vector<vlmv1::PageWarning> clean;
        map(vlmv1::RESPONSE_FORMAT_NEMOTRON_PARSE_V2,
            "<x_0.1><y_0.1>kept<x_0.9><y_0.2><class_Text>\n", &clean);
        require(clean.empty(), "nemotron v2: a closed answer reports nothing");
    }
}

// test_nemotron_parse_v3_5.py: artifact/duplicate drop, bbox scaling,
// and the LaTeX tabular table.
void verify_nemotron_parse_v3_5() {
    const vlm::mapping::PageContext page = page_context(600, 800);
    const docv1::Document blocks = map_or_fail(
        vlmv1::RESPONSE_FORMAT_NEMOTRON_PARSE_V3_5,
        "</s>" + v35_block("Text", "Hello<tbc> world") + v35_block("Text", "Hello<tbc> world") +
            "<x_0.5><y_0.5><class_Text>" + v35_block("Text", "next"),
        page);
    require(blocks.texts_size() == 2 && base(blocks.texts(0)).text() == "Hello world" &&
                base(blocks.texts(1)).text() == "next",
            "nemotron v3.5: artifacts, duplicates and malformed blocks dropped");

    const docv1::Document boxes = map_or_fail(
        vlmv1::RESPONSE_FORMAT_NEMOTRON_PARSE_V3_5,
        v35_block("Text", "inside", "0.1", "0.25", "0.5", "0.5") +
            v35_block("Mystery", "outside", "0.0", "0.9", "1.2", "1.1"),
        page);
    require(boxes.texts_size() == 2, "nemotron v3.5: two blocks");
    const docv1::BoundingBox& inside = base(boxes.texts(0)).prov(0).bbox();
    require(near(inside.l(), 60) && near(inside.t(), 200) && near(inside.r(), 300) &&
                near(inside.b(), 400),
            "nemotron v3.5: normalized box scales to the page");
    const docv1::BoundingBox& outside = base(boxes.texts(1)).prov(0).bbox();
    require(near(outside.l(), 0) && near(outside.t(), 720) && near(outside.r(), 600) &&
                near(outside.b(), 800),
            "nemotron v3.5: box clamps to the page");
    require(base(boxes.texts(1)).label() == docv1::DOC_ITEM_LABEL_TEXT,
            "nemotron v3.5: unknown class is text");

    const std::string table =
        "\\begin{tabular}{cccc}\n"
        "\\multirow{2}{*}{\\thead{Solution}} & "
        "\\multicolumn{3}{c}{\\thead{Intracellular solutions}}\\\\\n"
        "\\mbox{} & \\thead{K<sup>+</sup>} & \\thead{**Na**} & \\thead{Cl}\\\\\n"
        "Kin \\$ & 145 & \\mbox{} & 5 \\% \\textless{} 6\\\\\n"
        "\\end{tabular}";
    const docv1::Document tables =
        map_or_fail(vlmv1::RESPONSE_FORMAT_NEMOTRON_PARSE_V3_5, v35_block("Table", table), page);
    require(tables.tables_size() == 1, "nemotron v3.5: one table");
    const docv1::TableData& data = tables.tables(0).data();
    require(data.num_rows() == 3 && data.num_cols() == 4, "nemotron v3.5: table shape 3x4");
    const docv1::TableCell* solution = cell_at(data, 0, 0);
    require(solution != nullptr && solution->text() == "Solution" && solution->row_span() == 2,
            "nemotron v3.5: multirow cell");
    const docv1::TableCell* intra = cell_at(data, 0, 1);
    require(intra != nullptr && intra->text() == "Intracellular solutions" &&
                intra->col_span() == 3,
            "nemotron v3.5: multicolumn cell");
    const docv1::TableCell* kin = cell_at(data, 2, 0);
    const docv1::TableCell* pct = cell_at(data, 2, 3);
    require(kin != nullptr && kin->text() == "Kin $" && !kin->column_header(),
            "nemotron v3.5: escaped dollar, body row");
    require(pct != nullptr && pct->text() == "5 % < 6", "nemotron v3.5: escapes in cells");
}

// DocLang (docling-core's DocLangDocDeserializer vocabulary).
void verify_doclang() {
    const std::string answer =
        "Sure, here it is:\n<doclang><default_resolution width=\"512\" height=\"512\"/>"
        "<heading level=\"1\"><location value=\"0\"/><location value=\"0\"/>"
        "<location value=\"256\"/><location value=\"51\"/>The Title</heading>"
        "<heading level=\"2\">Intro</heading>"
        "<text><bold>All bold</bold></text>"
        "<text>Hello <italic>world</italic></text>"
        "<list class=\"ordered\"><ldiv><marker>1.</marker></ldiv>first"
        "<ldiv><marker>2.</marker></ldiv>second</list>"
        "<table><ched/>A<ched/>B<nl/><fcel/>1<lcel/><nl/></table>"
        "<group><picture><label value=\"bar_chart\"/></picture><text>Figure 1</text>"
        "<footnote>Source: survey</footnote></group>"
        "<code><label value=\"python\"/>print(1)</code>"
        "<page_footer><layer value=\"furniture\"/>Page 3</page_footer>"
        "</doclang> trailing";
    const docv1::Document doc = map_or_fail(vlmv1::RESPONSE_FORMAT_DOCLANG, answer);
    require(doc.texts(0).has_title() && base(doc.texts(0)).text() == "The Title",
            "doclang: heading level 1 is the title");
    const docv1::BoundingBox& box = base(doc.texts(0)).prov(0).bbox();
    require(near(box.r(), 500) && near(box.b(), 51.0 * 1000 / 512),
            "doclang: locations scale from the 512 grid");
    require(doc.texts(1).has_section_header() && doc.texts(1).section_header().level() == 1 &&
                base(doc.texts(1)).text() == "Intro",
            "doclang: heading level 2 is a level-1 section header");
    const docv1::TextItemBase* bold = find_text(doc, "All bold");
    require(bold != nullptr && bold->formatting().bold(), "doclang: lone bold run formats text");
    const docv1::TextItemBase* world = find_text(doc, "world");
    require(world != nullptr && world->formatting().italic(), "doclang: mixed text inline run");
    const docv1::TextItemBase* first = find_text(doc, "first");
    require(first != nullptr && first->label() == docv1::DOC_ITEM_LABEL_LIST_ITEM,
            "doclang: list item");
    bool ordered = false;
    for (const auto& item : doc.texts()) {
        if (item.has_list_item() && item.list_item().base().text() == "second") {
            ordered = item.list_item().enumerated() && item.list_item().marker() == "2.";
        }
    }
    require(ordered, "doclang: ordered list keeps enumerated and marker");
    require(doc.tables_size() == 1, "doclang: one table");
    const docv1::TableData& data = doc.tables(0).data();
    require(data.num_rows() == 2 && data.num_cols() == 2, "doclang: OTSL table shape");
    const docv1::TableCell* one = cell_at(data, 1, 0);
    require(one != nullptr && one->text() == "1" && one->col_span() == 2,
            "doclang: lcel extends the span");
    require(cell_at(data, 0, 0)->column_header(), "doclang: ched is a column header");
    require(doc.pictures_size() == 1, "doclang: float group picture");
    const docv1::PictureItem& pic = doc.pictures(0);
    require(pic.captions_size() == 1 && pic.footnotes_size() == 1,
            "doclang: float group satellites become caption and footnote");
    require(pic.meta().classification().predictions_size() == 1 &&
                pic.meta().classification().predictions(0).class_name() == "bar_chart",
            "doclang: picture label is its classification");
    bool code = false;
    for (const auto& item : doc.texts()) {
        code = code || (item.has_code() && item.code().text() == "print(1)" &&
                        item.code().code_language_raw() == "python");
    }
    require(code, "doclang: code with language label");
    const docv1::TextItemBase* footer = find_text(doc, "Page 3");
    require(footer != nullptr && footer->content_layer() == docv1::CONTENT_LAYER_FURNITURE,
            "doclang: layer head sets the content layer");

    docv1::Document none;
    std::string error;
    require(!vlm::mapping::map_response(vlmv1::RESPONSE_FORMAT_DOCLANG, "<doctag>x</doctag>",
                                        page_context(), &none, &error) &&
                error == "No <doclang> XML fragment found in VLM response.",
            "doclang: missing fragment fails with docling's message, got: " + error);

    // docling-core#1092: an empty heading holding only locations keeps the
    // title or section_header item and its provenance instead of being dropped.
    const std::string empty_headings =
        "<doclang><default_resolution width=\"512\" height=\"512\"/>"
        "<heading level=\"1\"><location value=\"0\"/><location value=\"0\"/>"
        "<location value=\"256\"/><location value=\"51\"/></heading>"
        "<heading level=\"2\"><location value=\"10\"/><location value=\"60\"/>"
        "<location value=\"200\"/><location value=\"90\"/>   </heading>"
        "</doclang>";
    const docv1::Document empty_doc = map_or_fail(vlmv1::RESPONSE_FORMAT_DOCLANG, empty_headings);
    require(empty_doc.texts_size() == 2,
            "doclang: empty headings are preserved (" + std::to_string(empty_doc.texts_size()) +
                ")");
    require(empty_doc.texts(0).has_title() && base(empty_doc.texts(0)).text().empty() &&
                base(empty_doc.texts(0)).prov_size() == 1 &&
                near(base(empty_doc.texts(0)).prov(0).bbox().r(), 500),
            "doclang: empty level-1 heading keeps title and box");
    require(empty_doc.texts(1).has_section_header() &&
                empty_doc.texts(1).section_header().level() == 1 &&
                base(empty_doc.texts(1)).text().empty() &&
                base(empty_doc.texts(1)).prov_size() == 1,
            "doclang: whitespace-only level-2 heading keeps section_header and box");
}

// A layout-only answer (tasks with <layout> and without <ocr>) locates a
// caption and gives it no text. The region and the link to its picture or
// table are still content (#45); 500M on an Arc B70, 2026-12-01.
void verify_doclang_located_captions_without_text() {
    const std::string layout_only =
        "<doclang><picture><location value=\"60\"/><location value=\"60\"/>"
        "<location value=\"300\"/><location value=\"200\"/><caption>"
        "<location value=\"60\"/><location value=\"205\"/><location value=\"300\"/>"
        "<location value=\"215\"/></caption></picture><table><location value=\"60\"/>"
        "<location value=\"240\"/><location value=\"300\"/><location value=\"300\"/>"
        "<caption><location value=\"60\"/><location value=\"305\"/>"
        "<location value=\"300\"/><location value=\"315\"/></caption>"
        "<fcel/>a<fcel/>b<nl/></table></doclang>";
    std::vector<vlmv1::PageWarning> warnings;
    docv1::Document doc;
    std::string error;
    require(vlm::mapping::map_response(vlmv1::RESPONSE_FORMAT_DOCLANG, layout_only,
                                       page_context(1240, 1754), &doc, &error, &warnings),
            "doclang: layout-only captions map: " + error);
    require(doc.pictures_size() == 1 && doc.tables_size() == 1,
            "doclang: the picture and the table are there");
    require(doc.texts_size() == 2,
            "doclang: two located captions are kept, got " + std::to_string(doc.texts_size()));
    for (int i = 0; i < doc.texts_size(); i++) {
        const docv1::TextItemBase& caption = base(doc.texts(i));
        require(caption.label() == docv1::DOC_ITEM_LABEL_CAPTION && caption.text().empty(),
                "doclang: a caption with no text is a CAPTION item with empty text");
        require(caption.prov_size() == 1 && caption.prov(0).bbox().r() < 1240 - 1 &&
                    caption.prov(0).bbox().b() < 1754 - 1,
                "doclang: the caption keeps its own box, not the page");
    }
    // 512 grid on a 1240x1754 page: x 60 -> 145.31, y 205 -> 702.29.
    require(near(base(doc.texts(0)).prov(0).bbox().l(), 60 * 1240.0 / 512) &&
                near(base(doc.texts(0)).prov(0).bbox().t(), 205 * 1754.0 / 512),
            "doclang: the picture caption's box is the model's");
    require(doc.pictures(0).captions_size() == 1 && doc.tables(0).captions_size() == 1,
            "doclang: each located caption is linked to its owner");
    require(doc.tables(0).data().num_rows() == 1 && doc.tables(0).data().num_cols() == 2,
            "doclang: the table keeps its cells");
    require(warnings.empty(), "doclang: nothing was lost, so nothing is warned about");

    // A caption with neither text nor a location says nothing and stays out.
    const docv1::Document bare = map_or_fail(
        vlmv1::RESPONSE_FORMAT_DOCLANG,
        "<doclang><picture><location value=\"60\"/><location value=\"60\"/>"
        "<location value=\"300\"/><location value=\"200\"/><caption></caption></picture>"
        "</doclang>");
    require(bare.texts_size() == 0 && bare.pictures(0).captions_size() == 0,
            "doclang: an empty caption with no location is not an item");

    // Float-group satellites: a located <text> (extra caption) and
    // <footnote> with no text are kept the same way.
    const docv1::Document group = map_or_fail(
        vlmv1::RESPONSE_FORMAT_DOCLANG,
        "<doclang><group><picture><location value=\"60\"/><location value=\"60\"/>"
        "<location value=\"300\"/><location value=\"200\"/></picture>"
        "<text><location value=\"60\"/><location value=\"205\"/><location value=\"300\"/>"
        "<location value=\"215\"/></text><footnote><location value=\"60\"/>"
        "<location value=\"220\"/><location value=\"300\"/><location value=\"230\"/>"
        "</footnote></group></doclang>");
    require(group.pictures_size() == 1 && group.pictures(0).captions_size() == 1 &&
                group.pictures(0).footnotes_size() == 1,
            "doclang: located satellites with no text stay linked (captions " +
                std::to_string(group.pictures(0).captions_size()) + ", footnotes " +
                std::to_string(group.pictures(0).footnotes_size()) + ")");
}

// Inline runs of a located element have no location of their own. They
// lie inside their host's region and must not claim the page (#46); both
// models, 2026-12-01.
void verify_doclang_inline_runs_keep_the_host_box() {
    const vlm::mapping::PageContext page = page_context(1240, 1754);
    const docv1::Document doc = map_or_fail(
        vlmv1::RESPONSE_FORMAT_DOCLANG,
        "<doclang><text><location value=\"45\"/><location value=\"210\"/>"
        "<location value=\"246\"/><location value=\"231\"/>where "
        "<formula>\\theta_{fus}</formula> are trainable.</text></doclang>",
        page);
    require(doc.texts_size() == 4,
            "doclang: host and three inline runs, got " + std::to_string(doc.texts_size()));
    const docv1::BoundingBox& host = base(doc.texts(0)).prov(0).bbox();
    require(near(host.l(), 45 * 1240.0 / 512) && near(host.t(), 210 * 1754.0 / 512) &&
                near(host.r(), 246 * 1240.0 / 512) && near(host.b(), 231 * 1754.0 / 512),
            "doclang: the host keeps the model's box");
    require(doc.texts(2).has_formula() && base(doc.texts(2)).text() == "\\theta_{fus}",
            "doclang: the inline formula is a FORMULA item");
    for (int i = 1; i < doc.texts_size(); i++) {
        const docv1::BoundingBox& box = base(doc.texts(i)).prov(0).bbox();
        require(near(box.l(), host.l()) && near(box.t(), host.t()) && near(box.r(), host.r()) &&
                    near(box.b(), host.b()),
                "doclang: inline run " + std::to_string(i) +
                    " carries its host's box, not the page (l=" + std::to_string(box.l()) +
                    " r=" + std::to_string(box.r()) + ")");
    }

    // Formatting runs and a located list item's inline content, the same.
    const docv1::Document styled = map_or_fail(
        vlmv1::RESPONSE_FORMAT_DOCLANG,
        "<doclang><text><location value=\"10\"/><location value=\"10\"/>"
        "<location value=\"100\"/><location value=\"20\"/>plain <bold>strong</bold> tail"
        "</text><list><ldiv/><location value=\"10\"/><location value=\"30\"/>"
        "<location value=\"100\"/><location value=\"40\"/>item "
        "<italic>slanted</italic> end</list></doclang>",
        page);
    for (const char* run : {"plain", "strong", "tail"}) {
        const docv1::TextItemBase* item = find_text(styled, run);
        require(item != nullptr && item->prov_size() == 1 &&
                    near(item->prov(0).bbox().r(), 100 * 1240.0 / 512) &&
                    near(item->prov(0).bbox().b(), 20 * 1754.0 / 512),
                std::string("doclang: run \"") + run + "\" sits in its text's box");
    }
    for (const char* run : {"slanted", "end"}) {
        const docv1::TextItemBase* item = find_text(styled, run);
        require(item != nullptr && item->prov_size() == 1 &&
                    near(item->prov(0).bbox().t(), 30 * 1754.0 / 512) &&
                    near(item->prov(0).bbox().b(), 40 * 1754.0 / 512),
                std::string("doclang: run \"") + run + "\" sits in its list item's box");
    }

    // With no location anywhere the page is all there is to say.
    const docv1::Document unlocated = map_or_fail(
        vlmv1::RESPONSE_FORMAT_DOCLANG,
        "<doclang><text>where <formula>x</formula> holds.</text></doclang>", page);
    const docv1::TextItemBase* where = find_text(unlocated, "where");
    require(where != nullptr && near(where->prov(0).bbox().r(), 1240) &&
                near(where->prov(0).bbox().b(), 1754),
            "doclang: an answer with no locations keeps the full-page box");
}

// <rtl> marks a right-to-left run (Arabic, Hebrew). It wraps text the way a
// formatting tag does, and the text inside it is the page's content: a list
// item whose words sit in <rtl>, or a run of it between other runs, used to
// come out empty.
void verify_doclang_rtl_text_is_kept() {
    const vlm::mapping::PageContext page = page_context(1240, 1754);
    const auto all_text = [](const docv1::Document& doc) {
        std::string joined;
        for (const auto& item : doc.texts()) {
            joined += base(item).text() + "|";
        }
        return joined;
    };

    // List items: all of the item in <rtl>, <rtl> beside plain text, and
    // formatting inside <rtl>.
    const docv1::Document list = map_or_fail(
        vlmv1::RESPONSE_FORMAT_DOCLANG,
        "<doclang><list><ldiv/><location value=\"10\"/><location value=\"30\"/>"
        "<location value=\"100\"/><location value=\"40\"/><rtl>\u0643\u0644\u0645\u0629 "
        "\u0623\u0648\u0644\u0649</rtl>"
        "<ldiv/><rtl>\u0643\u0644\u0645\u0629 \u062b\u0627\u0646\u064a\u0629</rtl> 2024"
        "<ldiv/><rtl>\u0628\u062f\u0627\u064a\u0629 <bold>\u0639\u0631\u064a\u0636</bold>"
        "</rtl></list></doclang>",
        page);
    int items = 0;
    for (const auto& item : list.texts()) {
        items += item.has_list_item() ? 1 : 0;
    }
    require(items == 3, "doclang: three list items, got " + std::to_string(items));
    for (const char* words :
         {"\u0643\u0644\u0645\u0629 \u0623\u0648\u0644\u0649",
          "\u0643\u0644\u0645\u0629 \u062b\u0627\u0646\u064a\u0629", "2024",
          "\u0628\u062f\u0627\u064a\u0629", "\u0639\u0631\u064a\u0636"}) {
        require(find_text(list, words) != nullptr,
                std::string("doclang: list item text in <rtl> is kept: \"") + words +
                    "\" missing from " + all_text(list));
    }
    const docv1::TextItemBase* first = find_text(list, "\u0623\u0648\u0644\u0649");
    require(first != nullptr && first->prov_size() == 1 &&
                near(first->prov(0).bbox().t(), 30 * 1754.0 / 512),
            "doclang: an <rtl> list item keeps its box");
    require(list.texts(0).has_list_item() &&
                base(list.texts(0)).text() ==
                    "\u0643\u0644\u0645\u0629 \u0623\u0648\u0644\u0649",
            "doclang: an item that is one <rtl> run is a list item with that text, got \"" +
                base(list.texts(0)).text() + "\"");
    const docv1::TextItemBase* bold = find_text(list, "\u0639\u0631\u064a\u0636");
    require(bold != nullptr && bold->formatting().bold(),
            "doclang: formatting inside <rtl> is kept");

    // A run of <rtl> between other runs of a text, a caption and a heading.
    const docv1::Document mixed = map_or_fail(
        vlmv1::RESPONSE_FORMAT_DOCLANG,
        "<doclang><text><location value=\"10\"/><location value=\"10\"/>"
        "<location value=\"100\"/><location value=\"20\"/>before "
        "<rtl>\u0648\u0633\u0637</rtl> after</text>"
        "<picture><location value=\"10\"/><location value=\"50\"/><location value=\"100\"/>"
        "<location value=\"90\"/><caption>Fig 1 <rtl>\u0634\u0643\u0644</rtl> end"
        "</caption></picture>"
        "<rtl>\u0641\u0642\u0631\u0629 \u0645\u0633\u062a\u0642\u0644\u0629</rtl>"
        "</doclang>",
        page);
    for (const char* words :
         {"before", "\u0648\u0633\u0637", "after", "Fig 1", "\u0634\u0643\u0644", "end",
          "\u0641\u0642\u0631\u0629 \u0645\u0633\u062a\u0642\u0644\u0629"}) {
        require(find_text(mixed, words) != nullptr,
                std::string("doclang: <rtl> run is kept: \"") + words + "\" missing from " +
                    all_text(mixed));
    }
    require(all_text(mixed).find("rtl") == std::string::npos &&
                all_text(list).find("rtl") == std::string::npos,
            "doclang: the <rtl> tag itself never reaches the text");
}

// The model sometimes closes a block with the wrong tag: a <text> ended by
// </heading>. A closing tag that matches nothing open used to be dropped,
// which left the <text> open to the end of the answer with every later
// element nested inside it as an inline child.
void verify_doclang_block_closed_by_the_wrong_tag() {
    const vlm::mapping::PageContext page = page_context(1240, 1754);
    const docv1::Document doc = map_or_fail(
        vlmv1::RESPONSE_FORMAT_DOCLANG,
        "<doclang><text><location value=\"51\"/><location value=\"314\"/>"
        "<location value=\"96\"/><location value=\"323\"/>aaa bbb</heading>"
        "<heading level=\"2\"><location value=\"51\"/><location value=\"324\"/>"
        "<location value=\"65\"/><location value=\"327\"/>ccc ddd</heading>"
        "<text><location value=\"51\"/><location value=\"332\"/><location value=\"84\"/>"
        "<location value=\"335\"/>eee fff</text></doclang>",
        page);
    require(doc.texts_size() == 3 && doc.groups_size() == 0,
            "doclang: three sibling items and no inline group, got " +
                std::to_string(doc.texts_size()) + " texts and " +
                std::to_string(doc.groups_size()) + " groups");
    require(base(doc.texts(0)).text() == "aaa bbb" && doc.texts(1).has_section_header() &&
                base(doc.texts(1)).text() == "ccc ddd" && base(doc.texts(2)).text() == "eee fff",
            "doclang: each element keeps its own text and label");
    require(doc.body().children_size() == 3,
            "doclang: all three sit on the page, not inside the first, got " +
                std::to_string(doc.body().children_size()));
    require(near(base(doc.texts(2)).prov(0).bbox().t(), 332 * 1754.0 / 512),
            "doclang: the later elements keep their own boxes");

    // A stray inline closer is still dropped, and so is a block closer
    // where no text block is open: neither ends anything.
    const docv1::Document stray = map_or_fail(
        vlmv1::RESPONSE_FORMAT_DOCLANG,
        "<doclang><text>one</bold> two</text><list><ldiv/>first</text><ldiv/>second</list>"
        "</doclang>",
        page);
    require(find_text(stray, "one two") != nullptr || (find_text(stray, "one") != nullptr &&
                                                       find_text(stray, "two") != nullptr),
            "doclang: a stray inline closer does not cut its text short");
    int items = 0;
    for (const auto& item : stray.texts()) {
        items += item.has_list_item() ? 1 : 0;
    }
    require(items == 2 && find_text(stray, "first") != nullptr &&
                find_text(stray, "second") != nullptr,
            "doclang: a stray block closer inside a list ends nothing");
}

// The model sometimes writes a whole <rtl> element inside a CDATA section,
// where it is character data: the caption read "<rtl>words</rtl>". Such a
// run is the right-to-left run it spells; any other CDATA stays literal.
void verify_doclang_rtl_inside_cdata() {
    const docv1::Document doc = map_or_fail(
        vlmv1::RESPONSE_FORMAT_DOCLANG,
        "<doclang><table><location value=\"63\"/><location value=\"181\"/>"
        "<location value=\"449\"/><location value=\"298\"/><caption>"
        "<location value=\"130\"/><location value=\"168\"/><location value=\"382\"/>"
        "<location value=\"176\"/><![CDATA[<rtl>\u0646\u0635 \u0642\u0635\u064a\u0631</rtl>]]>"
        "</caption><ched/>aaa<ched/>bbb<nl/><fcel/>ccc<fcel/><![CDATA[aaa & bbb]]><nl/>"
        "<fcel/><![CDATA[x <rtl> y]]><fcel/><![CDATA[a <b> c]]><nl/></table>"
        "<text><![CDATA[lead <rtl>\u0648\u0633\u0637</rtl> & tail]]></text></doclang>",
        page_context(1240, 1754));
    require(doc.tables_size() == 1 && doc.tables(0).captions_size() == 1,
            "doclang: the table keeps its caption");
    const docv1::TextItemBase* caption = find_text(doc, "\u0646\u0635 \u0642\u0635\u064a\u0631");
    require(caption != nullptr && caption->text() == "\u0646\u0635 \u0642\u0635\u064a\u0631",
            "doclang: an <rtl> element inside CDATA is its words, got \"" +
                (caption != nullptr ? caption->text() : std::string("nothing")) + "\"");
    const docv1::TableData& data = doc.tables(0).data();
    require(cell_at(data, 1, 1) != nullptr && cell_at(data, 1, 1)->text() == "aaa & bbb",
            "doclang: CDATA with an ampersand stays literal");
    require(cell_at(data, 2, 0) != nullptr && cell_at(data, 2, 0)->text() == "x <rtl> y" &&
                cell_at(data, 2, 1) != nullptr && cell_at(data, 2, 1)->text() == "a <b> c",
            "doclang: CDATA that is not a whole <rtl> run stays literal");
    for (const char* words : {"lead", "\u0648\u0633\u0637", "& tail"}) {
        require(find_text(doc, words) != nullptr,
                std::string("doclang: a CDATA run around <rtl> keeps \"") + words + "\"");
    }
    for (const auto& item : doc.texts()) {
        require(base(item).text().find("rtl>") == std::string::npos,
                "doclang: no <rtl> tag is left in \"" + base(item).text() + "\"");
    }
}

// An answer cut off at max_tokens never writes </doclang>, and the page it
// was cut on is a long one. Docling reads no fragment from it; this mapper
// used to follow and return the page as raw text. What arrived is mapped:
// whole elements as they are, the one the cut landed in from what came of
// it, and that one is named.
void verify_doclang_answer_without_closing_tag() {
    const vlm::mapping::PageContext page = page_context(1240, 1754);
    const auto map = [&](const std::string& answer, docv1::Document* doc,
                         std::vector<vlmv1::PageWarning>* warnings) {
        std::string error;
        const bool ok = vlm::mapping::map_response(vlmv1::RESPONSE_FORMAT_DOCLANG, answer, page,
                                                   doc, &error, warnings);
        return std::pair{ok, error};
    };
    const auto incomplete = [](const std::vector<vlmv1::PageWarning>& warnings) {
        std::vector<std::string> refs;
        for (const vlmv1::PageWarning& warning : warnings) {
            if (warning.code() == vlmv1::PAGE_WARNING_CODE_ELEMENT_INCOMPLETE) {
                refs.push_back(warning.ref());
            }
        }
        return refs;
    };
    const std::string head =
        "<doclang><default_resolution width=\"512\" height=\"512\"/>"
        "<heading level=\"1\"><location value=\"10\"/><location value=\"10\"/>"
        "<location value=\"200\"/><location value=\"30\"/>Whole heading</heading>"
        "<text><location value=\"10\"/><location value=\"40\"/><location value=\"200\"/>"
        "<location value=\"60\"/>Whole paragraph.</text>";

    {
        // The endpoint stripped the stop string: every element is whole.
        docv1::Document doc;
        std::vector<vlmv1::PageWarning> warnings;
        const auto [ok, error] = map(head, &doc, &warnings);
        require(ok, "doclang: an answer missing only </doclang> maps: " + error);
        require(doc.texts_size() == 2 && find_text(doc, "Whole paragraph.") != nullptr,
                "doclang: both whole elements are kept");
        require(warnings.empty(), "doclang: whole elements raise no warning");
    }
    {
        // Cut in the middle of a paragraph.
        docv1::Document doc;
        std::vector<vlmv1::PageWarning> warnings;
        const auto [ok, error] =
            map(head + "<text><location value=\"10\"/><location value=\"70\"/>"
                       "<location value=\"200\"/><location value=\"90\"/>Cut off in the mid",
                &doc, &warnings);
        require(ok, "doclang: an answer cut inside a text maps: " + error);
        require(doc.texts_size() == 3 && find_text(doc, "Cut off in the mid") != nullptr,
                "doclang: the cut paragraph keeps the words that arrived");
        require(incomplete(warnings) == std::vector<std::string>{"#/texts/2"},
                "doclang: the cut paragraph is named as incomplete");
    }
    {
        // Cut in the middle of a table: the rows that came are its rows.
        docv1::Document doc;
        std::vector<vlmv1::PageWarning> warnings;
        const auto [ok, error] =
            map(head + "<table><location value=\"10\"/><location value=\"100\"/>"
                       "<location value=\"400\"/><location value=\"300\"/>"
                       "<ched/>A<ched/>B<nl/><fcel/>1<fcel/>2<nl/><fcel/>3<fcel/>",
                &doc, &warnings);
        require(ok, "doclang: an answer cut inside a table maps: " + error);
        require(doc.tables_size() == 1 && doc.tables(0).data().num_rows() >= 2 &&
                    cell_at(doc.tables(0).data(), 1, 1) != nullptr &&
                    cell_at(doc.tables(0).data(), 1, 1)->text() == "2",
                "doclang: the cut table keeps the rows that arrived, got " +
                    std::to_string(doc.tables_size() == 1 ? doc.tables(0).data().num_rows() : -1));
        require(doc.texts_size() == 2, "doclang: the elements before the table are whole");
        require(incomplete(warnings) == std::vector<std::string>{"#/tables/0"},
                "doclang: the cut table is named as incomplete");
    }
    {
        // Cut in the middle of a tag: the half-written tag is not text.
        for (const char* tail :
             {"<text><location value=\"10\"/><location value=\"7", "<text>Words then </te",
              "<tex"}) {
            docv1::Document doc;
            std::vector<vlmv1::PageWarning> warnings;
            const auto [ok, error] = map(head + tail, &doc, &warnings);
            require(ok, std::string("doclang: an answer cut inside a tag maps: ") + error);
            for (const auto& item : doc.texts()) {
                require(base(item).text().find('<') == std::string::npos &&
                            base(item).text().find("value=") == std::string::npos,
                        std::string("doclang: a half-written tag never reaches the text: \"") +
                            base(item).text() + "\"");
            }
            require(find_text(doc, "Whole paragraph.") != nullptr,
                    "doclang: the whole elements before a cut tag are kept");
        }
    }
    {
        // Nothing to salvage is still not a page.
        docv1::Document doc;
        std::vector<vlmv1::PageWarning> warnings;
        require(!map("I cannot read this page.", &doc, &warnings).first,
                "doclang: prose with no <doclang> is not a fragment");
        docv1::Document prose;
        require(!map("<doclang> is the format I was asked for, but", &prose, &warnings).first,
                "doclang: prose after an opening tag builds no item and is not a page");
    }
}

// The 2B, asked for table, formula and layout together, returns a table's
// region and caption and no cells. The TableItem stays; the page must say
// its content is missing (#49); RTX 4080 through vLLM, 2026-12-01.
void verify_doclang_table_without_cells_is_reported() {
    const std::string tables_without_cells =
        "<doclang><table><location value=\"81\"/><location value=\"43\"/>"
        "<location value=\"430\"/><location value=\"77\"/><caption><location value=\"60\"/>"
        "<location value=\"84\"/><location value=\"451\"/><location value=\"104\"/>"
        "Table 3: (caption text cut)</caption></table><table><location value=\"81\"/>"
        "<location value=\"113\"/><location value=\"430\"/><location value=\"138\"/>"
        "<caption><location value=\"60\"/><location value=\"144\"/>"
        "<location value=\"452\"/><location value=\"172\"/>Table 4: (caption text cut)"
        "</caption></table><table><location value=\"110\"/><location value=\"179\"/>"
        "<location value=\"401\"/><location value=\"201\"/><caption>"
        "<location value=\"60\"/><location value=\"207\"/><location value=\"452\"/>"
        "<location value=\"228\"/>Table 5: (caption text cut)</caption></table></doclang>";
    std::vector<vlmv1::PageWarning> warnings;
    docv1::Document doc;
    std::string error;
    require(vlm::mapping::map_response(vlmv1::RESPONSE_FORMAT_DOCLANG, tables_without_cells,
                                       page_context(1240, 1754), &doc, &error, &warnings),
            "doclang: tables without cells map: " + error);
    require(doc.tables_size() == 3, "doclang: the three located tables stay");
    require(warnings.size() == 3,
            "doclang: each table without cells is reported, got " +
                std::to_string(warnings.size()) + " warnings");
    for (int i = 0; i < 3; i++) {
        const docv1::TableItem& table = doc.tables(i);
        require(table.data().num_rows() == 0 && table.data().table_cells_size() == 0 &&
                    table.captions_size() == 1 && table.prov_size() == 1 &&
                    table.prov(0).bbox().r() < 1240 - 1,
                "doclang: the table keeps its box and caption and has no cells");
        require(warnings[i].code() == vlmv1::PAGE_WARNING_CODE_TABLE_CELLS_MISSING &&
                    warnings[i].ref() == "#/tables/" + std::to_string(i) &&
                    warnings[i].message().find("no cells") != std::string::npos,
                "doclang: the warning names the table: " + warnings[i].ref() + " " +
                    warnings[i].message());
    }

    // A table that came back with cells raises nothing.
    warnings.clear();
    docv1::Document filled;
    require(vlm::mapping::map_response(
                vlmv1::RESPONSE_FORMAT_DOCLANG,
                "<doclang><table><location value=\"81\"/><location value=\"43\"/>"
                "<location value=\"430\"/><location value=\"77\"/><fcel/>a<fcel/>b<nl/>"
                "</table></doclang>",
                page_context(1240, 1754), &filled, &error, &warnings) &&
                filled.tables(0).data().table_cells_size() == 2 && warnings.empty(),
            "doclang: a table with cells is not warned about");

    // A table element with neither a location nor cells still yields the
    // item, and the same warning without a region.
    warnings.clear();
    docv1::Document unlocated;
    require(vlm::mapping::map_response(vlmv1::RESPONSE_FORMAT_DOCLANG,
                                       "<doclang><table></table></doclang>",
                                       page_context(1240, 1754), &unlocated, &error, &warnings),
            "doclang: an empty table element maps: " + error);
    require(unlocated.tables_size() == 1 && warnings.size() == 1 &&
                warnings[0].code() == vlmv1::PAGE_WARNING_CODE_TABLE_CELLS_MISSING &&
                warnings[0].message().find("no region") != std::string::npos,
            "doclang: an empty unlocated table is reported too");
}

void verify_mineru2_unsupported() {
    docv1::Document doc;
    std::string error;
    require(!vlm::mapping::map_response(vlmv1::RESPONSE_FORMAT_MINERU2, "anything", page_context(),
                                        &doc, &error),
            "mineru2: not mapped");
    require(error.find("MinerU2") != std::string::npos, "mineru2: typed message, got: " + error);

    error.clear();
    require(!vlm::mapping::map_response(vlmv1::RESPONSE_FORMAT_SURYA_HTML, "anything",
                                        page_context(), &doc, &error),
            "surya_html: not mapped");
    require(error.find("surya_html") != std::string::npos,
            "surya_html: typed message, got: " + error);

    error.clear();
    require(!vlm::mapping::map_response(vlmv1::RESPONSE_FORMAT_LIGHTONOCR_MARKDOWN, "anything",
                                        page_context(), &doc, &error),
            "lightonocr_markdown: not mapped");
    require(error.find("lightonocr_markdown") != std::string::npos,
            "lightonocr_markdown: typed message, got: " + error);

    error.clear();
    require(!vlm::mapping::map_response(vlmv1::RESPONSE_FORMAT_UNLIMITED_OCR2, "anything",
                                        page_context(), &doc, &error),
            "unlimited_ocr2: not mapped");
    require(error.find("unlimited_ocr2") != std::string::npos,
            "unlimited_ocr2: typed message, got: " + error);
}

}  // namespace

int main() {
    try {
        verify_deepseekocr_markdown();
        verify_unlimited_ocr_markdown();
        verify_chandra_html();
        verify_dots_json();
        verify_an_unusable_layout_answer_is_a_mapping_failure();
        verify_nemotron_parse_v2();
        verify_nemotron_parse_v3_5();
        verify_dropped_content_is_reported();
        verify_doclang();
        verify_doclang_located_captions_without_text();
        verify_doclang_inline_runs_keep_the_host_box();
        verify_doclang_table_without_cells_is_reported();
        verify_doclang_rtl_text_is_kept();
        verify_doclang_rtl_inside_cdata();
        verify_doclang_block_closed_by_the_wrong_tag();
        verify_doclang_answer_without_closing_tag();
        verify_mineru2_unsupported();
    } catch (const std::exception& error) {
        std::println(stderr, "{}", error.what());
        return 1;
    }
    std::println("docling-formats-test passed");
    return 0;
}
