// Parsing of the Ultralytics ONNX "names" metadata, a Python dict repr.

#include <gtest/gtest.h>

#include <string>
#include <vector>

#include "yolos/core/onnx_metadata.hpp"

namespace {

using Names = std::vector<std::string>;
using yolos::onnxmeta::parseUltralyticsNamesMetadata;

TEST(NamesMetadata, PlainNames) {
    EXPECT_EQ(parseUltralyticsNamesMetadata("{1: 'car', 0: 'person'}"), (Names{"person", "car"}));
}

TEST(NamesMetadata, ApostropheInDoubleQuotedName) {
    EXPECT_EQ(parseUltralyticsNamesMetadata(R"({0: "bird's nest", 1: 'car'})"),
              (Names{"bird's nest", "car"}));
}

TEST(NamesMetadata, DoubleQuoteInSingleQuotedName) {
    EXPECT_EQ(parseUltralyticsNamesMetadata(R"({0: '6" pipe'})"), (Names{"6\" pipe"}));
}

TEST(NamesMetadata, Escapes) {
    // Python: repr({0: 'a\'b"c', 1: 'back\\slash', 2: 'tab\there'})
    EXPECT_EQ(parseUltralyticsNamesMetadata(R"({0: 'a\'b"c', 1: 'back\\slash', 2: 'tab\there'})"),
              (Names{"a'b\"c", "back\\slash", "tab\there"}));
}

TEST(NamesMetadata, CodePointEscapesBecomeUtf8) {
    EXPECT_EQ(parseUltralyticsNamesMetadata(R"({0: 'a\xa0b', 1: '\u200b', 2: '\U000e0001'})"),
              (Names{"a\xc2\xa0" "b", "\xe2\x80\x8b", "\xf3\xa0\x80\x81"}));
}

TEST(NamesMetadata, KeyLikeTextInsideNameIsNotAnEntry) {
    EXPECT_EQ(parseUltralyticsNamesMetadata(R"({0: "ratio 1: '2'"})"), (Names{"ratio 1: '2'"}));
}

}  // namespace
