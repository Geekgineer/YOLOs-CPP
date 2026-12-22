#pragma once

// Parse Ultralytics ONNX custom metadata "names" (Python dict string).

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <cctype>
#include <regex>
#include <string>
#include <utility>
#include <vector>

namespace yolos {
namespace onnxmeta {

namespace detail {

inline void appendUtf8(std::string& out, unsigned long cp) {
    if (cp < 0x80) {
        out += static_cast<char>(cp);
        return;
    }
    const int extra = cp < 0x800 ? 1 : cp < 0x10000 ? 2 : 3;
    const unsigned long lead = (0xF00UL >> (extra + 1)) & 0xFF;
    out += static_cast<char>(lead | (cp >> (6 * extra)));
    for (int shift = 6 * (extra - 1); shift >= 0; shift -= 6) {
        out += static_cast<char>(0x80 | ((cp >> shift) & 0x3F));
    }
}

/// Read a Python string literal body starting at `pos`, just past the opening
/// `quote`. Leaves `pos` past the closing quote; false if there is none.
inline bool readPyString(const std::string& s, size_t& pos, char quote, std::string& out) {
    while (pos < s.size()) {
        const char c = s[pos++];
        if (c == quote) {
            return true;
        }
        if (c != '\\' || pos >= s.size()) {
            out += c;
            continue;
        }
        const char e = s[pos++];
        const size_t digits = e == 'x' ? 2 : e == 'u' ? 4 : e == 'U' ? 8 : 0;
        if (digits != 0) {
            const std::string hex = s.substr(pos, digits);
            if (hex.size() == digits &&
                hex.find_first_not_of("0123456789abcdefABCDEF") == std::string::npos) {
                appendUtf8(out, std::stoul(hex, nullptr, 16));
                pos += digits;
                continue;
            }
        }
        switch (e) {
            case 'n': out += '\n'; break;
            case 'r': out += '\r'; break;
            case 't': out += '\t'; break;
            case '\\': case '\'': case '"': out += e; break;
            default: out += '\\'; out += e; break;  // not an escape: keep as is
        }
    }
    return false;
}

} // namespace detail

inline std::vector<std::string> parseUltralyticsNamesMetadata(const std::string& raw) {
    std::vector<std::pair<int, std::string>> pairs;
    // e.g. {0: 'person', 1: "bird's nest", ...}
    const std::regex key(R"((\d+)\s*:\s*(['"]))");
    size_t pos = 0;
    std::smatch m;
    while (std::regex_search(raw.cbegin() + pos, raw.cend(), m, key)) {
        const int idx = std::stoi(m[1].str());
        pos += m.position(0) + m.length(0);
        std::string name;
        if (!detail::readPyString(raw, pos, *m[2].first, name)) {
            break;
        }
        pairs.emplace_back(idx, std::move(name));
    }
    if (pairs.empty()) {
        return {};
    }
    std::sort(pairs.begin(), pairs.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    std::vector<std::string> out;
    out.reserve(pairs.size());
    for (const auto& p : pairs) {
        out.push_back(p.second);
    }
    return out;
}

/// Read an arbitrary custom metadata string from an ONNX session (empty if absent).
inline std::string tryGetCustomMetadata(const Ort::Session& session, const std::string& key) {
    Ort::AllocatorWithDefaultOptions allocator;
    Ort::ModelMetadata meta = session.GetModelMetadata();
    auto valueAlloc = meta.LookupCustomMetadataMapAllocated(key.c_str(), allocator);
    if (!valueAlloc) {
        return {};
    }
    const char* p = valueAlloc.get();
    return (p && *p) ? std::string(p) : std::string();
}

/// Read Ultralytics `names` custom metadata from an ONNX session, if present.
inline std::vector<std::string> tryGetExportedClassNames(const Ort::Session& session) {
    const std::string raw = tryGetCustomMetadata(session, "names");
    if (raw.empty()) {
        return {};
    }
    return parseUltralyticsNamesMetadata(raw);
}

} // namespace onnxmeta
} // namespace yolos
