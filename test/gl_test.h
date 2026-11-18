// Shared fixture and trace helpers for tests that run against //test/mock_gl.
#pragma once
#include <GLES3/gl3.h>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <sstream>
#include <string>
#include <vector>

namespace gltest {

// js("gl.enable", GL_BLEND) -> "gl.enable(3042);"   js("gl.bindBuffer", GL_UNIFORM_BUFFER, "B[99]") -> ...
inline void jsArgs(std::ostringstream&) {}
template <class T, class... Rest>
void jsArgs(std::ostringstream& o, const T& first, const Rest&... rest) {
    o << first;
    if (sizeof...(rest)) o << ',';
    jsArgs(o, rest...);
}
template <class... A>
std::string js(const char* fn, const A&... args) {
    std::ostringstream o;
    o << fn << '(';
    jsArgs(o, args...);
    o << ");";
    return o.str();
}

// Number of logged calls that start with `prefix`, among those from index `from` on.
inline int calls(const std::string& prefix, size_t from = 0) {
    return int(std::count_if(g_log.begin() + std::ptrdiff_t(std::min(from, g_log.size())), g_log.end(),
                             [&](const std::string& s) { return s.rfind(prefix, 0) == 0; }));
}
inline std::ptrdiff_t firstIndex(const std::string& prefix, size_t from = 0) {
    for (size_t i = from; i < g_log.size(); ++i)
        if (g_log[i].rfind(prefix, 0) == 0) return std::ptrdiff_t(i);
    return -1;
}
inline std::string trace(size_t from = 0) {
    std::string s = "\ntrace:\n";
    for (size_t i = from; i < g_log.size(); ++i) s += "  " + g_log[i] + "\n";
    return s;
}

// Succeeds when the given calls all occur, in this order (not necessarily adjacent).
// With `from`, only the calls from that index on are looked at.
inline ::testing::AssertionResult inOrder(std::initializer_list<std::string> prefixes, size_t from = 0) {
    const size_t start = from;
    for (const std::string& p : prefixes) {
        const std::ptrdiff_t at = firstIndex(p, from);
        if (at < 0) return ::testing::AssertionFailure() << "missing or out of order: " << p << trace(start);
        from = size_t(at) + 1;
    }
    return ::testing::AssertionSuccess();
}

// The bytes of the first upload of the frame's uniform buffer logged from `from` on.
inline std::vector<int> uploaded(size_t from) {
    std::vector<int> bytes;
    const std::string open = "gl.bufferData(" + std::to_string(GL_UNIFORM_BUFFER) + ",new Uint8Array([";
    const std::ptrdiff_t at = firstIndex(open, from);
    if (at < 0) return bytes;
    const std::string& line = g_log[size_t(at)];
    for (size_t i = open.size(); i < line.size() && line[i] != ']'; ++i) {
        if (line[i] == ',') continue;
        size_t used = 0;
        bytes.push_back(std::stoi(line.substr(i), &used));
        i += used - 1;
    }
    return bytes;
}

// Resets the fake context in the constructor, so a test can adjust g_gl
// (extensions, query answers) before it creates a glcb::Device.
class GlTest : public ::testing::Test {
protected:
    GlTest() {
        g_gl = MockGl{};
        g_log.clear();
    }
};

}  // namespace gltest
