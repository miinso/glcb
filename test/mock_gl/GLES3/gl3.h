// Mock GLES 3.0 for host tests.
//
// Every call is appended to g_log as the equivalent WebGL2 JavaScript statement
// (object ids become P[n], B[n], V[n], T[n], S[n], F[n]). Tests assert on that
// trace, and tools/replay runs the same trace in a real browser.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <algorithm>
#include <string>
#include <utility>
#include <vector>

typedef unsigned GLuint;
typedef unsigned GLenum;
typedef int GLint;
typedef int GLsizei;
typedef unsigned GLbitfield;
typedef float GLfloat;
typedef unsigned char GLboolean;
typedef char GLchar;
typedef unsigned char GLubyte;
typedef uint64_t GLuint64;
typedef struct __GLsync* GLsync;
typedef ptrdiff_t GLsizeiptr;
typedef ptrdiff_t GLintptr;

enum : unsigned {
    GL_NONE = 0, GL_ZERO = 0, GL_ONE = 1,
    GL_POINTS = 0, GL_LINES = 1, GL_LINE_STRIP = 3, GL_TRIANGLES = 4, GL_TRIANGLE_STRIP = 5,
    GL_LESS = 0x201, GL_LEQUAL = 0x203, GL_GREATER = 0x204,
    GL_SRC_ALPHA = 0x302, GL_ONE_MINUS_SRC_ALPHA = 0x303,
    GL_FRONT = 0x404, GL_BACK = 0x405, GL_FRONT_AND_BACK = 0x408,
    GL_CULL_FACE = 0xB44, GL_DEPTH_TEST = 0xB71, GL_BLEND = 0xBE2,
    GL_POLYGON_OFFSET_FILL = 0x8037, GL_RASTERIZER_DISCARD = 0x8C89,
    GL_UNSIGNED_BYTE = 0x1401, GL_UNSIGNED_SHORT = 0x1403, GL_UNSIGNED_INT = 0x1405, GL_INT = 0x1404, GL_FLOAT = 0x1406,
    GL_TEXTURE_2D = 0xDE1, GL_TEXTURE_CUBE_MAP = 0x8513, GL_TEXTURE0 = 0x84C0,
    GL_UNIFORM_BUFFER = 0x8A11, GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT = 0x8A34,
    GL_MAX_VERTEX_ATTRIBS = 0x8869, GL_MAX_VERTEX_TEXTURE_IMAGE_UNITS = 0x8B4C, GL_MAX_UNIFORM_BLOCK_SIZE = 0x8A30,
    GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_ATTRIBS = 0x8C8B,
    GL_COPY_WRITE_BUFFER = 0x8F37, GL_TRANSFORM_FEEDBACK_BUFFER = 0x8C8E,
    GL_ARRAY_BUFFER = 0x8892, GL_STREAM_DRAW = 0x88E0, GL_DYNAMIC_COPY = 0x88EA, GL_FRAMEBUFFER = 0x8D40,
    GL_COLOR_BUFFER_BIT = 0x4000, GL_DEPTH_BUFFER_BIT = 0x100,
    GL_DEPTH_ATTACHMENT = 0x8D00, GL_DEPTH = 0x1801,
    GL_QUERY_RESULT = 0x8866, GL_QUERY_RESULT_AVAILABLE = 0x8867,
    GL_FALSE = 0, GL_TRUE = 1, GL_MAP_READ_BIT = 1, GL_RGBA = 0x1908,
    GL_STREAM_READ = 0x88E1, GL_PIXEL_PACK_BUFFER = 0x88EB, GL_COPY_READ_BUFFER = 0x8F36,
    GL_SYNC_GPU_COMMANDS_COMPLETE = 0x9117, GL_ALREADY_SIGNALED = 0x911A, GL_TIMEOUT_EXPIRED = 0x911B,
    GL_CONDITION_SATISFIED = 0x911C, GL_WAIT_FAILED = 0x911D,
    GL_FRAGMENT_SHADER = 0x8B30, GL_VERTEX_SHADER = 0x8B31,
    GL_COMPILE_STATUS = 0x8B81, GL_LINK_STATUS = 0x8B82,
    GL_INTERLEAVED_ATTRIBS = 0x8C8C, GL_SEPARATE_ATTRIBS = 0x8C8D,
    GL_INVALID_INDEX = 0xFFFFFFFFu,
    GL_EXTENSIONS = 0x1F03, GL_NUM_EXTENSIONS = 0x821D,
    GL_COLOR_ATTACHMENT0 = 0x8CE0, GL_FRAMEBUFFER_COMPLETE = 0x8CD5, GL_FRAMEBUFFER_UNSUPPORTED = 0x8CDD,
    GL_MAX_DRAW_BUFFERS = 0x8824, GL_MAX_COLOR_ATTACHMENTS = 0x8CDF, GL_MAX_TEXTURE_IMAGE_UNITS = 0x8872,
    GL_MAX_TEXTURE_SIZE = 0xD33, GL_PIXEL_UNPACK_BUFFER = 0x88EC, GL_STATIC_DRAW = 0x88E4,
    GL_TEXTURE_MAG_FILTER = 0x2800, GL_TEXTURE_MIN_FILTER = 0x2801, GL_NEAREST = 0x2600,
    GL_RED = 0x1903, GL_RG = 0x8227, GL_RGB = 0x1907,
    GL_RED_INTEGER = 0x8D94, GL_RG_INTEGER = 0x8228, GL_RGB_INTEGER = 0x8D98, GL_RGBA_INTEGER = 0x8D99,
    GL_R32F = 0x822E, GL_RG32F = 0x8230, GL_RGB32F = 0x8815, GL_RGBA32F = 0x8814,
    GL_R32I = 0x8235, GL_RG32I = 0x823B, GL_RGB32I = 0x8D83, GL_RGBA32I = 0x8D82,
    GL_R32UI = 0x8236, GL_RG32UI = 0x823C, GL_RGB32UI = 0x8D71, GL_RGBA32UI = 0x8D70,
};

// What the fake context supports and how its queries answer.
struct MockGl {
    bool multiDraw = true, clipControl = true, polygonOffsetClamp = true,
         polygonMode = true, depthClamp = true, timerQuery = false,
         colorBufferFloat = true, floatBlend = true, textureFloatLinear = true;
    // A native context's extension strings: those that are on, and those ANGLE
    // would turn on when asked (GL_REQUESTABLE_EXTENSIONS_ANGLE).
    std::vector<std::string> extensions, requestable;
    bool queryReady = false;       // GL_QUERY_RESULT_AVAILABLE
    unsigned queryResultNs = 0;    // GL_QUERY_RESULT
    bool gpuDisjoint = false;      // GL_GPU_DISJOINT_EXT
    int uboAlign = 256;
    // Limits, at the minimum GLES 3.0 allows.
    int maxTfSeparate = 4, maxVertexAttribs = 16, maxUniformBlockSize = 16384, maxVertexTextureUnits = 16;
    int maxTextureSize = 2048, maxDrawBuffers = 4, maxColorAttachments = 4, maxTextureUnits = 16;
    unsigned unpackBuffer = 0;     // what is bound to GL_PIXEL_UNPACK_BUFFER
    unsigned framebufferStatus = GL_FRAMEBUFFER_COMPLETE;  // what glCheckFramebufferStatus answers
    // Framebuffers: the first one a device creates is F[60].
    unsigned nextFramebuffer = 60;
    unsigned nextQuery = 500;

    // Buffers: the first one a device creates (its frame UBO) is B[99].
    unsigned nextBuffer = 99;
    // Vertex arrays a device creates count up from V[50]; lower ids are the application's.
    unsigned nextVertexArray = 50;
    // So do its textures, from T[80].
    unsigned nextTexture = 80;

    // Fences and readback.
    unsigned nextSync = 1;
    GLenum waitResult = GL_TIMEOUT_EXPIRED;  // what glClientWaitSync answers
    std::vector<uint8_t> readbackData;       // what a staging buffer "contains"; padded with zeros
    bool mapFails = false;                   // glMapBufferRange returns null

    // Shaders and programs. Ids count up from here.
    unsigned nextShader = 1, nextProgram = 100;
    std::string compileErrorIfContains;     // a shader whose source contains this fails to compile
    bool linkOk = true;
    std::vector<std::string> missingNames;  // uniform blocks / uniforms the linked program does not have
    std::vector<std::string> sources;                                // shader id -> source
    std::vector<std::pair<unsigned, unsigned>> attachments;          // (program, shader)
    std::vector<std::pair<unsigned, std::string>> blocks, uniforms;  // index / location -> (program, name)
};
inline MockGl g_gl;
inline std::vector<std::string> g_log;

namespace mockgl {
template <class... A>
void log(const char* fmt, A... a) {
    const int n = std::snprintf(nullptr, 0, fmt, a...);
    std::string s(size_t(n), '\0');
    std::snprintf(&s[0], size_t(n) + 1, fmt, a...);
    g_log.push_back(s);
}
inline void log(const char* s) { g_log.push_back(s); }
inline std::string bytes(const void* d, size_t n) {
    std::string s = "new Uint8Array([";
    const uint8_t* p = static_cast<const uint8_t*>(d);
    for (size_t i = 0; i < n; ++i) { s += std::to_string(p[i]); if (i + 1 < n) s += ','; }
    return s + "])";
}
inline std::string quote(const std::string& text) {
    std::string out = "\"";
    for (char c : text) {
        if (c == '\n') out += "\\n";
        else if (c == '"' || c == '\\') { out += '\\'; out += c; }
        else out += c;
    }
    return out + "\"";
}
inline bool compiles(unsigned shader) {
    const std::string& bad = g_gl.compileErrorIfContains;
    return bad.empty() || g_gl.sources[shader].find(bad) == std::string::npos;
}
inline bool missing(const char* name) {
    return std::find(g_gl.missingNames.begin(), g_gl.missingNames.end(), name) != g_gl.missingNames.end();
}
inline void copyLog(const char* text, GLsizei bufSize, GLsizei* length, GLchar* out) {
    const int n = std::snprintf(out, size_t(bufSize), "%s", text);
    if (length) *length = n < bufSize ? n : bufSize - 1;
}
}  // namespace mockgl

inline void glGetIntegerv(GLenum pname, GLint* v) {
    if (pname == GL_UNIFORM_BUFFER_OFFSET_ALIGNMENT) *v = g_gl.uboAlign;
    else if (pname == GL_MAX_TRANSFORM_FEEDBACK_SEPARATE_ATTRIBS) *v = g_gl.maxTfSeparate;
    else if (pname == GL_MAX_VERTEX_ATTRIBS) *v = g_gl.maxVertexAttribs;
    else if (pname == GL_MAX_VERTEX_TEXTURE_IMAGE_UNITS) *v = g_gl.maxVertexTextureUnits;
    else if (pname == GL_MAX_UNIFORM_BLOCK_SIZE) *v = g_gl.maxUniformBlockSize;
    else if (pname == GL_MAX_TEXTURE_SIZE) *v = g_gl.maxTextureSize;
    else if (pname == GL_MAX_DRAW_BUFFERS) *v = g_gl.maxDrawBuffers;
    else if (pname == GL_MAX_COLOR_ATTACHMENTS) *v = g_gl.maxColorAttachments;
    else if (pname == GL_MAX_TEXTURE_IMAGE_UNITS) *v = g_gl.maxTextureUnits;
    else if (pname == 0x8FBB /* GL_GPU_DISJOINT_EXT */) *v = g_gl.gpuDisjoint;
    else if (pname == GL_NUM_EXTENSIONS) *v = GLint(g_gl.extensions.size());
    else if (pname == 0x93A9 /* GL_NUM_REQUESTABLE_EXTENSIONS_ANGLE */) *v = GLint(g_gl.requestable.size());
    else *v = 0;
}
inline const GLubyte* glGetStringi(GLenum name, GLuint index) {
    const std::vector<std::string>* list = nullptr;
    if (name == GL_EXTENSIONS) list = &g_gl.extensions;
    if (name == 0x93A8 /* GL_REQUESTABLE_EXTENSIONS_ANGLE */) list = &g_gl.requestable;
    if (!list || index >= list->size()) return nullptr;
    return reinterpret_cast<const GLubyte*>((*list)[index].c_str());
}
inline void glGenBuffers(GLsizei n, GLuint* b) {
    for (GLsizei i = 0; i < n; ++i) {
        b[i] = g_gl.nextBuffer++;
        mockgl::log("B[%u]=gl.createBuffer();", b[i]);
    }
}
inline void glDeleteBuffers(GLsizei n, const GLuint* b) {
    for (GLsizei i = 0; i < n; ++i)
        if (b[i]) mockgl::log("gl.deleteBuffer(B[%u]);", b[i]);
}
inline GLsync glFenceSync(GLenum condition, GLbitfield flags) {
    const unsigned id = g_gl.nextSync++;
    mockgl::log("SY[%u]=gl.fenceSync(%u,%u);", id, condition, flags);
    return reinterpret_cast<GLsync>(uintptr_t(id));
}
inline GLenum glClientWaitSync(GLsync sync, GLbitfield flags, GLuint64 timeout) {
    mockgl::log("gl.clientWaitSync(SY[%u],%u,%u);", unsigned(reinterpret_cast<uintptr_t>(sync)), flags, unsigned(timeout));
    return g_gl.waitResult;
}
inline void glDeleteSync(GLsync sync) { mockgl::log("gl.deleteSync(SY[%u]);", unsigned(reinterpret_cast<uintptr_t>(sync))); }
inline void glFlush() { mockgl::log("gl.flush();"); }
inline void glCopyBufferSubData(GLenum readTarget, GLenum writeTarget, GLintptr readOffset, GLintptr writeOffset, GLsizeiptr size) {
    mockgl::log("gl.copyBufferSubData(%u,%u,%d,%d,%d);", readTarget, writeTarget, int(readOffset), int(writeOffset), int(size));
}
inline void glReadPixels(GLint x, GLint y, GLsizei w, GLsizei h, GLenum format, GLenum type, void* offset) {
    mockgl::log("gl.readPixels(%d,%d,%d,%d,%u,%u,%d);", x, y, w, h, format, type, int(reinterpret_cast<uintptr_t>(offset)));
}
// Native GLES reads a buffer by mapping it. WebGL2 has no such call, so these
// two lines are not JavaScript: a trace that contains them is not replayable.
inline void* glMapBufferRange(GLenum target, GLintptr offset, GLsizeiptr length, GLbitfield access) {
    mockgl::log("native.mapBufferRange(%u,%d,%d,%u);", target, int(offset), int(length), access);
    if (g_gl.mapFails) return nullptr;
    if (g_gl.readbackData.size() < size_t(offset + length)) g_gl.readbackData.resize(size_t(offset + length));
    return g_gl.readbackData.data() + offset;
}
inline GLboolean glUnmapBuffer(GLenum target) {
    mockgl::log("native.unmapBuffer(%u);", target);
    return GL_TRUE;
}
inline void glGenQueries(GLsizei, GLuint* q) { *q = g_gl.nextQuery++; mockgl::log("Q[%u]=gl.createQuery();", *q); }
inline void glDeleteQueries(GLsizei, const GLuint*) {}
inline void glBeginQuery(GLenum t, GLuint q) { mockgl::log("gl.beginQuery(%u,Q[%u]);", t, q); }
inline void glEndQuery(GLenum t) { mockgl::log("gl.endQuery(%u);", t); }
inline void glGetQueryObjectuiv(GLuint q, GLenum pname, GLuint* v) {
    mockgl::log("gl.getQueryParameter(Q[%u],%u);", q, pname);
    *v = pname == GL_QUERY_RESULT_AVAILABLE ? GLuint(g_gl.queryReady) : g_gl.queryResultNs;
}
inline GLuint glCreateShader(GLenum type) {
    const GLuint id = g_gl.nextShader++;
    if (g_gl.sources.size() <= id) g_gl.sources.resize(id + 1);
    mockgl::log("SH[%u]=gl.createShader(%u);", id, type);
    return id;
}
inline void glShaderSource(GLuint s, GLsizei count, const GLchar* const* strings, const GLint*) {
    std::string text;
    for (GLsizei i = 0; i < count; ++i) text += strings[i];
    g_gl.sources[s] = text;
    mockgl::log("gl.shaderSource(SH[%u],%s);", s, mockgl::quote(text).c_str());
}
inline void glCompileShader(GLuint s) { mockgl::log("gl.compileShader(SH[%u]);", s); }
inline void glGetShaderiv(GLuint s, GLenum pname, GLint* v) {
    mockgl::log("gl.getShaderParameter(SH[%u],%u);", s, pname);
    *v = pname == GL_COMPILE_STATUS ? mockgl::compiles(s) : 0;
}
inline void glGetShaderInfoLog(GLuint s, GLsizei bufSize, GLsizei* length, GLchar* out) {
    mockgl::log("gl.getShaderInfoLog(SH[%u]);", s);
    mockgl::copyLog("ERROR: mock compile failure", bufSize, length, out);
}
inline void glDeleteShader(GLuint s) { mockgl::log("gl.deleteShader(SH[%u]);", s); }
inline GLuint glCreateProgram() {
    const GLuint id = g_gl.nextProgram++;
    mockgl::log("P[%u]=gl.createProgram();", id);
    return id;
}
inline void glAttachShader(GLuint p, GLuint s) {
    g_gl.attachments.emplace_back(p, s);
    mockgl::log("gl.attachShader(P[%u],SH[%u]);", p, s);
}
inline void glDetachShader(GLuint p, GLuint s) { mockgl::log("gl.detachShader(P[%u],SH[%u]);", p, s); }
inline void glTransformFeedbackVaryings(GLuint p, GLsizei count, const GLchar* const* names, GLenum mode) {
    std::string list;
    for (GLsizei i = 0; i < count; ++i) list += mockgl::quote(names[i]) + (i + 1 < count ? "," : "");
    mockgl::log("gl.transformFeedbackVaryings(P[%u],[%s],%u);", p, list.c_str(), mode);
}
inline void glLinkProgram(GLuint p) { mockgl::log("gl.linkProgram(P[%u]);", p); }
inline void glGetProgramiv(GLuint p, GLenum pname, GLint* v) {
    mockgl::log("gl.getProgramParameter(P[%u],%u);", p, pname);
    bool ok = g_gl.linkOk;
    for (const auto& a : g_gl.attachments)
        if (a.first == p && !mockgl::compiles(a.second)) ok = false;
    *v = pname == GL_LINK_STATUS ? ok : 0;
}
inline void glGetProgramInfoLog(GLuint p, GLsizei bufSize, GLsizei* length, GLchar* out) {
    mockgl::log("gl.getProgramInfoLog(P[%u]);", p);
    mockgl::copyLog("ERROR: mock link failure", bufSize, length, out);
}
inline void glDeleteProgram(GLuint p) { mockgl::log("gl.deleteProgram(P[%u]);", p); }
// Lookups are not logged on their own: the binding call that uses the result
// logs the lookup inline, so the trace stays valid against real indices.
inline GLuint glGetUniformBlockIndex(GLuint p, const GLchar* name) {
    if (mockgl::missing(name)) return GL_INVALID_INDEX;
    g_gl.blocks.emplace_back(p, name);
    return GLuint(g_gl.blocks.size() - 1);
}
inline void glUniformBlockBinding(GLuint p, GLuint index, GLuint slot) {
    mockgl::log("gl.uniformBlockBinding(P[%u],gl.getUniformBlockIndex(P[%u],%s),%u);", p, p,
                mockgl::quote(g_gl.blocks[index].second).c_str(), slot);
}
inline GLint glGetUniformLocation(GLuint p, const GLchar* name) {
    if (mockgl::missing(name)) return -1;
    g_gl.uniforms.emplace_back(p, name);
    return GLint(g_gl.uniforms.size() - 1);
}
inline void glUniform1i(GLint location, GLint v) {
    const auto& u = g_gl.uniforms[size_t(location)];
    mockgl::log("gl.uniform1i(gl.getUniformLocation(P[%u],%s),%d);", u.first, mockgl::quote(u.second).c_str(), v);
}
inline void glUseProgram(GLuint p) { mockgl::log("gl.useProgram(P[%u]);", p); }
inline void glEnable(GLenum c) { mockgl::log("gl.enable(%u);", c); }
inline void glDisable(GLenum c) { mockgl::log("gl.disable(%u);", c); }
inline void glCullFace(GLenum c) { mockgl::log("gl.cullFace(%u);", c); }
inline void glDepthMask(GLboolean b) { mockgl::log("gl.depthMask(%s);", b ? "true" : "false"); }
inline void glDepthFunc(GLenum f) { mockgl::log("gl.depthFunc(%u);", f); }
inline void glBlendFuncSeparate(GLenum a, GLenum b, GLenum c, GLenum d) { mockgl::log("gl.blendFuncSeparate(%u,%u,%u,%u);", a, b, c, d); }
inline void glPolygonOffset(GLfloat f, GLfloat u) { mockgl::log("gl.polygonOffset(%.9g,%.9g);", double(f), double(u)); }
inline void glViewport(GLint x, GLint y, GLsizei w, GLsizei h) { mockgl::log("gl.viewport(%d,%d,%d,%d);", x, y, w, h); }
inline void glBindFramebuffer(GLenum t, GLuint f) { mockgl::log("gl.bindFramebuffer(%u,F[%u]);", t, f); }
inline void glClearColor(GLfloat r, GLfloat g, GLfloat b, GLfloat a) { mockgl::log("gl.clearColor(%.9g,%.9g,%.9g,%.9g);", double(r), double(g), double(b), double(a)); }
inline void glClearDepthf(GLfloat d) { mockgl::log("gl.clearDepth(%.9g);", double(d)); }
inline void glClear(GLbitfield m) { mockgl::log("gl.clear(%u);", m); }
inline void glGenFramebuffers(GLsizei n, GLuint* f) {
    for (GLsizei i = 0; i < n; ++i) {
        f[i] = g_gl.nextFramebuffer++;
        mockgl::log("F[%u]=gl.createFramebuffer();", f[i]);
    }
}
inline void glDeleteFramebuffers(GLsizei n, const GLuint* f) {
    for (GLsizei i = 0; i < n; ++i)
        if (f[i]) mockgl::log("gl.deleteFramebuffer(F[%u]);", f[i]);
}
inline void glFramebufferTexture2D(GLenum t, GLenum attachment, GLenum textarget, GLuint texture, GLint level) {
    mockgl::log("gl.framebufferTexture2D(%u,%u,%u,T[%u],%d);", t, attachment, textarget, texture, level);
}
inline void glDrawBuffers(GLsizei n, const GLenum* buffers) {
    std::string list;
    for (GLsizei i = 0; i < n; ++i) list += (i ? "," : "") + std::to_string(buffers[i]);
    mockgl::log("gl.drawBuffers([%s]);", list.c_str());
}
inline GLenum glCheckFramebufferStatus(GLenum t) {
    mockgl::log("gl.checkFramebufferStatus(%u);", t);
    return g_gl.framebufferStatus;
}
inline void glInvalidateFramebuffer(GLenum t, GLsizei, const GLenum* a) { mockgl::log("gl.invalidateFramebuffer(%u,[%u]);", t, *a); }
inline void glGenVertexArrays(GLsizei n, GLuint* v) {
    for (GLsizei i = 0; i < n; ++i) {
        v[i] = g_gl.nextVertexArray++;
        mockgl::log("V[%u]=gl.createVertexArray();", v[i]);
    }
}
inline void glDeleteVertexArrays(GLsizei n, const GLuint* v) {
    for (GLsizei i = 0; i < n; ++i) mockgl::log("gl.deleteVertexArray(V[%u]);", v[i]);
}
inline void glBindVertexArray(GLuint v) { mockgl::log("gl.bindVertexArray(V[%u]);", v); }
inline void glEnableVertexAttribArray(GLuint i) { mockgl::log("gl.enableVertexAttribArray(%u);", i); }
inline void glVertexAttribPointer(GLuint i, GLint size, GLenum type, GLboolean normalized, GLsizei stride, const void* offset) {
    mockgl::log("gl.vertexAttribPointer(%u,%d,%u,%s,%d,%d);", i, size, type, normalized ? "true" : "false", stride, int(uintptr_t(offset)));
}
inline void glVertexAttribIPointer(GLuint i, GLint size, GLenum type, GLsizei stride, const void* offset) {
    mockgl::log("gl.vertexAttribIPointer(%u,%d,%u,%d,%d);", i, size, type, stride, int(uintptr_t(offset)));
}
inline void glBindBuffer(GLenum t, GLuint b) {
    if (t == GL_PIXEL_UNPACK_BUFFER) g_gl.unpackBuffer = b;
    mockgl::log("gl.bindBuffer(%u,B[%u]);", t, b);
}
inline void glBufferData(GLenum t, GLsizeiptr n, const void* d, GLenum u) {
    if (d) mockgl::log("gl.bufferData(%u,%s,%u);", t, mockgl::bytes(d, size_t(n)).c_str(), u);
    else mockgl::log("gl.bufferData(%u,%d,%u);", t, int(n), u);  // allocate only
}
inline void glBufferSubData(GLenum t, GLintptr o, GLsizeiptr n, const void* d) { mockgl::log("gl.bufferSubData(%u,%d,%s);", t, int(o), mockgl::bytes(d, size_t(n)).c_str()); }
inline void glBindBufferRange(GLenum t, GLuint s, GLuint b, GLintptr o, GLsizeiptr n) { mockgl::log("gl.bindBufferRange(%u,%u,B[%u],%d,%d);", t, s, b, int(o), int(n)); }
inline void glBindBufferBase(GLenum t, GLuint s, GLuint b) { mockgl::log("gl.bindBufferBase(%u,%u,B[%u]);", t, s, b); }
inline void glActiveTexture(GLenum u) { mockgl::log("gl.activeTexture(%u);", u); }
inline void glBindTexture(GLenum t, GLuint x) { mockgl::log("gl.bindTexture(%u,T[%u]);", t, x); }
inline void glBindSampler(GLuint u, GLuint s) { mockgl::log("gl.bindSampler(%u,S[%u]);", u, s); }
inline void glGenTextures(GLsizei n, GLuint* t) {
    for (GLsizei i = 0; i < n; ++i) {
        t[i] = g_gl.nextTexture++;
        mockgl::log("T[%u]=gl.createTexture();", t[i]);
    }
}
inline void glDeleteTextures(GLsizei n, const GLuint* t) {
    for (GLsizei i = 0; i < n; ++i) mockgl::log("gl.deleteTexture(T[%u]);", t[i]);
}
inline void glTexStorage2D(GLenum t, GLsizei levels, GLenum format, GLsizei w, GLsizei h) { mockgl::log("gl.texStorage2D(%u,%d,%u,%d,%d);", t, levels, format, w, h); }
inline void glTexParameteri(GLenum t, GLenum name, GLint value) { mockgl::log("gl.texParameteri(%u,%u,%d);", t, name, value); }
// With a pixel unpack buffer bound, `pixels` is the offset into it. Without
// one it points at 32-bit texels, which WebGL2 takes as a view of their kind.
inline void glTexSubImage2D(GLenum t, GLint level, GLint x, GLint y, GLsizei w, GLsizei h, GLenum format, GLenum type, const void* pixels) {
    if (g_gl.unpackBuffer) {
        mockgl::log("gl.texSubImage2D(%u,%d,%d,%d,%d,%d,%u,%u,%d);", t, level, x, y, w, h, format, type, int(uintptr_t(pixels)));
        return;
    }
    const size_t lanes = format == GL_RED || format == GL_RED_INTEGER ? 1 : format == GL_RG || format == GL_RG_INTEGER ? 2
                         : format == GL_RGB || format == GL_RGB_INTEGER ? 3 : 4;
    const char* view = type == GL_FLOAT ? "Float32Array" : type == GL_INT ? "Int32Array" : "Uint32Array";
    mockgl::log("gl.texSubImage2D(%u,%d,%d,%d,%d,%d,%u,%u,new %s(%s.buffer));", t, level, x, y, w, h, format, type, view,
                mockgl::bytes(pixels, size_t(w) * size_t(h) * lanes * 4).c_str());
}
inline void glDrawArrays(GLenum m, GLint f, GLsizei c) { mockgl::log("gl.drawArrays(%u,%d,%d);", m, f, c); }
inline void glDrawArraysInstanced(GLenum m, GLint f, GLsizei c, GLsizei n) { mockgl::log("gl.drawArraysInstanced(%u,%d,%d,%d);", m, f, c, n); }
inline void glDrawElements(GLenum m, GLsizei c, GLenum t, const void* o) { mockgl::log("gl.drawElements(%u,%d,%u,%d);", m, c, t, int(uintptr_t(o))); }
inline void glDrawElementsInstanced(GLenum m, GLsizei c, GLenum t, const void* o, GLsizei n) { mockgl::log("gl.drawElementsInstanced(%u,%d,%u,%d,%d);", m, c, t, int(uintptr_t(o)), n); }
inline void glBeginTransformFeedback(GLenum m) { mockgl::log("gl.beginTransformFeedback(%u);", m); }
inline void glEndTransformFeedback() { mockgl::log("gl.endTransformFeedback();"); }
