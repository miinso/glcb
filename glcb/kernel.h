// kernel.h — describes a computation over the elements of some arrays and
// plans the GL program that runs it. C++17, no GL dependency: this only
// produces a ProgramDesc.
//
// A kernel names the arrays it reads and writes, its parameters, and a body
// of GLSL statements. The body sees one element:
//
//   s.<name>        the element of every input, output and temporary
//   P.<name>        the kernel's parameters
//   gid             the index of the element in the launch, from 0
//   iter            which step this is, when the dispatch is repeated: 0, 1, ...
//   load_<name>(i)  element i of a gathered array, and size_<name>() its length
//
//   Kernel accelerate;
//   accelerate.name   = "accelerate";
//   accelerate.in     = {{"vel", vec4}};
//   accelerate.out    = {{"vel", vec4}};
//   accelerate.params = {{"g", vec3}, {"dt", f32}};
//   accelerate.body   = "s.vel.xyz += P.g * P.dt;";
//
//   Kernel move;                          // in: pos, vel   out: pos   params: dt
//   move.body = "s.pos.xyz += s.vel.xyz * P.dt;";
//
// A Program is kernels fused in order: they run one after the other on the
// same element, in one shader and one draw. What an earlier kernel wrote, or
// kept in a temporary, a later one reads from the element and not from an
// array, so the program above reads the arrays vel and pos and writes vel
// and pos. arrays(program) lists them.
//
//   const Program program{{&accelerate, &move}};
//   Layout buffers;                       // where each array of the program lives
//   buffers.in = buffers.out = {Home::Buffer, Home::Buffer};
//   const Plan p = plan(program, buffers);
//
// Where the arrays live decides how the program runs. With every array in a
// buffer it is a transform feedback draw (Backend::Feedback): input i is the
// vertex attribute at location i, output j is captured into target j, and
// one uniform block, glcb_Params on slot kParamsSlot, holds
//
//   ivec4 launch;        // a Launch: x elements, y the first vertex of the draw
//                        // (gid = gl_VertexID - y), z the row length, w the step
//   P<k>_<kernel> k<k>;  // per kernel k that has parameters: a std140 struct of
//                        // Plan::paramSizes[k] bytes, each starting on a multiple of 16
//
// beginBlock() and appendParams() lay those bytes out for one dispatch.
//
// With every array in a texture it is one triangle drawn over a framebuffer
// (Backend::Grid): an element is a texel, the fragment at column x of row y
// runs element y * row length + x, input i is fetched from the fragment's own
// texel of a sampler, output j is colour attachment j, and fragments past the
// launch count are discarded. glcb_Params is the same block. The row length
// is that of the arrays the program reads and writes, which are folded alike;
// it is the last entry of glcb_Shape, after the gathers. Float arrays can be
// written this way only where float textures can be drawn into
// (Profile::floatTargets).
//
// A gathered array is read at any index, so it lives in a texture, whatever
// the backend: gather g is a sampler on texture unit g, and a second block,
// glcb_Shape on slot kShapeSlot, says how each is folded into rows:
//
//   ivec4 arr[G];        // per gather: x = row length - 1, y = elements, z = log2(row length)
//
// Rows are a power of two long, so an index splits into column and row with a
// mask and a shift. A gather sees the array as it was before the dispatch:
// what a kernel writes is not visible to a gather in the same program. The
// inputs of a grid program take the units after the gathers.
//
// A fused program is not bit-identical to its kernels run one by one: the
// compiler rearranges arithmetic across their bodies.
//
// The names go into the shader. Those of arrays, temporaries and parameters
// are members of a struct there, so each is a GLSL identifier that is not a
// word of the language (kReservedWords: flat, sample, input, ...), does not
// start with gl_, webgl_ or _webgl_ and has no two underscores in a row. The
// names of kernels and of gathered arrays only follow a prefix (k0_<kernel>,
// load_<name>): any letters, digits and underscores that put no two
// underscores in a row there. And a kernel with parameters names nothing P.
//
// What cannot be planned comes back as Backend::None with the reason in
// Plan::why. That includes a program too large for the context: pass the
// device's Profile (Device::profile()) so plan() knows its limits.
#pragma once

#include "program_desc.h"
#include "shader.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

namespace glcb {
namespace kernel {

enum class Scalar : uint8_t { F32, I32, U32 };

struct Type {
    Scalar scalar;
    uint8_t lanes;  // 1 to 4
};

struct Var {
    std::string name;
    Type type;
};

struct Kernel {
    std::string name;       // an identifier: part of the names of the kernel's function and parameter struct
    std::vector<Var> in;    // arrays read at the element; a name that is also in `out` is the same member of s
    std::vector<Var> out;   // arrays written at the element
    std::vector<Var> temps; // members of s that are neither read from nor written to an array
    std::vector<Var> params;
    std::string body;
    std::vector<Var> gather;  // arrays read at any index, through load_<name>(i) and size_<name>()
};

struct Program {
    std::vector<const Kernel*> kernels;
};

// The words GLSL ES 3.00 keeps for itself (section 3.8 of its specification):
// its keywords, then the words it reserves for later. None can name a member
// of a struct, so none can name an array, a temporary or a parameter.
inline constexpr std::array kReservedWords = {
    "const", "uniform", "layout", "centroid", "flat", "smooth", "break", "continue", "do", "for", "while", "switch", "case", "default", "if", "else",
    "in", "out", "inout", "float", "int", "void", "bool", "true", "false", "invariant", "discard", "return",
    "mat2", "mat3", "mat4", "mat2x2", "mat2x3", "mat2x4", "mat3x2", "mat3x3", "mat3x4", "mat4x2", "mat4x3", "mat4x4",
    "vec2", "vec3", "vec4", "ivec2", "ivec3", "ivec4", "bvec2", "bvec3", "bvec4", "uint", "uvec2", "uvec3", "uvec4",
    "lowp", "mediump", "highp", "precision",
    "sampler2D", "sampler3D", "samplerCube", "sampler2DShadow", "samplerCubeShadow", "sampler2DArray", "sampler2DArrayShadow",
    "isampler2D", "isampler3D", "isamplerCube", "isampler2DArray", "usampler2D", "usampler3D", "usamplerCube", "usampler2DArray",
    "struct",
    // reserved
    "attribute", "varying", "coherent", "volatile", "restrict", "readonly", "writeonly", "resource", "atomic_uint", "noperspective",
    "patch", "sample", "subroutine", "common", "partition", "active", "asm", "class", "union", "enum", "typedef", "template", "this",
    "goto", "inline", "noinline", "public", "static", "extern", "external", "interface", "long", "short", "double", "half", "fixed", "unsigned", "superp",
    "input", "output", "hvec2", "hvec3", "hvec4", "dvec2", "dvec3", "dvec4", "fvec2", "fvec3", "fvec4", "sampler3DRect", "filter",
    "image1D", "image2D", "image3D", "imageCube", "iimage1D", "iimage2D", "iimage3D", "iimageCube", "uimage1D", "uimage2D", "uimage3D", "uimageCube",
    "image1DArray", "image2DArray", "iimage1DArray", "iimage2DArray", "uimage1DArray", "uimage2DArray",
    "imageBuffer", "iimageBuffer", "uimageBuffer",
    "sampler1D", "sampler1DShadow", "sampler1DArray", "sampler1DArrayShadow", "isampler1D", "isampler1DArray", "usampler1D", "usampler1DArray",
    "sampler2DRect", "sampler2DRectShadow", "isampler2DRect", "usampler2DRect", "samplerBuffer", "isamplerBuffer", "usamplerBuffer",
    "sampler2DMS", "isampler2DMS", "usampler2DMS", "sampler2DMSArray", "isampler2DMSArray", "usampler2DMSArray",
    "sizeof", "cast", "namespace", "using",
};

enum class Home : uint8_t { Buffer, Texture };

// Where each input and output of a program lives, in the order of
// arrays(program). An empty list puts every array of that side in a texture.
// A program's arrays are all in buffers or all in textures so far.
struct Layout {
    std::vector<Home> in, out;
};

// What the context allows. The defaults are what every GLES 3.0 context has.
struct Profile {
    uint32_t captures = 4;        // arrays one transform feedback captures, each into its own buffer
    uint32_t attributes = 16;     // vertex attributes
    uint32_t blockBytes = 16384;  // bytes in a uniform block
    uint32_t vertexUnits = 16;    // texture units a vertex shader can sample
    uint32_t drawBuffers = 4;     // colour attachments one draw writes
    uint32_t fragmentUnits = 16;  // texture units a fragment shader can sample
    bool floatTargets = false;    // float textures can be drawn into (EXT_color_buffer_float)
};

enum class Backend : uint8_t { None, Feedback, Grid };

// The arrays a program reads and writes, each once, in the order its kernels
// first name them. A Layout follows these lists.
struct Arrays {
    std::vector<Var> in, out;
};

struct Plan {
    Backend backend = Backend::None;
    ProgramDesc desc;
    Arrays arrays;                     // Feedback: input i is attribute i, output j is capture j
                                       // Grid: input i is the sampler on unit gathers + i, output j is attachment j
    std::vector<Var> gathers;          // gather g is the sampler on unit g and entry g of glcb_Shape
                                       // Grid: one more entry follows them, the shape of the program's own arrays
    std::vector<uint32_t> paramSizes;  // per kernel: bytes of its std140 parameter struct
    uint32_t blockBytes = 0;           // bytes of glcb_Params: the launch, then the parameter structs
    std::string why;                   // for Backend::None
};

// The uniform buffer slots of glcb_Params and glcb_Shape.
constexpr uint32_t kParamsSlot = 6, kShapeSlot = 7;

// One entry of glcb_Shape: how the texture of a gathered array is folded.
struct Shape {
    int32_t mask = 0;   // row length - 1; the row length is a power of two
    int32_t count = 0;  // elements
    int32_t shift = 0;  // log2(row length)
    int32_t unused = 0;
};

// How an array lies in a texture: element i is texel (i % width, i / width).
// width is a power of two so a kernel finds the texel with a mask and a shift.
struct Fold {
    uint32_t width = 0, rows = 0;
};
constexpr uint32_t kMaxRow = 4096;  // texels in a row, where the context allows as many and the array fits in them

// The fold of `count` elements in a context whose textures may be `maxSide`
// texels a side: one row as long as the next power of two for a small array,
// rows of kMaxRow for a large one, and for one that would take more of those
// than a texture has, rows twice as long, and twice again, as far as the
// context allows. So an array has the rows it had wherever it fitted, and
// 67108864 elements are 8192 rows of 8192 where textures may be 8192 a side.
// {0, 0} if the array fits no texture. An empty array still takes a texel.
inline Fold fold(uint32_t count, uint32_t maxSide) {
    const auto rows = [count](uint32_t width) noexcept { return std::max(1u, count / width + (count % width != 0)); };
    uint32_t width = 1;
    while (width < count && width * 2 <= std::min(kMaxRow, maxSide)) width *= 2;
    while (rows(width) > maxSide && width <= maxSide / 2) width *= 2;
    return rows(width) <= maxSide ? Fold{width, rows(width)} : Fold{};
}
// Rows of a folded texture that the first `count` elements take.
inline uint32_t rowsOf(const Fold& fold, uint32_t count) { return (count + fold.width - 1) / fold.width; }
inline Shape shape(const Fold& fold, uint32_t count) {
    Shape s;
    s.mask = int32_t(fold.width - 1);
    s.count = int32_t(count);
    while ((1u << s.shift) < fold.width) ++s.shift;
    return s;
}

// Lanes of the texel that holds one element of an array that lives in a
// texture. A three-lane array takes four: GLES 3.0 draws into no
// three-channel 32-bit format.
inline uint32_t texelLanes(Type t) { return t.lanes == 3 ? 4u : t.lanes; }

// The texels of a whole folded texture, row after row, for `count` elements
// at `data` (4 bytes a lane, tightly packed): texel i holds element i, and
// what the elements do not fill is zero.
inline std::vector<uint32_t> texels(const void* data, Type type, uint32_t count, const Fold& fold) {
    const size_t lanes = texelLanes(type), bytes = size_t(4) * type.lanes;  // of a texel, and in an element
    std::vector<uint32_t> out(size_t(fold.width) * fold.rows * lanes, 0u);
    const auto* from = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < count; ++i) std::memcpy(&out[i * lanes], from + i * bytes, bytes);
    return out;
}

inline std::string glslType(Type t) {
    assert(t.lanes >= 1 && t.lanes <= 4 && "a type has 1 to 4 lanes");
    static const char* const scalar[] = {"float", "int", "uint"};
    static const char* const vector[] = {"vec", "ivec", "uvec"};
    const size_t s = size_t(t.scalar);
    return t.lanes == 1 ? scalar[s] : vector[s] + std::to_string(t.lanes);
}

// Members of a std140 struct: where each starts, and the bytes the struct takes.
struct Std140 {
    std::vector<uint32_t> offsets;
    uint32_t size = 0;
};

inline Std140 std140(const std::vector<Var>& members) {
    Std140 at;
    uint32_t end = 0;
    for (const Var& m : members) {
        const uint32_t align = m.type.lanes > 2 ? 16u : 4u * m.type.lanes;  // a vec3 is aligned like a vec4
        const uint32_t offset = (end + align - 1) / align * align;
        at.offsets.push_back(offset);
        end = offset + 4u * m.type.lanes;
    }
    at.size = (end + 15u) / 16u * 16u;
    return at;
}  // LCOV_EXCL_LINE: gcov puts only the unwind cleanup on this brace

// The first member of glcb_Params: what one dispatch runs over.
struct Launch {
    int32_t count = 0;  // elements
    int32_t first = 0;  // the first vertex of the draw
    int32_t width = 0;  // elements in a row, for a kernel that works on a grid
    int32_t iter = 0;   // which step this is, when a dispatch is repeated
};

// Starts the bytes of glcb_Params for one dispatch. `block` is reused: what
// it held is dropped, its capacity is kept.
inline void beginBlock(std::vector<uint8_t>& block, const Launch& launch) {
    block.resize(sizeof launch);
    std::memcpy(block.data(), &launch, sizeof launch);
}

// Appends one kernel's parameter struct on the next multiple of 16 and pads
// it with zeros to a multiple of 16, as std140 lays out a struct member.
inline void appendParams(std::vector<uint8_t>& block, const void* params, uint32_t size) {
    if (size == 0) return;
    const size_t at = block.size();
    block.resize(at + (size_t(size) + 15u) / 16u * 16u, 0);
    std::memcpy(block.data() + at, params, size);
}

namespace detail {

// How many of the `arrays` a side of a layout names live in textures.
inline size_t inTextures(const std::vector<Home>& homes, size_t arrays) {
    // A list of another size is the empty one: every array in a texture.
    return homes.size() == arrays ? size_t(std::count(homes.begin(), homes.end(), Home::Texture)) : arrays;
}

// Index of the variable called `name`, or the size of the list.
inline size_t find(const std::vector<Var>& vars, const std::string& name) {
    size_t i = 0;
    while (i < vars.size() && vars[i].name != name) ++i;
    return i;
}

// The element the kernels of a program share.
struct Element {
    std::vector<Var> members;     // of `State`, in the order the kernels first name them
    std::vector<size_t> namedBy;  // per member: the kernel that named it first
    Arrays arrays;
    std::vector<size_t> writtenBy;  // per output array: the kernel that writes it first
    std::vector<Var> gathers;       // each gathered array once, in the order the kernels first name them
    std::vector<size_t> gatheredBy; // per gather: the kernel that named it first
    std::string why;              // set when two uses of a name disagree on its type
};

// Adds `v`, named by kernel `k`, to the element. False if the member is already there.
inline bool add(Element& e, const Program& program, size_t k, const Var& v) {
    const size_t m = find(e.members, v.name);
    if (m == e.members.size()) {
        e.members.push_back(v);
        e.namedBy.push_back(k);
        return true;
    }
    const Type had = e.members[m].type;
    if ((had.scalar != v.type.scalar || had.lanes != v.type.lanes) && e.why.empty())
        e.why = v.name + " is " + glslType(had) + " in kernel " + program.kernels[e.namedBy[m]]->name + " and " +
                glslType(v.type) + " in kernel " + program.kernels[k]->name;
    return false;
}

// Adds the gather `v` of kernel `k`, or says why it cannot be one.
inline void addGather(Element& e, const Program& program, size_t k, const Var& v) {
    if (!e.why.empty()) return;
    const std::string& kernel = program.kernels[k]->name;
    // What an earlier kernel wrote sits in other elements of the same draw, not in the texture.
    const size_t written = find(e.arrays.out, v.name);
    if (written < e.arrays.out.size()) {
        e.why = "kernel " + kernel + " gathers " + v.name + ", which kernel " +
                program.kernels[e.writtenBy[written]]->name +
                " writes earlier in the same program; gather it in a later dispatch";
        return;
    }
    const size_t g = find(e.gathers, v.name);
    if (g == e.gathers.size()) {
        e.gathers.push_back(v);
        e.gatheredBy.push_back(k);
        return;
    }
    const Type had = e.gathers[g].type;
    if (had.scalar != v.type.scalar || had.lanes != v.type.lanes)
        e.why = v.name + " is gathered as " + glslType(had) + " in kernel " + program.kernels[e.gatheredBy[g]]->name +
                " and as " + glslType(v.type) + " in kernel " + kernel;
}

inline Element element(const Program& program) {
    Element e;
    for (size_t k = 0; k < program.kernels.size(); ++k) {
        assert(program.kernels[k] && "a program holds no null kernel");
        const Kernel& kernel = *program.kernels[k];
        // A member no kernel has named yet comes from an array; one an earlier
        // kernel wrote, or kept as a temporary, is already in the element.
        for (const Var& v : kernel.in)
            if (add(e, program, k, v)) e.arrays.in.push_back(v);
        for (const Var& v : kernel.gather) addGather(e, program, k, v);
        for (const Var& v : kernel.out) {
            add(e, program, k, v);
            if (find(e.arrays.out, v.name) == e.arrays.out.size()) {
                e.arrays.out.push_back(v);
                e.writtenBy.push_back(k);
            }
        }
        for (const Var& v : kernel.temps) add(e, program, k, v);
    }
    return e;
}  // LCOV_EXCL_LINE: gcov puts only the unwind cleanup on this brace

// The sampler kind of each scalar, in the order of Scalar.
inline const char* samplerType(Scalar s) {
    static const char* const sampler[] = {"sampler2D", "isampler2D", "usampler2D"};
    return sampler[size_t(s)];
}

// A sampler of an integer kind has no default precision, and lowp would lose bits.
inline std::string samplerPrecisions(const std::vector<Var>& gathers, const std::vector<Var>& fetched = {}) {
    std::string src;
    for (const Scalar kind : {Scalar::F32, Scalar::I32, Scalar::U32}) {
        const auto ofKind = [kind](const Var& v) { return v.type.scalar == kind; };
        if (std::any_of(gathers.begin(), gathers.end(), ofKind) || std::any_of(fetched.begin(), fetched.end(), ofKind)) {
            src += "precision highp ";
            src += samplerType(kind);
            src += ";\n";
        }
    }
    return src;
}  // LCOV_EXCL_LINE: gcov puts only the unwind cleanup on this brace

// What picks the lanes of a type out of a texel.
inline const char* lanes(Type t) {
    static const char* const swizzle[] = {".x", ".xy", ".xyz", ""};
    return swizzle[t.lanes - 1];
}

// The shape block, one sampler per gathered array, and its load and size
// functions. `own` adds an entry after the gathers: the fold of the arrays a
// grid program reads and writes.
inline std::string gatherSource(const std::vector<Var>& gathers, bool own = false) {
    if (gathers.empty() && !own) return "";
    std::string src =
        "layout(std140) uniform glcb_Shape {\n  ivec4 arr[" + std::to_string(gathers.size() + (own ? 1 : 0)) + "];\n} S;\n";
    for (size_t g = 0; g < gathers.size(); ++g) {
        src += "uniform ";
        src += samplerType(gathers[g].type.scalar);
        src += " glcb_t" + std::to_string(g) + ";\n";
    }
    for (size_t g = 0; g < gathers.size(); ++g) {
        const Var& v = gathers[g];
        const std::string unit = std::to_string(g);
        src += glslType(v.type);
        src += " load_";
        src += v.name;
        src += "(int i) { return texelFetch(glcb_t";
        src += unit;
        src += ", ivec2(i & S.arr[";
        src += unit;
        src += "].x, i >> S.arr[";
        src += unit;
        src += "].z), 0)";
        src += lanes(v.type);
        src += "; }\nint size_";
        src += v.name;
        src += "() { return S.arr[";
        src += unit;
        src += "].y; }\n";
    }
    return src;
}  // LCOV_EXCL_LINE: gcov puts only the unwind cleanup on this brace

inline std::string place(size_t k) { return "k" + std::to_string(k); }

// True when `name` is letters, digits and underscores alone.
inline bool wordCharacters(const std::string& name) {
    return std::all_of(name.begin(), name.end(), [](char c) {
        return c == '_' || (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
    });
}

// What is wrong with `name` as a member of a struct of the shader, where it
// is spelled as it is. Empty if nothing is. The rules are those of GLSL ES
// 3.00 as a WebGL2 context compiles it.
inline std::string memberFault(const std::string& name) {
    // Of the characters a name is made of, those up to '9' are the digits; an empty name starts with its end, 0.
    if (!wordCharacters(name) || name[0] <= '9')
        return "is not an identifier: letters, digits and underscores, the first not a digit";
    if (std::any_of(kReservedWords.begin(), kReservedWords.end(), [&name](const char* word) { return name == word; }))
        return "is a word GLSL ES 3.00 keeps for itself";
    for (const char* prefix : {"gl_", "webgl_", "_webgl_"})
        if (name.rfind(prefix, 0) == 0)
            return std::string("starts with ") + prefix + ", which a WebGL2 shader may not start a name with";
    if (name.find("__") != std::string::npos) return "has two underscores in a row, which GLSL keeps for itself";
    return "";
}

// The same for a name the shader only spells after a prefix, as `spelled`.
inline std::string suffixFault(const std::string& name, const std::string& spelled) {
    if (!wordCharacters(name)) return "is not named with letters, digits and underscores alone";
    if (spelled.find("__") != std::string::npos)
        return "puts two underscores in a row into " + spelled + ", which GLSL keeps for itself";
    return "";
}

// The first name of the program its shader could not hold, with what is
// wrong with it. Empty if there is none.
inline std::string nameFault(const Program& program) {
    for (size_t k = 0; k < program.kernels.size(); ++k) {
        assert(program.kernels[k] && "a program holds no null kernel");
        const Kernel& kernel = *program.kernels[k];
        const std::string own = suffixFault(kernel.name, place(k) + "_" + kernel.name);
        if (!own.empty()) return "kernel '" + kernel.name + "' " + own;
        std::string why;
        const auto check = [&](const char* what, const std::string& name, const std::string& fault) {
            if (fault.empty()) return;
            why = what;
            why += " '";
            why += name;
            why += "' of kernel ";
            why += kernel.name;
            why += " ";
            why += fault;
        };
        // Inside the body of a kernel with parameters P is a macro for them: s.P and P.P would not survive it.
        const auto fault = [&](const std::string& name) {
            if (!kernel.params.empty() && name == "P")
                return std::string("is what the body of a kernel with parameters calls its parameters");
            return memberFault(name);
        };
        const auto members = [&](const char* what, const std::vector<Var>& vars) {
            for (size_t i = 0; i < vars.size() && why.empty(); ++i) check(what, vars[i].name, fault(vars[i].name));
        };
        members("array", kernel.in);
        for (size_t g = 0; g < kernel.gather.size() && why.empty(); ++g)
            check("gathered array", kernel.gather[g].name, suffixFault(kernel.gather[g].name, "load_" + kernel.gather[g].name));
        members("array", kernel.out);
        members("temporary", kernel.temps);
        members("parameter", kernel.params);
        if (!why.empty()) return why;
    }
    return "";
}  // LCOV_EXCL_LINE: gcov puts only the unwind cleanup on this brace

// What both backends' shaders start with: precisions, the parameter structs,
// glcb_Params and the gathers. `fetched` are the arrays read through samplers
// besides; `own` asks for the shape entry of the program's own arrays.
inline std::string head(const Program& program, const Element& e, const std::vector<Var>& fetched, bool own = false) {
    const auto params = [&](size_t k) { return "P" + std::to_string(k) + "_" + program.kernels[k]->name; };

    std::string src = "#version 300 es\nprecision highp float;\nprecision highp int;\n";
    src += samplerPrecisions(e.gathers, fetched);
    for (size_t k = 0; k < program.kernels.size(); ++k) {
        if (program.kernels[k]->params.empty()) continue;
        src += "struct " + params(k) + " {\n";
        for (const Var& p : program.kernels[k]->params) src += "  " + glslType(p.type) + " " + p.name + ";\n";
        src += "};\n";
    }
    src += "layout(std140) uniform glcb_Params {\n  ivec4 launch;\n";
    for (size_t k = 0; k < program.kernels.size(); ++k)
        if (!program.kernels[k]->params.empty()) src += "  " + params(k) + " " + place(k) + ";\n";
    src += "} D;\n";
    src += gatherSource(e.gathers, own);
    return src;
}  // LCOV_EXCL_LINE: gcov puts only the unwind cleanup on this brace

// The element, and one function per kernel.
inline std::string kernelsSource(const Program& program, const Element& e) {
    std::string src = "struct State {\n";
    for (const Var& m : e.members) src += "  " + glslType(m.type) + " " + m.name + ";\n";
    src += "};\n";
    for (size_t k = 0; k < program.kernels.size(); ++k) {
        const Kernel& kernel = *program.kernels[k];
        if (!kernel.params.empty()) src += "#define P D." + place(k) + "\n";
        src += "void " + place(k) + "_" + kernel.name + "(inout State s, int gid, int iter) {\n" + kernel.body + "\n}\n";
        if (!kernel.params.empty()) src += "#undef P\n";
    }
    return src;
}  // LCOV_EXCL_LINE: gcov puts only the unwind cleanup on this brace

// The statements of main that fill the element, run the kernels on it and
// write the outputs. `read(i)` is the expression for the element of input i.
template <class Read>
std::string runSource(const Program& program, const Element& e, const Read& read) {
    std::string src = "  State s;\n";
    for (const Var& m : e.members) {
        const size_t i = find(e.arrays.in, m.name);
        src += "  s." + m.name + " = " + (i < e.arrays.in.size() ? read(i) : glslType(m.type) + "(0)") + ";\n";
    }
    for (size_t k = 0; k < program.kernels.size(); ++k)
        src += "  " + place(k) + "_" + program.kernels[k]->name + "(s, gid, D.launch.w);\n";
    for (size_t j = 0; j < e.arrays.out.size(); ++j)
        src += "  glcb_o" + std::to_string(j) + " = s." + e.arrays.out[j].name + ";\n";
    return src;
}  // LCOV_EXCL_LINE: gcov puts only the unwind cleanup on this brace

// A program's kernels, fused in order into one transform feedback vertex shader.
inline std::string feedbackSource(const Program& program, const Element& e) {
    std::string src = head(program, e, {});
    for (size_t i = 0; i < e.arrays.in.size(); ++i)
        src += "layout(location = " + std::to_string(i) + ") in " + glslType(e.arrays.in[i].type) + " glcb_i" +
               std::to_string(i) + ";\n";
    // An integer output that is not flat does not compile.
    for (size_t j = 0; j < e.arrays.out.size(); ++j)
        src += std::string(e.arrays.out[j].type.scalar == Scalar::F32 ? "out " : "flat out ") +
               glslType(e.arrays.out[j].type) + " glcb_o" + std::to_string(j) + ";\n";
    src += kernelsSource(program, e);
    src += "void main() {\n  int gid = gl_VertexID - D.launch.y;\n";
    src += runSource(program, e, [](size_t i) { return "glcb_i" + std::to_string(i); });
    src += "  gl_Position = vec4(0.0);\n}\n";
    return src;
}  // LCOV_EXCL_LINE: gcov puts only the unwind cleanup on this brace

// One triangle that covers the target: every texel gets one fragment.
inline const char* gridVertexSource() {
    return "#version 300 es\n"
           "void main() {\n"
           "  gl_Position = vec4(float(gl_VertexID & 1) * 4.0 - 1.0, float(gl_VertexID >> 1) * 4.0 - 1.0, 0.0, 1.0);\n"
           "}\n";
}

// A program's kernels, fused in order into one fragment shader that runs once per texel.
inline std::string gridSource(const Program& program, const Element& e) {
    std::string src = head(program, e, e.arrays.in, true);
    for (size_t i = 0; i < e.arrays.in.size(); ++i) {
        src += "uniform ";
        src += samplerType(e.arrays.in[i].type.scalar);
        src += " glcb_i" + std::to_string(i) + ";\n";
    }
    for (size_t j = 0; j < e.arrays.out.size(); ++j)
        src += "layout(location = " + std::to_string(j) + ") out " + glslType(e.arrays.out[j].type) + " glcb_o" +
               std::to_string(j) + ";\n";
    src += kernelsSource(program, e);
    src += "void main() {\n  ivec2 at = ivec2(gl_FragCoord.xy);\n  int gid = (at.y << S.arr[" +
           std::to_string(e.gathers.size()) + "].z) + at.x;\n  if (gid >= D.launch.x) discard;\n";
    src += runSource(program, e, [&](size_t i) {
        return "texelFetch(glcb_i" + std::to_string(i) + ", at, 0)" + lanes(e.arrays.in[i].type);
    });
    src += "}\n";
    return src;
}  // LCOV_EXCL_LINE: gcov puts only the unwind cleanup on this brace

// Why the context cannot run the program as a transform feedback draw, or "".
inline std::string feedbackLimit(const Element& e, const Profile& profile) {
    if (e.arrays.out.size() > profile.captures)
        return "the program writes " + std::to_string(e.arrays.out.size()) + " arrays and a capture holds " +
               std::to_string(profile.captures);
    if (e.arrays.in.size() > profile.attributes)
        return "the program reads " + std::to_string(e.arrays.in.size()) + " arrays and a draw has " +
               std::to_string(profile.attributes) + " attributes";
    if (e.gathers.size() > profile.vertexUnits)
        return "the program gathers " + std::to_string(e.gathers.size()) + " arrays and a vertex shader has " +
               std::to_string(profile.vertexUnits) + " texture units";
    return "";
}

// Why the context cannot run the program as a draw over a framebuffer, or "".
inline std::string gridLimit(const Element& e, const Profile& profile) {
    if (e.arrays.out.size() > profile.drawBuffers)
        return "the program writes " + std::to_string(e.arrays.out.size()) + " arrays and a framebuffer has " +
               std::to_string(profile.drawBuffers) + " colour attachments";
    if (e.arrays.in.size() + e.gathers.size() > profile.fragmentUnits)
        return "the program reads " + std::to_string(e.arrays.in.size()) + " arrays and gathers " +
               std::to_string(e.gathers.size()) + ", and a fragment shader has " + std::to_string(profile.fragmentUnits) +
               " texture units";
    for (const Var& v : e.arrays.out)
        if (v.type.scalar == Scalar::F32 && !profile.floatTargets)
            return v.name + " is a float array written into a texture, which this context cannot draw into "
                            "(no EXT_color_buffer_float)";
    return "";
}

}  // namespace detail

inline Arrays arrays(const Program& program) { return detail::element(program).arrays; }

inline Plan plan(const Program& program, const Layout& layout, const Profile& profile = {}) {
    Plan p;
    if (program.kernels.empty()) {
        p.why = "the program has no kernels";
        return p;
    }
    p.why = detail::nameFault(program);
    if (!p.why.empty()) return p;
    const detail::Element e = detail::element(program);
    if (!e.why.empty()) {
        p.why = e.why;
        return p;
    }
    assert((layout.in.empty() || layout.in.size() == e.arrays.in.size()) && "a layout names every input or none");
    assert((layout.out.empty() || layout.out.size() == e.arrays.out.size()) && "a layout names every output or none");
    if (e.arrays.out.empty()) {
        p.why = "no kernel of the program writes an array";
        return p;
    }
    const size_t arrays = e.arrays.in.size() + e.arrays.out.size();
    const size_t textures =
        detail::inTextures(layout.in, e.arrays.in.size()) + detail::inTextures(layout.out, e.arrays.out.size());
    if (textures != 0 && textures != arrays) {
        p.why = "the arrays of a program are all in buffers or all in textures so far, and this one has both";
        return p;
    }
    const bool grid = textures != 0;
    p.why = grid ? detail::gridLimit(e, profile) : detail::feedbackLimit(e, profile);
    if (!p.why.empty()) return p;
    std::vector<uint32_t> paramSizes;
    uint32_t blockBytes = 16;  // the launch
    for (const Kernel* kernel : program.kernels) {
        paramSizes.push_back(std140(kernel->params).size);
        blockBytes += paramSizes.back();
    }
    if (blockBytes > profile.blockBytes) {
        p.why = "the launch and the parameters take " + std::to_string(blockBytes) + " bytes and a uniform block holds " +
                std::to_string(profile.blockBytes);
        return p;
    }

    p.backend = grid ? Backend::Grid : Backend::Feedback;
    p.arrays = e.arrays;
    p.paramSizes = paramSizes;
    p.blockBytes = blockBytes;
    p.desc.blocks = {{"glcb_Params", kParamsSlot}};
    if (grid || !e.gathers.empty()) p.desc.blocks.push_back({"glcb_Shape", kShapeSlot});
    for (size_t g = 0; g < e.gathers.size(); ++g) p.desc.samplers.push_back({"glcb_t" + std::to_string(g), uint32_t(g)});
    p.gathers = e.gathers;
    if (grid) {
        p.desc.vertex = detail::gridVertexSource();
        p.desc.fragment = detail::gridSource(program, e);
        for (size_t i = 0; i < e.arrays.in.size(); ++i)
            p.desc.samplers.push_back({"glcb_i" + std::to_string(i), uint32_t(e.gathers.size() + i)});
        return p;
    }
    p.desc.vertex = detail::feedbackSource(program, e);
    p.desc.fragment = shader::fragmentSource();
    for (size_t j = 0; j < e.arrays.out.size(); ++j) p.desc.varyings.push_back("glcb_o" + std::to_string(j));
    return p;
}

}  // namespace kernel
}  // namespace glcb
