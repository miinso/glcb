// Unit: glcb::shader. Kernel fusion and amalgamation at pipeline-creation
// time: a pass is a "pointwise chain over per-vertex state", its stages are
// fused into one transform-feedback vertex shader, and the shader is
// amalgamated from a fixed prelude plus the stage snippets.
//
// Helper cases (resolve, functionName) come first; the assembled-source cases build
// on them.
#include "glcb/shader.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <string>
#include <vector>

namespace {

using glcb::shader::Chain;
using glcb::shader::Snippet;
using ::testing::ElementsAre;
using ::testing::HasSubstr;
using ::testing::StartsWith;

int occurrences(const std::string& haystack, const std::string& needle) {
    int n = 0;
    for (size_t at = haystack.find(needle); at != std::string::npos; at = haystack.find(needle, at + 1)) ++n;
    return n;
}

// True when the needles appear in `haystack` in the given order.
::testing::AssertionResult inOrder(const std::string& haystack, std::initializer_list<std::string> needles) {
    size_t from = 0;
    for (const std::string& n : needles) {
        const size_t at = haystack.find(n, from);
        if (at == std::string::npos)
            return ::testing::AssertionFailure() << "missing or out of order: \"" << n << "\" in\n" << haystack;
        from = at + n.size();
    }
    return ::testing::AssertionSuccess();
}

const Snippet kIntegrate{"integrate", "s.vel += sim.gravity.xyz * sim.dt; s.pos += s.vel * sim.dt;"};
const Snippet kDamp{"damp", "s.vel *= sim.damping;"};
const char* const kSimBlock = "uniform Sim { vec4 gravity; float dt; float damping; } sim;";

Chain cloth() {
    Chain c;
    c.state = {{"vec3", "pos"}, {"vec3", "vel"}};
    c.stages = {&kIntegrate, &kDamp};
    c.uniforms = kSimBlock;
    return c;
}

// Scenario: an empty chain resolves to nothing
//   Given no stages
//   When they are resolved
//   Then the unique list and the call order are empty
TEST(ResolveStages, EmptyChain) {
    // Given / When
    const glcb::shader::Calls calls = glcb::shader::resolve({});

    // Then
    EXPECT_TRUE(calls.unique.empty());
    EXPECT_TRUE(calls.order.empty());
}

// Scenario: distinct stages keep their order
//   Given stages integrate, damp
//   When they are resolved
//   Then the unique list is integrate, damp and the call order is 0, 1
TEST(ResolveStages, DistinctStagesKeepFirstUseOrder) {
    // Given / When
    const glcb::shader::Calls calls = glcb::shader::resolve({&kIntegrate, &kDamp});

    // Then
    EXPECT_THAT(calls.unique, ElementsAre(&kIntegrate, &kDamp));
    EXPECT_THAT(calls.order, ElementsAre(0u, 1u));
}

// Scenario: a repeated stage maps to its first function
//   Given stages damp, integrate, damp
//   When they are resolved
//   Then the unique list is damp, integrate and the call order is 0, 1, 0
TEST(ResolveStages, RepeatedStageReusesItsIndex) {
    // Given / When
    const glcb::shader::Calls calls = glcb::shader::resolve({&kDamp, &kIntegrate, &kDamp});

    // Then
    EXPECT_THAT(calls.unique, ElementsAre(&kDamp, &kIntegrate));
    EXPECT_THAT(calls.order, ElementsAre(0u, 1u, 0u));
}

// Scenario: identity is the snippet object, not its name
//   Given two snippets named "pin"
//   When a chain of the two is resolved
//   Then both stay in the unique list
TEST(ResolveStages, SameNameDifferentObjectIsDistinct) {
    // Given
    const Snippet a{"pin", "s.pos.y = 0.0;"}, b{"pin", "s.vel = vec3(0.0);"};

    // When
    const glcb::shader::Calls calls = glcb::shader::resolve({&a, &b});

    // Then
    EXPECT_EQ(calls.unique.size(), 2u);
}

// Scenario: function names carry the unique index
//   Given a snippet and its index in the unique list
//   When its function is named
//   Then snippet "damp" at index 1 is called stage1_damp
TEST(FunctionName, CombinesIndexAndSnippetName) {
    // Given / When / Then
    EXPECT_EQ(glcb::shader::functionName(1, kDamp), "stage1_damp");
}

// Scenario: two pointwise stages are fused into one vertex shader
//   Given per-vertex state (pos, vel) and the stages integrate then damp
//   When the vertex shader is assembled
//   Then it is a GLSL ES 3.00 shader
//   And main loads the state from the attributes, runs integrate then damp,
//       and writes every field to its varying
TEST(ShaderChain, StagesAreFusedIntoOneMainInOrder) {
    // Given
    const Chain chain = cloth();

    // When
    const std::string src = glcb::shader::vertexSource(chain);

    // Then
    EXPECT_THAT(src, StartsWith("#version 300 es\n"));
    EXPECT_TRUE(inOrder(src, {
        "struct State {", "vec3 pos;", "vec3 vel;", "};",
        "void main() {",
        "State s = State(a_pos, a_vel);",
        "stage0_integrate(s);",
        "stage1_damp(s);",
        "v_pos = s.pos;",
        "v_vel = s.vel;",
        "}",
    }));
    EXPECT_EQ(occurrences(src, "void main()"), 1);
}

// Scenario: attributes get explicit locations
//   (a location query after link would force a synchronous compile; see tfjs #7577)
//   Given state fields pos and vel
//   When the vertex shader is assembled
//   Then field i is declared as an input at location i and as an output varying
TEST(ShaderChain, AttributesHaveExplicitLocationsInStateOrder) {
    // Given / When
    const std::string src = glcb::shader::vertexSource(cloth());

    // Then
    EXPECT_THAT(src, HasSubstr("layout(location = 0) in vec3 a_pos;"));
    EXPECT_THAT(src, HasSubstr("layout(location = 1) in vec3 a_vel;"));
    EXPECT_THAT(src, HasSubstr("out vec3 v_pos;"));
    EXPECT_THAT(src, HasSubstr("out vec3 v_vel;"));
}

// Scenario: an unsigned state field is captured flat
//   (GLSL ES 3.00 refuses an integer vertex output that is not flat)
//   Given a chain whose state is an unsigned hash h and a float x
//   When its vertex shader is generated
//   Then h leaves the shader as a flat output
//   And x leaves it as a plain output
TEST(ShaderChain, IntegerFieldsAreCapturedFlat) {
    // Given
    Chain c;
    c.state = {{"uint", "h"}, {"float", "x"}};

    // When
    const std::string src = glcb::shader::vertexSource(c);

    // Then
    EXPECT_THAT(src, HasSubstr("\nflat out uint v_h;\n"));
    EXPECT_THAT(src, HasSubstr("\nout float v_x;\n"));
}

// Scenario: which state types count as integers
//   Given the scalar and vector types a state field can have
//   When each is asked whether it is an integer type
//   Then int, uint and their vectors are
//   And float, its vectors and the matrices are not
TEST(ShaderChain, IntegerTypesAreTheSignedAndUnsignedScalarsAndVectors) {
    // Given
    const char* const integers[] = {"int", "uint", "ivec2", "ivec3", "ivec4", "uvec2", "uvec3", "uvec4"};
    const char* const others[] = {"float", "vec2", "vec3", "vec4", "mat2", "mat3", "mat4", "mat2x3"};

    // When / Then
    for (const char* type : integers) EXPECT_TRUE(glcb::shader::isInteger(type)) << type;
    for (const char* type : others) EXPECT_FALSE(glcb::shader::isInteger(type)) << type;
}

// Scenario: the uniform declarations are visible to every stage
//   Given a chain with a uniform block
//   When the vertex shader is assembled
//   Then the block is declared once, before the first stage function
TEST(ShaderChain, UniformsPrecedeStageFunctions) {
    // Given / When
    const std::string src = glcb::shader::vertexSource(cloth());

    // Then
    EXPECT_EQ(occurrences(src, kSimBlock), 1);
    EXPECT_TRUE(inOrder(src, {kSimBlock, "void stage0_integrate(inout State s)"}));
}

// Scenario: a stage that appears twice is amalgamated once
//   Given a chain damp, integrate, damp
//   When the vertex shader is assembled
//   Then damp's function is defined once and called twice, around integrate
TEST(ShaderChain, RepeatedStageIsDefinedOnceAndCalledTwice) {
    // Given
    Chain chain = cloth();
    chain.stages = {&kDamp, &kIntegrate, &kDamp};

    // When
    const std::string src = glcb::shader::vertexSource(chain);

    // Then
    EXPECT_EQ(occurrences(src, "void stage0_damp(inout State s)"), 1);
    EXPECT_EQ(occurrences(src, "void stage1_integrate(inout State s)"), 1);
    EXPECT_TRUE(inOrder(src, {"void main() {", "stage0_damp(s);", "stage1_integrate(s);", "stage0_damp(s);"}));
}

// Scenario: two different snippets that share a name
//   Given two snippets both named "pin" with different bodies
//   When a chain using both is assembled
//   Then each gets its own function and both bodies are present
TEST(ShaderChain, SameNamedSnippetsDoNotCollide) {
    // Given
    const Snippet pinA{"pin", "s.pos.y = max(s.pos.y, 0.0);"};
    const Snippet pinB{"pin", "s.vel = vec3(0.0);"};
    Chain chain = cloth();
    chain.stages = {&pinA, &pinB};

    // When
    const std::string src = glcb::shader::vertexSource(chain);

    // Then
    EXPECT_THAT(src, HasSubstr("void stage0_pin(inout State s)"));
    EXPECT_THAT(src, HasSubstr("void stage1_pin(inout State s)"));
    EXPECT_THAT(src, HasSubstr(pinA.body));
    EXPECT_THAT(src, HasSubstr(pinB.body));
}

// Scenario: the capture list for glTransformFeedbackVaryings
//   Given state fields pos and vel
//   When the varyings are requested
//   Then they are v_pos and v_vel, in state order
TEST(ShaderChain, VaryingsFollowStateOrder) {
    // Given / When
    const std::vector<std::string> names = glcb::shader::varyings(cloth());

    // Then
    EXPECT_THAT(names, ElementsAre("v_pos", "v_vel"));
}

// Scenario: the cache key covers everything the generated source depends on
//   (tfjs #6478: a key that missed one branch let two shaders share a binary)
//   Given chains that differ in stage order, stage body, state layout or uniforms,
//       and one that is rebuilt identically
//   When keys and sources are compared pairwise
//   Then two chains have equal keys exactly when their sources are equal
TEST(ShaderChain, KeysAreEqualExactlyWhenSourcesAre) {
    // Given
    const Snippet dampHard{"damp", "s.vel *= 0.5;"};
    std::vector<Chain> chains(7, cloth());
    chains[1] = cloth();                                         // identical rebuild
    chains[2].stages = {&kDamp, &kIntegrate};                    // order
    chains[3].stages = {&kIntegrate, &dampHard};                 // body
    chains[4].state = {{"vec3", "pos"}, {"vec4", "vel"}};        // field type
    chains[5].state = {{"vec3", "vel"}, {"vec3", "pos"}};        // field order
    chains[6].uniforms = "uniform Sim { vec4 gravity; float dt; float damping; float pad; } sim;";

    // When / Then
    for (size_t i = 0; i < chains.size(); ++i) {
        for (size_t j = i + 1; j < chains.size(); ++j) {
            const bool sameSource = glcb::shader::vertexSource(chains[i]) == glcb::shader::vertexSource(chains[j]);
            const bool sameKey = glcb::shader::key(chains[i]) == glcb::shader::key(chains[j]);
            EXPECT_EQ(sameKey, sameSource) << "chains " << i << " and " << j;
            EXPECT_EQ(sameSource, i == 0 && j == 1) << "chains " << i << " and " << j;
        }
    }
}

// Scenario: the program needs a fragment shader to link
//   Given a program whose work is all in its vertex shader
//   When the fragment source is requested
//   Then it is a GLSL ES 3.00 shader with an empty main
TEST(ShaderChain, FragmentShaderIsAMinimalStub) {
    // Given / When
    const std::string fs = glcb::shader::fragmentSource();

    // Then
    EXPECT_THAT(fs, StartsWith("#version 300 es\n"));
    EXPECT_THAT(fs, HasSubstr("void main() {}"));
}

}  // namespace
