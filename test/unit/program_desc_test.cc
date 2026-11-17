// Unit: glcb::ProgramDesc, the plain-data description a GL program is built
// from, and its cache key.
#include "glcb/program_desc.h"

#include <gmock/gmock.h>
#include <gtest/gtest.h>

namespace {

using glcb::ProgramDesc;
using ::testing::ElementsAre;

ProgramDesc sample() {
    ProgramDesc d;
    d.vertex = "void main(){gl_Position=vec4(0.0);}";
    d.fragment = "void main(){}";
    d.varyings = {"v_pos", "v_vel"};
    d.blocks = {{"Sim", 1}};
    d.samplers = {{"u_tex", 0}};
    return d;
}

// Scenario: two descriptions with the same content
//   Given two descriptions built the same way
//   When their keys are compared
//   Then they have the same key
TEST(ProgramKey, IdenticalDescriptionsShareAKey) {
    // Given / When / Then
    EXPECT_EQ(glcb::key(sample()), glcb::key(sample()));
}

// Scenario: the key covers everything the build reads
//   (tfjs #6478: a key that missed one input let two programs share a binary)
//   Given a description and copies that each differ in exactly one field
//   When the key of each copy is compared with the original's
//   Then every copy has a key different from the original
TEST(ProgramKey, EveryFieldChangesTheKey) {
    // Given
    const uint64_t base = glcb::key(sample());
    ProgramDesc d;

    // When / Then
    d = sample(); d.vertex += " ";
    EXPECT_NE(glcb::key(d), base) << "vertex source";
    d = sample(); d.fragment += " ";
    EXPECT_NE(glcb::key(d), base) << "fragment source";
    d = sample(); d.varyings[1] = "v_vel2";
    EXPECT_NE(glcb::key(d), base) << "varying name";
    d = sample(); d.varyings = {"v_vel", "v_pos"};
    EXPECT_NE(glcb::key(d), base) << "varying order (it is the feedback buffer index)";
    d = sample(); d.varyings.clear();
    EXPECT_NE(glcb::key(d), base) << "no varyings";
    d = sample(); d.blocks[0].name = "Frame";
    EXPECT_NE(glcb::key(d), base) << "block name";
    d = sample(); d.blocks[0].index = 2;
    EXPECT_NE(glcb::key(d), base) << "block slot";
    d = sample(); d.samplers[0].name = "u_other";
    EXPECT_NE(glcb::key(d), base) << "sampler name";
    d = sample(); d.samplers[0].index = 3;
    EXPECT_NE(glcb::key(d), base) << "sampler unit";
}

// Scenario: text cannot slide between the two shaders
//   Given vertex "ab" + fragment "c", and vertex "a" + fragment "bc"
//   When the key of each is taken
//   Then the keys differ
TEST(ProgramKey, ShaderBoundaryIsPartOfTheKey) {
    // Given
    ProgramDesc x, y;
    x.vertex = "ab"; x.fragment = "c";
    y.vertex = "a";  y.fragment = "bc";

    // When
    const uint64_t keyX = glcb::key(x), keyY = glcb::key(y);

    // Then
    EXPECT_NE(keyX, keyY);
}

// Scenario: a uniform block binding is not a sampler binding
//   Given ("X", 1) once as a block and once as a sampler
//   When the key of each is taken
//   Then the keys differ
TEST(ProgramKey, BlocksAndSamplersAreDistinct) {
    // Given
    ProgramDesc x, y;
    x.blocks = {{"X", 1}};
    y.samplers = {{"X", 1}};

    // When
    const uint64_t keyX = glcb::key(x), keyY = glcb::key(y);

    // Then
    EXPECT_NE(keyX, keyY);
}

// Scenario: a pointwise chain becomes a transform-feedback program description
//   Given a chain over (pos, vel)
//   When it is turned into a program description
//   Then the vertex source, fragment stub and varyings are the chain's
//   And no bindings are assumed
TEST(FeedbackProgram, TakesSourcesAndVaryingsFromTheChain) {
    // Given
    static const glcb::shader::Snippet damp{"damp", "s.vel *= 0.5;"};
    glcb::shader::Chain chain;
    chain.state = {{"vec3", "pos"}, {"vec3", "vel"}};
    chain.stages = {&damp};

    // When
    const ProgramDesc d = glcb::feedbackProgram(chain);

    // Then
    EXPECT_EQ(d.vertex, glcb::shader::vertexSource(chain));
    EXPECT_EQ(d.fragment, glcb::shader::fragmentSource());
    EXPECT_THAT(d.varyings, ElementsAre("v_pos", "v_vel"));
    EXPECT_TRUE(d.blocks.empty());
    EXPECT_TRUE(d.samplers.empty());
}

}  // namespace
