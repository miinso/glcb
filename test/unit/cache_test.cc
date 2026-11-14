// Unit: glcb::KeyedCache, key -> handle with creation on miss.
#include "glcb/cache.h"

#include <gtest/gtest.h>

#include <vector>

namespace {

// Scenario: a miss creates the handle
//   Given an empty cache
//   When key 7 is requested
//   Then the factory runs once and its handle is returned
TEST(KeyedCache, MissCallsTheFactory) {
    glcb::KeyedCache<unsigned> cache;
    int made = 0;
    EXPECT_EQ(cache.getOrCreate(7, [&] { ++made; return 100u; }), 100u);
    EXPECT_EQ(made, 1);
    EXPECT_EQ(cache.size(), 1u);
}

// Scenario: a hit returns the stored handle
//   Given key 7 already created as handle 100
//   When key 7 is requested again with a factory that would return 200
//   Then 100 is returned and the factory does not run
TEST(KeyedCache, HitDoesNotCallTheFactory) {
    glcb::KeyedCache<unsigned> cache;
    cache.getOrCreate(7, [] { return 100u; });
    int made = 0;
    EXPECT_EQ(cache.getOrCreate(7, [&] { ++made; return 200u; }), 100u);
    EXPECT_EQ(made, 0);
}

// Scenario: keys are independent
//   When keys 7 and 8 are requested
//   Then each gets its own handle
TEST(KeyedCache, DifferentKeysGetDifferentHandles) {
    glcb::KeyedCache<unsigned> cache;
    EXPECT_EQ(cache.getOrCreate(7, [] { return 100u; }), 100u);
    EXPECT_EQ(cache.getOrCreate(8, [] { return 101u; }), 101u);
    EXPECT_EQ(cache.size(), 2u);
}

// Scenario: a failed creation is not remembered
//   Given a factory that returns the null handle (0)
//   When the same key is requested twice
//   Then the factory runs both times and nothing is stored
TEST(KeyedCache, NullHandleIsNotCached) {
    glcb::KeyedCache<unsigned> cache;
    int made = 0;
    EXPECT_EQ(cache.getOrCreate(7, [&] { ++made; return 0u; }), 0u);
    EXPECT_EQ(cache.getOrCreate(7, [&] { ++made; return 0u; }), 0u);
    EXPECT_EQ(made, 2);
    EXPECT_EQ(cache.size(), 0u);
}

// Scenario: the owner can visit every handle (to release them)
//   Given handles 100 and 101 in the cache
//   Then forEach visits both
TEST(KeyedCache, ForEachVisitsEveryHandle) {
    glcb::KeyedCache<unsigned> cache;
    cache.getOrCreate(7, [] { return 100u; });
    cache.getOrCreate(8, [] { return 101u; });
    unsigned sum = 0;
    int visits = 0;
    cache.forEach([&](unsigned h) { sum += h; ++visits; });
    EXPECT_EQ(visits, 2);
    EXPECT_EQ(sum, 201u);
}

}  // namespace
