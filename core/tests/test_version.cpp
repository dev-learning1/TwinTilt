#include <gtest/gtest.h>

#include <string>

#include "twintilt/version.hpp"

TEST(Version, NotEmpty) { EXPECT_FALSE(std::string(twintilt::CoreVersion()).empty()); }
