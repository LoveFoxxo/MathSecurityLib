// Local gtest entry point: keeps the suites independent of gtest_main's
// runtime-library flavour, which differs between gtest builds.
#include <gtest/gtest.h>

int main(int argc, char **argv)
{
	::testing::InitGoogleTest(&argc, argv);
	return RUN_ALL_TESTS();
}
