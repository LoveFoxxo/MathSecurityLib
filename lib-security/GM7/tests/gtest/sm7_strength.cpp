// Threat 1 + 2: quantum square-root audit and brute-force work factor.
#include <gtest/gtest.h>

#include <gmssl/sm7/sm7_qr.h>
#include <gmssl/sm7/sm7_brute.h>

TEST(Sm7Qr, EffectiveBits)
{
	unsigned eff = 0, it = 0;
	ASSERT_EQ(sm7_qr_effective_bits(128, &eff), 1);
	EXPECT_EQ(eff, 64u);
	ASSERT_EQ(sm7_qr_search_bitlen(128, &it), 1);
	EXPECT_EQ(it, 64u);

	ASSERT_EQ(sm7_qr_effective_bits(127, &eff), 1);
	EXPECT_EQ(eff, 63u);
	ASSERT_EQ(sm7_qr_search_bitlen(127, &it), 1);
	EXPECT_EQ(it, 64u);
}

TEST(Sm7Qr, StrengthCheck)
{
	int ok = 0;
	ASSERT_EQ(sm7_qr_strength_ok(128, 64, &ok), 1);
	EXPECT_EQ(ok, 1);
	ASSERT_EQ(sm7_qr_strength_ok(128, 65, &ok), 1);
	EXPECT_EQ(ok, 0);
}

TEST(Sm7Qr, BadArgs)
{
	unsigned v = 0;
	EXPECT_EQ(sm7_qr_effective_bits(0, nullptr), 0);
	EXPECT_EQ(gm7_errno(), GM7_EINVAL);
	EXPECT_EQ(sm7_qr_effective_bits(4097, &v), 0);
	EXPECT_EQ(gm7_errno(), GM7_ERANGE);
}

TEST(Sm7Brute, SpaceBitlen)
{
	unsigned worst = 0, avg = 0;
	ASSERT_EQ(sm7_brute_space_bitlen(128, &worst, &avg), 1);
	EXPECT_EQ(worst, 128u);
	EXPECT_EQ(avg, 127u);

	ASSERT_EQ(sm7_brute_space_bitlen(1, &worst, &avg), 1);
	EXPECT_EQ(worst, 1u);
	EXPECT_EQ(avg, 0u);
}

TEST(Sm7Brute, TimeBitlen)
{
	unsigned w = 0, a = 0;
	ASSERT_EQ(sm7_brute_time_bitlen(128, 64, &w, &a), 1);
	EXPECT_EQ(w, 64u);
	EXPECT_EQ(a, 63u);

	// throughput above the key space: under one second, clamped to zero
	ASSERT_EQ(sm7_brute_time_bitlen(8, 64, &w, &a), 1);
	EXPECT_EQ(w, 0u);
	EXPECT_EQ(a, 0u);
}

TEST(Sm7Brute, MarginCheck)
{
	int ok = 0;
	ASSERT_EQ(sm7_brute_margin_ok(128, 112, &ok), 1);
	EXPECT_EQ(ok, 1);
	ASSERT_EQ(sm7_brute_margin_ok(80, 112, &ok), 1);
	EXPECT_EQ(ok, 0);
}
