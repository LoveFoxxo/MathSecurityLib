// Threat 3: permutation enumeration bounds and ordered state replay.
#include <gtest/gtest.h>

#include <gmssl/sm7/sm7_perm.h>

TEST(Sm7Perm, Factorial)
{
	uint64_t f = 0;
	ASSERT_EQ(sm7_perm_factorial(0, &f), 1);
	EXPECT_EQ(f, 1u);
	ASSERT_EQ(sm7_perm_factorial(5, &f), 1);
	EXPECT_EQ(f, 120u);

	unsigned bits = 0;
	ASSERT_EQ(sm7_perm_factorial_bitlen(5, &bits), 1);
	EXPECT_EQ(bits, 6u); // floor(log2 120)

	unsigned sbits = 0;
	ASSERT_EQ(sm7_perm_signed_bitlen(5, &sbits), 1);
	EXPECT_EQ(sbits, 11u); // 6 + 5
}

TEST(Sm7Perm, FactorialOverflowRejected)
{
	uint64_t f = 0;
	EXPECT_EQ(sm7_perm_factorial(SM7_PERM_MAX_N + 1u, &f), 0);
	EXPECT_EQ(gm7_errno(), GM7_ERANGE);
}

TEST(Sm7Perm, ReplayIsReproducible)
{
	SM7_PERM_STATE a, b;
	ASSERT_EQ(sm7_perm_state_init(&a, 42u), 1);
	ASSERT_EQ(sm7_perm_state_init(&b, 42u), 1);

	for (uint64_t i = 1; i <= 5; i++) {
		ASSERT_EQ(sm7_perm_transition(&a, (uint32_t)i, i), 1);
		ASSERT_EQ(sm7_perm_transition(&b, (uint32_t)i, i), 1);
	}
	EXPECT_EQ(sm7_perm_state_eq(&a, &b), 1);
}

TEST(Sm7Perm, ReorderedOrReplayedTransitionRejected)
{
	SM7_PERM_STATE s;
	ASSERT_EQ(sm7_perm_state_init(&s, 7u), 1);
	ASSERT_EQ(sm7_perm_transition(&s, 10u, 10u), 1);
	// replay the same sequence number
	EXPECT_EQ(sm7_perm_transition(&s, 10u, 10u), 0);
	EXPECT_EQ(gm7_errno(), GM7_ESTATE);
	// older sequence number
	EXPECT_EQ(sm7_perm_transition(&s, 1u, 3u), 0);
	EXPECT_EQ(gm7_errno(), GM7_ESTATE);
}
