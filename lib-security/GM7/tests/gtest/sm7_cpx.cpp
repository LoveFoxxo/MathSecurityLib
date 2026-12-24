// Threat 6: exact Gaussian-integer representative engine.
#include <gtest/gtest.h>

#include <gmssl/sm7/sm7_cpx.h>

TEST(Sm7Cpx, AddSub)
{
	SM7_CPX a, b, r;
	ASSERT_EQ(sm7_cpx_set(1, 2, &a), 1);
	ASSERT_EQ(sm7_cpx_set(3, 4, &b), 1);

	ASSERT_EQ(sm7_cpx_add(&r, &a, &b), 1);
	EXPECT_EQ(r.re, 4);
	EXPECT_EQ(r.im, 6);

	ASSERT_EQ(sm7_cpx_sub(&r, &a, &b), 1);
	EXPECT_EQ(r.re, -2);
	EXPECT_EQ(r.im, -2);
}

TEST(Sm7Cpx, Multiply)
{
	// (1 + 2i)(3 + 4i) = (3 - 8) + (4 + 6)i = -5 + 10i
	SM7_CPX a, b, r, want;
	ASSERT_EQ(sm7_cpx_set(1, 2, &a), 1);
	ASSERT_EQ(sm7_cpx_set(3, 4, &b), 1);
	ASSERT_EQ(sm7_cpx_set(-5, 10, &want), 1);
	ASSERT_EQ(sm7_cpx_mul(&r, &a, &b), 1);
	EXPECT_EQ(sm7_cpx_eq(&r, &want), 1);
}

TEST(Sm7Cpx, ConjAndNorm)
{
	SM7_CPX a, c;
	uint64_t norm = 0;
	ASSERT_EQ(sm7_cpx_set(3, 4, &a), 1);
	ASSERT_EQ(sm7_cpx_conj(&a, &c), 1);
	EXPECT_EQ(c.re, 3);
	EXPECT_EQ(c.im, -4);
	ASSERT_EQ(sm7_cpx_norm(&a, &norm), 1);
	EXPECT_EQ(norm, 25u);
}

TEST(Sm7Cpx, MassConservation)
{
	SM7_CPX v[2];
	uint64_t mass = 0;
	ASSERT_EQ(sm7_cpx_set(3, 4, &v[0]), 1);
	ASSERT_EQ(sm7_cpx_set(1, 2, &v[1]), 1);
	ASSERT_EQ(sm7_cpx_mass(v, 2, &mass), 1);
	EXPECT_EQ(mass, 25u + 5u);
}

TEST(Sm7Cpx, OverflowReported)
{
	SM7_CPX a, b, r;
	uint64_t norm = 0;
	ASSERT_EQ(sm7_cpx_set(INT64_MAX, 0, &a), 1);
	ASSERT_EQ(sm7_cpx_norm(&a, &norm), 0);
	EXPECT_EQ(gm7_errno(), GM7_EOVERFLOW);

	ASSERT_EQ(sm7_cpx_set(INT64_MAX, 0, &a), 1);
	ASSERT_EQ(sm7_cpx_set(INT64_MAX, 0, &b), 1);
	EXPECT_EQ(sm7_cpx_mul(&r, &a, &b), 0);
}
