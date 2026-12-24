// Threat 8: polynomial reduction, multiplication and power splitting.
#include <gtest/gtest.h>

#include <gmssl/sm7/sm7_poly.h>

TEST(Sm7Poly, Multiply)
{
	int32_t ca[2] = { 1, 1 };   // x + 1
	int32_t cb[2] = { 2, 1 };   // x + 2
	SM7_POLY a, b, r, want;

	ASSERT_EQ(sm7_poly_set(&a, ca, 1), 1);
	ASSERT_EQ(sm7_poly_set(&b, cb, 1), 1);
	ASSERT_EQ(sm7_poly_mul(&r, &a, &b), 1);

	int32_t wc[3] = { 2, 3, 1 }; // x^2 + 3x + 2
	ASSERT_EQ(sm7_poly_set(&want, wc, 2), 1);
	EXPECT_EQ(sm7_poly_eq(&r, &want), 1);
}

TEST(Sm7Poly, AddAndScale)
{
	int32_t ca[2] = { 1, 1 };
	int32_t cb[2] = { 2, -1 };
	SM7_POLY a, b, r, want;
	ASSERT_EQ(sm7_poly_set(&a, ca, 1), 1);
	ASSERT_EQ(sm7_poly_set(&b, cb, 1), 1);
	ASSERT_EQ(sm7_poly_add(&r, &a, &b), 1);
	int32_t w[2] = { 3, 0 };
	ASSERT_EQ(sm7_poly_set(&want, w, 0), 1);
	EXPECT_EQ(sm7_poly_eq(&r, &want), 1);

	ASSERT_EQ(sm7_poly_scale(&r, &a, 3), 1);
	int32_t ws[2] = { 3, 3 };
	ASSERT_EQ(sm7_poly_set(&want, ws, 1), 1);
	EXPECT_EQ(sm7_poly_eq(&r, &want), 1);
}

TEST(Sm7Poly, EvalHorner)
{
	int32_t c[3] = { 2, -3, 1 }; // x^2 - 3x + 2
	SM7_POLY p;
	int64_t y = 0;
	ASSERT_EQ(sm7_poly_set(&p, c, 2), 1);
	ASSERT_EQ(sm7_poly_eval(&p, 2, &y), 1);
	EXPECT_EQ(y, 0);
	ASSERT_EQ(sm7_poly_eval(&p, 0, &y), 1);
	EXPECT_EQ(y, 2);
}

TEST(Sm7Poly, PowerSplittingInvariant)
{
	int32_t c[2] = { 1, 1 }; // x + 1
	SM7_POLY a, p2, p1, p1b, prod;
	ASSERT_EQ(sm7_poly_set(&a, c, 1), 1);

	ASSERT_EQ(sm7_poly_pow(&a, 2, &p2), 1);
	ASSERT_EQ(sm7_poly_pow(&a, 1, &p1), 1);
	ASSERT_EQ(sm7_poly_pow(&a, 1, &p1b), 1);
	ASSERT_EQ(sm7_poly_mul(&prod, &p1, &p1b), 1);
	EXPECT_EQ(sm7_poly_eq(&p2, &prod), 1);

	int32_t w[3] = { 1, 2, 1 }; // (x+1)^2 = x^2 + 2x + 1
	SM7_POLY want;
	ASSERT_EQ(sm7_poly_set(&want, w, 2), 1);
	EXPECT_EQ(sm7_poly_eq(&p2, &want), 1);
}

TEST(Sm7Poly, IntegerRoot)
{
	int32_t c[3] = { 2, -3, 1 }; // (x-1)(x-2)
	SM7_POLY p;
	int32_t root = 0;
	int found = 0;
	ASSERT_EQ(sm7_poly_set(&p, c, 2), 1);
	ASSERT_EQ(sm7_poly_integer_root(&p, &root, &found), 1);
	EXPECT_EQ(found, 1);
	EXPECT_TRUE(root == 1 || root == 2);

	int32_t noreal[2] = { 1, 1 }; // x + 1 -> root -1
	SM7_POLY q;
	ASSERT_EQ(sm7_poly_set(&q, noreal, 1), 1);
	ASSERT_EQ(sm7_poly_integer_root(&q, &root, &found), 1);
	EXPECT_EQ(found, 1);
	EXPECT_EQ(root, -1);
}

TEST(Sm7Poly, DegreeOverflowRejected)
{
	int32_t c[8] = { 1, 1, 1, 1, 1, 1, 1, 1 };
	SM7_POLY a, r;
	ASSERT_EQ(sm7_poly_set(&a, c, SM7_POLY_MAX_DEG), 1);
	EXPECT_EQ(sm7_poly_mul(&r, &a, &a), 0);
	EXPECT_EQ(gm7_errno(), GM7_EOVERFLOW);
}
