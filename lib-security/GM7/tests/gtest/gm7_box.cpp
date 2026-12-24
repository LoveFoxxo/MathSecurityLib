// BOX: interior moves, boundary does not.
#include <gtest/gtest.h>

#include <cstring>

#include <gmssl/box/gm7_box.h>

#include "gm7_test_util.h"

static void seed_from(uint8_t seed[32], uint32_t tag)
{
	Gm7Rng rng(tag * 7919u + 13u);
	rng.bytes(seed, 32);
}

TEST(Box, DeterministicFromSeed)
{
	uint8_t seed[32];
	seed_from(seed, 1);

	GM7_BOX a, b;
	ASSERT_EQ(gm7_box_init(&a, seed), 1);
	ASSERT_EQ(gm7_box_init(&b, seed), 1);

	EXPECT_EQ(0, memcmp(&a, &b, sizeof(a)));
	EXPECT_EQ(gm7_box_equiv(&a, &b), 1);
}

TEST(Box, ProductInvariantUnderReboxing)
{
	uint8_t seed[32];
	seed_from(seed, 2);

	GM7_BOX box;
	ASSERT_EQ(gm7_box_init(&box, seed), 1);

	GM7_BOX_MAT product0;
	ASSERT_EQ(gm7_box_observe(&box, &product0), 1);

	GM7_BOX previous = box;
	for (int i = 0; i < 200; i++) {
		uint8_t rs[32];
		seed_from(rs, static_cast<uint32_t>(1000 + i));
		ASSERT_EQ(gm7_box_rebox(&box, rs), 1);

		GM7_BOX_MAT p;
		ASSERT_EQ(gm7_box_observe(&box, &p), 1);
		ASSERT_TRUE(gm7_box_mat_eq(&p, &product0)) << "round " << i;

		// the interior really did change
		EXPECT_NE(0, memcmp(previous.f, box.f, sizeof(box.f))) << "round " << i;
		previous = box;
	}
}

TEST(Box, EvaluationUnaffectedByReboxing)
{
	uint8_t seed[32];
	seed_from(seed, 3);

	GM7_BOX box;
	ASSERT_EQ(gm7_box_init(&box, seed), 1);

	Gm7Rng rng(9);
	for (int i = 0; i < 16; i++) {
		uint32_t in[GM7_BOX_DIM], a[GM7_BOX_DIM], b[GM7_BOX_DIM];
		for (int j = 0; j < GM7_BOX_DIM; j++) in[j] = rng.u32() % GM7_BOX_PRIME;

		ASSERT_EQ(gm7_box_eval(&box, in, a), 1);

		uint8_t rs[32];
		seed_from(rs, static_cast<uint32_t>(500 + i));
		ASSERT_EQ(gm7_box_rebox(&box, rs), 1);
		ASSERT_EQ(gm7_box_eval(&box, in, b), 1);

		EXPECT_EQ(0, memcmp(a, b, sizeof(a)));
	}
}

TEST(Box, DifferentSeedsDifferentBoxes)
{
	uint8_t s1[32], s2[32];
	seed_from(s1, 4);
	seed_from(s2, 5);

	GM7_BOX a, b;
	ASSERT_EQ(gm7_box_init(&a, s1), 1);
	ASSERT_EQ(gm7_box_init(&b, s2), 1);
	EXPECT_EQ(gm7_box_equiv(&a, &b), 0);
	EXPECT_NE(0, memcmp(a.f, b.f, sizeof(a.f)));
}

TEST(Box, MatrixInverse)
{
	uint8_t seed[32];
	seed_from(seed, 6);

	GM7_BOX box;
	ASSERT_EQ(gm7_box_init(&box, seed), 1);

	for (int i = 0; i < GM7_BOX_FACTORS; i++) {
		GM7_BOX_MAT inv, prod;
		ASSERT_EQ(gm7_box_mat_inv(&inv, &box.f[i]), 1);
		ASSERT_EQ(gm7_box_mat_mul(&prod, &box.f[i], &inv), 1);

		GM7_BOX_MAT id;
		ASSERT_EQ(gm7_box_mat_id(&id), 1);
		EXPECT_TRUE(gm7_box_mat_eq(&prod, &id)) << "factor " << i;
	}
}

TEST(Box, IdentityAndRejects)
{
	GM7_BOX_MAT id;
	ASSERT_EQ(gm7_box_mat_id(&id), 1);
	for (int i = 0; i < GM7_BOX_DIM; i++)
		for (int j = 0; j < GM7_BOX_DIM; j++)
			EXPECT_EQ(id.m[i][j], (i == j) ? 1u : 0u);

	GM7_BOX box;
	GM7_BOX_MAT prod;
	EXPECT_EQ(gm7_box_init(nullptr, nullptr), 0);
	EXPECT_EQ(gm7_box_observe(nullptr, &prod), 0);
	(void)box;
}
