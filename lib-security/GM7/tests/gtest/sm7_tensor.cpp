// Threat 7: tensor boxing -- external digest invariant, interior opaque.
#include <gtest/gtest.h>

#include <cstring>

#include <gmssl/sm7/sm7_tensor.h>

static void seed_from(uint8_t seed[32], uint32_t tag)
{
	for (int i = 0; i < 32; i++) seed[i] = (uint8_t)(tag + i * 31u);
}

TEST(Sm7Tensor, DigestInvariantAcrossRefresh)
{
	uint8_t seed[32];
	seed_from(seed, 1);

	SM7_TENSOR t;
	ASSERT_EQ(sm7_tensor_init(&t, seed), 1);

	uint8_t d0[SM3_DIGEST_SIZE], d1[SM3_DIGEST_SIZE];
	ASSERT_EQ(sm7_tensor_observe_digest(&t, d0), 1);

	for (int i = 0; i < 20; i++) {
		uint8_t rs[32];
		seed_from(rs, static_cast<uint32_t>(100 + i));
		ASSERT_EQ(sm7_tensor_refresh(&t, rs), 1);
		ASSERT_EQ(sm7_tensor_observe_digest(&t, d1), 1);
		EXPECT_EQ(0, memcmp(d0, d1, SM3_DIGEST_SIZE));
		EXPECT_EQ(sm7_tensor_refresh_count(&t), static_cast<uint64_t>(i + 1));
	}
}

TEST(Sm7Tensor, InteriorFactorsChange)
{
	uint8_t seed[32], rs[32];
	seed_from(seed, 2);
	seed_from(rs, 3);

	SM7_TENSOR t;
	ASSERT_EQ(sm7_tensor_init(&t, seed), 1);
	GM7_BOX before = t.box;
	ASSERT_EQ(sm7_tensor_refresh(&t, rs), 1);
	EXPECT_NE(0, memcmp(before.f, t.box.f, sizeof(t.box.f)));
}

TEST(Sm7Tensor, EvalStableUnderRefresh)
{
	uint8_t seed[32], rs[32];
	seed_from(seed, 4);
	seed_from(rs, 5);

	SM7_TENSOR t;
	ASSERT_EQ(sm7_tensor_init(&t, seed), 1);

	uint32_t in[GM7_BOX_DIM] = { 1, 2, 3, 4 };
	uint32_t out0[GM7_BOX_DIM], out1[GM7_BOX_DIM];
	ASSERT_EQ(sm7_tensor_eval(&t, in, out0), 1);
	ASSERT_EQ(sm7_tensor_refresh(&t, rs), 1);
	ASSERT_EQ(sm7_tensor_eval(&t, in, out1), 1);
	EXPECT_EQ(0, memcmp(out0, out1, sizeof(out0)));
}

TEST(Sm7Tensor, ExternalInvariant)
{
	uint8_t s1[32], s2[32];
	seed_from(s1, 6);
	seed_from(s2, 7);

	SM7_TENSOR a, b;
	ASSERT_EQ(sm7_tensor_init(&a, s1), 1);
	ASSERT_EQ(sm7_tensor_init(&b, s1), 1);
	EXPECT_EQ(sm7_tensor_external_invariant(&a, &b), 1);

	SM7_TENSOR c;
	ASSERT_EQ(sm7_tensor_init(&c, s2), 1);
	EXPECT_EQ(sm7_tensor_external_invariant(&a, &c), 0);
}
