// Laplace imaginary transform: exact invertibility and integrity.
#include <gtest/gtest.h>

#include <vector>

#include <gmssl/num/gm7_litrans.h>

#include "gm7_test_util.h"

TEST(Litrans, RoundtripIsExact)
{
	Gm7Rng rng(11);
	for (int round = 0; round < 50; round++) {
		const size_t n = 4 * (1 + round % 8);
		std::vector<uint32_t> in(n), out(n);
		std::vector<GM7_GAUSS> spec(n);

		for (size_t i = 0; i < n; i++) in[i] = rng.u32();

		ASSERT_EQ(gm7_lit_forward(in.data(), n, spec.data()), 1);
		ASSERT_EQ(gm7_lit_inverse(spec.data(), n, out.data()), 1);
		EXPECT_EQ(0, memcmp(in.data(), out.data(), n * sizeof(uint32_t)));
	}
}

TEST(Litrans, Parseval)
{
	const uint32_t in[8] = { 1, 2, 3, 4, 100, 200, 300, 400 };
	GM7_GAUSS spec[8];
	uint64_t mass = 0, direct = 0;

	ASSERT_EQ(gm7_lit_forward(in, 8, spec), 1);
	ASSERT_EQ(gm7_lit_mass(spec, 8, &mass), 1);
	for (int i = 0; i < 8; i++) direct += static_cast<uint64_t>(in[i]) * in[i];

	EXPECT_EQ(mass, 4 * direct);
}

TEST(Litrans, TamperDetected)
{
	uint32_t in[16];
	Gm7Rng rng(3);
	for (int i = 0; i < 16; i++) in[i] = rng.u32();

	GM7_GAUSS spec[16];
	ASSERT_EQ(gm7_lit_forward(in, 16, spec), 1);
	ASSERT_EQ(gm7_lit_verify(spec, 16, in), 1);

	spec[5].re += 1;
	EXPECT_EQ(gm7_lit_verify(spec, 16, in), 0);
}

TEST(Litrans, RejectsBadLength)
{
	uint32_t in[6] = { 0 };
	GM7_GAUSS spec[6];
	EXPECT_EQ(gm7_lit_forward(in, 6, spec), 0);
	EXPECT_EQ(gm7_errno(), GM7_EINVAL);
	EXPECT_EQ(gm7_lit_inverse(spec, 0, in), 0);
}

TEST(Litrans, BignumRoundtrip)
{
	Gm7Rng rng(17);
	for (int i = 0; i < 20; i++) {
		uint8_t buf[64];
		const size_t len = 16 + static_cast<size_t>(i);
		rng.bytes(buf, len);
		buf[0] |= 1;

		GM7_BIGNUM a, b;
		ASSERT_EQ(gm7_bn_from_bytes_be(&a, buf, len), 1);
		ASSERT_EQ(gm7_lit_bignum_roundtrip(&a, &b), 1);
		EXPECT_EQ(gm7_bn_cmp(&a, &b), 0);
	}
}

TEST(Litrans, BignumTamperFails)
{
	uint8_t buf[24] = { 0x80, 0x11, 0x22, 0x33 };
	GM7_BIGNUM a, b;
	GM7_GAUSS spec[GM7_BIGNUM_LIMBS];
	size_t n = 0;

	ASSERT_EQ(gm7_bn_from_bytes_be(&a, buf, sizeof(buf)), 1);
	ASSERT_EQ(gm7_lit_bignum_forward(&a, spec, GM7_ARRAY_SIZE(spec), &n), 1);
	spec[1].im += 1;
	EXPECT_EQ(gm7_lit_bignum_inverse(spec, n, &b), 0);
}
