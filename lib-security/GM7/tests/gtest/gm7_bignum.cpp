// SM3 / SM4 known-answer vectors and bignum properties.
#include <gtest/gtest.h>

#include <cstring>
#include <vector>

#include <gmssl/sm3.h>
#include <gmssl/num/gm7_bignum.h>

#include "gm7_test_util.h"

static std::vector<uint8_t> hex2bin(const char *hex)
{
	std::vector<uint8_t> out;
	for (size_t i = 0; hex[i] && hex[i + 1]; i += 2) {
		auto nib = [](char c) -> int {
			if (c >= '0' && c <= '9') return c - '0';
			if (c >= 'a' && c <= 'f') return c - 'a' + 10;
			return c - 'A' + 10;
		};
		out.push_back(static_cast<uint8_t>((nib(hex[i]) << 4) | nib(hex[i + 1])));
	}
	return out;
}

TEST(Sm3, KatAbc)
{
	uint8_t dgst[SM3_DIGEST_SIZE];
	SM3_CTX ctx;
	sm3_init(&ctx);
	sm3_update(&ctx, reinterpret_cast<const uint8_t *>("abc"), 3);
	sm3_finish(&ctx, dgst);

	auto want = hex2bin("66c7f0f462eeedd9d1f2d46bdc10e4e24167c4875cf2f7a2297da02b8f4ba8e0");
	ASSERT_EQ(want.size(), sizeof(dgst));
	EXPECT_EQ(0, memcmp(dgst, want.data(), sizeof(dgst)));
}

TEST(Sm3, StreamingEquivalence)
{
	const char *msg = "the quick brown fox jumps over the lazy dog";
	size_t n = strlen(msg);
	uint8_t one[SM3_DIGEST_SIZE], many[SM3_DIGEST_SIZE];
	SM3_CTX ctx;

	sm3_init(&ctx);
	sm3_update(&ctx, reinterpret_cast<const uint8_t *>(msg), n);
	sm3_finish(&ctx, one);

	sm3_init(&ctx);
	for (size_t i = 0; i < n; i++)
		sm3_update(&ctx, reinterpret_cast<const uint8_t *>(msg + i), 1);
	sm3_finish(&ctx, many);

	EXPECT_EQ(0, memcmp(one, many, sizeof(one)));
}

TEST(Bignum, DivModRoundtrip)
{
	Gm7Rng rng(1234);
	for (int i = 0; i < 200; i++) {
		uint8_t ab[128], bb[64];
		size_t an = 1 + rng.below(120), bn = 1 + rng.below(40);
		rng.bytes(ab, an);
		rng.bytes(bb, bn);
		ab[0] |= 1;
		bb[0] |= 1;

		GM7_BIGNUM a, b, q, r, t, s;
		ASSERT_EQ(gm7_bn_from_bytes_be(&a, ab, an), 1);
		ASSERT_EQ(gm7_bn_from_bytes_be(&b, bb, bn), 1);
		ASSERT_EQ(gm7_bn_divmod(&q, &r, &a, &b), 1);
		ASSERT_EQ(gm7_bn_mul(&t, &q, &b), 1);
		ASSERT_EQ(gm7_bn_add(&t, &t, &r), 1);
		EXPECT_EQ(gm7_bn_cmp(&t, &a), 0);
		EXPECT_LT(gm7_bn_cmp(&r, &b), 0);
		EXPECT_FALSE(gm7_bn_is_negative(&r));

		ASSERT_EQ(gm7_bn_mod(&s, &a, &b), 1);
		EXPECT_EQ(gm7_bn_cmp(&s, &r), 0);
	}
}

TEST(Bignum, DecimalRoundtrip)
{
	Gm7Rng rng(99);
	for (int i = 0; i < 20; i++) {
		uint8_t buf[200];
		rng.bytes(buf, sizeof(buf));
		buf[0] |= 1;

		GM7_BIGNUM a, b;
		char dec[GM7_BIGNUM_DEC_MAX];
		size_t len = 0;
		ASSERT_EQ(gm7_bn_from_bytes_be(&a, buf, sizeof(buf)), 1);
		ASSERT_EQ(gm7_bn_to_dec(&a, dec, sizeof(dec), &len), 1);
		ASSERT_EQ(gm7_bn_from_dec(&b, dec, len), 1);
		EXPECT_EQ(gm7_bn_cmp(&a, &b), 0);
	}
}

TEST(Bignum, ModexpFermat)
{
	// p = 2^61 - 1 is prime; 7^(p-1) == 1 (mod p)
	GM7_BIGNUM m, e, b, x, one;
	ASSERT_EQ(gm7_bn_from_dec(&m, "2305843009213693951", 19), 1);
	ASSERT_EQ(gm7_bn_from_u64(&b, 7), 1);
	ASSERT_EQ(gm7_bn_from_u64(&one, 1), 1);
	ASSERT_EQ(gm7_bn_sub(&e, &m, &one), 1);

	ASSERT_EQ(gm7_bn_modpow(&x, &b, &e, &m), 1);
	EXPECT_EQ(gm7_bn_cmp_u64(&x, 1), 0);
}

TEST(Bignum, ModexpMatchesU64)
{
	// cross-check against 64-bit arithmetic on small operands
	Gm7Rng rng(7);
	for (int i = 0; i < 50; i++) {
		uint64_t base = rng.next() % 1000, exp = rng.next() % 20, mod = 1 + rng.next() % 100000;
		uint64_t want = 1 % mod, b = base % mod, e = exp;
		while (e) {
			if (e & 1) want = want * b % mod;
			b = b * b % mod;
			e >>= 1;
		}

		GM7_BIGNUM B, E, M, X;
		ASSERT_EQ(gm7_bn_from_u64(&B, base), 1);
		ASSERT_EQ(gm7_bn_from_u64(&E, exp), 1);
		ASSERT_EQ(gm7_bn_from_u64(&M, mod), 1);
		ASSERT_EQ(gm7_bn_modpow(&X, &B, &E, &M), 1);
		EXPECT_EQ(gm7_bn_cmp_u64(&X, want), 0) << "base=" << base << " exp=" << exp << " mod=" << mod;
	}
}

TEST(Bignum, OverflowIsReported)
{
	GM7_BIGNUM a;
	uint8_t big[513];
	memset(big, 0xff, sizeof(big));
	EXPECT_EQ(gm7_bn_from_bytes_be(&a, big, sizeof(big)), 0);
	EXPECT_EQ(gm7_errno(), GM7_EOVERFLOW);

	GM7_BIGNUM max, one, sum;
	uint8_t full[GM7_BIGNUM_LIMBS * 4];
	memset(full, 0xff, sizeof(full));
	ASSERT_EQ(gm7_bn_from_bytes_be(&max, full, sizeof(full)), 1);
	ASSERT_EQ(gm7_bn_from_u64(&one, 1), 1);
	EXPECT_EQ(gm7_bn_add(&sum, &max, &one), 0);
	EXPECT_EQ(gm7_errno(), GM7_EOVERFLOW);
}

TEST(Bignum, DivisionByZeroRejected)
{
	GM7_BIGNUM a, z, q, r;
	ASSERT_EQ(gm7_bn_from_u64(&a, 42), 1);
	ASSERT_EQ(gm7_bn_zero(&z), 1);
	EXPECT_EQ(gm7_bn_divmod(&q, &r, &a, &z), 0);
	EXPECT_EQ(gm7_errno(), GM7_EINVAL);
}

TEST(Bignum, BytesRoundtrip)
{
	uint8_t in[64], out[64];
	Gm7Rng rng(5);
	rng.bytes(in, sizeof(in));
	in[0] |= 0x80;

	GM7_BIGNUM a;
	size_t olen = 0;
	ASSERT_EQ(gm7_bn_from_bytes_be(&a, in, sizeof(in)), 1);
	ASSERT_EQ(gm7_bn_to_bytes_be(&a, out, sizeof(out), &olen), 1);
	ASSERT_EQ(olen, sizeof(in));
	EXPECT_EQ(0, memcmp(in, out, sizeof(in)));
}
