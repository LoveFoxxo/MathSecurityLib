// CloseSSL engine: composed seal/open pipeline, tamper and replay rejection.
#include <gtest/gtest.h>

#include <cstring>

#include <cstddef>

#include <gmssl/closesl/cs7_engine.h>
#include <gmssl/closesl/cs7_guard.h>
#include <gmssl/closesl/cs7_abi.h>

static void keyfill(uint8_t *p, size_t n, uint8_t v)
{
	for (size_t i = 0; i < n; i++) p[i] = (uint8_t)(v + i * 7u);
}

TEST(Cs7Guard, CheckedSizeArithmetic)
{
	size_t out = 0;
	ASSERT_EQ(cs7_add_size(1, 2, &out), 1);
	EXPECT_EQ(out, 3u);
	EXPECT_EQ(cs7_add_size(SIZE_MAX, 1, &out), 0);
	EXPECT_EQ(out, SIZE_MAX);

	ASSERT_EQ(cs7_mul_size(3, 4, &out), 1);
	EXPECT_EQ(out, 12u);
	EXPECT_EQ(cs7_mul_size(SIZE_MAX, 2, &out), 0);

	size_t bytes = 0;
	ASSERT_EQ(cs7_guard_array(16, 4, &bytes), 1);
	EXPECT_EQ(bytes, 64u);

	EXPECT_EQ(cs7_range(0, 1), 1);
	EXPECT_EQ(cs7_range(1, 1), 0);
}

TEST(Cs7Engine, Roundtrip)
{
	uint8_t tkey[32], kA[32], kB[32], nA[16], nB[16], seed[32];
	keyfill(tkey, 32, 1); keyfill(kA, 32, 2); keyfill(kB, 32, 3);
	keyfill(nA, 16, 4); keyfill(nB, 16, 5); keyfill(seed, 32, 6);

	CS7_ENGINE e;
	ASSERT_EQ(cs7_engine_init(&e, tkey, kA, nA, kB, nB, seed), 1);

	const uint8_t msg[] = "closeSSL composed pipeline payload";
	uint8_t frame[CS7_MAX_FRAME];
	uint8_t back[CS7_MAX_PLAINTEXT];
	size_t flen = 0, blen = 0;

	ASSERT_EQ(cs7_engine_seal(&e, 100u, msg, sizeof(msg), frame, sizeof(frame), &flen), 1);
	ASSERT_EQ(cs7_engine_open(&e, frame, flen, back, sizeof(back), &blen), 1);
	EXPECT_EQ(blen, sizeof(msg));
	EXPECT_EQ(0, memcmp(back, msg, sizeof(msg)));
}

TEST(Cs7Engine, TamperedPayloadRejected)
{
	uint8_t tkey[32], kA[32], kB[32], nA[16], nB[16], seed[32];
	keyfill(tkey, 32, 11); keyfill(kA, 32, 12); keyfill(kB, 32, 13);
	keyfill(nA, 16, 14); keyfill(nB, 16, 15); keyfill(seed, 32, 16);

	CS7_ENGINE e;
	ASSERT_EQ(cs7_engine_init(&e, tkey, kA, nA, kB, nB, seed), 1);

	const uint8_t msg[] = "tamper-me";
	uint8_t frame[CS7_MAX_FRAME];
	uint8_t back[CS7_MAX_PLAINTEXT];
	size_t flen = 0, blen = 0;
	ASSERT_EQ(cs7_engine_seal(&e, 200u, msg, sizeof(msg), frame, sizeof(frame), &flen), 1);

	// flip a payload byte inside the transport frame (offset 18 + 2)
	frame[18 + 2] ^= 1u;
	EXPECT_EQ(cs7_engine_open(&e, frame, flen, back, sizeof(back), &blen), 0);
}

TEST(Cs7Engine, ReplayRejected)
{
	uint8_t tkey[32], kA[32], kB[32], nA[16], nB[16], seed[32];
	keyfill(tkey, 32, 21); keyfill(kA, 32, 22); keyfill(kB, 32, 23);
	keyfill(nA, 16, 24); keyfill(nB, 16, 25); keyfill(seed, 32, 26);

	CS7_ENGINE e;
	ASSERT_EQ(cs7_engine_init(&e, tkey, kA, nA, kB, nB, seed), 1);

	const uint8_t msg[] = "replay";
	uint8_t frame[CS7_MAX_FRAME];
	size_t flen = 0;
	ASSERT_EQ(cs7_engine_seal(&e, 300u, msg, sizeof(msg), frame, sizeof(frame), &flen), 1);
	// same sequence again on the same engine
	EXPECT_EQ(cs7_engine_seal(&e, 300u, msg, sizeof(msg), frame, sizeof(frame), &flen), 0);
	EXPECT_EQ(gm7_errno(), GM7_ESTATE);
	EXPECT_EQ(cs7_engine_replays(&e), 1u);
}

TEST(Cs7Engine, SharedKeyRejectedAtInit)
{
	uint8_t tkey[32], k[32], nA[16], nB[16], seed[32];
	keyfill(tkey, 32, 31); keyfill(k, 32, 32);
	keyfill(nA, 16, 33); keyfill(nB, 16, 34); keyfill(seed, 32, 35);

	CS7_ENGINE e;
	EXPECT_EQ(cs7_engine_init(&e, tkey, k, nA, k, nB, seed), 0);
	EXPECT_EQ(gm7_errno(), GM7_EAUTH);
}

TEST(Cs7Engine, StrengthGate)
{
	int ok = 0;
	ASSERT_EQ(cs7_engine_keybits_ok(128, 64, &ok), 1);
	EXPECT_EQ(ok, 1);
	ASSERT_EQ(cs7_engine_keybits_ok(80, 64, &ok), 1);
	EXPECT_EQ(ok, 0);
}

TEST(Cs7Engine, Selfcheck)
{
	EXPECT_EQ(cs7_selfcheck(), 1);
}

TEST(Cs7Abi, FrozenLayout)
{
	EXPECT_EQ(sizeof(CS7_ENGINE), static_cast<size_t>(CS7_ABI_SIZE_CS7_ENGINE));
	EXPECT_EQ(offsetof(CS7_ENGINE, tkey), static_cast<size_t>(CS7_ABI_OFF_CS7_ENGINE_tkey));
	EXPECT_EQ(offsetof(CS7_ENGINE, a), static_cast<size_t>(CS7_ABI_OFF_CS7_ENGINE_a));
	EXPECT_EQ(offsetof(CS7_ENGINE, b), static_cast<size_t>(CS7_ABI_OFF_CS7_ENGINE_b));
	EXPECT_EQ(offsetof(CS7_ENGINE, tensor), static_cast<size_t>(CS7_ABI_OFF_CS7_ENGINE_tensor));
	EXPECT_EQ(offsetof(CS7_ENGINE, in_seq), static_cast<size_t>(CS7_ABI_OFF_CS7_ENGINE_in_seq));
	EXPECT_EQ(offsetof(CS7_ENGINE, out_seq), static_cast<size_t>(CS7_ABI_OFF_CS7_ENGINE_out_seq));
	EXPECT_EQ(offsetof(CS7_ENGINE, replays), static_cast<size_t>(CS7_ABI_OFF_CS7_ENGINE_replays));
	EXPECT_EQ(offsetof(CS7_ENGINE, in_started), static_cast<size_t>(CS7_ABI_OFF_CS7_ENGINE_in_started));
	EXPECT_EQ(offsetof(CS7_ENGINE, out_started), static_cast<size_t>(CS7_ABI_OFF_CS7_ENGINE_out_started));
}
