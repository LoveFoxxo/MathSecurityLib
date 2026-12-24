// The six hardening axes, each with a failure it must catch.
#include <gtest/gtest.h>

#include <cstring>
#include <string>

#include <gmssl/harden/gm7_harden.h>

TEST(HardenMem, CanaryCatchesOverflow)
{
	ASSERT_EQ(gm7_hmem_init(), 1);
	const uint8_t payload[32] = { 1, 2, 3, 4 };
	ASSERT_EQ(gm7_hmem_store(payload, sizeof(payload)), 1);
	EXPECT_EQ(gm7_hmem_verify(), 1);

	// simulate a write one byte past the data region
	gm7_hmem_peek()[gm7_hmem_capacity()] = 0x00;
	EXPECT_EQ(gm7_hmem_verify(), 0);
	EXPECT_EQ(gm7_errno(), GM7_ETAMPER);

	ASSERT_EQ(gm7_hmem_init(), 1);
	EXPECT_EQ(gm7_hmem_verify(), 1);
}

TEST(HardenMem, BoundsCheckedStore)
{
	ASSERT_EQ(gm7_hmem_init(), 1);
	uint8_t big[300];
	memset(big, 0xaa, sizeof(big));
	EXPECT_EQ(gm7_hmem_store(big, sizeof(big)), 0);
	EXPECT_EQ(gm7_errno(), GM7_ERANGE);

	uint8_t half[200];
	memset(half, 0xbb, sizeof(half));
	EXPECT_EQ(gm7_hmem_store(half, 200), 1);
	EXPECT_EQ(gm7_hmem_store(half, 100), 0);	// pool exhausted, not silently truncated
	EXPECT_EQ(gm7_errno(), GM7_ENOMEM);
}

TEST(HardenMem, ZeroWipes)
{
	uint8_t buf[16];
	memset(buf, 0x5a, sizeof(buf));
	gm7_hmem_zero(buf, sizeof(buf));
	for (size_t i = 0; i < sizeof(buf); i++) EXPECT_EQ(buf[i], 0);
}

TEST(HardenCpu, ConstantTimeSelect)
{
	EXPECT_EQ(gm7_hcpu_ct_select(0xffffffffu, 0x1111u, 0x2222u), 0x1111u);
	EXPECT_EQ(gm7_hcpu_ct_select(0x00000000u, 0x1111u, 0x2222u), 0x2222u);
	gm7_hcpu_barrier();
}

TEST(HardenCpu, ConstantTimeCompare)
{
	uint8_t a[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
	uint8_t b[8];
	memcpy(b, a, sizeof(a));
	EXPECT_EQ(gm7_hcpu_ct_eq(a, b, sizeof(a)), 1);

	b[7] ^= 0x80;
	EXPECT_EQ(gm7_hcpu_ct_eq(a, b, sizeof(a)), 0);
}

TEST(HardenCompute, CheckedArithmetic)
{
	uint64_t r = 0;
	EXPECT_EQ(gm7_hcomp_add(UINT64_MAX, 1, &r), 0);
	EXPECT_EQ(gm7_errno(), GM7_EOVERFLOW);
	EXPECT_EQ(gm7_hcomp_mul(UINT64_MAX, 2, &r), 0);
	EXPECT_EQ(gm7_hcomp_sub(1, 2, &r), 0);
	EXPECT_EQ(gm7_hcomp_div(1, 0, &r), 0);
	EXPECT_EQ(gm7_hcomp_add(2, 3, &r), 1);
	EXPECT_EQ(r, 5u);
	EXPECT_EQ(gm7_hcomp_div(7, 2, &r), 1);
	EXPECT_EQ(r, 3u);
	EXPECT_EQ(gm7_hcomp_range(3, 4), 1);
	EXPECT_EQ(gm7_hcomp_range(4, 4), 0);
	EXPECT_EQ(gm7_hcomp_range(0, 0), 0);
}

TEST(HardenTransport, SealOpenRoundtrip)
{
	uint8_t key[32];
	memset(key, 0x11, sizeof(key));

	uint8_t frame[512], back[128];
	size_t flen = 0, blen = 0;
	uint64_t seq = gm7_htrans_last_seq() + 1;

	ASSERT_EQ(gm7_htrans_seal(key, seq, reinterpret_cast<const uint8_t *>("hello"), 5,
		frame, sizeof(frame), &flen), 1);
	ASSERT_EQ(gm7_htrans_open(key, frame, flen, back, sizeof(back), &blen), 1);
	ASSERT_EQ(blen, 5u);
	EXPECT_EQ(0, memcmp(back, "hello", 5));
}

TEST(HardenTransport, TagCatchesAnyBitFlip)
{
	uint8_t key[32];
	memset(key, 0x22, sizeof(key));

	uint8_t frame[256], back[64];
	size_t flen = 0, blen = 0;
	uint64_t seq = gm7_htrans_last_seq() + 1;
	ASSERT_EQ(gm7_htrans_seal(key, seq, reinterpret_cast<const uint8_t *>("payload"), 7,
		frame, sizeof(frame), &flen), 1);

	for (size_t bit = 0; bit < flen; bit++) {
		uint8_t tmp[256];
		memcpy(tmp, frame, flen);
		tmp[bit] ^= 0x01;
		EXPECT_EQ(gm7_htrans_open(key, tmp, flen, back, sizeof(back), &blen), 0)
			<< "bit " << bit << " accepted";
	}
}

TEST(HardenTransport, WrongKeyRejected)
{
	uint8_t k1[32], k2[32], frame[256], back[64];
	size_t flen = 0, blen = 0;
	memset(k1, 0x01, sizeof(k1));
	memset(k2, 0x02, sizeof(k2));

	ASSERT_EQ(gm7_htrans_seal(k1, gm7_htrans_last_seq() + 1,
		reinterpret_cast<const uint8_t *>("x"), 1, frame, sizeof(frame), &flen), 1);
	EXPECT_EQ(gm7_htrans_open(k2, frame, flen, back, sizeof(back), &blen), 0);
	EXPECT_EQ(gm7_errno(), GM7_EAUTH);
}

TEST(HardenTransport, ReplayAndOrderRejected)
{
	uint8_t key[32], frame[256], back[64];
	size_t flen = 0, blen = 0;
	memset(key, 0x33, sizeof(key));

	uint64_t seq = gm7_htrans_last_seq() + 10;
	ASSERT_EQ(gm7_htrans_seal(key, seq, reinterpret_cast<const uint8_t *>("r"), 1,
		frame, sizeof(frame), &flen), 1);

	uint64_t before = gm7_htrans_replay_count();
	ASSERT_EQ(gm7_htrans_open(key, frame, flen, back, sizeof(back), &blen), 1);
	EXPECT_EQ(gm7_htrans_open(key, frame, flen, back, sizeof(back), &blen), 0);
	EXPECT_EQ(gm7_htrans_replay_count(), before + 1);
	EXPECT_EQ(gm7_errno(), GM7_EAUTH);
}

TEST(HardenTransport, LengthAndSizeGuards)
{
	uint8_t key[32], frame[64], back[8];
	size_t flen = 0, blen = 0;
	uint8_t big[GM7_HFRAME_MAX + 1];
	memset(big, 0, sizeof(big));
	memset(key, 0x44, sizeof(key));

	EXPECT_EQ(gm7_htrans_seal(key, 1, big, sizeof(big), frame, sizeof(frame), &flen), 0);
	EXPECT_EQ(gm7_errno(), GM7_ERANGE);

	ASSERT_EQ(gm7_htrans_seal(key, gm7_htrans_last_seq() + 1,
		reinterpret_cast<const uint8_t *>("abc"), 3, frame, sizeof(frame), &flen), 1);
	EXPECT_EQ(gm7_htrans_open(key, frame, flen - 1, back, sizeof(back), &blen), 0);
	EXPECT_EQ(gm7_htrans_open(key, frame, 4, back, sizeof(back), &blen), 0);
}

TEST(HardenCache, LockScrubUnlock)
{
	uint8_t page[128];
	memset(page, 0x77, sizeof(page));

	int before = gm7_hcache_locked_blocks();
	ASSERT_EQ(gm7_hcache_lock(page, sizeof(page)), 1);
	EXPECT_EQ(gm7_hcache_locked_blocks(), before + 1);

	gm7_hcache_scrub(page, sizeof(page));
	for (size_t i = 0; i < sizeof(page); i++) EXPECT_EQ(page[i], 0);

	ASSERT_EQ(gm7_hcache_unlock(page, sizeof(page)), 1);
	EXPECT_EQ(gm7_hcache_locked_blocks(), before);
}

TEST(HardenExec, SealAndDetectTamper)
{
	uint8_t code[64];
	memset(code, 0x90, sizeof(code));

	ASSERT_EQ(gm7_hexec_seal(code, sizeof(code)), 1);
	EXPECT_EQ(gm7_hexec_verify(code, sizeof(code)), 1);

	uint64_t v0 = gm7_hexec_violations();
	code[10] = 0xcc;
	EXPECT_EQ(gm7_hexec_verify(code, sizeof(code)), 0);
	EXPECT_EQ(gm7_hexec_violations(), v0 + 1);
	EXPECT_EQ(gm7_errno(), GM7_ETAMPER);

	EXPECT_EQ(gm7_hexec_verify(code, sizeof(code) - 1), 0);	// length change
}

TEST(HardenAxes, SixAxesReported)
{
	int axes[GM7_AXIS_COUNT];
	ASSERT_EQ(gm7_harden_axes(axes), 1);

	for (int i = 0; i < GM7_AXIS_COUNT; i++)
		EXPECT_EQ(axes[i], 1) << "axis " << i << " not enforced";

	char report[256] = { 0 };
	ASSERT_EQ(gm7_harden_selfcheck(report, sizeof(report)), 1);
	std::string s(report);
	for (const char *name : { "mem", "cpu", "compute", "transport", "cache", "exec" })
		EXPECT_NE(s.find(name), std::string::npos) << name;
	EXPECT_EQ(s.find("unavailable"), std::string::npos) << s;
}

TEST(HardenAxes, RejectsNullReport)
{
	EXPECT_EQ(gm7_harden_axes(nullptr), 0);
	EXPECT_EQ(gm7_errno(), GM7_EINVAL);
	EXPECT_EQ(gm7_harden_selfcheck(nullptr, 0), 0);
}
