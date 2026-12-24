// Contract: the hardening layer is transparent.  Old code, same bytes.
#include <gtest/gtest.h>

#include <cstring>
#include <string>

#include <gmssl/sm3.h>
#include <gmssl/sm4.h>
#include <gmssl/harden/gm7_harden.h>
#include <gmssl/legacy/gm7_abi_frozen.h>
#include <gmssl/legacy/gm7_legacy.h>

static void hex2bin(const char *hex, uint8_t *out, size_t n)
{
	auto nib = [](char c) -> int {
		if (c >= '0' && c <= '9') return c - '0';
		if (c >= 'a' && c <= 'f') return c - 'a' + 10;
		return c - 'A' + 10;
	};
	for (size_t i = 0; i < n; i++)
		out[i] = static_cast<uint8_t>((nib(hex[2 * i]) << 4) | nib(hex[2 * i + 1]));
}

TEST(Contract, Sm4KnownAnswerUnchangedByHardening)
{
	static const char *key_hex = "0123456789abcdeffedcba9876543210";
	static const char *ct_hex = "681edf34d206965e86b3e94f536e4246";

	uint8_t key[16], pt[16], ct[16], want[16];
	hex2bin(key_hex, key, 16);
	hex2bin(key_hex, pt, 16);
	hex2bin(ct_hex, want, 16);

	// plain legacy call
	SM4_KEY k;
	sm4_set_encrypt_key(&k, key);
	sm4_encrypt(&k, pt, ct);
	EXPECT_EQ(0, memcmp(ct, want, 16));

	// the same call, inside every hardening wrapper we have
	ASSERT_EQ(gm7_hmem_init(), 1);
	ASSERT_EQ(gm7_hcache_lock(key, sizeof(key)), 1);
	gm7_hcpu_barrier();

	uint8_t ct2[16], frame[128];
	size_t flen = 0, blen = 0;
	ASSERT_EQ(gm7_htrans_seal(key, gm7_htrans_last_seq() + 1, pt, sizeof(pt),
		frame, sizeof(frame), &flen), 1);
	ASSERT_EQ(gm7_htrans_open(key, frame, flen, ct2, sizeof(ct2), &blen), 1);
	ASSERT_EQ(blen, 16u);
	ASSERT_EQ(gm7_hmem_store(ct2, 16), 1);

	sm4_encrypt(&k, gm7_hmem_peek(), ct2);
	EXPECT_EQ(0, memcmp(ct2, want, 16));

	gm7_hcache_scrub(ct2, sizeof(ct2));
	gm7_hcache_unlock(key, sizeof(key));
	EXPECT_EQ(gm7_hmem_verify(), 1);
}

TEST(Contract, Sm3DigestUnchangedByHardening)
{
	uint8_t d1[SM3_DIGEST_SIZE], d2[SM3_DIGEST_SIZE];
	const char *msg = "GM7 contract: hardening is invisible to the ABI";

	SM3_CTX ctx;
	sm3_init(&ctx);
	sm3_update(&ctx, reinterpret_cast<const uint8_t *>(msg), strlen(msg));
	sm3_finish(&ctx, d1);

	int axes[GM7_AXIS_COUNT];
	ASSERT_EQ(gm7_harden_axes(axes), 1);

	sm3_init(&ctx);
	for (size_t i = 0; i < strlen(msg); i++) {
		uint8_t ch = static_cast<uint8_t>(msg[i]);
		gm7_hcpu_barrier();
		sm3_update(&ctx, &ch, 1);
	}
	sm3_finish(&ctx, d2);

	EXPECT_EQ(0, memcmp(d1, d2, sizeof(d1)));
}

TEST(Contract, AbiStillFrozenAfterUse)
{
	// exercise every new module, then re-check the frozen layout
	uint8_t seed[16] = { 0 };
	gm7_harden_axes(nullptr);
	gm7_hmem_init();

	EXPECT_EQ(sizeof(SM3_CTX), static_cast<size_t>(GM7_ABI_SIZE_SM3_CTX));
	EXPECT_EQ(sizeof(SM4_KEY), static_cast<size_t>(GM7_ABI_SIZE_SM4_KEY));
	EXPECT_EQ(sizeof(SM4_GCM_CTX), static_cast<size_t>(GM7_ABI_SIZE_SM4_GCM_CTX));
	(void)seed;
}

TEST(Contract, EveryFrozenLegacyHasAHardeningOwner)
{
	for (size_t i = 0; i < gm7_legacy_count(); i++) {
		const GM7_LEGACY_ENTRY *ep = gm7_legacy_entry(i);
		ASSERT_NE(ep, nullptr);
		const GM7_LEGACY_ENTRY &e = *ep;
		std::string succ(e.successor);
		EXPECT_EQ(succ.compare(0, 6, std::string("gmssl/")), 0) << e.name;
		EXPECT_NE(succ.find("gm7_"), std::string::npos) << e.name;
	}
}

TEST(Contract, ErrorsDoNotLeakIntoLegacyCalls)
{
	// provoke a failure in a new module, then use legacy code normally
	EXPECT_EQ(gm7_hcomp_div(1, 0, nullptr), 0);
	EXPECT_EQ(gm7_hcomp_add(UINT64_MAX, 1, nullptr), 0);

	SM4_KEY k;
	uint8_t key[16] = { 0 }, pt[16] = { 0 }, ct[16];
	sm4_set_encrypt_key(&k, key);
	sm4_encrypt(&k, pt, ct);
	// deterministic: same key/plaintext, same ciphertext as a fresh call
	uint8_t ct2[16];
	sm4_encrypt(&k, pt, ct2);
	EXPECT_EQ(0, memcmp(ct, ct2, 16));
}
