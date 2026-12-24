// ABI contract: the frozen baseline must still describe the live headers.
#include <gtest/gtest.h>

#include <cstddef>
#include <cstring>
#include <string>
#include <type_traits>

#include <gmssl/sm2.h>
#include <gmssl/sm3.h>
#include <gmssl/sm4.h>

#include <gmssl/legacy/gm7_abi_frozen.h>
#include <gmssl/legacy/gm7_legacy.h>

TEST(Abi, PointerWidth)
{
	EXPECT_EQ(sizeof(void *), static_cast<size_t>(GM7_ABI_POINTER_SIZE));
}

TEST(Abi, Sizes)
{
	EXPECT_EQ(sizeof(SM3_CTX), static_cast<size_t>(GM7_ABI_SIZE_SM3_CTX));
	EXPECT_EQ(sizeof(SM3_HMAC_CTX), static_cast<size_t>(GM7_ABI_SIZE_SM3_HMAC_CTX));
	EXPECT_EQ(sizeof(SM4_KEY), static_cast<size_t>(GM7_ABI_SIZE_SM4_KEY));
	EXPECT_EQ(sizeof(SM4_CBC_CTX), static_cast<size_t>(GM7_ABI_SIZE_SM4_CBC_CTX));
	EXPECT_EQ(sizeof(SM4_CTR_CTX), static_cast<size_t>(GM7_ABI_SIZE_SM4_CTR_CTX));
	EXPECT_EQ(sizeof(SM4_GCM_CTX), static_cast<size_t>(GM7_ABI_SIZE_SM4_GCM_CTX));
	EXPECT_EQ(sizeof(SM2_KEY), static_cast<size_t>(GM7_ABI_SIZE_SM2_KEY));
	EXPECT_EQ(sizeof(SM2_SIGNATURE), static_cast<size_t>(GM7_ABI_SIZE_SM2_SIGNATURE));
}

TEST(Abi, Offsets)
{
	EXPECT_EQ(offsetof(SM3_CTX, digest), static_cast<size_t>(GM7_ABI_OFF_SM3_CTX_digest));
	EXPECT_EQ(offsetof(SM3_CTX, nblocks), static_cast<size_t>(GM7_ABI_OFF_SM3_CTX_nblocks));
	EXPECT_EQ(offsetof(SM3_CTX, num), static_cast<size_t>(GM7_ABI_OFF_SM3_CTX_num));
	EXPECT_EQ(offsetof(SM4_KEY, rk), static_cast<size_t>(GM7_ABI_OFF_SM4_KEY_rk));
	EXPECT_EQ(offsetof(SM4_CBC_CTX, iv), static_cast<size_t>(GM7_ABI_OFF_SM4_CBC_CTX_iv));
	EXPECT_EQ(offsetof(SM4_CBC_CTX, block_nbytes), static_cast<size_t>(GM7_ABI_OFF_SM4_CBC_CTX_block_nbytes));
	EXPECT_EQ(offsetof(SM4_GCM_CTX, Y), static_cast<size_t>(GM7_ABI_OFF_SM4_GCM_CTX_Y));
	EXPECT_EQ(offsetof(SM4_GCM_CTX, encedlen), static_cast<size_t>(GM7_ABI_OFF_SM4_GCM_CTX_encedlen));
	EXPECT_EQ(offsetof(SM2_KEY, public_key), static_cast<size_t>(GM7_ABI_OFF_SM2_KEY_public_key));
	EXPECT_EQ(offsetof(SM2_KEY, private_key), static_cast<size_t>(GM7_ABI_OFF_SM2_KEY_private_key));
}

TEST(Abi, ExportedSignatures)
{
	using sm3_init_fn = void (*)(SM3_CTX *);
	using sm3_update_fn = void (*)(SM3_CTX *, const uint8_t *, size_t);
	using sm3_finish_fn = void (*)(SM3_CTX *, uint8_t *);
	using sm4_setkey_fn = void (*)(SM4_KEY *, const uint8_t *);
	using sm4_encrypt_fn = void (*)(const SM4_KEY *, const uint8_t *, uint8_t *);
	using sm4_cbc_pad_enc_fn = int (*)(const SM4_KEY *, const uint8_t *, const uint8_t *, size_t, uint8_t *, size_t *);

	EXPECT_TRUE((std::is_same<decltype(&sm3_init), sm3_init_fn>::value));
	EXPECT_TRUE((std::is_same<decltype(&sm3_update), sm3_update_fn>::value));
	EXPECT_TRUE((std::is_same<decltype(&sm3_finish), sm3_finish_fn>::value));
	EXPECT_TRUE((std::is_same<decltype(&sm4_set_encrypt_key), sm4_setkey_fn>::value));
	EXPECT_TRUE((std::is_same<decltype(&sm4_set_decrypt_key), sm4_setkey_fn>::value));
	EXPECT_TRUE((std::is_same<decltype(&sm4_encrypt), sm4_encrypt_fn>::value));
	EXPECT_TRUE((std::is_same<decltype(&sm4_cbc_padding_encrypt), sm4_cbc_pad_enc_fn>::value));
}

TEST(Abi, ConstantsUnchanged)
{
	EXPECT_EQ(SM3_DIGEST_SIZE, 32);
	EXPECT_EQ(SM3_BLOCK_SIZE, 64);
	EXPECT_EQ(SM4_KEY_SIZE, 16);
	EXPECT_EQ(SM4_BLOCK_SIZE, 16);
	EXPECT_EQ(SM4_NUM_ROUNDS, 32);
	EXPECT_EQ(GM7_LEGACY_ABI_EPOCH, 1);
}

TEST(Legacy, RetirementTable)
{
	ASSERT_EQ(gm7_legacy_count(), static_cast<size_t>(7));

	for (size_t i = 0; i < gm7_legacy_count(); i++) {
		const GM7_LEGACY_ENTRY *ep = gm7_legacy_entry(i);
		ASSERT_NE(ep, nullptr);
		const GM7_LEGACY_ENTRY &e = *ep;
		EXPECT_NE(e.name, nullptr);
		EXPECT_NE(e.status, nullptr);
		EXPECT_NE(e.successor, nullptr);
		EXPECT_TRUE(std::string(e.successor).find("gm7_") != std::string::npos) << e.name;
	}

	EXPECT_TRUE(gm7_legacy_is_frozen("sm4"));
	EXPECT_TRUE(gm7_legacy_is_frozen("sm3"));
	EXPECT_FALSE(gm7_legacy_is_frozen("sm9"));
	EXPECT_FALSE(gm7_legacy_is_frozen("nope"));
	EXPECT_EQ(gm7_legacy_lookup("sm2")->status, std::string("frozen"));
}
