// SM7 additive layer: frozen layout baseline must match the live headers.
#include <gtest/gtest.h>

#include <cstddef>

#include <gmssl/sm7/sm7_perm.h>
#include <gmssl/sm7/sm7_ops.h>
#include <gmssl/sm7/sm7_cpx.h>
#include <gmssl/sm7/sm7_couple.h>
#include <gmssl/sm7/sm7_poly.h>
#include <gmssl/sm7/sm7_tensor.h>
#include <gmssl/sm7/sm7_abi.h>

TEST(Sm7Abi, Sizes)
{
	EXPECT_EQ(sizeof(SM7_PERM_STATE), static_cast<size_t>(SM7_ABI_SIZE_SM7_PERM_STATE));
	EXPECT_EQ(sizeof(SM7_OPS_SHARD), static_cast<size_t>(SM7_ABI_SIZE_SM7_OPS_SHARD));
	EXPECT_EQ(sizeof(SM7_CPX), static_cast<size_t>(SM7_ABI_SIZE_SM7_CPX));
	EXPECT_EQ(sizeof(SM7_COUPLE_CHANNEL), static_cast<size_t>(SM7_ABI_SIZE_SM7_COUPLE_CHANNEL));
	EXPECT_EQ(sizeof(SM7_POLY), static_cast<size_t>(SM7_ABI_SIZE_SM7_POLY));
	EXPECT_EQ(sizeof(SM7_TENSOR), static_cast<size_t>(SM7_ABI_SIZE_SM7_TENSOR));
}

TEST(Sm7Abi, Offsets)
{
	EXPECT_EQ(offsetof(SM7_PERM_STATE, state), static_cast<size_t>(SM7_ABI_OFF_SM7_PERM_STATE_state));
	EXPECT_EQ(offsetof(SM7_PERM_STATE, seq), static_cast<size_t>(SM7_ABI_OFF_SM7_PERM_STATE_seq));
	EXPECT_EQ(offsetof(SM7_OPS_SHARD, start), static_cast<size_t>(SM7_ABI_OFF_SM7_OPS_SHARD_start));
	EXPECT_EQ(offsetof(SM7_OPS_SHARD, count), static_cast<size_t>(SM7_ABI_OFF_SM7_OPS_SHARD_count));
	EXPECT_EQ(offsetof(SM7_CPX, re), static_cast<size_t>(SM7_ABI_OFF_SM7_CPX_re));
	EXPECT_EQ(offsetof(SM7_CPX, im), static_cast<size_t>(SM7_ABI_OFF_SM7_CPX_im));
	EXPECT_EQ(offsetof(SM7_COUPLE_CHANNEL, key), static_cast<size_t>(SM7_ABI_OFF_SM7_COUPLE_CHANNEL_key));
	EXPECT_EQ(offsetof(SM7_COUPLE_CHANNEL, nonce), static_cast<size_t>(SM7_ABI_OFF_SM7_COUPLE_CHANNEL_nonce));
	EXPECT_EQ(offsetof(SM7_POLY, deg), static_cast<size_t>(SM7_ABI_OFF_SM7_POLY_deg));
	EXPECT_EQ(offsetof(SM7_TENSOR, box), static_cast<size_t>(SM7_ABI_OFF_SM7_TENSOR_box));
	EXPECT_EQ(offsetof(SM7_TENSOR, digest), static_cast<size_t>(SM7_ABI_OFF_SM7_TENSOR_digest));
	EXPECT_EQ(offsetof(SM7_TENSOR, refreshes), static_cast<size_t>(SM7_ABI_OFF_SM7_TENSOR_refreshes));
}

TEST(Sm7Abi, ConstantsUnchanged)
{
	EXPECT_EQ(SM7_PERM_MAX_N, 12u);
	EXPECT_EQ(SM7_OPS_MAX_WORKERS, 64u);
	EXPECT_EQ(SM7_CPX_MAX_N, 128u);
	EXPECT_EQ(SM7_POLY_MAX_DEG, 7);
	EXPECT_EQ(SM7_COUPLE_KEY_SIZE, 32);
	EXPECT_EQ(SM7_COUPLE_NONCE_SIZE, 16);
}
