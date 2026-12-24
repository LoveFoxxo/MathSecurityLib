// Threat 5: CPU-native checked operators and deterministic shard plan.
#include <gtest/gtest.h>

#include <gmssl/sm7/sm7_ops.h>

TEST(Sm7Ops, BitwiseAndRotate)
{
	uint32_t r = 0;
	ASSERT_EQ(sm7_ops_xor(0xa5a5a5a5u, 0x5a5a5a5au, &r), 1);
	EXPECT_EQ(r, 0xffffffffu);

	ASSERT_EQ(sm7_ops_rotl(0x1u, 4, &r), 1);
	EXPECT_EQ(r, 0x10u);
	ASSERT_EQ(sm7_ops_rotl(0x80000000u, 1, &r), 1);
	EXPECT_EQ(r, 0x1u);

	ASSERT_EQ(sm7_ops_shl(0x1u, 4, &r), 1);
	EXPECT_EQ(r, 0x10u);
	EXPECT_EQ(sm7_ops_shl(0x80000000u, 1, &r), 0);
	EXPECT_EQ(gm7_errno(), GM7_EOVERFLOW);

	ASSERT_EQ(sm7_ops_mod(17u, 5u, &r), 1);
	EXPECT_EQ(r, 2u);
	EXPECT_EQ(sm7_ops_mod(17u, 0u, &r), 0);
}

TEST(Sm7Ops, CheckedAddMul)
{
	uint64_t r = 0;
	ASSERT_EQ(sm7_ops_add64(1, 2, &r), 1);
	EXPECT_EQ(r, 3u);
	EXPECT_EQ(sm7_ops_add64(UINT64_MAX, 1, &r), 0);
	EXPECT_EQ(gm7_errno(), GM7_EOVERFLOW);

	ASSERT_EQ(sm7_ops_mul64(3, 4, &r), 1);
	EXPECT_EQ(r, 12u);
	EXPECT_EQ(sm7_ops_mul64(UINT64_MAX, 2, &r), 0);
}

TEST(Sm7Ops, ShardPlanEvenAndUneven)
{
	SM7_OPS_SHARD shards[SM7_OPS_MAX_WORKERS];
	unsigned n = 0;

	ASSERT_EQ(sm7_ops_plan(10, 3, shards, &n), 1);
	EXPECT_EQ(n, 3u);
	EXPECT_EQ(shards[0].count, 4u);
	EXPECT_EQ(shards[1].count, 3u);
	EXPECT_EQ(shards[2].count, 3u);
	EXPECT_EQ(shards[0].start, 0u);
	EXPECT_EQ(shards[1].start, 4u);
	EXPECT_EQ(shards[2].start, 7u);
	EXPECT_EQ(shards[2].start + shards[2].count, 10u);

	// more workers than items: one shard per item
	ASSERT_EQ(sm7_ops_plan(2, 8, shards, &n), 1);
	EXPECT_EQ(n, 2u);
	EXPECT_EQ(shards[0].count, 1u);
	EXPECT_EQ(shards[1].count, 1u);

	// empty work
	ASSERT_EQ(sm7_ops_plan(0, 4, shards, &n), 1);
	EXPECT_EQ(n, 0u);
}

TEST(Sm7Ops, ShardPlanBadArgs)
{
	SM7_OPS_SHARD s;
	unsigned n = 0;
	EXPECT_EQ(sm7_ops_plan(10, 0, &s, &n), 0);
	EXPECT_EQ(gm7_errno(), GM7_ERANGE);
	EXPECT_EQ(sm7_ops_plan(10, SM7_OPS_MAX_WORKERS + 1u, &s, &n), 0);
}
