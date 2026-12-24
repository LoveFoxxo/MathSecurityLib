// Threat 4: independent-channel separation and tag coupling audit.
#include <gtest/gtest.h>

#include <cstring>

#include <gmssl/sm7/sm7_couple.h>

static void fill(uint8_t *p, size_t n, uint8_t v)
{
	for (size_t i = 0; i < n; i++) p[i] = (uint8_t)(v + i);
}

TEST(Sm7Couple, SeparatedChannels)
{
	SM7_COUPLE_CHANNEL a, b;
	uint8_t ka[32], kb[32], na[16], nb[16];
	fill(ka, sizeof(ka), 1);
	fill(kb, sizeof(kb), 2);
	fill(na, sizeof(na), 3);
	fill(nb, sizeof(nb), 4);

	ASSERT_EQ(sm7_couple_channel_init(&a, ka, na), 1);
	ASSERT_EQ(sm7_couple_channel_init(&b, kb, nb), 1);

	int separated = 0;
	ASSERT_EQ(sm7_couple_separated(&a, &b, &separated), 1);
	EXPECT_EQ(separated, 1);
}

TEST(Sm7Couple, TagsDifferForSharedPlaintext)
{
	SM7_COUPLE_CHANNEL a, b;
	uint8_t ka[32], kb[32], na[16], nb[16];
	fill(ka, sizeof(ka), 5);
	fill(kb, sizeof(kb), 6);
	fill(na, sizeof(na), 7);
	fill(nb, sizeof(nb), 8);
	ASSERT_EQ(sm7_couple_channel_init(&a, ka, na), 1);
	ASSERT_EQ(sm7_couple_channel_init(&b, kb, nb), 1);

	const uint8_t payload[] = "identical payload under two membranes";
	int distinct = 0;
	ASSERT_EQ(sm7_couple_tags_distinct(&a, &b, payload, sizeof(payload), &distinct), 1);
	EXPECT_EQ(distinct, 1);
}

TEST(Sm7Couple, SealVerifyRoundtrip)
{
	SM7_COUPLE_CHANNEL ch;
	uint8_t key[32], nonce[16];
	fill(key, sizeof(key), 9);
	fill(nonce, sizeof(nonce), 10);
	ASSERT_EQ(sm7_couple_channel_init(&ch, key, nonce), 1);

	const uint8_t payload[] = "audit frame";
	uint8_t tag[SM7_COUPLE_TAG_SIZE];
	ASSERT_EQ(sm7_couple_seal(&ch, 3u, payload, sizeof(payload), tag), 1);
	EXPECT_EQ(sm7_couple_verify(&ch, 3u, payload, sizeof(payload), tag), 1);

	uint8_t bad[SM7_COUPLE_TAG_SIZE];
	memcpy(bad, tag, sizeof(tag));
	bad[0] ^= 1u;
	EXPECT_EQ(sm7_couple_verify(&ch, 3u, payload, sizeof(payload), bad), 0);
	EXPECT_EQ(gm7_errno(), GM7_EAUTH);
}

TEST(Sm7Couple, SharedKeyRejectedAsCoupled)
{
	SM7_COUPLE_CHANNEL a, b;
	uint8_t k[32], na[16], nb[16];
	fill(k, sizeof(k), 11);
	fill(na, sizeof(na), 12);
	fill(nb, sizeof(nb), 13);
	ASSERT_EQ(sm7_couple_channel_init(&a, k, na), 1);
	ASSERT_EQ(sm7_couple_channel_init(&b, k, nb), 1);

	int separated = 0;
	ASSERT_EQ(sm7_couple_separated(&a, &b, &separated), 1);
	EXPECT_EQ(separated, 0);

	const uint8_t payload[] = "x";
	int distinct = 0;
	EXPECT_EQ(sm7_couple_tags_distinct(&a, &b, payload, 1, &distinct), 0);
	EXPECT_EQ(gm7_errno(), GM7_EAUTH);
}
