#include <gmssl/sm7/sm7_couple.h>
#include "gm7_internal.h"
#include <string.h>

static void put_be64(uint8_t *p, uint64_t v)
{
	int i;
	for (i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (56 - 8 * i));
}

static int couple_tag(const SM7_COUPLE_CHANNEL *ch, uint64_t seq,
	const uint8_t *in, size_t n, uint8_t tag[SM7_COUPLE_TAG_SIZE])
{
	uint8_t k[SM3_BLOCK_SIZE], ok[SM3_BLOCK_SIZE], ih[SM3_DIGEST_SIZE];
	uint8_t seqbuf[8];
	SM3_CTX ctx;
	size_t i;

	if (!ch) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!in && n) { gm7_set_errno(GM7_EINVAL); return 0; }

	put_be64(seqbuf, seq);

	/* HMAC-SM3, inner/outer blocks (same construction as the transport seal) */
	memset(k, 0x36, sizeof(k));
	for (i = 0; i < SM7_COUPLE_KEY_SIZE; i++) k[i] ^= ch->key[i];
	sm3_init(&ctx);
	sm3_update(&ctx, k, sizeof(k));
	sm3_update(&ctx, ch->nonce, SM7_COUPLE_NONCE_SIZE);
	sm3_update(&ctx, seqbuf, sizeof(seqbuf));
	if (n) sm3_update(&ctx, in, n);
	sm3_finish(&ctx, ih);

	memset(ok, 0x5c, sizeof(ok));
	for (i = 0; i < SM7_COUPLE_KEY_SIZE; i++) ok[i] ^= ch->key[i];
	sm3_init(&ctx);
	sm3_update(&ctx, ok, sizeof(ok));
	sm3_update(&ctx, ih, sizeof(ih));
	sm3_finish(&ctx, tag);
	return 1;
}

int sm7_couple_channel_init(SM7_COUPLE_CHANNEL *ch,
	const uint8_t key[SM7_COUPLE_KEY_SIZE],
	const uint8_t nonce[SM7_COUPLE_NONCE_SIZE])
{
	if (!ch || !key || !nonce) { gm7_set_errno(GM7_EINVAL); return 0; }
	memcpy(ch->key, key, SM7_COUPLE_KEY_SIZE);
	memcpy(ch->nonce, nonce, SM7_COUPLE_NONCE_SIZE);
	return 1;
}

int sm7_couple_seal(const SM7_COUPLE_CHANNEL *ch, uint64_t seq,
	const uint8_t *in, size_t n, uint8_t tag[SM7_COUPLE_TAG_SIZE])
{
	if (!tag) { gm7_set_errno(GM7_EINVAL); return 0; }
	return couple_tag(ch, seq, in, n, tag);
}

int sm7_couple_verify(const SM7_COUPLE_CHANNEL *ch, uint64_t seq,
	const uint8_t *in, size_t n, const uint8_t tag[SM7_COUPLE_TAG_SIZE])
{
	uint8_t want[SM7_COUPLE_TAG_SIZE];
	if (!tag) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!couple_tag(ch, seq, in, n, want)) return 0;
	if (!gm7_secure_equal(want, tag, SM7_COUPLE_TAG_SIZE)) {
		gm7_set_errno(GM7_EAUTH);
		return 0;
	}
	return 1;
}

int sm7_couple_separated(const SM7_COUPLE_CHANNEL *a, const SM7_COUPLE_CHANNEL *b,
	int *separated)
{
	int key_diff, nonce_diff;
	if (!a || !b || !separated) { gm7_set_errno(GM7_EINVAL); return 0; }
	key_diff = memcmp(a->key, b->key, SM7_COUPLE_KEY_SIZE) != 0;
	nonce_diff = memcmp(a->nonce, b->nonce, SM7_COUPLE_NONCE_SIZE) != 0;
	*separated = key_diff && nonce_diff;
	return 1;
}

int sm7_couple_tags_distinct(const SM7_COUPLE_CHANNEL *a,
	const SM7_COUPLE_CHANNEL *b, const uint8_t *in, size_t n, int *distinct)
{
	uint8_t ta[SM7_COUPLE_TAG_SIZE], tb[SM7_COUPLE_TAG_SIZE];
	int separated;

	if (!distinct) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!a || !b || (!in && n)) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!sm7_couple_separated(a, b, &separated)) return 0;
	if (!separated) { gm7_set_errno(GM7_EAUTH); return 0; }

	if (!couple_tag(a, 1u, in, n, ta)) return 0;
	if (!couple_tag(b, 1u, in, n, tb)) return 0;
	*distinct = memcmp(ta, tb, SM7_COUPLE_TAG_SIZE) != 0;
	return 1;
}
