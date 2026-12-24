#include <gmssl/closesl/cs7_engine.h>
#include <gmssl/closesl/cs7_guard.h>
#include <gmssl/harden/gm7_harden.h>
#include <gmssl/sm7/sm7_qr.h>
#include <gmssl/sm7/sm7_brute.h>
#include "gm7_internal.h"
#include <string.h>

#define CS7_INNER_MAX	(4 + CS7_COMMIT_SIZE + CS7_MAX_PLAINTEXT)

static void fold_limbs(const uint8_t *in, size_t n, uint32_t limbs[GM7_BOX_DIM])
{
	int i;
	memset(limbs, 0, GM7_BOX_DIM * sizeof(uint32_t));
	for (i = 0; i < (int)n && i < GM7_BOX_DIM * 4; i++)
		limbs[i / 4] |= (uint32_t)in[i] << (8 * (i % 4));
}

static int make_commitment(const CS7_ENGINE *e, const uint8_t *in, size_t n,
	uint8_t commit[CS7_COMMIT_SIZE])
{
	uint32_t limbs[GM7_BOX_DIM], out[GM7_BOX_DIM];
	int i;

	fold_limbs(in, n, limbs);
	if (!sm7_tensor_eval(&e->tensor, limbs, out)) return 0;
	for (i = 0; i < GM7_BOX_DIM; i++)
		gm7_store_be32(commit + i * 4, out[i]);
	return 1;
}

int cs7_engine_init(CS7_ENGINE *e,
	const uint8_t tkey[32],
	const uint8_t keyA[32], const uint8_t nonceA[16],
	const uint8_t keyB[32], const uint8_t nonceB[16],
	const uint8_t seed[32])
{
	int separated = 0;

	if (!e || !tkey || !keyA || !nonceA || !keyB || !nonceB || !seed) {
		gm7_set_errno(GM7_EINVAL);
		return 0;
	}
	memset(e, 0, sizeof(*e));
	memcpy(e->tkey, tkey, 32);

	if (!sm7_couple_channel_init(&e->a, keyA, nonceA)) return 0;
	if (!sm7_couple_channel_init(&e->b, keyB, nonceB)) return 0;
	if (!sm7_couple_separated(&e->a, &e->b, &separated)) return 0;
	if (!separated) { gm7_set_errno(GM7_EAUTH); return 0; }

	if (!sm7_tensor_init(&e->tensor, seed)) return 0;
	e->in_seq = 0;
	e->out_seq = 0;
	e->replays = 0;
	e->in_started = 0;
	e->out_started = 0;
	return 1;
}

int cs7_engine_seal(CS7_ENGINE *e, uint64_t seq,
	const uint8_t *in, size_t n, uint8_t *out, size_t cap, size_t *outlen)
{
	uint8_t inner[CS7_INNER_MAX];
	uint8_t commit[CS7_COMMIT_SIZE];
	uint8_t tagA[CS7_TAG_SIZE], tagB[CS7_TAG_SIZE];
	size_t inner_len, need, tframe_len = 0;
	uint32_t len32;

	if (!e || (!in && n) || !out) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (n > CS7_MAX_PLAINTEXT) { gm7_set_errno(GM7_ERANGE); return 0; }
	if (e->out_started && seq <= e->out_seq) {
		e->replays++;
		gm7_set_errno(GM7_ESTATE);
		return 0;
	}

	if (!make_commitment(e, in, n, commit)) return 0;

	inner_len = 4 + CS7_COMMIT_SIZE + n;
	len32 = (uint32_t)n;
	gm7_store_be32(inner, len32);
	memcpy(inner + 4, commit, CS7_COMMIT_SIZE);
	if (n) memcpy(inner + 4 + CS7_COMMIT_SIZE, in, n);

	if (!gm7_htrans_seal(e->tkey, seq, inner, inner_len,
		out, cap, &tframe_len)) return 0;

	if (!sm7_couple_seal(&e->a, seq, inner, inner_len, tagA)) return 0;
	if (!sm7_couple_seal(&e->b, seq, inner, inner_len, tagB)) return 0;

	if (!cs7_add_size(tframe_len, CS7_TAG_SIZE * 2, &need)) return 0;
	if (cap < need) { gm7_set_errno(GM7_ERANGE); return 0; }

	memcpy(out + tframe_len, tagA, CS7_TAG_SIZE);
	memcpy(out + tframe_len + CS7_TAG_SIZE, tagB, CS7_TAG_SIZE);

	e->out_seq = seq;
	e->out_started = 1;
	if (outlen) *outlen = need;
	return 1;
}

int cs7_engine_open(CS7_ENGINE *e,
	const uint8_t *in, size_t n, uint8_t *out, size_t cap, size_t *outlen)
{
	uint8_t inner[CS7_INNER_MAX];
	uint8_t commit[CS7_COMMIT_SIZE];
	uint8_t tagA[CS7_TAG_SIZE], tagB[CS7_TAG_SIZE];
	size_t tframe_len, inner_len = 0, plen;
	uint64_t seq;
	int ok;

	if (!e || !in || !out) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (n < CS7_TAG_SIZE * 2) { gm7_set_errno(GM7_EINVAL); return 0; }

	tframe_len = n - CS7_TAG_SIZE * 2;
	if (!cs7_range(tframe_len, n)) return 0;

	if (!gm7_htrans_open(e->tkey, in, tframe_len, inner, sizeof(inner), &inner_len))
		return 0;

	if (inner_len < 4 + CS7_COMMIT_SIZE) { gm7_set_errno(GM7_EINVAL); return 0; }
	plen = gm7_load_be32(inner);
	if (plen > CS7_MAX_PLAINTEXT) { gm7_set_errno(GM7_ERANGE); return 0; }
	if (inner_len != 4 + CS7_COMMIT_SIZE + plen) {
		gm7_set_errno(GM7_EINVAL);
		return 0;
	}

	seq = gm7_load_be64(in + 6);	/* harden frame header: seq at offset 6 */
	if (e->in_started && seq <= e->in_seq) {
		e->replays++;
		gm7_set_errno(GM7_ESTATE);
		return 0;
	}

	if (!make_commitment(e, inner + 4 + CS7_COMMIT_SIZE, plen, commit)) return 0;
	if (!gm7_secure_equal(commit, inner + 4, CS7_COMMIT_SIZE)) {
		gm7_set_errno(GM7_ETAMPER);
		return 0;
	}

	memcpy(tagA, in + tframe_len, CS7_TAG_SIZE);
	memcpy(tagB, in + tframe_len + CS7_TAG_SIZE, CS7_TAG_SIZE);
	if (!sm7_couple_verify(&e->a, seq, inner, inner_len, tagA)) return 0;
	if (!sm7_couple_verify(&e->b, seq, inner, inner_len, tagB)) return 0;

	if (cap < plen) { gm7_set_errno(GM7_ERANGE); return 0; }
	if (plen) memcpy(out, inner + 4 + CS7_COMMIT_SIZE, plen);

	e->in_seq = seq;
	e->in_started = 1;
	if (outlen) *outlen = plen;
	return 1;
}

int cs7_engine_keybits_ok(unsigned key_bits, unsigned target_effective, int *ok)
{
	int classical = 0;
	if (!ok) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!sm7_qr_strength_ok(key_bits, target_effective, ok)) return 0;
	if (!sm7_brute_margin_ok(key_bits, target_effective, &classical)) return 0;
	*ok = *ok && classical;
	return 1;
}

uint64_t cs7_engine_replays(const CS7_ENGINE *e)
{
	return e ? e->replays : 0u;
}

int cs7_selfcheck(void)
{
	static const uint8_t tkey[32] = {
		0xc1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
		0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
		0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
		0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x01 };
	static const uint8_t kA[32] = {
		0xa1, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
		0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
		0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
		0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02 };
	static const uint8_t kB[32] = {
		0xb2, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
		0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
		0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
		0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x03 };
	static const uint8_t nA[16] = { 0x0a, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1 };
	static const uint8_t nB[16] = { 0x0b, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2 };
	static const uint8_t seed[32] = {
		0x5c, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
		0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
		0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
		0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x04 };
	static const uint8_t probe[] = "cs7-engine-roundtrip-probe";

	CS7_ENGINE e;
	uint8_t frame[CS7_MAX_FRAME];
	uint8_t back[CS7_MAX_PLAINTEXT];
	size_t flen = 0, blen = 0;
	uint64_t seq = gm7_htrans_last_seq() + 100u;

	if (!cs7_engine_init(&e, tkey, kA, nA, kB, nB, seed)) return 0;
	if (!cs7_engine_seal(&e, seq, probe, sizeof(probe), frame, sizeof(frame), &flen))
		return 0;
	if (!cs7_engine_open(&e, frame, flen, back, sizeof(back), &blen)) return 0;
	if (blen != sizeof(probe)) return 0;
	return gm7_secure_equal(back, probe, sizeof(probe));
}
