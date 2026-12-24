/*
 *  gmssl/sm7/sm7_couple.h -- threat 4: membrane-coupling audit.
 *
 *  Two channels are handled independently: each owns a 32-byte key and a
 *  16-byte nonce. Tags are SM3-HMAC over (nonce || sequence || payload).
 *  The audit checks that the two channels are separated (distinct key and
 *  nonce) and that identical payloads under distinct keys produce distinct
 *  tags -- a concrete, testable absence of direct tag coupling.
 *
 *  What it is NOT: a differential/side-channel leakage assessment, proof of
 *  independence under chosen-plaintext attack, or a key-agreement protocol.
 */

#ifndef SM7_COUPLE_H
#define SM7_COUPLE_H

#include <stdint.h>
#include <stddef.h>
#include <gmssl/gm7_core.h>
#include <gmssl/sm3.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SM7_COUPLE_KEY_SIZE	32
#define SM7_COUPLE_NONCE_SIZE	16
#define SM7_COUPLE_TAG_SIZE	SM3_DIGEST_SIZE

typedef struct {
	uint8_t key[SM7_COUPLE_KEY_SIZE];
	uint8_t nonce[SM7_COUPLE_NONCE_SIZE];
} SM7_COUPLE_CHANNEL;

int sm7_couple_channel_init(SM7_COUPLE_CHANNEL *ch,
	const uint8_t key[SM7_COUPLE_KEY_SIZE],
	const uint8_t nonce[SM7_COUPLE_NONCE_SIZE]);

/* Compute the per-channel tag. */
int sm7_couple_seal(const SM7_COUPLE_CHANNEL *ch, uint64_t seq,
	const uint8_t *in, size_t n, uint8_t tag[SM7_COUPLE_TAG_SIZE]);

/* Constant-time verify against a supplied tag. */
int sm7_couple_verify(const SM7_COUPLE_CHANNEL *ch, uint64_t seq,
	const uint8_t *in, size_t n, const uint8_t tag[SM7_COUPLE_TAG_SIZE]);

/* 1 when key and nonce both differ between the two channels. */
int sm7_couple_separated(const SM7_COUPLE_CHANNEL *a, const SM7_COUPLE_CHANNEL *b,
	int *separated);

/*
 * For identical payloads, tags must differ when the channels are separated.
 * Writes `distinct` only on success. Returns GM7_EAUTH if the channels share
 * key or nonce.
 */
int sm7_couple_tags_distinct(const SM7_COUPLE_CHANNEL *a,
	const SM7_COUPLE_CHANNEL *b, const uint8_t *in, size_t n, int *distinct);

#ifdef __cplusplus
}
#endif
#endif
