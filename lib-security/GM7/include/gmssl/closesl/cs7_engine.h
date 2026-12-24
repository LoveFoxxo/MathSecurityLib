/*
 *  gmssl/closesl/cs7_engine.h -- CloseSSL composed engine.
 *
 *  This is the layer that actually wires the GM7/SM7 primitives into one
 *  operational authenticated channel, instead of leaving them as parallel
 *  standalone units. One seal/open pipeline composes:
 *
 *    - harden transport sealed frame (length, HMAC, monotonic replay)
 *    - two independent SM7 couple channels (membrane A / B, separated keys)
 *    - SM7 tensor commitment (boxed equivalence-class digest bound to msg)
 *    - SM7 ops/qr/brute guards and strength gate
 *
 *  Wire format (sealed output):
 *
 *    [ harden transport frame : inner = len(4 BE) || commit(16) || plaintext ]
 *    [ couple-A tag 32 ] [ couple-B tag 32 ]
 *
 *  Boundary: this is an authenticated framing/boxing substrate. It is not a
 *  new block cipher, not a post-quantum construction, and no constant-time
 *  or chosen-plaintext security proof is claimed here.
 */

#ifndef CS7_ENGINE_H
#define CS7_ENGINE_H

#include <stdint.h>
#include <stddef.h>
#include <gmssl/gm7_core.h>
#include <gmssl/sm7/sm7_couple.h>
#include <gmssl/sm7/sm7_tensor.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CS7_COMMIT_SIZE	(GM7_BOX_DIM * 4)
#define CS7_TAG_SIZE	SM7_COUPLE_TAG_SIZE
#define CS7_MAX_PLAINTEXT	(4096 - 4 - CS7_COMMIT_SIZE)
#define CS7_MAX_FRAME	(4 + CS7_COMMIT_SIZE + CS7_MAX_PLAINTEXT + CS7_TAG_SIZE * 2)

typedef struct {
	uint8_t tkey[32];
	SM7_COUPLE_CHANNEL a;
	SM7_COUPLE_CHANNEL b;
	SM7_TENSOR tensor;
	uint64_t in_seq;
	uint64_t out_seq;
	uint64_t replays;
	int in_started;
	int out_started;
} CS7_ENGINE;

/*
 * Initialize the engine. Transport key, two membrane keys/nonces and tensor
 * seed are all caller-supplied fixed-size buffers. Channels A and B must be
 * separated (distinct key and nonce); init fails GM7_EAUTH otherwise.
 */
int cs7_engine_init(CS7_ENGINE *e,
	const uint8_t tkey[32],
	const uint8_t keyA[32], const uint8_t nonceA[16],
	const uint8_t keyB[32], const uint8_t nonceB[16],
	const uint8_t seed[32]);

/*
 * Seal one plaintext frame. seq must be strictly increasing across the
 * engine. outlen receives the total frame length. Capacity is checked with
 * overflow guards before any copy.
 */
int cs7_engine_seal(CS7_ENGINE *e, uint64_t seq,
	const uint8_t *in, size_t n, uint8_t *out, size_t cap, size_t *outlen);

/*
 * Open one sealed frame. Verifies transport frame, tensor commitment and both
 * membrane tags in constant time; rejects replay and length tampering.
 */
int cs7_engine_open(CS7_ENGINE *e,
	const uint8_t *in, size_t n, uint8_t *out, size_t cap, size_t *outlen);

/* Strength gate: Grover-effective + classical margin over key_bits. */
int cs7_engine_keybits_ok(unsigned key_bits, unsigned target_effective, int *ok);

/* Number of rejected replayed/out-of-order frames seen by this engine. */
uint64_t cs7_engine_replays(const CS7_ENGINE *e);

/*
 * Built-in roundtrip self-check: seal a fixed probe through a private engine
 * state and open it back. Returns 1 only if every composed layer agrees.
 * Used by the GM7 harden self-check and by gtest.
 */
int cs7_selfcheck(void);

#ifdef __cplusplus
}
#endif
#endif
