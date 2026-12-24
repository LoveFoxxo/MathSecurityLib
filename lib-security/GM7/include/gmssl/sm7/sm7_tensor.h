/*
 *  gmssl/sm7/sm7_tensor.h -- threat 7: tensor boxing.
 *
 *  A tensor wraps the GM7 multilinear box. Outside, only the observed product
 *  -- summarized by an SM3 digest -- is visible. Each refresh re-boxes the
 *  interior factors (they all change) while the observed product, and thus
 *  the external digest, stay bit-identical. A monotone refresh counter
 *  records how many times the interior was rewritten; the factors themselves
 *  are never exported.
 *
 *  Invariant under test:
 *    digest(tensor after k refreshes) == digest(original);
 *    internal factors differ after a refresh;
 *    refresh count is non-decreasing.
 *
 *  What it is NOT: a general-purpose obfuscator, a hidden-oracle, or proof
 *  that the interior cannot be inferred from enough observations.
 */

#ifndef SM7_TENSOR_H
#define SM7_TENSOR_H

#include <stdint.h>
#include <gmssl/gm7_core.h>
#include <gmssl/box/gm7_box.h>
#include <gmssl/sm3.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
	GM7_BOX box;
	uint8_t digest[SM3_DIGEST_SIZE];
	uint64_t refreshes;
} SM7_TENSOR;

int sm7_tensor_init(SM7_TENSOR *t, const uint8_t seed[32]);

/* Re-box the interior; increments the refresh counter. */
int sm7_tensor_refresh(SM7_TENSOR *t, const uint8_t seed[32]);

/* Copy the external observation digest. */
int sm7_tensor_observe_digest(const SM7_TENSOR *t, uint8_t digest[SM3_DIGEST_SIZE]);

/* Evaluate through the observed product (same interface as the box). */
int sm7_tensor_eval(const SM7_TENSOR *t,
	const uint32_t in[GM7_BOX_DIM], uint32_t out[GM7_BOX_DIM]);

/* 1 when the two tensors present the same external digest. */
int sm7_tensor_external_invariant(const SM7_TENSOR *a, const SM7_TENSOR *b);

uint64_t sm7_tensor_refresh_count(const SM7_TENSOR *t);

#ifdef __cplusplus
}
#endif
#endif
