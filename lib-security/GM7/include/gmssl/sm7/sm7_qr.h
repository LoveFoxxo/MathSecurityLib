/*
 *  gmssl/sm7/sm7_qr.h -- threat 1: quantum square-root / Grover audit.
 *
 *  What it does: given a symmetric key bit-length, estimate the effective
 *  strength under a Grover-style square-root search. The model is the
 *  textbook one: a n-bit key has search space 2^n, Grover reaches about
 *  2^{n/2} iterations, so the effective bit strength is n/2.
 *
 *  What it is NOT: a quantum-resistant construction, a lower/upper bound
 *  proof for any real cryptosystem, or a replacement for parameter
 *  analysis by a standards body. Inputs are bounded integers; all results
 *  are exact integer counts/bit-lengths, no floating point.
 */

#ifndef SM7_QR_H
#define SM7_QR_H

#include <stdint.h>
#include <gmssl/gm7_core.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SM7_QR_MIN_BITS	1u
#define SM7_QR_MAX_BITS	4096u

/* Effective bits remaining after a square-root search: floor(n/2). */
int sm7_qr_effective_bits(unsigned key_bits, unsigned *effective);

/* Bit-length of the Grover iteration count: ceil(n/2) = (n+1)/2. */
int sm7_qr_search_bitlen(unsigned key_bits, unsigned *iter_bitlen);

/*
 * Parameter check: is the effective strength of key_bits >= target_effective?
 * ok is written only on success. Returns 0 with GM7_EINVAL on bad bounds.
 */
int sm7_qr_strength_ok(unsigned key_bits, unsigned target_effective, int *ok);

#ifdef __cplusplus
}
#endif
#endif
