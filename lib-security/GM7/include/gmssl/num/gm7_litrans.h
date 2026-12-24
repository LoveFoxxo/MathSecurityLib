/*
 *  gmssl/num/gm7_litrans.h -- Laplace imaginary transform (LIT).
 *
 *  Idea: an integer is a sequence of digits.  Treat that sequence as a signal
 *  sampled on the imaginary axis and transform it with the fourth roots of
 *  unity {1, i, -1, -i}; the result lives in the Gaussian integers Z[i].
 *  Because ±1 and ±i are units of Z[i], the transform is *exactly* invertible
 *  in integer arithmetic: no rounding, no floating point, no spectral leak.
 *
 *  Two uses:
 *    - carry the widest integer a host can hold into a complex domain where
 *      multiply/rotate is cheap (big-integer transport);
 *    - integrity check: inverse(forward(x)) == x, and Parseval's identity
 *      sum|X|^2 == 4 sum|x|^2 holds for any honest transform.
 */

#ifndef GM7_LITRANS_H
#define GM7_LITRANS_H

#include <stdint.h>
#include <stddef.h>
#include <gmssl/gm7_core.h>
#include <gmssl/num/gm7_bignum.h>

#ifdef __cplusplus
extern "C" {
#endif


#define GM7_LIT_BLOCK	4

typedef struct {
	int64_t re;
	int64_t im;
} GM7_GAUSS;

/* Length must be a multiple of GM7_LIT_BLOCK. */
int gm7_lit_forward(const uint32_t *in, size_t n, GM7_GAUSS *out);
int gm7_lit_inverse(const GM7_GAUSS *in, size_t n, uint32_t *out);

/* sum of |X_k|^2, the Parseval invariant */
int gm7_lit_mass(const GM7_GAUSS *t, size_t n, uint64_t *mass);

/* Integer <-> spectral domain. */
int gm7_lit_bignum_forward(const GM7_BIGNUM *x, GM7_GAUSS *out, size_t cap, size_t *outlen);
int gm7_lit_bignum_inverse(const GM7_GAUSS *in, size_t n, GM7_BIGNUM *x);
int gm7_lit_bignum_roundtrip(const GM7_BIGNUM *x, GM7_BIGNUM *y);

/* Constant-time integrity check of a spectral block against a plain image. */
int gm7_lit_verify(const GM7_GAUSS *t, size_t n, const uint32_t *expect);


#ifdef __cplusplus
}
#endif
#endif
