#ifndef GM71_NTT_H
#define GM71_NTT_H

#include <stddef.h>
#include <stdint.h>
#include <gm71/gm71_platform.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * NTT for the NIST-friendly prime 998244353 with primitive root 3.
 *
 * This is exact modular arithmetic, not an FFT approximation. It is intended
 * as the polynomial-multiplication substrate for later lattice/module work.
 * The transform length must be a power of two dividing MOD-1 and must not
 * exceed GM71_NTT_MAX_N.
 */

#define GM71_NTT_MOD 998244353u
#define GM71_NTT_ROOT 3u
#define GM71_NTT_MAX_LOG2 20u
#define GM71_NTT_MAX_N (1u << GM71_NTT_MAX_LOG2)

typedef struct {
    uint32_t n;
    uint32_t inv_n;
} gm71_ntt_ctx;

GM71_MATH_API int gm71_ntt_init(gm71_ntt_ctx *ctx, uint32_t n);
GM71_MATH_API int gm71_ntt_forward(const gm71_ntt_ctx *ctx, uint32_t *a);
GM71_MATH_API int gm71_ntt_inverse(const gm71_ntt_ctx *ctx, uint32_t *a);

/*
 * Exact polynomial convolution over F_MOD.
 *
 * a/an and b/bn are coefficient arrays in ascending degree. The output
 * capacity must be at least an + bn - 1. Empty inputs are rejected. The result
 * length is always an + bn - 1, including a leading zero coefficient when the
 * mathematical product is zero.
 */
GM71_MATH_API int gm71_poly_mul_ntt(uint32_t *out, size_t out_cap,
    const uint32_t *a, size_t an,
    const uint32_t *b, size_t bn);

GM71_MATH_API const char *gm71_math_version(void);

#ifdef __cplusplus
}
#endif

#endif /* GM71_NTT_H */
