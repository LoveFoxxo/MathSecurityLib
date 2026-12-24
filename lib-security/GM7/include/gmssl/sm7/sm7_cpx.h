/*
 *  gmssl/sm7/sm7_cpx.h -- threat 6: exact complex representative engine.
 *
 *  Wide representative values are carried in the Gaussian integers Z[i]:
 *  each value is a pair (re, im) of int64 limbs. Arithmetic is exact: add,
 *  subtract, multiply, conjugate and norm are computed in integer work
 *  widths, and every overflow is reported as GM7_EOVERFLOW -- no float,
 *  no e^i expansion truncated to a screen.
 *
 *  The block layout (int64 re, im) matches GM7_GAUSS from num/gm7_litrans.h,
 *  so a cpx block can be pushed through the existing Laplace transform and
 *  checked against its Parseval mass.
 *
 *  What it is NOT: a floating-point complex library, a high-precision real
 *  evaluator, or proof that complex representation hides any secret.
 */

#ifndef SM7_CPX_H
#define SM7_CPX_H

#include <stdint.h>
#include <stddef.h>
#include <gmssl/gm7_core.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SM7_CPX_MAX_N	128

typedef struct {
	int64_t re;
	int64_t im;
} SM7_CPX;

int sm7_cpx_zero(SM7_CPX *z);
int sm7_cpx_set(int64_t re, int64_t im, SM7_CPX *z);

int sm7_cpx_add(SM7_CPX *r, const SM7_CPX *a, const SM7_CPX *b);
int sm7_cpx_sub(SM7_CPX *r, const SM7_CPX *a, const SM7_CPX *b);
int sm7_cpx_mul(SM7_CPX *r, const SM7_CPX *a, const SM7_CPX *b);

int sm7_cpx_conj(const SM7_CPX *a, SM7_CPX *r);

/* norm = re^2 + im^2, uint64, overflow checked. */
int sm7_cpx_norm(const SM7_CPX *a, uint64_t *norm);

int sm7_cpx_eq(const SM7_CPX *a, const SM7_CPX *b);

/* sum of norms over a block; Parseval-style mass, overflow checked. */
int sm7_cpx_mass(const SM7_CPX *v, size_t n, uint64_t *mass);

#ifdef __cplusplus
}
#endif
#endif
