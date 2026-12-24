/*
 *  gmssl/sm7/sm7_poly.h -- threat 8: polynomial reduction and power splitting.
 *
 *  Exact small-degree integer polynomials (degree <= SM7_POLY_MAX_DEG).
 *  Coefficients are int32; addition, multiplication, scaling, Horner
 *  evaluation and binary-exponentiation are overflow-checked. The power
 *  splitting invariant p^e == p^a * p^b (e = a + b) is checked by tests.
 *
 *  A bounded rational-root probe (rational root theorem: an integer root
 *  divides the constant term) is provided as a reduction aid only.
 *
 *  What it is NOT: a full computer-algebra factorization system, a polynomial
 *  commitment, or evidence that any hand cipher resists algebraic attack.
 */

#ifndef SM7_POLY_H
#define SM7_POLY_H

#include <stdint.h>
#include <gmssl/gm7_core.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SM7_POLY_MAX_DEG	7

typedef struct {
	int deg;
	int32_t c[SM7_POLY_MAX_DEG + 1];
} SM7_POLY;

int sm7_poly_zero(SM7_POLY *p);

/* coeffs[0..deg], coeffs[deg] must be nonzero (deg >= 0). */
int sm7_poly_set(SM7_POLY *p, const int32_t *coeffs, int deg);

int sm7_poly_add(SM7_POLY *r, const SM7_POLY *a, const SM7_POLY *b);
int sm7_poly_mul(SM7_POLY *r, const SM7_POLY *a, const SM7_POLY *b);
int sm7_poly_scale(SM7_POLY *r, const SM7_POLY *a, int32_t k);

/* Horner evaluation in checked int64. */
int sm7_poly_eval(const SM7_POLY *p, int32_t x, int64_t *y);

/* r = p^e, binary exponentiation; e == 0 gives the constant 1. */
int sm7_poly_pow(const SM7_POLY *p, uint32_t e, SM7_POLY *r);

int sm7_poly_eq(const SM7_POLY *a, const SM7_POLY *b);

/*
 * Rational-root probe: write *root when an integer divisor of the constant
 * term evaluates to zero. *found is 0 when none exists. Fails GM7_ERANGE
 * for a zero constant term (roots unbounded) or non-constant deg == 0.
 */
int sm7_poly_integer_root(const SM7_POLY *p, int32_t *root, int *found);

#ifdef __cplusplus
}
#endif
#endif
