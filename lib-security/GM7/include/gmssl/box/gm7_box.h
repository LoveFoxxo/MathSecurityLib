/*
 *  gmssl/box/gm7_box.h -- BOX: multilinear product hiding.
 *
 *  A state is split into K matrix factors whose *product* is the only thing the
 *  outside is allowed to see:
 *
 *        observable = f_1 * f_2 * ... * f_K            (matrices over F_p)
 *
 *  Re-boxing picks random invertible R_i and rewrites the factors as
 *
 *        (R_0^-1 f_1 R_1) (R_1^-1 f_2 R_2) ... (R_{K-1}^-1 f_K R_0)
 *
 *  The telescopes cancel, so the product -- and every evaluation of the box --
 *  is bit-identical, while every individual factor changes.  That is the
 *  precise sense in which "the variation produced by the product of the
 *  factors is not observable from outside": the interior moves, the boundary
 *  does not.  This is a concrete, testable instance of the multilinear-map
 *  idea, not a general-purpose obfuscator, and its security is not claimed
 *  beyond the randomizer's indistinguishability heuristic.
 */

#ifndef GM7_BOX_H
#define GM7_BOX_H

#include <stdint.h>
#include <stddef.h>
#include <gmssl/gm7_core.h>

#ifdef __cplusplus
extern "C" {
#endif


#define GM7_BOX_DIM		4
#define GM7_BOX_FACTORS		4
#define GM7_BOX_PRIME		2147483647u

typedef struct {
	uint32_t m[GM7_BOX_DIM][GM7_BOX_DIM];
} GM7_BOX_MAT;

typedef struct {
	GM7_BOX_MAT f[GM7_BOX_FACTORS];
} GM7_BOX;

int gm7_box_mat_id(GM7_BOX_MAT *r);
int gm7_box_mat_mul(GM7_BOX_MAT *r, const GM7_BOX_MAT *a, const GM7_BOX_MAT *b);
int gm7_box_mat_inv(GM7_BOX_MAT *r, const GM7_BOX_MAT *a);
int gm7_box_mat_eq(const GM7_BOX_MAT *a, const GM7_BOX_MAT *b);

int gm7_box_init(GM7_BOX *box, const uint8_t seed[32]);
int gm7_box_rebox(GM7_BOX *box, const uint8_t seed[32]);
int gm7_box_observe(const GM7_BOX *box, GM7_BOX_MAT *product);
int gm7_box_eval(const GM7_BOX *box, const uint32_t in[GM7_BOX_DIM], uint32_t out[GM7_BOX_DIM]);
int gm7_box_equiv(const GM7_BOX *a, const GM7_BOX *b);


#ifdef __cplusplus
}
#endif
#endif
