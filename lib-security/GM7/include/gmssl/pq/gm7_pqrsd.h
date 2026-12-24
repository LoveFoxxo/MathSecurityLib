/*
 *  gmssl/pq/gm7_pqrsd.h -- post-quantum square-root dimension reduction.
 *
 *  What it is: an exact-integer lattice toolkit.  The "dimension reduction" is
 *  LLL-style basis reduction -- the classical way to collapse the search space
 *  of a lattice problem from "the whole space" to "one short vector".  The
 *  "square root" is the covolume: sqrt(det(B B^T)), computed with integer
 *  square root, never a float.
 *
 *  What it is NOT: a new cryptosystem, and not a claim of post-quantum
 *  security.  It is the hardening substrate used to re-shape PQ key material
 *  and to *test* that a basis was re-shaped without changing the lattice.
 *
 *  Honesty notes:
 *    - inputs are bounded (see GM7_PQ_MAX_DIM, int64 entries); overflow is
 *      reported as GM7_EOVERFLOW instead of wrapping;
 *    - the Gram-Schmidt pass uses long double, so the reduced basis is
 *      *verified* (unimodular transform, preserved determinant) rather than
 *      trusted;
 *    - this is not constant time.
 */

#ifndef GM7_PQRSD_H
#define GM7_PQRSD_H

#include <stdint.h>
#include <stddef.h>
#include <gmssl/gm7_core.h>

#ifdef __cplusplus
extern "C" {
#endif


#define GM7_PQ_MAX_DIM	8

typedef struct {
	int n;
	int64_t basis[GM7_PQ_MAX_DIM][GM7_PQ_MAX_DIM];
} GM7_PQ_LATTICE;

/* rows: n*n, row major */
int gm7_pq_init(GM7_PQ_LATTICE *lat, int n, const int64_t *rows);
int gm7_pq_copy(GM7_PQ_LATTICE *dst, const GM7_PQ_LATTICE *src);

int gm7_pq_det(const GM7_PQ_LATTICE *lat, int64_t *det);
int gm7_pq_isqrt(uint64_t v, uint64_t *root);
int gm7_pq_covolume_sqrt(const GM7_PQ_LATTICE *lat, uint64_t *root);
int gm7_pq_shortest(const GM7_PQ_LATTICE *lat, uint64_t *norm2);

/*
 * Reduce in place.  unimod (optional) receives the unimodular transform U with
 * reduced = U * original, |det U| == 1.  That is the machine-checkable proof
 * that the lattice itself did not change.
 */
int gm7_pq_reduce(GM7_PQ_LATTICE *lat, int64_t unimod[GM7_PQ_MAX_DIM][GM7_PQ_MAX_DIM]);
int gm7_pq_is_reduced(const GM7_PQ_LATTICE *lat);

/* how many basis directions became strictly shorter (0..n) */
int gm7_pq_reduced_dims(const GM7_PQ_LATTICE *before, const GM7_PQ_LATTICE *after);


#ifdef __cplusplus
}
#endif
#endif
