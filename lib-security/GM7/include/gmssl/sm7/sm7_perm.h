/*
 *  gmssl/sm7/sm7_perm.h -- threat 3: group-algebra / manifold enumeration audit.
 *
 *  Two bounded, exact audits:
 *    1. Permutation enumeration: the order of S_n is n!; reported exactly
 *       (n <= SM7_PERM_MAX_N so 64-bit holds) and as a bit-length.
 *    2. State-machine replay: a tiny ordered transition state. Transitions
 *       are accepted only on a strictly increasing sequence number, so a
 *       replayed or reordered transition cannot advance the state. Replaying
 *       the same sequence from the same seed reproduces the same state.
 *
 *  What it is NOT: a full group-theory solver, a manifold geometry engine,
 *  or proof that any protocol state space is small enough to enumerate.
 */

#ifndef SM7_PERM_H
#define SM7_PERM_H

#include <stdint.h>
#include <gmssl/gm7_core.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SM7_PERM_MAX_N	12u

/* n! exactly; 0! = 1. Fails GM7_ERANGE when n > SM7_PERM_MAX_N. */
int sm7_perm_factorial(unsigned n, uint64_t *fact);

/* floor(log2(n!)) for n >= 1. */
int sm7_perm_factorial_bitlen(unsigned n, unsigned *bits);

/* Signed permutation enumeration bound: n! * 2^n, reported as bit-length. */
int sm7_perm_signed_bitlen(unsigned n, unsigned *bits);

typedef struct {
	uint32_t state;
	uint64_t seq;
} SM7_PERM_STATE;

int sm7_perm_state_init(SM7_PERM_STATE *s, uint32_t seed);

/*
 * Apply one transition. `step` mixes into the state; `seq` must be strictly
 * greater than the last accepted sequence. Rejects GM7_ESTATE on replay
 * (seq <= current) and GM7_EINVAL on null state.
 */
int sm7_perm_transition(SM7_PERM_STATE *s, uint32_t step, uint64_t seq);

/* State equality after the same transition sequence. */
int sm7_perm_state_eq(const SM7_PERM_STATE *a, const SM7_PERM_STATE *b);

#ifdef __cplusplus
}
#endif
#endif
