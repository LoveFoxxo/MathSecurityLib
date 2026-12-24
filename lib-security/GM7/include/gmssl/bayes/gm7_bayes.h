/*
 *  gmssl/bayes/gm7_bayes.h -- idempotent Bayesian sampling.
 *
 *  Two idempotence guarantees, both machine-checkable:
 *
 *   1. Sampling.  The generator is counter based: draw(index) depends only on
 *      (key, index), never on call order, thread, or how many draws happened
 *      before.  Re-running a job, splitting it across workers, or replaying it
 *      out of order yields byte-identical samples.
 *
 *   2. Posterior update.  Beta-Bernoulli evidence is deduplicated by evidence
 *      id, so feeding the same observation twice leaves the posterior exactly
 *      as feeding it once.  f(f(x)) == f(x).
 *
 *  Arithmetic is fixed point in 1/1000 units: no floating point, no rounding
 *  drift between runs, so the posterior is reproducible on any host.
 */

#ifndef GM7_BAYES_H
#define GM7_BAYES_H

#include <stdint.h>
#include <stddef.h>
#include <gmssl/gm7_core.h>

#ifdef __cplusplus
extern "C" {
#endif


#define GM7_BAYES_SCALE		1000u
#define GM7_BAYES_MAX_CATS	32

typedef struct {
	uint64_t seed;
} GM7_BAYES_KEY;

int gm7_bayes_key_init(GM7_BAYES_KEY *key, const uint8_t seed[16]);
int gm7_bayes_rng(const GM7_BAYES_KEY *key, uint64_t index, uint64_t *out);

/* Categorical draw; result depends only on (key, index). */
int gm7_bayes_sample(const GM7_BAYES_KEY *key, const uint32_t *weights, size_t n,
	uint64_t index, size_t *out);

typedef struct {
	uint64_t alpha_milli;
	uint64_t beta_milli;
	uint64_t last_evidence;
	uint64_t applied;
	uint64_t skipped;
	int has_last;
} GM7_BAYES_POST;

int gm7_bayes_post_init(GM7_BAYES_POST *p, uint64_t alpha_milli, uint64_t beta_milli);
int gm7_bayes_observe(GM7_BAYES_POST *p, uint64_t evidence_id, int success, int *applied);
int gm7_bayes_mean_milli(const GM7_BAYES_POST *p);
int gm7_bayes_ess_milli(const GM7_BAYES_POST *p);	/* alpha + beta */


#ifdef __cplusplus
}
#endif
#endif
