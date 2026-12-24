/*
 *  gmssl/harden/gm7_harden.h -- the six hardening axes.
 *
 *  The old algorithms are not going to be rewritten tonight.  What can be done
 *  tonight, and is done here, is to wrap the places where they are weak with a
 *  hardening layer that is independent of the algorithm:
 *
 *     1. MEM       memory safety      -- guarded pool, canaries, wiped scratch
 *     2. CPU       micro-arch safety  -- speculation barrier, constant-time
 *                                        select/compare, cache scrub
 *     3. COMPUTE   arithmetic safety   -- checked add/sub/mul/div, strict
 *                                        range checks, no silent wrap
 *     4. TRANSPORT transport safety    -- sealed frames: length, HMAC tag,
 *                                        monotonic sequence, replay refusal
 *     5. CACHE     cache/swap safety   -- page locking, post-use scrub,
 *                                        "no secrets left in swap" accounting
 *     6. EXEC      execution safety    -- code-region sealing and verification
 *                                        with a violation counter
 *
 *  Every axis is additive: nothing here redefines a 国密/GmSSL entry point, and
 *  none of it changes the bytes produced by the algorithms underneath.
 */

#ifndef GM7_HARDEN_H
#define GM7_HARDEN_H

#include <stdint.h>
#include <stddef.h>
#include <gmssl/gm7_core.h>

#ifdef __cplusplus
extern "C" {
#endif


#define GM7_AXIS_MEM		0
#define GM7_AXIS_CPU		1
#define GM7_AXIS_COMPUTE	2
#define GM7_AXIS_TRANSPORT	3
#define GM7_AXIS_CACHE		4
#define GM7_AXIS_EXEC		5
#define GM7_AXIS_COUNT		6

/* ---- 1. MEM -------------------------------------------------------- */

int gm7_hmem_init(void);
int gm7_hmem_store(const void *src, size_t n);
int gm7_hmem_verify(void);
void gm7_hmem_zero(void *p, size_t n);
uint8_t *gm7_hmem_peek(void);		/* self-test hook */
size_t gm7_hmem_capacity(void);

/* ---- 2. CPU -------------------------------------------------------- */

void gm7_hcpu_barrier(void);
uint32_t gm7_hcpu_ct_select(uint32_t mask, uint32_t a, uint32_t b);
int gm7_hcpu_ct_eq(const void *a, const void *b, size_t n);
void gm7_hcpu_scrub(void *p, size_t n);

/* ---- 3. COMPUTE ---------------------------------------------------- */

int gm7_hcomp_add(uint64_t a, uint64_t b, uint64_t *r);
int gm7_hcomp_sub(uint64_t a, uint64_t b, uint64_t *r);
int gm7_hcomp_mul(uint64_t a, uint64_t b, uint64_t *r);
int gm7_hcomp_div(uint64_t a, uint64_t b, uint64_t *r);
int gm7_hcomp_range(size_t idx, size_t len);

/* ---- 4. TRANSPORT -------------------------------------------------- */

#define GM7_HFRAME_MAX		4096

int gm7_htrans_seal(const uint8_t key[32], uint64_t seq,
	const uint8_t *in, size_t n, uint8_t *out, size_t cap, size_t *outlen);
int gm7_htrans_open(const uint8_t key[32],
	const uint8_t *in, size_t n, uint8_t *out, size_t cap, size_t *outlen);
uint64_t gm7_htrans_last_seq(void);
uint64_t gm7_htrans_replay_count(void);

/* ---- 5. CACHE / SWAP ----------------------------------------------- */

int gm7_hcache_lock(void *p, size_t n);
int gm7_hcache_unlock(void *p, size_t n);
void gm7_hcache_scrub(void *p, size_t n);
int gm7_hcache_locked_blocks(void);

/* ---- 6. EXEC ------------------------------------------------------- */

int gm7_hexec_seal(const void *code, size_t n);
int gm7_hexec_verify(const void *code, size_t n);
uint64_t gm7_hexec_violations(void);

/* ---- summary ------------------------------------------------------- */

int gm7_harden_axes(int axes[GM7_AXIS_COUNT]);
int gm7_harden_selfcheck(char *report, size_t cap);


#ifdef __cplusplus
}
#endif
#endif
