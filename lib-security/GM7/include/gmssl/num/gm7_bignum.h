/*
 *  gmssl/num/gm7_bignum.h -- arbitrary precision integers.
 *
 *  Scope: exact integer arithmetic up to GM7_BIGNUM_BITS bits, i.e. the whole
 *  range a single host can address (default 4096 bits; raise the macro for
 *  wider "supercomputer" operands). Every routine is deterministic: no
 *  floating point, no allocation, no global state. Results are exact or the
 *  call fails with GM7_EOVERFLOW -- it never silently truncates.
 *
 *  Layout is a fixed-size value struct so that callers can place it on the
 *  stack or inside another context without a heap allocator.
 */

#ifndef GM7_BIGNUM_H
#define GM7_BIGNUM_H

#include <stdint.h>
#include <stddef.h>
#include <gmssl/gm7_core.h>

#ifdef __cplusplus
extern "C" {
#endif


#ifndef GM7_BIGNUM_LIMBS
#define GM7_BIGNUM_LIMBS	128		/* 128 * 32 = 4096 bits */
#endif

#define GM7_BIGNUM_BITS		(GM7_BIGNUM_LIMBS * 32)
#define GM7_BIGNUM_DEC_MAX	((GM7_BIGNUM_BITS / 3) + 8)

typedef struct {
	int sign;					/* -1, 0, +1 */
	size_t used;					/* significant limbs */
	uint32_t limb[GM7_BIGNUM_LIMBS];		/* little endian */
} GM7_BIGNUM;

GM7_CT_ASSERT(bignum_limbs, GM7_BIGNUM_LIMBS >= 2);

int gm7_bn_zero(GM7_BIGNUM *r);
int gm7_bn_from_u64(GM7_BIGNUM *r, uint64_t v);
int gm7_bn_copy(GM7_BIGNUM *r, const GM7_BIGNUM *a);
int gm7_bn_is_zero(const GM7_BIGNUM *a);
int gm7_bn_is_negative(const GM7_BIGNUM *a);
int gm7_bn_cmp(const GM7_BIGNUM *a, const GM7_BIGNUM *b);
int gm7_bn_cmp_u64(const GM7_BIGNUM *a, uint64_t v);
size_t gm7_bn_bitlen(const GM7_BIGNUM *a);

int gm7_bn_add(GM7_BIGNUM *r, const GM7_BIGNUM *a, const GM7_BIGNUM *b);
int gm7_bn_sub(GM7_BIGNUM *r, const GM7_BIGNUM *a, const GM7_BIGNUM *b);
int gm7_bn_mul(GM7_BIGNUM *r, const GM7_BIGNUM *a, const GM7_BIGNUM *b);
int gm7_bn_divmod(GM7_BIGNUM *q, GM7_BIGNUM *r, const GM7_BIGNUM *a, const GM7_BIGNUM *b);
int gm7_bn_mod(GM7_BIGNUM *r, const GM7_BIGNUM *a, const GM7_BIGNUM *m);
int gm7_bn_shl(GM7_BIGNUM *r, const GM7_BIGNUM *a, size_t bits);
int gm7_bn_shr(GM7_BIGNUM *r, const GM7_BIGNUM *a, size_t bits);

int gm7_bn_from_bytes_be(GM7_BIGNUM *r, const uint8_t *in, size_t inlen);
int gm7_bn_to_bytes_be(const GM7_BIGNUM *a, uint8_t *out, size_t outcap, size_t *outlen);
int gm7_bn_from_dec(GM7_BIGNUM *r, const char *str, size_t len);
int gm7_bn_to_dec(const GM7_BIGNUM *a, char *out, size_t outcap, size_t *outlen);

/* Modular arithmetic; operands are taken modulo m, results in [0, m). */
int gm7_bn_modadd(GM7_BIGNUM *r, const GM7_BIGNUM *a, const GM7_BIGNUM *b, const GM7_BIGNUM *m);
int gm7_bn_modmul(GM7_BIGNUM *r, const GM7_BIGNUM *a, const GM7_BIGNUM *b, const GM7_BIGNUM *m);
int gm7_bn_modpow(GM7_BIGNUM *r, const GM7_BIGNUM *b, const GM7_BIGNUM *e, const GM7_BIGNUM *m);


#ifdef __cplusplus
}
#endif
#endif
