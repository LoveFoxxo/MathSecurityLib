/*
 *  gmssl/closesl/cs7_guard.h -- CloseSSL engine: checked size arithmetic.
 *
 *  Precedent: nginx-hardened noz math layer. Every engine entry point funnels
 *  its sizes through these guards first, so an untrusted count can never wrap
 *  into an allocation, offset or frame length. Failures write the overflow
 *  sentinel through *out and return 0 with a gm7 error code.
 *
 *  House style: 1 success / 0 failure, no allocation, no float, bounded.
 */

#ifndef CS7_GUARD_H
#define CS7_GUARD_H

#include <stdint.h>
#include <stddef.h>
#include <gmssl/gm7_core.h>

#ifdef __cplusplus
extern "C" {
#endif

#define CS7_SIZE_SENTINEL	SIZE_MAX

/* checked a + b; rejects overflow. */
int cs7_add_size(size_t a, size_t b, size_t *out);

/* checked a * b; rejects overflow and zero-element sentinel products. */
int cs7_mul_size(size_t a, size_t b, size_t *out);

/* checked count * element-size byte count (array guard). */
int cs7_guard_array(size_t count, size_t elem_size, size_t *bytes);

/* strict bound check: idx < len, both sane. */
int cs7_range(size_t idx, size_t len);

#ifdef __cplusplus
}
#endif
#endif
