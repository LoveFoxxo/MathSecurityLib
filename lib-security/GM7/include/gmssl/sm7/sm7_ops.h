/*
 *  gmssl/sm7/sm7_ops.h -- threat 5: CPU-native checked operators and sharding.
 *
 *  Bitwise XOR, rotate, shift, modular reduction and fixed-width add/mul are
 *  the operations a CPU is designed for. This module keeps them on plain
 *  host integer widths (no GPU assumption, no SIMD dependency), with every
 *  arithmetic overflow reported as GM7_EOVERFLOW instead of wrapping.
 *
 *  It also produces a deterministic, contiguous worker shard plan. The plan
 *  only partitions work items; threading itself is the caller's choice.
 *
 *  What it is NOT: a thread pool, a constant-time guarantee, or a measured
 *  speedup over any vectorized implementation.
 */

#ifndef SM7_OPS_H
#define SM7_OPS_H

#include <stdint.h>
#include <gmssl/gm7_core.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SM7_OPS_MAX_WORKERS	64u

int sm7_ops_xor(uint32_t a, uint32_t b, uint32_t *r);
int sm7_ops_rotl(uint32_t x, unsigned n, uint32_t *r);
/* Left shift with overflow check: bits shifted out are an error. */
int sm7_ops_shl(uint32_t x, unsigned n, uint32_t *r);
/* a mod m; m must be nonzero. */
int sm7_ops_mod(uint32_t a, uint32_t m, uint32_t *r);

int sm7_ops_add64(uint64_t a, uint64_t b, uint64_t *r);
int sm7_ops_mul64(uint64_t a, uint64_t b, uint64_t *r);

typedef struct {
	uint64_t start;
	uint64_t count;
} SM7_OPS_SHARD;

/*
 * Split [0, total) into `workers` contiguous shards. Writes the actual
 * shard count to `n` (>= 1, <= workers). Fails GM7_ERANGE for workers == 0
 * or > SM7_OPS_MAX_WORKERS, GM7_EINVAL for a null shard array.
 */
int sm7_ops_plan(uint64_t total, unsigned workers,
	SM7_OPS_SHARD *shards, unsigned *n);

#ifdef __cplusplus
}
#endif
#endif
