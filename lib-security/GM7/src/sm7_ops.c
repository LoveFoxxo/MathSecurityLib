#include <gmssl/sm7/sm7_ops.h>

int sm7_ops_xor(uint32_t a, uint32_t b, uint32_t *r)
{
	if (!r) { gm7_set_errno(GM7_EINVAL); return 0; }
	*r = a ^ b;
	return 1;
}

int sm7_ops_rotl(uint32_t x, unsigned n, uint32_t *r)
{
	if (!r) { gm7_set_errno(GM7_EINVAL); return 0; }
	n &= 31u;
	*r = (x << n) | (x >> ((32u - n) & 31u));
	return 1;
}

int sm7_ops_shl(uint32_t x, unsigned n, uint32_t *r)
{
	uint32_t v;
	if (!r) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (n >= 32u) { gm7_set_errno(GM7_ERANGE); return 0; }
	v = x << n;
	if ((v >> n) != x) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
	*r = v;
	return 1;
}

int sm7_ops_mod(uint32_t a, uint32_t m, uint32_t *r)
{
	if (!r) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (m == 0u) { gm7_set_errno(GM7_EINVAL); return 0; }
	*r = a % m;
	return 1;
}

int sm7_ops_add64(uint64_t a, uint64_t b, uint64_t *r)
{
	if (!r) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (a > UINT64_MAX - b) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
	*r = a + b;
	return 1;
}

int sm7_ops_mul64(uint64_t a, uint64_t b, uint64_t *r)
{
	if (!r) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (a != 0 && b > UINT64_MAX / a) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
	*r = a * b;
	return 1;
}

int sm7_ops_plan(uint64_t total, unsigned workers,
	SM7_OPS_SHARD *shards, unsigned *n)
{
	unsigned i, count;
	uint64_t base, rem;

	if (!shards || !n) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (workers == 0u || workers > SM7_OPS_MAX_WORKERS) {
		gm7_set_errno(GM7_ERANGE);
		return 0;
	}

	count = workers;
	if (count > total) count = (unsigned)total;
	if (count == 0u) {
		*n = 0u;
		return 1;
	}

	base = total / count;
	rem = total % count;

	for (i = 0u; i < count; i++) {
		shards[i].count = base + (i < rem ? 1u : 0u);
		shards[i].start = (i == 0u) ? 0u
			: shards[i - 1].start + shards[i - 1].count;
	}
	*n = count;
	return 1;
}
