#include <gmssl/sm7/sm7_perm.h>
#include <string.h>

static int valid_n(unsigned n)
{
	return n <= SM7_PERM_MAX_N;
}

int sm7_perm_factorial(unsigned n, uint64_t *fact)
{
	uint64_t f = 1;
	unsigned i;

	if (!fact) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!valid_n(n)) { gm7_set_errno(GM7_ERANGE); return 0; }
	for (i = 2u; i <= n; i++) {
		if (f > UINT64_MAX / i) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
		f *= i;
	}
	*fact = f;
	return 1;
}

int sm7_perm_factorial_bitlen(unsigned n, unsigned *bits)
{
	uint64_t f;
	unsigned b = 0;

	if (!bits) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (n == 0u) { gm7_set_errno(GM7_ERANGE); return 0; }
	if (!sm7_perm_factorial(n, &f)) return 0;
	while (f >>= 1) b++;
	*bits = b;
	return 1;
}

int sm7_perm_signed_bitlen(unsigned n, unsigned *bits)
{
	unsigned fbits;
	if (!bits) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (n == 0u) { gm7_set_errno(GM7_ERANGE); return 0; }
	if (!sm7_perm_factorial_bitlen(n, &fbits)) return 0;
	if (fbits + n > 64u) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
	*bits = fbits + n;
	return 1;
}

static uint32_t mix32(uint32_t state, uint32_t step, uint64_t seq)
{
	uint32_t x = state ^ step ^ (uint32_t)seq ^ (uint32_t)(seq >> 32);
	x ^= x << 13;
	x ^= x >> 17;
	x ^= x << 5;
	return x;
}

int sm7_perm_state_init(SM7_PERM_STATE *s, uint32_t seed)
{
	if (!s) { gm7_set_errno(GM7_EINVAL); return 0; }
	s->state = mix32(seed, 0u, 0u);
	s->seq = 0;
	return 1;
}

int sm7_perm_transition(SM7_PERM_STATE *s, uint32_t step, uint64_t seq)
{
	if (!s) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (seq <= s->seq) { gm7_set_errno(GM7_ESTATE); return 0; }
	s->state = mix32(s->state, step, seq);
	s->seq = seq;
	return 1;
}

int sm7_perm_state_eq(const SM7_PERM_STATE *a, const SM7_PERM_STATE *b)
{
	if (!a || !b) { gm7_set_errno(GM7_EINVAL); return 0; }
	return a->state == b->state && a->seq == b->seq;
}
