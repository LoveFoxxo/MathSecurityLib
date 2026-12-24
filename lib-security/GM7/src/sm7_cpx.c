#include <gmssl/sm7/sm7_cpx.h>
#include <string.h>

static int i64_add(int64_t a, int64_t b, int64_t *r)
{
	if (b >= 0 ? a > INT64_MAX - b : a < INT64_MIN - b) {
		gm7_set_errno(GM7_EOVERFLOW);
		return 0;
	}
	*r = a + b;
	return 1;
}

static int i64_sub(int64_t a, int64_t b, int64_t *r)
{
	if (b <= 0 ? a > INT64_MAX + b : a < INT64_MIN + b) {
		gm7_set_errno(GM7_EOVERFLOW);
		return 0;
	}
	*r = a - b;
	return 1;
}

static int i64_mul(int64_t a, int64_t b, int64_t *r)
{
	if (a == 0 || b == 0) { *r = 0; return 1; }
	if (a == -1) {
		if (b == INT64_MIN) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
		*r = -b;
		return 1;
	}
	if (b == -1) {
		if (a == INT64_MIN) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
		*r = -a;
		return 1;
	}
	if (a > INT64_MAX / b || a < INT64_MIN / b) {
		gm7_set_errno(GM7_EOVERFLOW);
		return 0;
	}
	*r = a * b;
	return 1;
}

int sm7_cpx_zero(SM7_CPX *z)
{
	if (!z) { gm7_set_errno(GM7_EINVAL); return 0; }
	z->re = 0;
	z->im = 0;
	return 1;
}

int sm7_cpx_set(int64_t re, int64_t im, SM7_CPX *z)
{
	if (!z) { gm7_set_errno(GM7_EINVAL); return 0; }
	z->re = re;
	z->im = im;
	return 1;
}

int sm7_cpx_add(SM7_CPX *r, const SM7_CPX *a, const SM7_CPX *b)
{
	if (!r || !a || !b) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!i64_add(a->re, b->re, &r->re)) return 0;
	if (!i64_add(a->im, b->im, &r->im)) return 0;
	return 1;
}

int sm7_cpx_sub(SM7_CPX *r, const SM7_CPX *a, const SM7_CPX *b)
{
	if (!r || !a || !b) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!i64_add(a->re, -b->re, &r->re)) return 0;
	if (!i64_add(a->im, -b->im, &r->im)) return 0;
	return 1;
}

int sm7_cpx_mul(SM7_CPX *r, const SM7_CPX *a, const SM7_CPX *b)
{
	int64_t ac, bd, ad, bc, re, im;
	SM7_CPX tmp;

	if (!r || !a || !b) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!i64_mul(a->re, b->re, &ac)) return 0;
	if (!i64_mul(a->im, b->im, &bd)) return 0;
	if (!i64_mul(a->re, b->im, &ad)) return 0;
	if (!i64_mul(a->im, b->re, &bc)) return 0;
	if (!i64_sub(ac, bd, &re)) return 0;
	if (!i64_add(ad, bc, &im)) return 0;
	tmp.re = re;
	tmp.im = im;
	*r = tmp;
	return 1;
}

int sm7_cpx_conj(const SM7_CPX *a, SM7_CPX *r)
{
	if (!r || !a) { gm7_set_errno(GM7_EINVAL); return 0; }
	r->re = a->re;
	r->im = -a->im;
	return 1;
}

int sm7_cpx_norm(const SM7_CPX *a, uint64_t *norm)
{
	int64_t r2, i2;
	uint64_t rn, in;

	if (!a || !norm) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!i64_mul(a->re, a->re, &r2)) return 0;
	if (!i64_mul(a->im, a->im, &i2)) return 0;
	rn = (uint64_t)r2;
	in = (uint64_t)i2;
	if (rn > UINT64_MAX - in) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
	*norm = rn + in;
	return 1;
}

int sm7_cpx_eq(const SM7_CPX *a, const SM7_CPX *b)
{
	if (!a || !b) { gm7_set_errno(GM7_EINVAL); return 0; }
	return a->re == b->re && a->im == b->im;
}

int sm7_cpx_mass(const SM7_CPX *v, size_t n, uint64_t *mass)
{
	uint64_t acc = 0;
	size_t i;

	if (!v || !mass) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (n == 0u || n > SM7_CPX_MAX_N) { gm7_set_errno(GM7_ERANGE); return 0; }

	for (i = 0; i < n; i++) {
		uint64_t m;
		if (!sm7_cpx_norm(&v[i], &m)) return 0;
		if (acc > UINT64_MAX - m) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
		acc += m;
	}
	*mass = acc;
	return 1;
}
