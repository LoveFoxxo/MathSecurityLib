#include <gmssl/sm7/sm7_poly.h>
#include <string.h>

static void normalize(SM7_POLY *p)
{
	while (p->deg > 0 && p->c[p->deg] == 0) p->deg--;
	if (p->deg == 0 && p->c[0] == 0) {
		/* zero polynomial stays deg 0 with c[0] = 0 */
	}
}

static int coeff_mul(int32_t a, int32_t b, int32_t *r)
{
	int64_t v = (int64_t)a * b;
	if (v < INT32_MIN || v > INT32_MAX) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
	*r = (int32_t)v;
	return 1;
}

int sm7_poly_zero(SM7_POLY *p)
{
	if (!p) { gm7_set_errno(GM7_EINVAL); return 0; }
	p->deg = 0;
	memset(p->c, 0, sizeof(p->c));
	return 1;
}

int sm7_poly_set(SM7_POLY *p, const int32_t *coeffs, int deg)
{
	int i;
	if (!p || !coeffs) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (deg < 0 || deg > SM7_POLY_MAX_DEG) { gm7_set_errno(GM7_ERANGE); return 0; }
	if (deg > 0 && coeffs[deg] == 0) { gm7_set_errno(GM7_EINVAL); return 0; }
	p->deg = deg;
	memset(p->c, 0, sizeof(p->c));
	for (i = 0; i <= deg; i++) p->c[i] = coeffs[i];
	normalize(p);
	return 1;
}

int sm7_poly_add(SM7_POLY *r, const SM7_POLY *a, const SM7_POLY *b)
{
	int i, deg;
	if (!r || !a || !b) { gm7_set_errno(GM7_EINVAL); return 0; }
	deg = a->deg > b->deg ? a->deg : b->deg;
	if (deg > SM7_POLY_MAX_DEG) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
	for (i = 0; i <= deg; i++) {
		int64_t s = (int64_t)a->c[i] + (int64_t)b->c[i];
		if (s < INT32_MIN || s > INT32_MAX) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
		r->c[i] = (int32_t)s;
	}
	r->deg = deg;
	normalize(r);
	return 1;
}

int sm7_poly_mul(SM7_POLY *r, const SM7_POLY *a, const SM7_POLY *b)
{
	int i, j, deg;
	int32_t tmp[SM7_POLY_MAX_DEG + 1];

	if (!r || !a || !b) { gm7_set_errno(GM7_EINVAL); return 0; }
	deg = a->deg + b->deg;
	if (deg > SM7_POLY_MAX_DEG) { gm7_set_errno(GM7_EOVERFLOW); return 0; }

	memset(tmp, 0, sizeof(tmp));
	for (i = 0; i <= a->deg; i++) {
		for (j = 0; j <= b->deg; j++) {
			int64_t v = (int64_t)tmp[i + j] + (int64_t)a->c[i] * b->c[j];
			if (v < INT32_MIN || v > INT32_MAX) {
				gm7_set_errno(GM7_EOVERFLOW);
				return 0;
			}
			tmp[i + j] = (int32_t)v;
		}
	}
	r->deg = deg;
	memcpy(r->c, tmp, sizeof(tmp));
	normalize(r);
	return 1;
}

int sm7_poly_scale(SM7_POLY *r, const SM7_POLY *a, int32_t k)
{
	int i;
	if (!r || !a) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (k == 0) return sm7_poly_zero(r);
	for (i = 0; i <= a->deg; i++) {
		int64_t v = (int64_t)a->c[i] * k;
		if (v < INT32_MIN || v > INT32_MAX) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
		r->c[i] = (int32_t)v;
	}
	r->deg = a->deg;
	normalize(r);
	return 1;
}

static int mul64(int64_t a, int64_t b, int64_t *r)
{
	if (a == 0 || b == 0) { *r = 0; return 1; }
	if (a == -1) {
		if (b == INT64_MIN) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
		*r = -b; return 1;
	}
	if (b == -1) {
		if (a == INT64_MIN) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
		*r = -a; return 1;
	}
	if (a > 0 && b > 0) {
		if (a > INT64_MAX / b) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
	} else if (a < 0 && b < 0) {
		if (a < INT64_MIN / b) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
	} else if (a > 0) {
		if (b < INT64_MIN / a) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
	} else {
		if (a < INT64_MIN / b) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
	}
	*r = a * b;
	return 1;
}

static int add64(int64_t a, int64_t b, int64_t *r)
{
	if (b >= 0 ? a > INT64_MAX - b : a < INT64_MIN - b) {
		gm7_set_errno(GM7_EOVERFLOW);
		return 0;
	}
	*r = a + b;
	return 1;
}

int sm7_poly_eval(const SM7_POLY *p, int32_t x, int64_t *y)
{
	int i;
	int64_t acc, prod;

	if (!p || !y) { gm7_set_errno(GM7_EINVAL); return 0; }
	acc = p->c[p->deg];
	for (i = p->deg - 1; i >= 0; i--) {
		if (!mul64(acc, x, &prod)) return 0;
		if (!add64(prod, p->c[i], &acc)) return 0;
	}
	*y = acc;
	return 1;
}

int sm7_poly_pow(const SM7_POLY *p, uint32_t e, SM7_POLY *r)
{
	SM7_POLY acc, base;
	static const int32_t one_coeff[1] = { 1 };
	int i;

	if (!p || !r) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!sm7_poly_set(&acc, one_coeff, 0)) return 0;
	if (!sm7_poly_set(&base, p->c, p->deg)) return 0;

	while (e) {
		SM7_POLY tmp;
		if (e & 1u) {
			if (!sm7_poly_mul(&tmp, &acc, &base)) return 0;
			acc = tmp;
		}
		e >>= 1u;
		if (e) {
			if (!sm7_poly_mul(&tmp, &base, &base)) return 0;
			base = tmp;
		}
	}
	for (i = 0; i <= SM7_POLY_MAX_DEG; i++) r->c[i] = acc.c[i];
	r->deg = acc.deg;
	return 1;
}

int sm7_poly_eq(const SM7_POLY *a, const SM7_POLY *b)
{
	int i;
	if (!a || !b) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (a->deg != b->deg) return 0;
	for (i = 0; i <= a->deg; i++)
		if (a->c[i] != b->c[i]) return 0;
	return 1;
}

static int abs32(int32_t v, uint32_t *out)
{
	if (v == INT32_MIN) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
	*out = (uint32_t)(v < 0 ? -v : v);
	return 1;
}

int sm7_poly_integer_root(const SM7_POLY *p, int32_t *root, int *found)
{
	uint32_t c0, d, i;
	int64_t y;

	if (!p || !root || !found) { gm7_set_errno(GM7_EINVAL); return 0; }
	*found = 0;

	if (p->deg == 0) { gm7_set_errno(GM7_ERANGE); return 0; }
	if (p->c[0] == 0) {
		*root = 0;
		*found = 1;
		return 1;
	}
	if (!abs32(p->c[0], &c0)) return 0;

	for (i = 1u; i <= c0 / i; i++) {
		if (c0 % i != 0) continue;
		d = i;
		{
			int32_t cand[2] = { (int32_t)d, -(int32_t)d };
			int k;
			for (k = 0; k < 2; k++) {
				if (!sm7_poly_eval(p, cand[k], &y)) return 0;
				if (y == 0) { *root = cand[k]; *found = 1; return 1; }
			}
		}
		d = c0 / i;
		if (d != i) {
			int32_t cand[2] = { (int32_t)d, -(int32_t)d };
			int k;
			for (k = 0; k < 2; k++) {
				if (!sm7_poly_eval(p, cand[k], &y)) return 0;
				if (y == 0) { *root = cand[k]; *found = 1; return 1; }
			}
		}
	}
	return 1;
}
