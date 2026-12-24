#include <gmssl/num/gm7_bignum.h>
#include <string.h>

#define LIMBS		GM7_BIGNUM_LIMBS
#define WIDE_LIMBS	(2 * LIMBS + 2)
#define BN_BASE		0x100000000ULL

/* ------------------------------------------------------------------ */
/* magnitude helpers (little-endian limb arrays)                       */
/* ------------------------------------------------------------------ */

static size_t ustrip(const uint32_t *a, size_t n)
{
	while (n > 0 && a[n - 1] == 0) n--;
	return n;
}

static int uclz(uint32_t x)
{
	int n = 0;
	if (!x) return 32;
	while (!(x & 0x80000000u)) { x <<= 1; n++; }
	return n;
}

static int ucmp(const uint32_t *a, size_t an, const uint32_t *b, size_t bn)
{
	an = ustrip(a, an);
	bn = ustrip(b, bn);
	if (an != bn) return an < bn ? -1 : 1;
	while (an-- > 0) {
		if (a[an] != b[an]) return a[an] < b[an] ? -1 : 1;
	}
	return 0;
}

/* r = a + b, requires an >= bn; returns carry */
static uint32_t uadd(uint32_t *r, const uint32_t *a, size_t an, const uint32_t *b, size_t bn)
{
	uint64_t carry = 0;
	size_t i;
	for (i = 0; i < bn; i++) {
		carry += (uint64_t)a[i] + b[i];
		r[i] = (uint32_t)carry;
		carry >>= 32;
	}
	for (; i < an; i++) {
		carry += a[i];
		r[i] = (uint32_t)carry;
		carry >>= 32;
	}
	return (uint32_t)carry;
}

/* r = a - b, requires a >= b */
static void usub(uint32_t *r, const uint32_t *a, size_t an, const uint32_t *b, size_t bn)
{
	uint64_t borrow = 0, t;
	size_t i;
	for (i = 0; i < bn; i++) {
		t = (uint64_t)a[i] - b[i] - borrow;
		r[i] = (uint32_t)t;
		borrow = (t >> 63) & 1;
	}
	for (; i < an; i++) {
		t = (uint64_t)a[i] - borrow;
		r[i] = (uint32_t)t;
		borrow = (t >> 63) & 1;
	}
}

/* r[0 .. an+bn-1] = a * b, zero padded */
static void umul(uint32_t *r, const uint32_t *a, size_t an, const uint32_t *b, size_t bn)
{
	size_t i, j;
	memset(r, 0, (an + bn) * sizeof(uint32_t));
	for (i = 0; i < an; i++) {
		uint64_t carry = 0;
		for (j = 0; j < bn; j++) {
			uint64_t t = (uint64_t)a[i] * b[j] + r[i + j] + carry;
			r[i + j] = (uint32_t)t;
			carry = t >> 32;
		}
		r[i + bn] = (uint32_t)carry;
	}
}

static uint32_t mul_small(uint32_t *a, size_t n, uint32_t m)
{
	uint64_t carry = 0;
	size_t i;
	for (i = 0; i < n; i++) {
		carry += (uint64_t)a[i] * m;
		a[i] = (uint32_t)carry;
		carry >>= 32;
	}
	return (uint32_t)carry;
}

static uint32_t add_small(uint32_t *a, size_t n, uint32_t v)
{
	uint64_t carry = v;
	size_t i;
	for (i = 0; i < n; i++) {
		carry += a[i];
		a[i] = (uint32_t)carry;
		carry >>= 32;
	}
	return (uint32_t)carry;
}

static uint32_t div_small(uint32_t *a, size_t n, uint32_t d)
{
	uint64_t rem = 0;
	size_t i;
	for (i = n; i-- > 0;) {
		uint64_t cur = (rem << 32) | a[i];
		a[i] = (uint32_t)(cur / d);
		rem = cur % d;
	}
	return (uint32_t)rem;
}

/*
 * Knuth algorithm D.  q must hold un limbs, r must hold vn limbs.
 * Requires vn >= 1 and v[vn-1] != 0.  Returns 0 when v is zero.
 */
static int udivmod(uint32_t *q, size_t *qn, uint32_t *r, size_t *rn,
	const uint32_t *u, size_t un, const uint32_t *v, size_t vn)
{
	uint32_t ua[WIDE_LIMBS], va[LIMBS + 1], prod[LIMBS + 1];
	size_t i, j, m;
	int s;

	un = ustrip(u, un);
	vn = ustrip(v, vn);
	if (vn == 0) return 0;

	memset(q, 0, un * sizeof(uint32_t));

	if (un < vn || ucmp(u, un, v, vn) < 0) {
		memcpy(r, u, un * sizeof(uint32_t));
		memset(r + un, 0, (vn - un) * sizeof(uint32_t));
		*rn = un;
		*qn = 0;
		return 1;
	}

	if (vn == 1) {
		uint64_t rem = 0;
		for (i = un; i-- > 0;) {
			uint64_t cur = (rem << 32) | u[i];
			q[i] = (uint32_t)(cur / v[0]);
			rem = cur % v[0];
		}
		*qn = ustrip(q, un);
		r[0] = (uint32_t)rem;
		*rn = ustrip(r, 1);
		return 1;
	}

	s = uclz(v[vn - 1]);

	va[vn] = 0;
	for (i = vn; i-- > 0;)
		va[i] = (uint32_t)(((uint64_t)v[i] << s) | (i ? ((uint64_t)v[i - 1] >> (32 - s)) : 0));

	ua[un] = (uint32_t)((uint64_t)u[un - 1] >> (32 - s));
	for (i = un; i-- > 0;)
		ua[i] = (uint32_t)(((uint64_t)u[i] << s) | (i ? ((uint64_t)u[i - 1] >> (32 - s)) : 0));

	for (j = un - vn + 1; j-- > 0;) {
		uint64_t num = ((uint64_t)ua[j + vn] << 32) | ua[j + vn - 1];
		uint64_t qhat = num / va[vn - 1];
		uint64_t rhat = num - qhat * va[vn - 1];
		uint64_t borrow;
		uint64_t carry;

		while (qhat >= BN_BASE
			|| qhat * va[vn - 2] > ((rhat << 32) | ua[j + vn - 2])) {
			qhat--;
			rhat += va[vn - 1];
			if (rhat >= BN_BASE) break;
		}

		/* prod = qhat * v, one extra limb */
		carry = 0;
		for (m = 0; m < vn; m++) {
			uint64_t p = qhat * va[m] + carry;
			prod[m] = (uint32_t)p;
			carry = p >> 32;
		}
		prod[vn] = (uint32_t)carry;

		/* ua[j .. j+vn] -= prod */
		borrow = 0;
		for (m = 0; m <= vn; m++) {
			uint64_t cur = ua[j + m];
			uint64_t sub = (uint64_t)prod[m] + borrow;
			if (cur >= sub) {
				ua[j + m] = (uint32_t)(cur - sub);
				borrow = 0;
			} else {
				ua[j + m] = (uint32_t)(cur + BN_BASE - sub);
				borrow = 1;
			}
		}

		if (borrow) {
			/* qhat was one too large: add the divisor back */
			qhat--;
			carry = 0;
			for (m = 0; m <= vn; m++) {
				uint64_t s2 = (uint64_t)ua[j + m] + (m < vn ? va[m] : 0) + carry;
				ua[j + m] = (uint32_t)s2;
				carry = s2 >> 32;
			}
		}

		q[j] = (uint32_t)qhat;
	}

	for (i = 0; i < vn; i++)
		r[i] = (uint32_t)(((uint64_t)ua[i] >> s) | ((uint64_t)ua[i + 1] << (32 - s)));

	*rn = ustrip(r, vn);
	*qn = ustrip(q, un - vn + 1);
	return 1;
}

/* ------------------------------------------------------------------ */
/* struct level helpers                                                */
/* ------------------------------------------------------------------ */

static void normalize(GM7_BIGNUM *a)
{
	a->used = ustrip(a->limb, a->used);
	if (a->used == 0) a->sign = 0;
	else if (a->sign == 0) a->sign = 1;
	memset(a->limb + a->used, 0, (LIMBS - a->used) * sizeof(uint32_t));
}

int gm7_bn_zero(GM7_BIGNUM *r)
{
	if (!r) { gm7_set_errno(GM7_EINVAL); return 0; }
	memset(r, 0, sizeof(*r));
	return 1;
}

int gm7_bn_from_u64(GM7_BIGNUM *r, uint64_t v)
{
	if (!r) return 0;
	memset(r, 0, sizeof(*r));
	r->limb[0] = (uint32_t)v;
	r->limb[1] = (uint32_t)(v >> 32);
	r->used = 2;
	r->sign = 1;
	normalize(r);
	return 1;
}

int gm7_bn_copy(GM7_BIGNUM *r, const GM7_BIGNUM *a)
{
	if (!r || !a) { gm7_set_errno(GM7_EINVAL); return 0; }
	memcpy(r, a, sizeof(*r));
	return 1;
}

int gm7_bn_is_zero(const GM7_BIGNUM *a)
{
	return a && a->sign == 0;
}

int gm7_bn_is_negative(const GM7_BIGNUM *a)
{
	return a && a->sign < 0;
}

size_t gm7_bn_bitlen(const GM7_BIGNUM *a)
{
	if (!a || a->used == 0) return 0;
	return (a->used - 1) * 32 + (size_t)(32 - uclz(a->limb[a->used - 1]));
}

int gm7_bn_cmp(const GM7_BIGNUM *a, const GM7_BIGNUM *b)
{
	int c;
	if (!a || !b) return 0;
	if (a->sign != b->sign) return a->sign < b->sign ? -1 : 1;
	if (a->sign == 0) return 0;
	c = ucmp(a->limb, a->used, b->limb, b->used);
	return a->sign > 0 ? c : -c;
}

int gm7_bn_cmp_u64(const GM7_BIGNUM *a, uint64_t v)
{
	GM7_BIGNUM t;
	if (!a) return 0;
	if (!gm7_bn_from_u64(&t, v)) return 0;
	return gm7_bn_cmp(a, &t);
}

int gm7_bn_add(GM7_BIGNUM *r, const GM7_BIGNUM *a, const GM7_BIGNUM *b)
{
	GM7_BIGNUM t;

	gm7_errno_reset();
	if (!r || !a || !b) { gm7_set_errno(GM7_EINVAL); return 0; }
	memset(&t, 0, sizeof(t));

	if (a->sign == 0) { t = *b; }
	else if (b->sign == 0) { t = *a; }
	else if (a->sign == b->sign) {
		const uint32_t *x = a->limb, *y = b->limb;
		size_t xn = a->used, yn = b->used;
		uint32_t carry;

		if (xn < yn) { x = b->limb; y = a->limb; xn = b->used; yn = a->used; }
		carry = uadd(t.limb, x, xn, y, yn);
		t.used = xn;
		if (carry) {
			if (xn + 1 > LIMBS) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
			t.limb[xn] = carry;
			t.used = xn + 1;
		}
		t.sign = a->sign;
	} else {
		int c = ucmp(a->limb, a->used, b->limb, b->used);
		if (c == 0) {
			t.sign = 0;
			t.used = 0;
		} else if (c > 0) {
			usub(t.limb, a->limb, a->used, b->limb, b->used);
			t.used = a->used;
			t.sign = a->sign;
		} else {
			usub(t.limb, b->limb, b->used, a->limb, a->used);
			t.used = b->used;
			t.sign = b->sign;
		}
	}

	normalize(&t);
	*r = t;
	return 1;
}

int gm7_bn_sub(GM7_BIGNUM *r, const GM7_BIGNUM *a, const GM7_BIGNUM *b)
{
	GM7_BIGNUM nb;
	if (!r || !a || !b) return 0;
	nb = *b;
	nb.sign = -nb.sign;
	return gm7_bn_add(r, a, &nb);
}

int gm7_bn_mul(GM7_BIGNUM *r, const GM7_BIGNUM *a, const GM7_BIGNUM *b)
{
	GM7_BIGNUM t;
	uint32_t prod[WIDE_LIMBS];
	size_t pn;

	if (!r || !a || !b) return 0;
	memset(&t, 0, sizeof(t));

	if (a->sign == 0 || b->sign == 0) { *r = t; return 1; }

	umul(prod, a->limb, a->used, b->limb, b->used);
	pn = ustrip(prod, a->used + b->used);
	if (pn > LIMBS) { gm7_set_errno(GM7_EOVERFLOW); return 0; }

	memcpy(t.limb, prod, pn * sizeof(uint32_t));
	t.used = pn;
	t.sign = a->sign * b->sign;
	normalize(&t);
	*r = t;
	return 1;
}

int gm7_bn_divmod(GM7_BIGNUM *q, GM7_BIGNUM *r, const GM7_BIGNUM *a, const GM7_BIGNUM *b)
{
	GM7_BIGNUM tq, tr;
	size_t qn = 0, rn = 0;

	if (!a || !b) return 0;
	if (b->sign == 0) { gm7_set_errno(GM7_EINVAL); return 0; }

	memset(&tq, 0, sizeof(tq));
	memset(&tr, 0, sizeof(tr));

	if (!udivmod(tq.limb, &qn, tr.limb, &rn, a->limb, a->used, b->limb, b->used))
		return 0;

	tq.used = qn; tq.sign = qn ? a->sign * b->sign : 0;
	tr.used = rn; tr.sign = rn ? a->sign : 0;
	normalize(&tq);
	normalize(&tr);

	if (q) *q = tq;
	if (r) *r = tr;
	return 1;
}

int gm7_bn_mod(GM7_BIGNUM *r, const GM7_BIGNUM *a, const GM7_BIGNUM *m)
{
	GM7_BIGNUM rem;
	if (!r || !a || !m) return 0;
	if (m->sign == 0) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!gm7_bn_divmod(NULL, &rem, a, m)) return 0;
	if (rem.sign < 0 && m->sign > 0) {
		GM7_BIGNUM t;
		if (!gm7_bn_add(&t, &rem, m)) return 0;
		rem = t;
	}
	*r = rem;
	return 1;
}

int gm7_bn_shl(GM7_BIGNUM *r, const GM7_BIGNUM *a, size_t bits)
{
	GM7_BIGNUM t;
	size_t limbs = bits / 32;
	unsigned int sh = (unsigned int)(bits % 32);
	size_t i;

	if (!r || !a) return 0;
	memset(&t, 0, sizeof(t));
	if (a->sign == 0) { *r = t; return 1; }
	if (a->used + limbs + 1 > LIMBS) { gm7_set_errno(GM7_EOVERFLOW); return 0; }

	for (i = a->used; i-- > 0;) {
		uint64_t v = (uint64_t)a->limb[i] << sh;
		t.limb[i + limbs] |= (uint32_t)v;
		t.limb[i + limbs + 1] = (uint32_t)(v >> 32);
	}
	t.used = a->used + limbs + 1;
	t.sign = a->sign;
	normalize(&t);
	*r = t;
	return 1;
}

int gm7_bn_shr(GM7_BIGNUM *r, const GM7_BIGNUM *a, size_t bits)
{
	GM7_BIGNUM t;
	size_t limbs = bits / 32;
	unsigned int sh = (unsigned int)(bits % 32);
	size_t i;

	if (!r || !a) return 0;
	memset(&t, 0, sizeof(t));
	if (a->sign == 0) { *r = t; return 1; }
	if (limbs >= a->used) { *r = t; return 1; }

	for (i = 0; i + limbs < a->used; i++) {
		uint64_t lo = (uint64_t)a->limb[i + limbs] >> sh;
		uint64_t hi = (i + limbs + 1 < a->used && sh)
			? ((uint64_t)a->limb[i + limbs + 1] << (32 - sh)) : 0;
		t.limb[i] = (uint32_t)(lo | hi);
	}
	t.used = a->used - limbs;
	t.sign = a->sign;
	normalize(&t);
	*r = t;
	return 1;
}

int gm7_bn_from_bytes_be(GM7_BIGNUM *r, const uint8_t *in, size_t inlen)
{
	size_t i;
	if (!r || (!in && inlen)) return 0;
	memset(r, 0, sizeof(*r));
	if (inlen > LIMBS * 4) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
	for (i = 0; i < inlen; i++) {
		size_t bit = (inlen - 1 - i) * 8;
		r->limb[bit / 32] |= (uint32_t)in[i] << (bit % 32);
	}
	r->used = LIMBS;
	r->sign = 1;
	normalize(r);
	return 1;
}

int gm7_bn_to_bytes_be(const GM7_BIGNUM *a, uint8_t *out, size_t outcap, size_t *outlen)
{
	size_t need, i;

	if (!a) return 0;
	need = (gm7_bn_bitlen(a) + 7) / 8;
	if (outlen) *outlen = need;
	if (!out || outcap < need) { gm7_set_errno(GM7_ERANGE); return 0; }
	for (i = 0; i < need; i++) {
		size_t bit = (need - 1 - i) * 8;
		out[i] = (uint8_t)(a->limb[bit / 32] >> (bit % 32));
	}
	return 1;
}

int gm7_bn_from_dec(GM7_BIGNUM *r, const char *str, size_t len)
{
	size_t i = 0;
	int neg = 0;

	if (!r || !str) return 0;
	memset(r, 0, sizeof(*r));
	if (len == 0) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (str[0] == '-' || str[0] == '+') { neg = str[0] == '-'; i = 1; }
	if (i == len) { gm7_set_errno(GM7_EINVAL); return 0; }

	r->used = 1;
	for (; i < len; i++) {
		uint32_t carry;
		if (str[i] < '0' || str[i] > '9') { gm7_set_errno(GM7_EINVAL); return 0; }
		carry = mul_small(r->limb, r->used, 10);
		if (carry) {
			if (r->used + 1 > LIMBS) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
			r->limb[r->used] = carry;
			r->used++;
		}
		carry = add_small(r->limb, r->used, (uint32_t)(str[i] - '0'));
		if (carry) {
			if (r->used + 1 > LIMBS) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
			r->limb[r->used] = carry;
			r->used++;
		}
	}
	r->sign = neg ? -1 : 1;
	normalize(r);
	if (neg) r->sign = -1;
	return 1;
}

int gm7_bn_to_dec(const GM7_BIGNUM *a, char *out, size_t outcap, size_t *outlen)
{
	uint32_t mag[LIMBS];
	size_t n, digits = 0, total, pos = 0;
	char buf[GM7_BIGNUM_DEC_MAX];

	if (!a) return 0;
	memcpy(mag, a->limb, sizeof(mag));
	n = a->used;

	if (n == 0) {
		if (outlen) *outlen = 1;
		if (!out || outcap < 2) { gm7_set_errno(GM7_ERANGE); return 0; }
		out[0] = '0'; out[1] = 0;
		return 1;
	}

	while (n > 0) {
		uint32_t chunk = div_small(mag, n, 1000000000u);
		int k;
		for (k = 0; k < 9; k++) {
			buf[digits++] = (char)('0' + chunk % 10);
			chunk /= 10;
		}
		n = ustrip(mag, n);
	}
	while (digits > 1 && buf[digits - 1] == '0') digits--;

	total = digits + (a->sign < 0 ? 1 : 0);
	if (outlen) *outlen = total;
	if (!out || outcap < total + 1) { gm7_set_errno(GM7_ERANGE); return 0; }

	if (a->sign < 0) out[pos++] = '-';
	if (digits == 0) {
		/* value is exactly zero */
		if (pos == 0) out[pos++] = '0';
	}
	while (digits > 0) out[pos++] = buf[--digits];
	out[pos] = 0;
	return 1;
}

/* ------------------------------------------------------------------ */
/* modular arithmetic                                                  */
/* ------------------------------------------------------------------ */

int gm7_bn_modadd(GM7_BIGNUM *r, const GM7_BIGNUM *a, const GM7_BIGNUM *b, const GM7_BIGNUM *m)
{
	GM7_BIGNUM x, y, s;

	if (!r || !a || !b || !m) return 0;
	if (m->sign == 0) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!gm7_bn_mod(&x, a, m)) return 0;
	if (!gm7_bn_mod(&y, b, m)) return 0;
	if (!gm7_bn_add(&s, &x, &y)) return 0;
	return gm7_bn_mod(r, &s, m);
}

int gm7_bn_modmul(GM7_BIGNUM *r, const GM7_BIGNUM *a, const GM7_BIGNUM *b, const GM7_BIGNUM *m)
{
	uint32_t prod[WIDE_LIMBS], quo[WIDE_LIMBS], rem[LIMBS + 1];
	size_t qn = 0, rn = 0;
	GM7_BIGNUM x, y, t;

	if (!r || !a || !b || !m) return 0;
	if (m->sign == 0) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!gm7_bn_mod(&x, a, m)) return 0;
	if (!gm7_bn_mod(&y, b, m)) return 0;
	if (x.sign == 0 || y.sign == 0) return gm7_bn_zero(r);

	umul(prod, x.limb, x.used, y.limb, y.used);
	if (!udivmod(quo, &qn, rem, &rn, prod, x.used + y.used, m->limb, m->used))
		return 0;

	memset(&t, 0, sizeof(t));
	memcpy(t.limb, rem, rn * sizeof(uint32_t));
	t.used = rn;
	t.sign = rn ? 1 : 0;
	normalize(&t);
	*r = t;
	return 1;
}

int gm7_bn_modpow(GM7_BIGNUM *r, const GM7_BIGNUM *b, const GM7_BIGNUM *e, const GM7_BIGNUM *m)
{
	GM7_BIGNUM base, acc;
	size_t i, bits;

	if (!r || !b || !e || !m) return 0;
	if (m->sign == 0) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (e->sign < 0) { gm7_set_errno(GM7_EINVAL); return 0; }

	if (gm7_bn_cmp_u64(m, 1) == 0) return gm7_bn_zero(r);
	if (!gm7_bn_mod(&base, b, m)) return 0;
	if (!gm7_bn_from_u64(&acc, 1)) return 0;

	bits = gm7_bn_bitlen(e);
	for (i = 0; i < bits; i++) {
		uint32_t bit = (e->limb[i / 32] >> (i % 32)) & 1u;
		if (bit) {
			if (!gm7_bn_modmul(&acc, &acc, &base, m)) return 0;
		}
		if (i + 1 < bits) {
			if (!gm7_bn_modmul(&base, &base, &base, m)) return 0;
		}
	}

	*r = acc;
	return 1;
}
