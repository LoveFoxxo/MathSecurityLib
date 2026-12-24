#include <gmssl/num/gm7_litrans.h>
#include <string.h>

/* i^e for e mod 4 */
static void wig(int e, int *re, int *im)
{
	switch (((e % 4) + 4) % 4) {
	case 0: *re = 1; *im = 0; break;
	case 1: *re = 0; *im = 1; break;
	case 2: *re = -1; *im = 0; break;
	default: *re = 0; *im = -1; break;
	}
}

int gm7_lit_forward(const uint32_t *in, size_t n, GM7_GAUSS *out)
{
	size_t b, j, k;

	if (!in || !out) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (n == 0 || (n % GM7_LIT_BLOCK) != 0) { gm7_set_errno(GM7_EINVAL); return 0; }

	for (b = 0; b < n / GM7_LIT_BLOCK; b++) {
		const uint32_t *x = in + b * GM7_LIT_BLOCK;
		GM7_GAUSS *X = out + b * GM7_LIT_BLOCK;

		for (k = 0; k < GM7_LIT_BLOCK; k++) {
			int64_t re = 0, im = 0;
			for (j = 0; j < GM7_LIT_BLOCK; j++) {
				int wr, wi;
				int64_t v = (int64_t)x[j];
				wig((int)(j * k), &wr, &wi);
				re += v * wr;
				im += v * wi;
			}
			X[k].re = re;
			X[k].im = im;
		}
	}
	return 1;
}

int gm7_lit_inverse(const GM7_GAUSS *in, size_t n, uint32_t *out)
{
	size_t b, j, k;

	if (!in || !out) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (n == 0 || (n % GM7_LIT_BLOCK) != 0) { gm7_set_errno(GM7_EINVAL); return 0; }

	for (b = 0; b < n / GM7_LIT_BLOCK; b++) {
		const GM7_GAUSS *X = in + b * GM7_LIT_BLOCK;
		uint32_t *x = out + b * GM7_LIT_BLOCK;

		for (j = 0; j < GM7_LIT_BLOCK; j++) {
			int64_t re = 0, im = 0;
			for (k = 0; k < GM7_LIT_BLOCK; k++) {
				int wr, wi;
				wig(-(int)(j * k), &wr, &wi);
				re += X[k].re * wr - X[k].im * wi;
				im += X[k].re * wi + X[k].im * wr;
			}
			if ((re % 4) != 0 || (im % 4) != 0) { gm7_set_errno(GM7_ETAMPER); return 0; }
			re /= 4;
			im /= 4;
			if (im != 0) { gm7_set_errno(GM7_ETAMPER); return 0; }
			if (re < 0 || re > (int64_t)UINT32_MAX) { gm7_set_errno(GM7_ERANGE); return 0; }
			x[j] = (uint32_t)re;
		}
	}
	return 1;
}

int gm7_lit_mass(const GM7_GAUSS *t, size_t n, uint64_t *mass)
{
	size_t i;
	uint64_t acc = 0;

	if (!t || !mass) { gm7_set_errno(GM7_EINVAL); return 0; }
	for (i = 0; i < n; i++) {
		int64_t re = t[i].re, im = t[i].im;
		uint64_t m = (uint64_t)(re * re) + (uint64_t)(im * im);
		if (acc + m < acc) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
		acc += m;
	}
	*mass = acc;
	return 1;
}

int gm7_lit_bignum_forward(const GM7_BIGNUM *x, GM7_GAUSS *out, size_t cap, size_t *outlen)
{
	size_t blocks, n, i;

	if (!x || !out) { gm7_set_errno(GM7_EINVAL); return 0; }

	blocks = (x->used + GM7_LIT_BLOCK - 1) / GM7_LIT_BLOCK;
	if (blocks == 0) blocks = 1;
	n = blocks * GM7_LIT_BLOCK;
	if (cap < n) { gm7_set_errno(GM7_ERANGE); return 0; }

	/* transform each 4-limb block directly */
	for (i = 0; i < n / GM7_LIT_BLOCK; i++) {
		uint32_t src[GM7_LIT_BLOCK];
		size_t k;
		for (k = 0; k < GM7_LIT_BLOCK; k++) {
			size_t idx = i * GM7_LIT_BLOCK + k;
			src[k] = (idx < x->used) ? x->limb[idx] : 0u;
		}
		if (!gm7_lit_forward(src, GM7_LIT_BLOCK, out + i * GM7_LIT_BLOCK)) return 0;
	}

	if (outlen) *outlen = n;
	return 1;
}

int gm7_lit_bignum_inverse(const GM7_GAUSS *in, size_t n, GM7_BIGNUM *x)
{
	GM7_BIGNUM r;
	size_t i, blocks;

	if (!in || !x) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (n == 0 || (n % GM7_LIT_BLOCK) != 0) { gm7_set_errno(GM7_EINVAL); return 0; }

	blocks = n / GM7_LIT_BLOCK;
	if (blocks > GM7_BIGNUM_LIMBS / GM7_LIT_BLOCK) { gm7_set_errno(GM7_EOVERFLOW); return 0; }

	memset(&r, 0, sizeof(r));
	for (i = 0; i < blocks; i++) {
		uint32_t dst[GM7_LIT_BLOCK];
		size_t k;
		if (!gm7_lit_inverse(in + i * GM7_LIT_BLOCK, GM7_LIT_BLOCK, dst)) return 0;
		for (k = 0; k < GM7_LIT_BLOCK; k++)
			r.limb[i * GM7_LIT_BLOCK + k] = dst[k];
	}
	r.used = GM7_BIGNUM_LIMBS;
	r.sign = 1;
	{
		/* normalize */
		while (r.used > 0 && r.limb[r.used - 1] == 0) r.used--;
		if (r.used == 0) r.sign = 0;
	}
	*x = r;
	return 1;
}

int gm7_lit_bignum_roundtrip(const GM7_BIGNUM *x, GM7_BIGNUM *y)
{
	GM7_GAUSS buf[GM7_BIGNUM_LIMBS];
	size_t n = 0;

	if (!x || !y) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!gm7_lit_bignum_forward(x, buf, GM7_ARRAY_SIZE(buf), &n)) return 0;
	if (!gm7_lit_bignum_inverse(buf, n, y)) return 0;
	return gm7_bn_cmp(x, y) == 0 ? 1 : (gm7_set_errno(GM7_ETAMPER), 0);
}

int gm7_lit_verify(const GM7_GAUSS *t, size_t n, const uint32_t *expect)
{
	uint32_t plain[GM7_BIGNUM_LIMBS];
	uint8_t diff = 0;
	size_t i;

	if (!t || !expect) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (n == 0 || n > GM7_ARRAY_SIZE(plain)) { gm7_set_errno(GM7_ERANGE); return 0; }

	if (!gm7_lit_inverse(t, n, plain)) return 0;
	for (i = 0; i < n; i++) diff |= (uint8_t)(plain[i] ^ expect[i]);
	if (diff) { gm7_set_errno(GM7_ETAMPER); return 0; }
	return 1;
}
