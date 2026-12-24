#include <gmssl/box/gm7_box.h>
#include <gmssl/sm4.h>
#include <string.h>

#define P	((uint64_t)GM7_BOX_PRIME)
#define D	GM7_BOX_DIM

static uint32_t modp(uint64_t v)
{
	return (uint32_t)(v % P);
}

static uint32_t addp(uint32_t a, uint32_t b)
{
	uint64_t s = (uint64_t)a + b;
	return (uint32_t)(s >= P ? s - P : s);
}

static uint32_t mulp(uint32_t a, uint32_t b)
{
	return modp((uint64_t)a * b);
}

static uint32_t powp(uint32_t a, uint32_t e)
{
	uint32_t r = 1;
	while (e) {
		if (e & 1u) r = mulp(r, a);
		a = mulp(a, a);
		e >>= 1;
	}
	return r;
}

static uint32_t invp(uint32_t a)
{
	return powp(a, GM7_BOX_PRIME - 2u);
}

/* SM4-CTR keystream: 32-byte key, counter in the whole block */
static void stream_bytes(const uint8_t key[32], uint64_t counter, uint8_t *out, size_t n)
{
	SM4_KEY k;
	uint8_t blk[SM4_BLOCK_SIZE];
	uint64_t ctr = counter;
	size_t i;

	sm4_set_encrypt_key(&k, key);
	while (n > 0) {
		size_t take = n < SM4_BLOCK_SIZE ? n : SM4_BLOCK_SIZE;
		for (i = 0; i < 8; i++) blk[i] = (uint8_t)(ctr >> (56 - 8 * i));
		for (i = 8; i < SM4_BLOCK_SIZE; i++) blk[i] = 0;
		sm4_encrypt(&k, blk, blk);
		memcpy(out, blk, take);
		out += take;
		n -= take;
		ctr++;
	}
}

static uint32_t rnd_word(const uint8_t key[32], uint64_t counter)
{
	uint8_t b[4];
	stream_bytes(key, counter, b, sizeof(b));
	return modp(((uint32_t)b[0] << 24) | ((uint32_t)b[1] << 16) | ((uint32_t)b[2] << 8) | b[3]);
}

int gm7_box_mat_id(GM7_BOX_MAT *r)
{
	int i, j;
	if (!r) { gm7_set_errno(GM7_EINVAL); return 0; }
	for (i = 0; i < D; i++)
		for (j = 0; j < D; j++)
			r->m[i][j] = (i == j) ? 1u : 0u;
	return 1;
}

int gm7_box_mat_mul(GM7_BOX_MAT *r, const GM7_BOX_MAT *a, const GM7_BOX_MAT *b)
{
	GM7_BOX_MAT t;
	int i, j, k;

	if (!r || !a || !b) { gm7_set_errno(GM7_EINVAL); return 0; }
	for (i = 0; i < D; i++) {
		for (j = 0; j < D; j++) {
			uint64_t acc = 0;
			for (k = 0; k < D; k++)
				acc += (uint64_t)a->m[i][k] * b->m[k][j] % P;
			t.m[i][j] = modp(acc);
		}
	}
	*r = t;
	return 1;
}

int gm7_box_mat_eq(const GM7_BOX_MAT *a, const GM7_BOX_MAT *b)
{
	int i, j;
	if (!a || !b) return 0;
	for (i = 0; i < D; i++)
		for (j = 0; j < D; j++)
			if (a->m[i][j] != b->m[i][j]) return 0;
	return 1;
}

int gm7_box_mat_inv(GM7_BOX_MAT *r, const GM7_BOX_MAT *a)
{
	uint32_t w[D][2 * D];
	int i, j, k;

	if (!r || !a) { gm7_set_errno(GM7_EINVAL); return 0; }

	for (i = 0; i < D; i++) {
		for (j = 0; j < D; j++) w[i][j] = a->m[i][j];
		for (j = 0; j < D; j++) w[i][D + j] = (i == j) ? 1u : 0u;
	}

	for (i = 0; i < D; i++) {
		int piv = -1;
		for (k = i; k < D; k++)
			if (w[k][i] != 0) { piv = k; break; }
		if (piv < 0) { gm7_set_errno(GM7_ESTATE); return 0; }

		if (piv != i)
			for (j = 0; j < 2 * D; j++) {
				uint32_t t = w[i][j]; w[i][j] = w[piv][j]; w[piv][j] = t;
			}

		{
			uint32_t iv = invp(w[i][i]);
			for (j = 0; j < 2 * D; j++) w[i][j] = mulp(w[i][j], iv);
		}

		for (k = 0; k < D; k++) {
			uint32_t f;
			if (k == i) continue;
			f = w[k][i];
			if (!f) continue;
			for (j = 0; j < 2 * D; j++)
				w[k][j] = addp(w[k][j], (uint32_t)(P - mulp(f, w[i][j])));
		}
	}

	for (i = 0; i < D; i++)
		for (j = 0; j < D; j++)
			r->m[i][j] = w[i][D + j];
	return 1;
}

/* random invertible matrix; counter is advanced by the caller-provided stream */
static int rand_invertible(GM7_BOX_MAT *r, const uint8_t key[32], uint64_t *counter)
{
	int tries;

	for (tries = 0; tries < 16; tries++) {
		int i, j;
		for (i = 0; i < D; i++)
			for (j = 0; j < D; j++)
				r->m[i][j] = rnd_word(key, (*counter)++);
		if (gm7_box_mat_inv(r, r)) return 1;
	}
	gm7_set_errno(GM7_ESTATE);
	return 0;
}

int gm7_box_init(GM7_BOX *box, const uint8_t seed[32])
{
	int i;

	if (!box || !seed) { gm7_set_errno(GM7_EINVAL); return 0; }

	for (i = 0; i < GM7_BOX_FACTORS; i++) {
		uint64_t ctr = (uint64_t)i * 1024;
		if (!rand_invertible(&box->f[i], seed, &ctr)) return 0;
	}
	return 1;
}

int gm7_box_rebox(GM7_BOX *box, const uint8_t seed[32])
{
	GM7_BOX_MAT R[GM7_BOX_FACTORS], Ri[GM7_BOX_FACTORS];
	GM7_BOX_MAT out[GM7_BOX_FACTORS];
	int i;

	if (!box || !seed) { gm7_set_errno(GM7_EINVAL); return 0; }

	for (i = 0; i < GM7_BOX_FACTORS; i++) {
		uint64_t ctr = 0x1000 + (uint64_t)i * 1024;
		if (!rand_invertible(&R[i], seed, &ctr)) return 0;
		if (!gm7_box_mat_inv(&Ri[i], &R[i])) return 0;
	}

	for (i = 0; i < GM7_BOX_FACTORS; i++) {
		GM7_BOX_MAT left, right, tmp;
		gm7_box_mat_id(&left);
		gm7_box_mat_id(&right);
		if (i > 0) left = Ri[i - 1];
		if (i < GM7_BOX_FACTORS - 1) right = R[i];

		gm7_box_mat_mul(&tmp, &left, &box->f[i]);
		gm7_box_mat_mul(&out[i], &tmp, &right);
	}

	for (i = 0; i < GM7_BOX_FACTORS; i++) box->f[i] = out[i];
	return 1;
}

int gm7_box_observe(const GM7_BOX *box, GM7_BOX_MAT *product)
{
	GM7_BOX_MAT acc;
	int i;

	if (!box || !product) { gm7_set_errno(GM7_EINVAL); return 0; }
	gm7_box_mat_id(&acc);
	for (i = 0; i < GM7_BOX_FACTORS; i++)
		gm7_box_mat_mul(&acc, &acc, &box->f[i]);
	*product = acc;
	return 1;
}

int gm7_box_eval(const GM7_BOX *box, const uint32_t in[GM7_BOX_DIM], uint32_t out[GM7_BOX_DIM])
{
	GM7_BOX_MAT prod;
	int i, j;

	if (!box || !in || !out) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!gm7_box_observe(box, &prod)) return 0;

	for (i = 0; i < D; i++) {
		uint64_t acc = 0;
		for (j = 0; j < D; j++) acc += (uint64_t)prod.m[i][j] * in[j] % P;
		out[i] = modp(acc);
	}
	return 1;
}

int gm7_box_equiv(const GM7_BOX *a, const GM7_BOX *b)
{
	GM7_BOX_MAT pa, pb;
	if (!a || !b) { gm7_set_errno(GM7_EINVAL); return 0; }
	gm7_box_observe(a, &pa);
	gm7_box_observe(b, &pb);
	return gm7_box_mat_eq(&pa, &pb);
}
