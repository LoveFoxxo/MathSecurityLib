#include <gmssl/sm7/sm7_tensor.h>
#include <string.h>

static int observe_digest(const SM7_TENSOR *t, uint8_t digest[SM3_DIGEST_SIZE])
{
	GM7_BOX_MAT product;
	uint8_t buf[GM7_BOX_DIM * GM7_BOX_DIM * 4];
	SM3_CTX ctx;
	int i, j, off = 0;

	if (!gm7_box_observe(&t->box, &product)) return 0;
	for (i = 0; i < GM7_BOX_DIM; i++) {
		for (j = 0; j < GM7_BOX_DIM; j++) {
			uint32_t v = product.m[i][j];
			buf[off++] = (uint8_t)(v >> 24);
			buf[off++] = (uint8_t)(v >> 16);
			buf[off++] = (uint8_t)(v >> 8);
			buf[off++] = (uint8_t)v;
		}
	}
	sm3_init(&ctx);
	sm3_update(&ctx, buf, sizeof(buf));
	sm3_finish(&ctx, digest);
	return 1;
}

int sm7_tensor_init(SM7_TENSOR *t, const uint8_t seed[32])
{
	if (!t || !seed) { gm7_set_errno(GM7_EINVAL); return 0; }
	memset(t, 0, sizeof(*t));
	if (!gm7_box_init(&t->box, seed)) return 0;
	if (!observe_digest(t, t->digest)) return 0;
	t->refreshes = 0;
	return 1;
}

int sm7_tensor_refresh(SM7_TENSOR *t, const uint8_t seed[32])
{
	uint8_t digest[SM3_DIGEST_SIZE];

	if (!t || !seed) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!gm7_box_rebox(&t->box, seed)) return 0;
	if (!observe_digest(t, digest)) return 0;
	if (memcmp(digest, t->digest, SM3_DIGEST_SIZE) != 0) {
		gm7_set_errno(GM7_ETAMPER);
		return 0;
	}
	t->refreshes++;
	return 1;
}

int sm7_tensor_observe_digest(const SM7_TENSOR *t, uint8_t digest[SM3_DIGEST_SIZE])
{
	if (!t || !digest) { gm7_set_errno(GM7_EINVAL); return 0; }
	memcpy(digest, t->digest, SM3_DIGEST_SIZE);
	return 1;
}

int sm7_tensor_eval(const SM7_TENSOR *t,
	const uint32_t in[GM7_BOX_DIM], uint32_t out[GM7_BOX_DIM])
{
	if (!t || !in || !out) { gm7_set_errno(GM7_EINVAL); return 0; }
	return gm7_box_eval(&t->box, in, out);
}

int sm7_tensor_external_invariant(const SM7_TENSOR *a, const SM7_TENSOR *b)
{
	if (!a || !b) { gm7_set_errno(GM7_EINVAL); return 0; }
	return memcmp(a->digest, b->digest, SM3_DIGEST_SIZE) == 0;
}

uint64_t sm7_tensor_refresh_count(const SM7_TENSOR *t)
{
	return t ? t->refreshes : 0u;
}
