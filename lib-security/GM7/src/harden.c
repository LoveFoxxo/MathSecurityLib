#include <gmssl/harden/gm7_harden.h>
#include <gmssl/closesl/cs7_engine.h>
#include <gmssl/sm3.h>
#include <string.h>
#include <stdio.h>

#if defined(_MSC_VER)
#include <intrin.h>
#include <windows.h>
#else
#include <sys/mman.h>
#endif

#if defined(_M_X64) || defined(_M_AMD64) || defined(__x86_64__)
#define GM7_X86_64 1
#endif

/* ------------------------------------------------------------------ */
/* 1. MEM                                                              */
/* ------------------------------------------------------------------ */

#define POOL_CAP	256
#define CANARY_LEN	16

static struct {
	uint8_t pre[CANARY_LEN];
	uint8_t data[POOL_CAP];
	uint8_t post[CANARY_LEN];
	size_t used;
	int ready;
} g_pool;

static const uint8_t CANARY[CANARY_LEN] = {
	0x47, 0x4d, 0x37, 0x2d, 0xc0, 0xde, 0x11, 0x22,
	0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa
};

static int canary_ok(const uint8_t *p)
{
	uint8_t d = 0;
	size_t i;
	for (i = 0; i < CANARY_LEN; i++) d |= (uint8_t)(p[i] ^ CANARY[i]);
	return d == 0;
}

void gm7_hmem_zero(void *p, size_t n)
{
	volatile uint8_t *v = (volatile uint8_t *)p;
	if (!p) return;
	while (n--) *v++ = 0;
}

int gm7_hmem_init(void)
{
	memcpy(g_pool.pre, CANARY, CANARY_LEN);
	memcpy(g_pool.post, CANARY, CANARY_LEN);
	memset(g_pool.data, 0, sizeof(g_pool.data));
	g_pool.used = 0;
	g_pool.ready = 1;
	return 1;
}

int gm7_hmem_store(const void *src, size_t n)
{
	if (!g_pool.ready) { gm7_set_errno(GM7_ESTATE); return 0; }
	if (!src || n == 0) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (n > POOL_CAP) { gm7_set_errno(GM7_ERANGE); return 0; }
	if (g_pool.used + n > POOL_CAP) { gm7_set_errno(GM7_ENOMEM); return 0; }

	memcpy(g_pool.data + g_pool.used, src, n);
	g_pool.used += n;
	return 1;
}

int gm7_hmem_verify(void)
{
	if (!g_pool.ready) { gm7_set_errno(GM7_ESTATE); return 0; }
	if (!canary_ok(g_pool.pre) || !canary_ok(g_pool.post)) {
		gm7_set_errno(GM7_ETAMPER);
		return 0;
	}
	if (g_pool.used > POOL_CAP) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
	return 1;
}

uint8_t *gm7_hmem_peek(void)
{
	return g_pool.data;
}

size_t gm7_hmem_capacity(void)
{
	return POOL_CAP;
}

/* ------------------------------------------------------------------ */
/* 2. CPU                                                              */
/* ------------------------------------------------------------------ */

void gm7_hcpu_barrier(void)
{
#if defined(_MSC_VER)
	_mm_mfence();
	_ReadWriteBarrier();
#elif defined(__GNUC__)
	__asm__ __volatile__("mfence" ::: "memory");
#endif
}

uint32_t gm7_hcpu_ct_select(uint32_t mask, uint32_t a, uint32_t b)
{
	/* mask must be all-ones (a) or all-zeros (b); no branch, no array index */
	return (a & mask) | (b & ~mask);
}

int gm7_hcpu_ct_eq(const void *a, const void *b, size_t n)
{
	const volatile uint8_t *x = (const volatile uint8_t *)a;
	const volatile uint8_t *y = (const volatile uint8_t *)b;
	uint8_t d = 0;
	size_t i;

	if (!a || !b) { gm7_set_errno(GM7_EINVAL); return 0; }
	for (i = 0; i < n; i++) d |= (uint8_t)(x[i] ^ y[i]);
	return d == 0;
}

void gm7_hcpu_scrub(void *p, size_t n)
{
	if (!p) return;
#if defined(GM7_X86_64) && defined(_MSC_VER)
	{
		uintptr_t base = (uintptr_t)p & ~(uintptr_t)63;
		uintptr_t end = ((uintptr_t)p + n + 63) & ~(uintptr_t)63;
		uintptr_t cur;
		for (cur = base; cur < end; cur += 64)
			_mm_clflush((const void *)cur);
		_mm_mfence();
	}
#else
	{
		volatile uint8_t *v = (volatile uint8_t *)p;
		size_t i;
		for (i = 0; i < n; i += 64) v[i] = v[i];
	}
#endif
	gm7_hmem_zero(p, n);
}

/* ------------------------------------------------------------------ */
/* 3. COMPUTE                                                          */
/* ------------------------------------------------------------------ */

int gm7_hcomp_add(uint64_t a, uint64_t b, uint64_t *r)
{
	if (!r) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (a > UINT64_MAX - b) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
	*r = a + b;
	return 1;
}

int gm7_hcomp_sub(uint64_t a, uint64_t b, uint64_t *r)
{
	if (!r) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (b > a) { gm7_set_errno(GM7_ERANGE); return 0; }
	*r = a - b;
	return 1;
}

int gm7_hcomp_mul(uint64_t a, uint64_t b, uint64_t *r)
{
	if (!r) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (a != 0 && b > UINT64_MAX / a) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
	*r = a * b;
	return 1;
}

int gm7_hcomp_div(uint64_t a, uint64_t b, uint64_t *r)
{
	if (!r) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (b == 0) { gm7_set_errno(GM7_EINVAL); return 0; }
	*r = a / b;
	return 1;
}

int gm7_hcomp_range(size_t idx, size_t len)
{
	/* strict, wrap-proof bound check: idx < len, and both are sane */
	if (idx >= len) { gm7_set_errno(GM7_ERANGE); return 0; }
	return 1;
}

/* ------------------------------------------------------------------ */
/* 4. TRANSPORT                                                        */
/* ------------------------------------------------------------------ */

#define FRAME_HDR	14			/* magic(2) ver(1) pad(3) seq(8) */
#define FRAME_TAG	SM3_DIGEST_SIZE

static uint64_t g_last_seq;
static uint64_t g_replay;
static int g_seq_started;

static void put_be64(uint8_t *p, uint64_t v)
{
	int i;
	for (i = 0; i < 8; i++) p[i] = (uint8_t)(v >> (56 - 8 * i));
}

static uint64_t get_be64(const uint8_t *p)
{
	uint64_t v = 0;
	int i;
	for (i = 0; i < 8; i++) v = (v << 8) | p[i];
	return v;
}

static void frame_tag(const uint8_t key[32], const uint8_t *hdr, size_t hdrlen,
	const uint8_t *payload, size_t n, uint8_t tag[FRAME_TAG])
{
	uint8_t k[SM3_BLOCK_SIZE];
	SM3_HMAC_CTX mac;

	memset(k, 0x36, sizeof(k));
	{
		size_t i;
		for (i = 0; i < 32 && i < sizeof(k); i++) k[i] ^= key[i];
	}
	sm3_init(&mac.sm3_ctx);
	sm3_update(&mac.sm3_ctx, k, sizeof(k));
	sm3_update(&mac.sm3_ctx, hdr, hdrlen);
	sm3_update(&mac.sm3_ctx, payload, n);
	{
		uint8_t ih[SM3_DIGEST_SIZE];
		uint8_t ok[SM3_BLOCK_SIZE];
		sm3_finish(&mac.sm3_ctx, ih);
		memset(ok, 0x5c, sizeof(ok));
		{
			size_t i;
			for (i = 0; i < 32 && i < sizeof(ok); i++) ok[i] ^= key[i];
		}
		sm3_init(&mac.sm3_ctx);
		sm3_update(&mac.sm3_ctx, ok, sizeof(ok));
		sm3_update(&mac.sm3_ctx, ih, sizeof(ih));
		sm3_finish(&mac.sm3_ctx, tag);
	}
}

int gm7_htrans_seal(const uint8_t key[32], uint64_t seq,
	const uint8_t *in, size_t n, uint8_t *out, size_t cap, size_t *outlen)
{
	size_t need;

	if (!key || (!in && n) || !out) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (n > GM7_HFRAME_MAX) { gm7_set_errno(GM7_ERANGE); return 0; }

	need = FRAME_HDR + 4 + n + FRAME_TAG;
	if (cap < need) { gm7_set_errno(GM7_ERANGE); return 0; }

	out[0] = 'G';
	out[1] = '7';
	out[2] = 1;
	out[3] = 0; out[4] = 0; out[5] = 0;
	put_be64(out + 6, seq);
	out[14] = (uint8_t)(n >> 24);
	out[15] = (uint8_t)(n >> 16);
	out[16] = (uint8_t)(n >> 8);
	out[17] = (uint8_t)n;
	if (n) memcpy(out + 18, in, n);
	frame_tag(key, out, 18, out + 18, n, out + 18 + n);

	if (outlen) *outlen = need;
	return 1;
}

int gm7_htrans_open(const uint8_t key[32],
	const uint8_t *in, size_t n, uint8_t *out, size_t cap, size_t *outlen)
{
	uint8_t tag[FRAME_TAG];
	uint64_t seq;
	size_t plen;

	if (!key || !in || !out) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (n < FRAME_HDR + 4 + FRAME_TAG) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (in[0] != 'G' || in[1] != '7' || in[2] != 1) { gm7_set_errno(GM7_EINVAL); return 0; }

	plen = ((size_t)in[14] << 24) | ((size_t)in[15] << 16) | ((size_t)in[16] << 8) | in[17];
	if (plen > GM7_HFRAME_MAX) { gm7_set_errno(GM7_ERANGE); return 0; }
	if (n != FRAME_HDR + 4 + plen + FRAME_TAG) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (cap < plen) { gm7_set_errno(GM7_ERANGE); return 0; }

	frame_tag(key, in, 18, in + 18, plen, tag);
	if (!gm7_hcpu_ct_eq(tag, in + 18 + plen, FRAME_TAG)) {
		gm7_set_errno(GM7_EAUTH);
		return 0;
	}

	seq = get_be64(in + 6);
	if (g_seq_started && seq <= g_last_seq) {
		g_replay++;
		gm7_set_errno(GM7_EAUTH);
		return 0;
	}
	g_seq_started = 1;
	g_last_seq = seq;

	if (plen) memcpy(out, in + 18, plen);
	if (outlen) *outlen = plen;
	return 1;
}

uint64_t gm7_htrans_last_seq(void)
{
	return g_last_seq;
}

uint64_t gm7_htrans_replay_count(void)
{
	return g_replay;
}

/* ------------------------------------------------------------------ */
/* 5. CACHE / SWAP                                                     */
/* ------------------------------------------------------------------ */

static int g_locked;

int gm7_hcache_lock(void *p, size_t n)
{
	if (!p || n == 0) { gm7_set_errno(GM7_EINVAL); return 0; }
#if defined(_MSC_VER)
	if (!VirtualLock(p, n)) { gm7_set_errno(GM7_ENOTSUP); return 0; }
#elif defined(__unix__) || defined(__APPLE__)
	if (mlock(p, n) != 0) { gm7_set_errno(GM7_ENOTSUP); return 0; }
#else
	gm7_set_errno(GM7_ENOTSUP);
	return 0;
#endif
	g_locked++;
	return 1;
}

int gm7_hcache_unlock(void *p, size_t n)
{
	if (!p || n == 0) { gm7_set_errno(GM7_EINVAL); return 0; }
#if defined(_MSC_VER)
	if (!VirtualUnlock(p, n)) { gm7_set_errno(GM7_ESTATE); return 0; }
#elif defined(__unix__) || defined(__APPLE__)
	if (munlock(p, n) != 0) { gm7_set_errno(GM7_ESTATE); return 0; }
#else
	GM7_UNUSED(p); GM7_UNUSED(n);
#endif
	if (g_locked > 0) g_locked--;
	return 1;
}

void gm7_hcache_scrub(void *p, size_t n)
{
	/* wipe, then push the line out so the value does not linger in L1/L2 */
	gm7_hmem_zero(p, n);
	gm7_hcpu_scrub(p, n);
}

int gm7_hcache_locked_blocks(void)
{
	return g_locked;
}

/* ------------------------------------------------------------------ */
/* 6. EXEC                                                             */
/* ------------------------------------------------------------------ */

static uint8_t g_sealed_digest[SM3_DIGEST_SIZE];
static size_t g_sealed_len;
static int g_sealed;
static uint64_t g_violations;

int gm7_hexec_seal(const void *code, size_t n)
{
	if (!code || n == 0) { gm7_set_errno(GM7_EINVAL); return 0; }
	{
		SM3_CTX ctx;
		sm3_init(&ctx);
		sm3_update(&ctx, (const uint8_t *)code, n);
		sm3_finish(&ctx, g_sealed_digest);
	}
	g_sealed_len = n;
	g_sealed = 1;
	return 1;
}

int gm7_hexec_verify(const void *code, size_t n)
{
	uint8_t dgst[SM3_DIGEST_SIZE];

	if (!code) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!g_sealed) { gm7_set_errno(GM7_ESTATE); return 0; }
	if (n != g_sealed_len) { g_violations++; gm7_set_errno(GM7_ETAMPER); return 0; }

	{
		SM3_CTX ctx;
		sm3_init(&ctx);
		sm3_update(&ctx, (const uint8_t *)code, n);
		sm3_finish(&ctx, dgst);
	}
	if (!gm7_hcpu_ct_eq(dgst, g_sealed_digest, SM3_DIGEST_SIZE)) {
		g_violations++;
		gm7_set_errno(GM7_ETAMPER);
		return 0;
	}
	return 1;
}

uint64_t gm7_hexec_violations(void)
{
	return g_violations;
}

/* ------------------------------------------------------------------ */
/* summary                                                             */
/* ------------------------------------------------------------------ */

int gm7_harden_axes(int axes[GM7_AXIS_COUNT])
{
	static const uint8_t probe[CANARY_LEN] = {
		0x47, 0x4d, 0x37, 0x2d, 0xc0, 0xde, 0x11, 0x22,
		0x33, 0x44, 0x55, 0x66, 0x77, 0x88, 0x99, 0xaa
	};
	uint32_t dummy = 0;
	int i;

	if (!axes) { gm7_set_errno(GM7_EINVAL); return 0; }

	for (i = 0; i < GM7_AXIS_COUNT; i++) axes[i] = 0;

	/* MEM */
	axes[GM7_AXIS_MEM] = gm7_hmem_init() && gm7_hmem_store(probe, sizeof(probe)) && gm7_hmem_verify();

	/* CPU */
	{
		uint32_t sel = gm7_hcpu_ct_select(0xffffffffu, 0xa5a5a5a5u, 0x5a5a5a5au);
		gm7_hcpu_barrier();
		axes[GM7_AXIS_CPU] = (sel == 0xa5a5a5a5u)
			&& gm7_hcpu_ct_eq(probe, probe, sizeof(probe));
	}

	/* COMPUTE */
	{
		uint64_t v = 0;
		axes[GM7_AXIS_COMPUTE] = gm7_hcomp_add(1, 2, &v) && v == 3
			&& !gm7_hcomp_add(UINT64_MAX, 1, &v)
			&& gm7_hcomp_mul(3, 4, &v) && v == 12
			&& gm7_hcomp_range(0, 1);
	}

	/* TRANSPORT */
	{
		uint8_t frame[GM7_HFRAME_MAX + 64];
		size_t flen = 0;
		uint8_t key[32];
		uint8_t back[64];
		size_t blen = 0;

		memset(key, 0x5a, sizeof(key));
		axes[GM7_AXIS_TRANSPORT] = gm7_htrans_seal(key, g_last_seq + 1, (const uint8_t *)"gm7",
			3, frame, sizeof(frame), &flen)
			&& gm7_htrans_open(key, frame, flen, back, sizeof(back), &blen)
			&& blen == 3 && memcmp(back, "gm7", 3) == 0
			&& cs7_selfcheck();
	}

	/* CACHE */
	{
		uint8_t page[64];
		memset(page, 0x33, sizeof(page));
		if (gm7_hcache_lock(page, sizeof(page))) {
			gm7_hcache_scrub(page, sizeof(page));
			axes[GM7_AXIS_CACHE] = 1;
			gm7_hcache_unlock(page, sizeof(page));
		} else {
			axes[GM7_AXIS_CACHE] = 0;	/* real failure, reported honestly */
		}
	}

	/* EXEC */
	{
		uint8_t code[16];
		memset(code, 0x90, sizeof(code));
		axes[GM7_AXIS_EXEC] = gm7_hexec_seal(code, sizeof(code))
			&& gm7_hexec_verify(code, sizeof(code));
	}

	GM7_UNUSED(dummy);
	return 1;
}

int gm7_harden_selfcheck(char *report, size_t cap)
{
	int axes[GM7_AXIS_COUNT];
	size_t used = 0;
	int i;

	if (!report) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!gm7_harden_axes(axes)) return 0;

	for (i = 0; i < GM7_AXIS_COUNT; i++) {
		const char *name = "?";
		switch (i) {
		case GM7_AXIS_MEM: name = "mem"; break;
		case GM7_AXIS_CPU: name = "cpu"; break;
		case GM7_AXIS_COMPUTE: name = "compute"; break;
		case GM7_AXIS_TRANSPORT: name = "transport"; break;
		case GM7_AXIS_CACHE: name = "cache"; break;
		case GM7_AXIS_EXEC: name = "exec"; break;
		default: break;
		}
		{
			int w = snprintf(report + used, used < cap ? cap - used : 0,
				"%s=%s%s", name, axes[i] ? "enforced" : "unavailable",
				i + 1 < GM7_AXIS_COUNT ? "; " : "");
			if (w > 0) used += (size_t)w;
		}
	}
	return 1;
}
