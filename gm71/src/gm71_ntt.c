#include <gm71/math/gm71_ntt.h>
#include <gmssl/gm7_core.h>

#include <stdlib.h>
#include <string.h>

static uint32_t mod_pow(uint32_t base, uint32_t exp)
{
    uint64_t result = 1;
    uint64_t b = base;

    while (exp != 0) {
        if (exp & 1u) {
            result = (result * b) % GM71_NTT_MOD;
        }
        b = (b * b) % GM71_NTT_MOD;
        exp >>= 1;
    }
    return (uint32_t)result;
}

static int is_power_of_two(uint32_t n)
{
    return n != 0 && (n & (n - 1u)) == 0;
}

int gm71_ntt_init(gm71_ntt_ctx *ctx, uint32_t n)
{
    if (ctx == NULL || !is_power_of_two(n) || n > GM71_NTT_MAX_N) {
        gm7_set_errno(GM7_EINVAL);
        return 0;
    }

    /* MOD - 1 = 119 * 2^23, so every supported power-of-two root exists. */
    if (((GM71_NTT_MOD - 1u) % n) != 0u) {
        gm7_set_errno(GM7_ERANGE);
        return 0;
    }

    ctx->n = n;
    ctx->inv_n = mod_pow(n, GM71_NTT_MOD - 2u);
    return 1;
}

static int transform(const gm71_ntt_ctx *ctx, uint32_t *a, int inverse)
{
    uint32_t n;
    uint32_t len;
    uint32_t i;

    if (ctx == NULL || a == NULL || ctx->n == 0u) {
        gm7_set_errno(GM7_EINVAL);
        return 0;
    }
    n = ctx->n;

    {
        uint32_t j = 0;
        for (i = 1; i < n; ++i) {
            uint32_t bit = n >> 1;
            while (j & bit) {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if (i < j) {
                uint32_t tmp = a[i];
                a[i] = a[j];
                a[j] = tmp;
            }
        }
    }

    for (len = 2; len <= n; len <<= 1) {
        uint32_t wlen = mod_pow(GM71_NTT_ROOT, (GM71_NTT_MOD - 1u) / len);
        uint32_t half = len >> 1;
        uint32_t start;

        if (inverse) {
            wlen = mod_pow(wlen, GM71_NTT_MOD - 2u);
        }

        for (start = 0; start < n; start += len) {
            uint64_t w = 1;
            uint32_t j;
            for (j = 0; j < half; ++j) {
                uint32_t u = a[start + j];
                uint32_t v = (uint32_t)((uint64_t)a[start + j + half] * w
                    % GM71_NTT_MOD);
                uint32_t sum = u + v;
                uint32_t diff;

                if (sum >= GM71_NTT_MOD) {
                    sum -= GM71_NTT_MOD;
                }
                diff = (u >= v) ? (u - v)
                    : (u + GM71_NTT_MOD - v);

                a[start + j] = sum;
                a[start + j + half] = diff;
                w = (w * wlen) % GM71_NTT_MOD;
            }
        }

        if (len == n) {
            break;
        }
    }

    if (inverse) {
        uint64_t inv = ctx->inv_n;
        for (i = 0; i < n; ++i) {
            a[i] = (uint32_t)((uint64_t)a[i] * inv % GM71_NTT_MOD);
        }
    }
    return 1;
}

int gm71_ntt_forward(const gm71_ntt_ctx *ctx, uint32_t *a)
{
    return transform(ctx, a, 0);
}

int gm71_ntt_inverse(const gm71_ntt_ctx *ctx, uint32_t *a)
{
    return transform(ctx, a, 1);
}

static uint32_t next_power_of_two(size_t value)
{
    uint32_t n = 1;
    while ((size_t)n < value) {
        if (n > (GM71_NTT_MAX_N >> 1)) {
            return 0;
        }
        n <<= 1;
    }
    return n;
}

int gm71_poly_mul_ntt(uint32_t *out, size_t out_cap,
    const uint32_t *a, size_t an,
    const uint32_t *b, size_t bn)
{
    gm71_ntt_ctx ctx;
    uint32_t *fa = NULL;
    uint32_t *fb = NULL;
    size_t need;
    uint32_t n;
    size_t i;
    int ok = 0;

    if (out == NULL || a == NULL || b == NULL || an == 0u || bn == 0u) {
        gm7_set_errno(GM7_EINVAL);
        return 0;
    }
    if (an > GM71_NTT_MAX_N || bn > GM71_NTT_MAX_N || an > out_cap) {
        gm7_set_errno(GM7_ERANGE);
        return 0;
    }
    if (an - 1u > SIZE_MAX - bn) {
        gm7_set_errno(GM7_EOVERFLOW);
        return 0;
    }

    need = an + bn - 1u;
    if (out_cap < need) {
        gm7_set_errno(GM7_ERANGE);
        return 0;
    }

    n = next_power_of_two(need);
    if (n == 0u || !gm71_ntt_init(&ctx, n)) {
        return 0;
    }

    fa = (uint32_t *)calloc(n, sizeof(uint32_t));
    fb = (uint32_t *)calloc(n, sizeof(uint32_t));
    if (fa == NULL || fb == NULL) {
        gm7_set_errno(GM7_ENOMEM);
        goto cleanup;
    }

    for (i = 0; i < an; ++i) {
        fa[i] = a[i] % GM71_NTT_MOD;
    }
    for (i = 0; i < bn; ++i) {
        fb[i] = b[i] % GM71_NTT_MOD;
    }

    if (!gm71_ntt_forward(&ctx, fa) || !gm71_ntt_forward(&ctx, fb)) {
        goto cleanup;
    }
    for (i = 0; i < n; ++i) {
        fa[i] = (uint32_t)((uint64_t)fa[i] * fb[i] % GM71_NTT_MOD);
    }
    if (!gm71_ntt_inverse(&ctx, fa)) {
        goto cleanup;
    }

    memcpy(out, fa, need * sizeof(uint32_t));
    ok = 1;

cleanup:
    free(fa);
    free(fb);
    return ok;
}
