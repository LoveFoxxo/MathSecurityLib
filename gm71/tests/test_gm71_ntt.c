#include <gm71/math/gm71_ntt.h>
#include <gmssl/gm7_core.h>

#include <stdio.h>
#include <string.h>

static int check_poly_mul(void)
{
    const uint32_t a[2] = {1u, 2u};
    const uint32_t b[2] = {3u, 4u};
    const uint32_t expected[3] = {3u, 10u, 8u};
    uint32_t out[3] = {0};

    if (!gm71_poly_mul_ntt(out, sizeof(out) / sizeof(out[0]),
            a, 2, b, 2)) {
        printf("NTT multiply failed: %s\n", gm7_strerror(gm7_errno()));
        return 1;
    }
    if (memcmp(out, expected, sizeof(expected)) != 0) {
        printf("NTT mismatch: %u %u %u\n", out[0], out[1], out[2]);
        return 1;
    }
    return 0;
}

static int check_rejects_bad_input(void)
{
    uint32_t out[4] = {0};
    const uint32_t a[1] = {1u};

    gm7_errno_reset();
    if (gm71_poly_mul_ntt(out, 1, NULL, 0, a, 1)) {
        return 1;
    }
    if (gm7_errno() != GM7_EINVAL) {
        return 1;
    }
    return 0;
}

int main(void)
{
    if (check_poly_mul() || check_rejects_bad_input()) {
        return 1;
    }
    printf("%s OK\n", gm71_math_version());
    return 0;
}
