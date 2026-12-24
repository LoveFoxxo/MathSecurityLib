#include <nhu/nhu.h>

#include <gmssl/gm7_core.h>

#include "gm71_sys_random.h"

int nhu_random_bytes(uint8_t *out, size_t len)
{
    if (out == NULL || len == 0u) {
        gm7_set_errno(GM7_EINVAL);
        return 0;
    }
    if (!gm71_sys_random(out, len)) {
        gm7_set_errno(GM7_ENOTSUP);
        return 0;
    }
    return 1;
}

int nhu_random_key(uint8_t key[NHU_DIGEST_SIZE])
{
    if (key == NULL) {
        gm7_set_errno(GM7_EINVAL);
        return 0;
    }
    return nhu_random_bytes(key, NHU_DIGEST_SIZE);
}
