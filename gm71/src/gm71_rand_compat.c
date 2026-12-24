/*
 * Completes the rand_bytes() ABI declared by legacy gmssl/rand.h but absent
 * from the trimmed GM7 source list. The implementation is an OS CSPRNG
 * bridge; it deliberately does not use rand(), time-seeded PRNG output, or a
 * reproducible test generator.
 */

#include <gmssl/rand.h>
#include "gm71_sys_random.h"

int rand_bytes(uint8_t *buf, size_t buflen)
{
    if (buf == NULL || buflen == 0u || buflen > RAND_BYTES_MAX_SIZE) {
        return 0;
    }
    return gm71_sys_random(buf, buflen);
}
