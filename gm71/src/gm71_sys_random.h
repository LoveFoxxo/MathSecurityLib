#ifndef GM71_SYS_RANDOM_H
#define GM71_SYS_RANDOM_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)

#include <windows.h>

/*
 * Dynamic BCrypt binding avoids depending on a relocated Windows SDK's
 * bcrypt.lib. bcrypt.dll is present on supported Windows versions; if it is
 * unavailable we fail closed instead of falling back to a deterministic RNG.
 */
static int gm71_sys_random(void *out, size_t len)
{
    typedef LONG (WINAPI *gm71_bcrypt_gen_random_fn)(
        void *algorithm, unsigned char *buffer,
        unsigned long length, unsigned long flags);

    static const unsigned long use_system_preferred_rng = 0x00000002UL;
    static const size_t max_chunk = 1u << 20;

    HMODULE bcrypt;
    gm71_bcrypt_gen_random_fn generate;
    unsigned char *p = (unsigned char *)out;

    if (out == NULL) {
        return 0;
    }
    if (len == 0u) {
        return 1;
    }

    bcrypt = LoadLibraryA("bcrypt.dll");
    if (bcrypt == NULL) {
        return 0;
    }

    generate = (gm71_bcrypt_gen_random_fn)
        GetProcAddress(bcrypt, "BCryptGenRandom");
    if (generate == NULL) {
        FreeLibrary(bcrypt);
        return 0;
    }

    while (len != 0u) {
        unsigned long chunk = (len > max_chunk)
            ? (unsigned long)max_chunk : (unsigned long)len;
        LONG status = generate(NULL, p, chunk, use_system_preferred_rng);
        if (status != 0) {
            FreeLibrary(bcrypt);
            return 0;
        }
        p += chunk;
        len -= chunk;
    }

    FreeLibrary(bcrypt);
    return 1;
}

#else

#include <errno.h>
#include <fcntl.h>
#include <unistd.h>

static int gm71_sys_random(void *out, size_t len)
{
    int fd;
    unsigned char *p = (unsigned char *)out;

    if (out == NULL) {
        return 0;
    }
    if (len == 0u) {
        return 1;
    }

    fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        return 0;
    }

    while (len != 0u) {
        ssize_t n = read(fd, p, len);
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            close(fd);
            return 0;
        }
        if (n == 0) {
            close(fd);
            return 0;
        }
        p += n;
        len -= (size_t)n;
    }

    close(fd);
    return 1;
}

#endif

#endif /* GM71_SYS_RANDOM_H */
