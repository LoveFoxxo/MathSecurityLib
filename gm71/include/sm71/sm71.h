#ifndef SM71_H
#define SM71_H

#include <stddef.h>
#include <stdint.h>
#include <gm71/gm71_platform.h>
#include <gmssl/sm7/sm7_couple.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SM71_DIGEST_SIZE 32u
#define SM71_MAX_LABEL_SIZE 64u
#define SM71_MAX_CONTEXT_SIZE 256u
#define SM71_MAX_OKM_SIZE (255u * SM71_DIGEST_SIZE)

/* Domain-separated SM3-HKDF extract/expand. Returns 1 on success, 0 on error. */
SM71_API int sm71_extract(const uint8_t *salt, size_t salt_len,
    const uint8_t *ikm, size_t ikm_len, uint8_t prk[SM71_DIGEST_SIZE]);

SM71_API int sm71_expand(const uint8_t prk[SM71_DIGEST_SIZE],
    const char *label, size_t label_len,
    const uint8_t *context, size_t context_len,
    uint8_t *okm, size_t okm_len);

typedef struct {
    uint8_t client_key[SM7_COUPLE_KEY_SIZE];
    uint8_t server_key[SM7_COUPLE_KEY_SIZE];
    uint8_t client_nonce[SM7_COUPLE_NONCE_SIZE];
    uint8_t server_nonce[SM7_COUPLE_NONCE_SIZE];
} sm71_session_keys;

/*
 * Derive separated client/server traffic keys and nonces from a 32-byte master
 * secret and an application transcript/fingerprint. This is a key-separation
 * primitive; it is not a complete handshake or authenticated key exchange.
 */
SM71_API int sm71_derive_session(const uint8_t master[SM71_DIGEST_SIZE],
    const uint8_t transcript[SM71_DIGEST_SIZE], sm71_session_keys *keys);

typedef struct {
    SM7_COUPLE_CHANNEL client;
    SM7_COUPLE_CHANNEL server;
} sm71_channel_pair;

SM71_API int sm71_channels_init(sm71_channel_pair *channels,
    const sm71_session_keys *keys);

SM71_API const char *sm71_security_version(void);

#ifdef __cplusplus
}
#endif

#endif /* SM71_H */
