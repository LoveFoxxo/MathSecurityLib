#include <sm71/sm71.h>

#include <gmssl/gm7_core.h>
#include <gmssl/sm3.h>

#include <string.h>

#define SM71_SM3_BLOCK_SIZE 64u

typedef struct {
    SM3_CTX inner;
    SM3_CTX outer;
} sm71_hmac_ctx;

static void hmac_init(sm71_hmac_ctx *ctx, const uint8_t *key, size_t key_len)
{
    uint8_t normalized[SM71_SM3_BLOCK_SIZE];
    uint8_t ipad[SM71_SM3_BLOCK_SIZE];
    uint8_t opad[SM71_SM3_BLOCK_SIZE];
    uint8_t digest[SM71_DIGEST_SIZE];
    size_t i;

    memset(normalized, 0, sizeof(normalized));
    if (key_len > SM71_SM3_BLOCK_SIZE) {
        sm3_init(&ctx->inner);
        sm3_update(&ctx->inner, key, key_len);
        sm3_finish(&ctx->inner, digest);
        memcpy(normalized, digest, sizeof(digest));
    } else if (key_len != 0u) {
        memcpy(normalized, key, key_len);
    }

    for (i = 0; i < SM71_SM3_BLOCK_SIZE; ++i) {
        ipad[i] = (uint8_t)(normalized[i] ^ 0x36u);
        opad[i] = (uint8_t)(normalized[i] ^ 0x5cu);
    }

    sm3_init(&ctx->inner);
    sm3_update(&ctx->inner, ipad, sizeof(ipad));
    sm3_init(&ctx->outer);
    sm3_update(&ctx->outer, opad, sizeof(opad));

    memset(normalized, 0, sizeof(normalized));
    memset(ipad, 0, sizeof(ipad));
    memset(opad, 0, sizeof(opad));
    memset(digest, 0, sizeof(digest));
}

static void hmac_update(sm71_hmac_ctx *ctx, const uint8_t *data, size_t len)
{
    if (len != 0u) {
        sm3_update(&ctx->inner, data, len);
    }
}

static void hmac_finish(sm71_hmac_ctx *ctx, uint8_t out[SM71_DIGEST_SIZE])
{
    uint8_t inner_digest[SM71_DIGEST_SIZE];

    sm3_finish(&ctx->inner, inner_digest);
    sm3_update(&ctx->outer, inner_digest, sizeof(inner_digest));
    sm3_finish(&ctx->outer, out);

    memset(inner_digest, 0, sizeof(inner_digest));
    memset(ctx, 0, sizeof(*ctx));
}

static int hmac_oneshot(const uint8_t *key, size_t key_len,
    const uint8_t *data, size_t data_len, uint8_t out[SM71_DIGEST_SIZE])
{
    sm71_hmac_ctx ctx;

    if (out == NULL || (key == NULL && key_len != 0u) ||
        (data == NULL && data_len != 0u)) {
        gm7_set_errno(GM7_EINVAL);
        return 0;
    }

    hmac_init(&ctx, key, key_len);
    hmac_update(&ctx, data, data_len);
    hmac_finish(&ctx, out);
    return 1;
}

int sm71_extract(const uint8_t *salt, size_t salt_len,
    const uint8_t *ikm, size_t ikm_len, uint8_t prk[SM71_DIGEST_SIZE])
{
    static const uint8_t zero_salt[SM71_DIGEST_SIZE] = {0};

    if (prk == NULL || (ikm == NULL && ikm_len != 0u)) {
        gm7_set_errno(GM7_EINVAL);
        return 0;
    }
    if (salt_len == 0u) {
        salt = zero_salt;
        salt_len = sizeof(zero_salt);
    }
    return hmac_oneshot(salt, salt_len, ikm, ikm_len, prk);
}

int sm71_expand(const uint8_t prk[SM71_DIGEST_SIZE],
    const char *label, size_t label_len,
    const uint8_t *context, size_t context_len,
    uint8_t *okm, size_t okm_len)
{
    uint8_t previous[SM71_DIGEST_SIZE];
    size_t produced = 0;
    uint8_t counter;

    if (prk == NULL || okm == NULL || okm_len == 0u ||
        okm_len > SM71_MAX_OKM_SIZE ||
        label_len > SM71_MAX_LABEL_SIZE ||
        context_len > SM71_MAX_CONTEXT_SIZE ||
        (label == NULL && label_len != 0u) ||
        (context == NULL && context_len != 0u)) {
        gm7_set_errno(GM7_EINVAL);
        return 0;
    }

    memset(previous, 0, sizeof(previous));
    for (counter = 1; produced < okm_len; ++counter) {
        sm71_hmac_ctx ctx;
        uint8_t block[SM71_DIGEST_SIZE];
        size_t take = okm_len - produced;

        if (counter == 0u) {
            gm7_set_errno(GM7_ERANGE);
            memset(previous, 0, sizeof(previous));
            return 0;
        }

        hmac_init(&ctx, prk, SM71_DIGEST_SIZE);
        hmac_update(&ctx, previous, SM71_DIGEST_SIZE);
        hmac_update(&ctx, (const uint8_t *)label, label_len);
        hmac_update(&ctx, context, context_len);
        hmac_update(&ctx, &counter, sizeof(counter));
        hmac_finish(&ctx, block);

        if (take > SM71_DIGEST_SIZE) {
            take = SM71_DIGEST_SIZE;
        }
        memcpy(okm + produced, block, take);
        produced += take;
        memcpy(previous, block, SM71_DIGEST_SIZE);
        memset(block, 0, sizeof(block));
    }

    memset(previous, 0, sizeof(previous));
    return 1;
}

int sm71_derive_session(const uint8_t master[SM71_DIGEST_SIZE],
    const uint8_t transcript[SM71_DIGEST_SIZE], sm71_session_keys *keys)
{
    static const char info[] = "SM7.1/session/v1/client-key+server-key+nonces";
    uint8_t prk[SM71_DIGEST_SIZE];
    uint8_t okm[96];
    int ok;

    if (master == NULL || transcript == NULL || keys == NULL) {
        gm7_set_errno(GM7_EINVAL);
        return 0;
    }

    if (!sm71_extract(transcript, SM71_DIGEST_SIZE,
            master, SM71_DIGEST_SIZE, prk)) {
        return 0;
    }

    ok = sm71_expand(prk, info, sizeof(info) - 1u,
        transcript, SM71_DIGEST_SIZE, okm, sizeof(okm));
    if (ok) {
        memcpy(keys->client_key, okm + 0, SM7_COUPLE_KEY_SIZE);
        memcpy(keys->server_key, okm + 32, SM7_COUPLE_KEY_SIZE);
        memcpy(keys->client_nonce, okm + 64, SM7_COUPLE_NONCE_SIZE);
        memcpy(keys->server_nonce, okm + 80, SM7_COUPLE_NONCE_SIZE);
    }

    memset(prk, 0, sizeof(prk));
    memset(okm, 0, sizeof(okm));
    return ok;
}

int sm71_channels_init(sm71_channel_pair *channels,
    const sm71_session_keys *keys)
{
    if (channels == NULL || keys == NULL) {
        gm7_set_errno(GM7_EINVAL);
        return 0;
    }

    if (!sm7_couple_channel_init(&channels->client,
            keys->client_key, keys->client_nonce) ||
        !sm7_couple_channel_init(&channels->server,
            keys->server_key, keys->server_nonce)) {
        return 0;
    }
    return 1;
}

const char *sm71_security_version(void)
{
    return "SM7.1-security-1.0.0";
}
