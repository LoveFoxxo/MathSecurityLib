#include <sm71/sm71.h>
#include <gmssl/gm7_core.h>

#include <stdio.h>
#include <string.h>

int main(void)
{
    uint8_t master[32];
    uint8_t transcript[32];
    sm71_session_keys k1, k2;
    sm71_channel_pair channels;
    uint8_t tag[SM7_COUPLE_TAG_SIZE];
    static const uint8_t message[] = "SM7.1 key separation test";
    int separated = 0;

    memset(master, 0x11, sizeof(master));
    memset(transcript, 0x22, sizeof(transcript));

    if (!sm71_derive_session(master, transcript, &k1) ||
        !sm71_derive_session(master, transcript, &k2)) {
        printf("derive failed: %s\n", gm7_strerror(gm7_errno()));
        return 1;
    }
    if (memcmp(&k1, &k2, sizeof(k1)) != 0) {
        printf("deterministic derivation mismatch\n");
        return 1;
    }
    if (memcmp(k1.client_key, k1.server_key, SM7_COUPLE_KEY_SIZE) == 0 ||
        memcmp(k1.client_nonce, k1.server_nonce, SM7_COUPLE_NONCE_SIZE) == 0) {
        printf("client/server keys were not separated\n");
        return 1;
    }
    if (!sm71_channels_init(&channels, &k1)) {
        printf("channel init failed\n");
        return 1;
    }
    if (!sm7_couple_separated(&channels.client, &channels.server, &separated) ||
        !separated) {
        printf("channels not separated\n");
        return 1;
    }
    if (!sm7_couple_seal(&channels.client, 1, message, sizeof(message) - 1, tag) ||
        !sm7_couple_verify(&channels.client, 1, message, sizeof(message) - 1, tag)) {
        printf("client seal/verify failed\n");
        return 1;
    }
    if (sm7_couple_verify(&channels.server, 1, message, sizeof(message) - 1, tag)) {
        printf("server accepted a client-only tag\n");
        return 1;
    }

    printf("%s OK\n", sm71_security_version());
    return 0;
}
