#include <nhu/nhu.h>
#include <gmssl/gm7_core.h>
#include <gmssl/rand.h>

#include <stdio.h>
#include <string.h>

static int test_policy_monotonic(void)
{
    nhu_policy a, b;

    if (!nhu_policy_strict(&a)) {
        return 1;
    }

    b = a;
    b.epoch++;
    if (!nhu_policy_update(&a, &b)) {
        printf("valid policy update rejected: %s\n", gm7_strerror(gm7_errno()));
        return 1;
    }

    b.epoch++;
    b.min_classical_bits = 64;
    if (nhu_policy_update(&a, &b)) {
        printf("weakening classical floor was accepted\n");
        return 1;
    }

    b = a;
    b.epoch++;
    b.flags &= ~NHU_F_REPLAY_PROTECTION;
    if (nhu_policy_update(&a, &b)) {
        printf("disabling replay protection was accepted\n");
        return 1;
    }
    return 0;
}

static int test_audit_ring(void)
{
    nhu_audit_log log;
    nhu_audit_event events[NHU_AUDIT_CAPACITY];
    size_t count;
    int i;

    nhu_audit_init(&log);
    for (i = 0; i < NHU_AUDIT_CAPACITY + 6; ++i) {
        if (!nhu_audit_record(&log, NHU_EVT_FRAME_REJECTED, GM7_EAUTH)) {
            return 1;
        }
    }

    count = nhu_audit_copy(&log, events, NHU_AUDIT_CAPACITY);
    if (count != NHU_AUDIT_CAPACITY || events[0].sequence != 7u ||
        events[NHU_AUDIT_CAPACITY - 1].sequence == 0u) {
        printf("audit ring ordering/count failed\n");
        return 1;
    }
    return 0;
}

static int test_frame_and_measure(void)
{
    static const uint8_t key[32] = {0x42};
    static const uint8_t message[] = "NHU authenticated frame";
    static const uint8_t expected_sm3_abc[32] = {
        0x66,0xc7,0xf0,0xf4,0x62,0xee,0xed,0xd9,
        0xd1,0xf2,0xd4,0x6b,0xdc,0x10,0xe4,0xe2,
        0x41,0x67,0xc4,0x87,0x5c,0xf2,0xf7,0xa2,
        0x29,0x7d,0xa0,0x2b,0x8f,0x4b,0xa8,0xe0
    };
    nhu_policy policy;
    uint8_t frame[sizeof(message) + 128];
    uint8_t plain[sizeof(message) + 16];
    uint8_t digest[32];
    size_t frame_len = 0;
    size_t plain_len = 0;

    if (!nhu_policy_strict(&policy)) {
        return 1;
    }
    if (!nhu_measure("abc", 3, digest) ||
        memcmp(digest, expected_sm3_abc, 32) != 0) {
        printf("SM3 known-answer measurement failed\n");
        return 1;
    }
    if (!nhu_frame_seal(&policy, key, 5001, message, sizeof(message) - 1,
            frame, sizeof(frame), &frame_len)) {
        printf("frame seal failed: %s\n", gm7_strerror(gm7_errno()));
        return 1;
    }
    if (!nhu_frame_open(&policy, key, frame, frame_len,
            plain, sizeof(plain), &plain_len) ||
        plain_len != sizeof(message) - 1 ||
        memcmp(plain, message, plain_len) != 0) {
        printf("frame open failed: %s\n", gm7_strerror(gm7_errno()));
        return 1;
    }

    frame[frame_len - 1] ^= 0x01;
    if (nhu_frame_open(&policy, key, frame, frame_len,
            plain, sizeof(plain), &plain_len)) {
        printf("tampered frame accepted\n");
        return 1;
    }
    return 0;
}

static int test_csprng_bridge(void)
{
    uint8_t a[32], b[32], legacy[32];

    if (!nhu_random_key(a) || !nhu_random_key(b)) {
        printf("NHU CSPRNG failed\n");
        return 1;
    }
    if (memcmp(a, b, sizeof(a)) == 0) {
        printf("CSPRNG returned repeated 256-bit blocks\n");
        return 1;
    }
    if (!rand_bytes(legacy, sizeof(legacy))) {
        printf("legacy rand_bytes bridge failed\n");
        return 1;
    }
    if (!nhu_random_bytes(NULL, 1)) {
        gm7_errno_reset();
    }
    return 0;
}

int main(void)
{
    if (test_policy_monotonic() || test_audit_ring() ||
        test_frame_and_measure() || test_csprng_bridge()) {
        return 1;
    }
    printf("%s OK\n", nhu_version());
    return 0;
}
