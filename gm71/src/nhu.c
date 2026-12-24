#include <nhu/nhu.h>

#include <gmssl/gm7_core.h>
#include <gmssl/sm3.h>
#include <gmssl/harden/gm7_harden.h>

#include <string.h>

int nhu_policy_strict(nhu_policy *policy)
{
    if (policy == NULL) {
        gm7_set_errno(GM7_EINVAL);
        return 0;
    }

    policy->epoch = 1;
    policy->min_classical_bits = 128;
    policy->min_quantum_bits = 64;
    policy->max_frame_bytes = NHU_MAX_FRAME_BYTES;
    policy->flags = NHU_REQUIRED_FLAGS;
    return 1;
}

int nhu_policy_validate(const nhu_policy *policy)
{
    if (policy == NULL || policy->epoch == 0u ||
        policy->min_classical_bits < 128u ||
        policy->min_quantum_bits < 64u ||
        policy->max_frame_bytes < 64u ||
        policy->max_frame_bytes > NHU_MAX_FRAME_BYTES ||
        (policy->flags & NHU_REQUIRED_FLAGS) != NHU_REQUIRED_FLAGS) {
        gm7_set_errno(GM7_EINVAL);
        return 0;
    }
    return 1;
}

int nhu_policy_update(nhu_policy *current, const nhu_policy *next)
{
    if (!nhu_policy_validate(current) || !nhu_policy_validate(next)) {
        return 0;
    }
    if (next->epoch <= current->epoch ||
        next->min_classical_bits < current->min_classical_bits ||
        next->min_quantum_bits < current->min_quantum_bits ||
        next->max_frame_bytes > current->max_frame_bytes ||
        (next->flags & current->flags) != current->flags) {
        gm7_set_errno(GM7_ESTATE);
        return 0;
    }

    *current = *next;
    return 1;
}

void nhu_audit_init(nhu_audit_log *log)
{
    if (log == NULL) {
        return;
    }
    memset(log, 0, sizeof(*log));
}

int nhu_audit_record(nhu_audit_log *log, uint32_t type, int reason)
{
    nhu_audit_event *event;

    if (log == NULL || type == 0u) {
        gm7_set_errno(GM7_EINVAL);
        return 0;
    }

    event = &log->events[log->head];
    event->sequence = log->total + 1u;
    event->type = type;
    event->reason = reason;

    log->total++;
    log->head = (uint32_t)(log->total % NHU_AUDIT_CAPACITY);
    return 1;
}

size_t nhu_audit_copy(const nhu_audit_log *log,
    nhu_audit_event *out, size_t out_cap)
{
    size_t count;
    size_t start;
    size_t i;

    if (log == NULL || out == NULL || out_cap == 0u) {
        return 0;
    }

    count = (log->total < NHU_AUDIT_CAPACITY)
        ? (size_t)log->total : NHU_AUDIT_CAPACITY;
    if (out_cap < count) {
        count = out_cap;
    }

    if (log->total <= NHU_AUDIT_CAPACITY) {
        start = 0;
    } else {
        start = log->head;
    }

    for (i = 0; i < count; ++i) {
        size_t index = (start + i) % NHU_AUDIT_CAPACITY;
        out[i] = log->events[index];
    }
    return count;
}

int nhu_constant_time_equal(const void *a, const void *b, size_t n)
{
    if (a == NULL || b == NULL) {
        return n == 0u;
    }
    return gm7_hcpu_ct_eq(a, b, n);
}

void nhu_scrub(void *p, size_t n)
{
    if (p != NULL && n != 0u) {
        gm7_hcpu_scrub(p, n);
    }
}

int nhu_measure(const void *code, size_t n, uint8_t digest[NHU_DIGEST_SIZE])
{
    SM3_CTX ctx;

    if (digest == NULL || (code == NULL && n != 0u)) {
        gm7_set_errno(GM7_EINVAL);
        return 0;
    }

    sm3_init(&ctx);
    if (n != 0u) {
        sm3_update(&ctx, (const uint8_t *)code, n);
    }
    sm3_finish(&ctx, digest);
    return 1;
}

int nhu_frame_seal(const nhu_policy *policy, const uint8_t key[32],
    uint64_t sequence, const uint8_t *in, size_t in_len,
    uint8_t *out, size_t out_cap, size_t *out_len)
{
    if (!nhu_policy_validate(policy) || key == NULL || out == NULL ||
        out_len == NULL || (in == NULL && in_len != 0u) ||
        in_len > policy->max_frame_bytes) {
        gm7_set_errno(GM7_EINVAL);
        return 0;
    }

    return gm7_htrans_seal(key, sequence, in, in_len,
        out, out_cap, out_len);
}

int nhu_frame_open(const nhu_policy *policy, const uint8_t key[32],
    const uint8_t *in, size_t in_len,
    uint8_t *out, size_t out_cap, size_t *out_len)
{
    if (!nhu_policy_validate(policy) || key == NULL || in == NULL ||
        out == NULL || out_len == NULL ||
        in_len > policy->max_frame_bytes + 64u) {
        gm7_set_errno(GM7_EINVAL);
        return 0;
    }

    return gm7_htrans_open(key, in, in_len, out, out_cap, out_len);
}

const char *nhu_version(void)
{
    return "NHU-1.0.0";
}
