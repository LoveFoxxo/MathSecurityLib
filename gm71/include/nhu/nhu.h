#ifndef NHU_H
#define NHU_H

#include <stddef.h>
#include <stdint.h>
#include <gm71/gm71_platform.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NHU_DIGEST_SIZE 32u
#define NHU_AUDIT_CAPACITY 64u
#define NHU_MAX_FRAME_BYTES 4096u

#define NHU_F_CONSTANT_TIME      (1u << 0)
#define NHU_F_REPLAY_PROTECTION  (1u << 1)
#define NHU_F_MEMORY_SCRUB       (1u << 2)
#define NHU_F_MODULE_MEASURE     (1u << 3)
#define NHU_F_ABI_ISOLATION      (1u << 4)
#define NHU_F_SYMBOL_HIDDEN      (1u << 5)
#define NHU_F_AUDIT_REQUIRED     (1u << 6)
#define NHU_F_STATE_MACHINE      (1u << 7)
#define NHU_F_RUNTIME_GUARD      (1u << 8)
#define NHU_REQUIRED_FLAGS      0x1ffu

typedef struct {
    uint32_t epoch;
    uint32_t min_classical_bits;
    uint32_t min_quantum_bits;
    uint32_t max_frame_bytes;
    uint32_t flags;
} nhu_policy;

NHU_API int nhu_policy_strict(nhu_policy *policy);
NHU_API int nhu_policy_validate(const nhu_policy *policy);

/* Monotonic security update: epoch must increase, floors cannot fall, required
 * protections cannot be disabled. Returns 0 and sets GM7 error on downgrade. */
NHU_API int nhu_policy_update(nhu_policy *current, const nhu_policy *next);

typedef enum {
    NHU_EVT_POLICY_DENIED = 1,
    NHU_EVT_FRAME_REJECTED = 2,
    NHU_EVT_REPLAY = 3,
    NHU_EVT_INTEGRITY_FAILURE = 4,
    NHU_EVT_ABI_VIOLATION = 5,
    NHU_EVT_RUNTIME_FAULT = 6
} nhu_event_type;

typedef struct {
    uint64_t sequence;
    uint32_t type;
    int reason;
} nhu_audit_event;

typedef struct {
    nhu_audit_event events[NHU_AUDIT_CAPACITY];
    uint64_t total;
    uint32_t head;
} nhu_audit_log;

NHU_API void nhu_audit_init(nhu_audit_log *log);
NHU_API int nhu_audit_record(nhu_audit_log *log, uint32_t type, int reason);
NHU_API size_t nhu_audit_copy(const nhu_audit_log *log,
    nhu_audit_event *out, size_t out_cap);

NHU_API int nhu_constant_time_equal(const void *a, const void *b, size_t n);
NHU_API void nhu_scrub(void *p, size_t n);
NHU_API int nhu_measure(const void *code, size_t n, uint8_t digest[NHU_DIGEST_SIZE]);

/* Fail-closed OS CSPRNG bridge; no deterministic fallback. */
NHU_API int nhu_random_bytes(uint8_t *out, size_t len);
NHU_API int nhu_random_key(uint8_t key[NHU_DIGEST_SIZE]);

/* Frame seal/open bound to a validated policy. Sequence is caller-managed and
 * must strictly increase for the same process-side receiver. */
NHU_API int nhu_frame_seal(const nhu_policy *policy, const uint8_t key[32],
    uint64_t sequence, const uint8_t *in, size_t in_len,
    uint8_t *out, size_t out_cap, size_t *out_len);

NHU_API int nhu_frame_open(const nhu_policy *policy, const uint8_t key[32],
    const uint8_t *in, size_t in_len,
    uint8_t *out, size_t out_cap, size_t *out_len);

NHU_API const char *nhu_version(void);

#ifdef __cplusplus
}
#endif

#endif /* NHU_H */
