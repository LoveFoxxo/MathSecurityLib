/*
 *  gmssl/sm7/sm7.h -- SM7 additive layer: version and shared contract.
 *
 *  Contract (same rules as GM7): ADDITIVE. No 国密/GmSSL symbol is touched,
 *  renamed or re-exported. SM7 routines return 1 on success / 0 on failure
 *  (GmSSL house style) and publish the precise reason through gm7_errno().
 *
 *  Honesty notes:
 *    - this is NOT a published commercial-cipher block, and no standard OID,
 *      parameter set or interop vector is claimed here;
 *    - the eight sm7_* modules are audit/hardening substrates built on exact
 *      classical arithmetic. They are not a new cryptosystem and do not
 *      constitute a post-quantum security proof;
 *    - every invariant exposed here is machine-checkable by tests/vectors.
 */

#ifndef SM7_H
#define SM7_H

#include <gmssl/gm7_core.h>

#ifdef __cplusplus
extern "C" {
#endif

const char *sm7_version(void);

#ifdef __cplusplus
}
#endif
#endif
