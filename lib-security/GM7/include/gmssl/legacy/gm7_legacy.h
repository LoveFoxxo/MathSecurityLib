/*
 *  gmssl/legacy/gm7_legacy.h -- retirement bookkeeping for the old algorithms.
 *
 *  The old algorithms are not deleted and not renamed: their headers, structs
 *  and exported symbols stay exactly where they are, because that is what
 *  "鍥藉瘑/鍟嗗瘑 ABI 涓€鑷? means.  What this header adds is a *status*: which
 *  algorithms are frozen, which are deprecated, and which new module is
 *  responsible for hardening them.
 *
 *  Deprecation is opt-in at compile time (define GM7_LEGACY_DEPRECATION_
 *  WARNINGS) so that existing consumers keep building clean.
 */

#ifndef GM7_LEGACY_H
#define GM7_LEGACY_H

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif


#define GM7_LEGACY_ABI_EPOCH	1

#if defined(GM7_LEGACY_DEPRECATION_WARNINGS)
#  if defined(_MSC_VER)
#    define GM7_LEGACY_DEPRECATED(msg) __declspec(deprecated(msg))
#  else
#    define GM7_LEGACY_DEPRECATED(msg) __attribute__((deprecated(msg)))
#  endif
#else
#  define GM7_LEGACY_DEPRECATED(msg)
#endif

typedef struct {
	const char *name;	/* "sm4" */
	const char *status;	/* "frozen" | "deprecated" */
	const char *successor;	/* header of the module that hardens it */
} GM7_LEGACY_ENTRY;

/* accessors, not data symbols: the DLL exports functions only */
const GM7_LEGACY_ENTRY *gm7_legacy_entry(size_t index);
size_t gm7_legacy_count(void);

const GM7_LEGACY_ENTRY *gm7_legacy_lookup(const char *name);
int gm7_legacy_is_frozen(const char *name);


#ifdef __cplusplus
}
#endif
#endif
