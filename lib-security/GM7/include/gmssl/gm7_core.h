/*
 *  GM7 core: shared error domain for the next-generation modules.
 *
 *  Contract: this header is ADDITIVE. It does not touch, rename or re-export
 *  any 国密/GmSSL symbol, so the existing ABI of <gmssl/*.h> stays byte-for-byte
 *  compatible. New modules return 1 on success / 0 on failure (GmSSL house
 *  style) and publish the precise reason through gm7_errno().
 */

#ifndef GM7_CORE_H
#define GM7_CORE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif


#define GM7_OK			0
#define GM7_EINVAL		1
#define GM7_ERANGE		2
#define GM7_EOVERFLOW	3
#define GM7_EAUTH		4
#define GM7_ESTATE		5
#define GM7_ENOMEM		6
#define GM7_ENOTSUP		7
#define GM7_ETAMPER		8

#define GM7_ARRAY_SIZE(a)	(sizeof(a) / sizeof((a)[0]))
#define GM7_UNUSED(x)		((void)(x))

/* Compile-time assertion usable at file scope in C99. */
#define GM7_CT_ASSERT(name, cond)	typedef char gm7_ct_assert_##name[(cond) ? 1 : -1]


int gm7_errno(void);
void gm7_set_errno(int err);
void gm7_errno_reset(void);
const char *gm7_strerror(int err);
const char *gm7_core_version(void);


#ifdef __cplusplus
}
#endif
#endif
