/*
 *  gmssl/legacy/gm7_abi_frozen.h -- frozen ABI baseline (x86-64 / LLP64).
 *
 *  These numbers were measured once, on a real build, and then frozen on
 *  purpose.  A test suite compares them against the live headers on every run:
 *
 *      if sizeof(SM4_GCM_CTX) ever changes, the build fails, not the customer.
 *
 *  Re-freezing requires bumping GM7_LEGACY_ABI_EPOCH and writing down why.
 *  Measurement host: MSVC 19.52 x64, /MD, default packing.
 */

#ifndef GM7_ABI_FROZEN_H
#define GM7_ABI_FROZEN_H

#define GM7_ABI_POINTER_SIZE			8

#define GM7_ABI_SIZE_SM3_CTX			112
#define GM7_ABI_OFF_SM3_CTX_digest		0
#define GM7_ABI_OFF_SM3_CTX_nblocks		32
#define GM7_ABI_OFF_SM3_CTX_num			104
#define GM7_ABI_SIZE_SM3_HMAC_CTX		176

#define GM7_ABI_SIZE_SM4_KEY			128
#define GM7_ABI_OFF_SM4_KEY_rk			0
#define GM7_ABI_SIZE_SM4_CBC_CTX		168
#define GM7_ABI_OFF_SM4_CBC_CTX_iv		128
#define GM7_ABI_OFF_SM4_CBC_CTX_block_nbytes	160
#define GM7_ABI_SIZE_SM4_CTR_CTX		168
#define GM7_ABI_SIZE_SM4_GCM_CTX		296
#define GM7_ABI_OFF_SM4_GCM_CTX_Y		240
#define GM7_ABI_OFF_SM4_GCM_CTX_encedlen	288

#define GM7_ABI_SIZE_SM2_KEY			128
#define GM7_ABI_OFF_SM2_KEY_public_key		0
#define GM7_ABI_OFF_SM2_KEY_private_key		96
#define GM7_ABI_SIZE_SM2_SIGNATURE		64

#define GM7_ABI_SIZE_GM7_BIGNUM			528
#define GM7_ABI_OFF_GM7_BIGNUM_limb		16
#define GM7_ABI_SIZE_GM7_PQ_LATTICE		520
#define GM7_ABI_SIZE_GM7_BOX_MAT		64
#define GM7_ABI_SIZE_GM7_BOX			256
#define GM7_ABI_SIZE_GM7_BAYES_POST		48

#endif
