/*
 *  gmssl/sm7/sm7_abi.h -- frozen layout baseline for the SM7 additive layer.
 *
 *  These numbers were measured once (MSVC x64, default packing) and are
 *  checked by tests/gtest/sm7_abi.cpp on every run. A layout drift fails the
 *  build test first. Re-freezing requires a deliberate record of why.
 *
 *  Only SM7-owned structs live here; legacy frozen constants stay in
 *  legacy/gm7_abi_frozen.h and are not rewritten.
 */

#ifndef SM7_ABI_H
#define SM7_ABI_H

#define SM7_ABI_SIZE_SM7_PERM_STATE	16
#define SM7_ABI_OFF_SM7_PERM_STATE_state	0
#define SM7_ABI_OFF_SM7_PERM_STATE_seq	8

#define SM7_ABI_SIZE_SM7_OPS_SHARD	16
#define SM7_ABI_OFF_SM7_OPS_SHARD_start	0
#define SM7_ABI_OFF_SM7_OPS_SHARD_count	8

#define SM7_ABI_SIZE_SM7_CPX		16
#define SM7_ABI_OFF_SM7_CPX_re		0
#define SM7_ABI_OFF_SM7_CPX_im		8

#define SM7_ABI_SIZE_SM7_COUPLE_CHANNEL	48
#define SM7_ABI_OFF_SM7_COUPLE_CHANNEL_key	0
#define SM7_ABI_OFF_SM7_COUPLE_CHANNEL_nonce	32

#define SM7_ABI_SIZE_SM7_POLY		36
#define SM7_ABI_OFF_SM7_POLY_deg	0

#define SM7_ABI_SIZE_SM7_TENSOR		296
#define SM7_ABI_OFF_SM7_TENSOR_box		0
#define SM7_ABI_OFF_SM7_TENSOR_digest	256
#define SM7_ABI_OFF_SM7_TENSOR_refreshes	288

#endif
