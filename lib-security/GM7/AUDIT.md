# GM7 接口审计报告（自动生成）

由 `tools/audit_api.py` 扫描 `include/gmssl/**.h` 与 `src/**.c` 生成。它回答的是**声明与实现的差集**，不是代码质量评分；一个头文件在这里「0%」意味着调用方编得过、链接不上。

复现：`py -3 tools/audit_api.py --md AUDIT.md`

## 总量

| 指标 | 数量 |
| --- | --- |
| 头文件中声明的函数（去重） | 2367 |
| 源文件中定义的函数（去重） | 601 |
| 声明且已实现 | 452 |
| 声明但未实现 | 1927 |
| 已实现但头文件未声明（内部符号） | 149 |

## 按来源分组

| 分组 | 声明 | 未实现 | 实现率 |
| --- | ---: | ---: | ---: |
| 上游 GmSSL 头文件 | 2233 | 1927 | 14% |
| GM7 新增模块 | 149 | 0 | 100% |

## 逐头文件缺口（按未实现数量排序）

| 头文件 | 声明 | 未实现 | 实现率 |
| --- | ---: | ---: | ---: |
| `include/gmssl/tls.h` | 449 | 413 | 8% |
| `include/gmssl/x509_ext.h` | 127 | 127 | 0% |
| `include/gmssl/xmss.h` | 96 | 96 | 0% |
| `include/gmssl/x509_cer.h` | 103 | 94 | 9% |
| `include/gmssl/sm9_z256.h` | 145 | 87 | 40% |
| `include/gmssl/secp256r1.h` | 85 | 85 | 0% |
| `include/gmssl/secp384r1.h` | 85 | 85 | 0% |
| `include/gmssl/sm9.h` | 80 | 75 | 6% |
| `include/gmssl/sphincs.h` | 72 | 72 | 0% |
| `include/gmssl/x509_crl.h` | 72 | 72 | 0% |
| `include/gmssl/asn1.h` | 70 | 70 | 0% |
| `include/gmssl/cms.h` | 68 | 68 | 0% |
| `include/gmssl/lms.h` | 62 | 62 | 0% |
| `include/gmssl/kyber.h` | 58 | 58 | 0% |
| `include/gmssl/x509_key.h` | 48 | 45 | 6% |
| `include/gmssl/ocsp.h` | 36 | 36 | 0% |
| `include/gmssl/sm2.h` | 76 | 30 | 61% |
| `include/gmssl/sdf.h` | 29 | 29 | 0% |
| `include/gmssl/sm4.h` | 65 | 29 | 55% |
| `include/gmssl/quic.h` | 28 | 28 | 0% |
| `include/gmssl/skf.h` | 27 | 27 | 0% |
| `include/gmssl/bn.h` | 25 | 25 | 0% |
| `include/gmssl/x509_alg.h` | 20 | 20 | 0% |
| `include/gmssl/pkcs8.h` | 18 | 18 | 0% |
| `include/gmssl/socket.h` | 18 | 18 | 0% |
| `include/gmssl/sha2.h` | 16 | 16 | 0% |
| `include/gmssl/aes.h` | 13 | 13 | 0% |
| `include/gmssl/x509_req.h` | 13 | 13 | 0% |
| `include/gmssl/lms_cl.h` | 11 | 11 | 0% |
| `include/gmssl/base64.h` | 10 | 10 | 0% |
| `include/gmssl/sct.h` | 10 | 10 | 0% |
| `include/gmssl/xmss_cl.h` | 10 | 10 | 0% |
| `include/gmssl/sha3.h` | 9 | 9 | 0% |
| `include/gmssl/error.h` | 7 | 7 | 0% |
| `include/gmssl/sm3.h` | 11 | 7 | 36% |
| `include/gmssl/mem.h` | 5 | 5 | 0% |
| `include/gmssl/block_cipher.h` | 4 | 4 | 0% |
| `include/gmssl/digest.h` | 4 | 4 | 0% |
| `include/gmssl/hkdf.h` | 4 | 4 | 0% |
| `include/gmssl/hmac.h` | 4 | 4 | 0% |
| `include/gmssl/http.h` | 4 | 4 | 0% |
| `include/gmssl/sm4_cl.h` | 4 | 4 | 0% |
| `include/gmssl/ec.h` | 3 | 3 | 0% |
| `include/gmssl/sha1.h` | 3 | 3 | 0% |
| `include/gmssl/sm3_x8_avx2.h` | 3 | 3 | 0% |
| `include/gmssl/sm4_cbc_mac.h` | 3 | 3 | 0% |
| `include/gmssl/file.h` | 2 | 2 | 0% |
| `include/gmssl/pem.h` | 2 | 2 | 0% |
| `include/gmssl/rdrand.h` | 2 | 2 | 0% |
| `include/gmssl/hex.h` | 1 | 1 | 0% |
| `include/gmssl/passwd.h` | 1 | 1 | 0% |
| `include/gmssl/pbkdf2.h` | 1 | 1 | 0% |
| `include/gmssl/rand.h` | 1 | 1 | 0% |
| `include/gmssl/rsa.h` | 1 | 1 | 0% |
| `include/gmssl/asm.h` | 0 | 0 | 100% |
| `include/gmssl/bayes/gm7_bayes.h` | 7 | 0 | 100% |
| `include/gmssl/box/gm7_box.h` | 9 | 0 | 100% |
| `include/gmssl/closesl/cs7_abi.h` | 0 | 0 | 100% |
| `include/gmssl/closesl/cs7_engine.h` | 6 | 0 | 100% |
| `include/gmssl/closesl/cs7_guard.h` | 4 | 0 | 100% |
| `include/gmssl/dylib.h` | 0 | 0 | 100% |
| `include/gmssl/endian.h` | 0 | 0 | 100% |
| `include/gmssl/gf128.h` | 10 | 0 | 100% |
| `include/gmssl/ghash.h` | 4 | 0 | 100% |
| `include/gmssl/gm7_core.h` | 3 | 0 | 100% |
| `include/gmssl/harden/gm7_harden.h` | 27 | 0 | 100% |
| `include/gmssl/hash256.h` | 0 | 0 | 100% |
| `include/gmssl/legacy/gm7_abi_frozen.h` | 0 | 0 | 100% |
| `include/gmssl/legacy/gm7_legacy.h` | 2 | 0 | 100% |
| `include/gmssl/num/gm7_bignum.h` | 22 | 0 | 100% |
| `include/gmssl/num/gm7_litrans.h` | 7 | 0 | 100% |
| `include/gmssl/oid.h` | 0 | 0 | 100% |
| `include/gmssl/pq/gm7_pqrsd.h` | 9 | 0 | 100% |
| `include/gmssl/sm2_z256.h` | 76 | 0 | 100% |
| `include/gmssl/sm7/sm7.h` | 0 | 0 | 100% |
| `include/gmssl/sm7/sm7_abi.h` | 0 | 0 | 100% |
| `include/gmssl/sm7/sm7_brute.h` | 3 | 0 | 100% |
| `include/gmssl/sm7/sm7_couple.h` | 5 | 0 | 100% |
| `include/gmssl/sm7/sm7_cpx.h` | 9 | 0 | 100% |
| `include/gmssl/sm7/sm7_ops.h` | 7 | 0 | 100% |
| `include/gmssl/sm7/sm7_perm.h` | 6 | 0 | 100% |
| `include/gmssl/sm7/sm7_poly.h` | 9 | 0 | 100% |
| `include/gmssl/sm7/sm7_qr.h` | 3 | 0 | 100% |
| `include/gmssl/sm7/sm7_tensor.h` | 6 | 0 | 100% |
| `include/gmssl/topo/gm7_topo.h` | 5 | 0 | 100% |
| `include/gmssl/version.h` | 1 | 0 | 100% |
| `include/gmssl/x509.h` | 0 | 0 | 100% |
| `include/gmssl/zuc.h` | 18 | 0 | 100% |

## 重复声明（同一原型写了两遍）

都是逐字相同的重复，不影响编译，但会让「只改一处」在将来变成 bug。本次审计**不修改**这些上游头文件，以免与上游 diff 纠缠；新增代码一律不得复制这种写法。

- `include/gmssl/sm2_z256.h`：`sm2_z256_point_print`
- `include/gmssl/sm4.h`：`sm4_ctr32_encrypt`, `sm4_ctr_encrypt`
- `include/gmssl/tls.h`：`tls13_add_pre_shared_key`, `tls13_certificate_print`, `tls13_certificate_request_print`, `tls13_certificate_verify_print`, `tls13_ctx_set_psk_key_exchange_modes`, `tls13_derive_secret`, `tls13_enable_pre_shared_key`, `tls13_gcm_decrypt`, `tls13_gcm_encrypt`, `tls13_hkdf_expand_label`, `tls13_hkdf_extract`, `tls13_psk_key_exchange_modes_print`

## 已实现但未声明的内部符号

这些符号是库的隐式 ABI（默认可见性/`WINDOWS_EXPORT_ALL_SYMBOLS` 会把它们导出），不属于公开契约，随时可能消失：

- `abs32`
- `add64`
- `add_small`
- `addp`
- `alg`
- `all_zero`
- `bit_reverse`
- `br3`
- `canary_ok`
- `ccm_args`
- `ccm_ctr`
- `ccm_mac`
- `cipher_body`
- `coeff_mul`
- `couple_tag`
- `ct_select`
- `ctr_crypt`
- `ctr_finish`
- `ctr_increment`
- `ctr_init`
- `ctr_update`
- `der_int_bytes`
- `div_small`
- `done_w`
- `edge_cmp`
- `eea_iv`
- `f_output`
- `f_transform`
- `fold_limbs`
- `frame_tag`
- `from_hex`
- `gcm_absorb_cipher`
- `gcm_j0`
- `gcm_params`
- `get_be64`
- `get_d`
- `get_pub`
- `gf_inv`
- `gf_mul`
- `ghash_block`
- `gm7_f_cmp`
- `gm7_f_from_bytes`
- `gm7_f_is_zero`
- `gm7_f_to_bytes`
- `gm7_mod_add`
- `gm7_mod_from`
- `gm7_mod_init`
- `gm7_mod_inv`
- `gm7_mod_mul`
- `gm7_mod_sub`
- `gm7_mod_to`
- `gm7_point_add`
- `gm7_point_from_octets`
- `gm7_point_generator`
- `gm7_point_get_xy`
- `gm7_point_infinity`
- `gm7_point_mul`
- `gm7_point_to_octets`
- `gm7_point_valid`
- `gm7_random`
- `gm7_random_scalar`
- `gm7_sm2_mods`
- `gs`
- `header`
- `hexval`
- `hsize`
- `i64_add`
- `i64_mul`
- `i64_sub`
- `inc32`
- `init_w`
- `invp`
- `join32`
- `l1`
- `l2`
- `lfsr_init`
- `lfsr_shift`
- `lfsr_work`
- `mac256_word`
- `mac32_word`
- `mac_block`
- `make31`
- `make_commitment`
- `mix32`
- `mix64`
- `mod_normal`
- `modp`
- `mods`
- `mont_exp`
- `mul64`
- `mul_overflow`
- `mul_small`
- `mulp`
- `normalize`
- `observe_digest`
- `p0`
- `p1`
- `point_aff`
- `point_copy_masked`
- `point_double`
- `powp`
- `put`
- `put_be64`
- `rand_invertible`
- `raw_sub`
- `reduce31`
- `reduce_n`
- `rnd_word`
- `rot31`
- `select_f`
- `set_pub`
- `sm2_ciphertext_to_c1c2c3_der`
- `sm2_decrypt_from_der`
- `sm2_ecdsa_sign`
- `sm2_ecdsa_verify`
- `sm2_encrypt_to_der`
- `sm2_public_key_from_octets`
- `sm2_public_key_to_compressed_octets`
- `sm2_public_key_to_octets`
- `sm4_affine`
- `sm4_ck`
- `sm4_ctr_blocks`
- `sm4_key_linear`
- `sm4_round_linear`
- `sm4_sbox`
- `sm4_schedule`
- `sm4_tau`
- `store_len`
- `stream_bytes`
- `take`
- `tlv`
- `uadd`
- `uclz`
- `ucmp`
- `udivmod`
- `uf_find`
- `uf_union`
- `umul`
- `usub`
- `valid_bits`
- `valid_n`
- `valid_private`
- `wb`
- `wh`
- `wig`
- `wint`
- `ws`
- `zuc256_setup`
- `zuc_warmup`

## 结论

1. 上游头文件声明 2233 个函数，缺 1927 个（实现率 14%）。`tls.h`、`x509_*`、`cms.h`、`ocsp.h`、`xmss.h`、`sphincs.h`、`kyber.h`、`secp256r1.h`/`secp384r1.h` 这些是「有 API、无实现」的空壳，README 里那句「头文件存在不代表符号已实现」仍然成立，且缺口是这个量级。
2. GM7 新增模块声明 149 个函数，缺 0 个（实现率 100%）。新代码的方向是「先实现、后声明」，所以新增头文件不会把这个缺口继续挖大。
3. 这份审计只做**机械比对**：它能证明符号在不在，不能证明实现是否正确。正确性由 `tests/` 的 14 个 ctest 目标负责；两者互补，缺一不可。
