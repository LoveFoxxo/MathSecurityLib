# GM7.1/SM7.1/NHU 复用映射

原则：优先直接编译并调用 `lib-security/GM7` 的真实 `.c` 实现，不把旧算法复制成无法同步的分叉副本。只有旧库缺少标准封装（例如一次性 HMAC-SM3/HKDF 上下文）时，才在新层用旧原语补齐组合逻辑。

## 已接通

| 新模块 | 旧符号/源文件 | 新调用点 | 验证 |
| --- | --- | --- | --- |
| `sm71_extract` / `sm71_expand` | `sm3_init`、`sm3_update`、`sm3_finish`；`src/sm3.c` | `src/sm71.c` HMAC-SM3 与域分离 expand | 派生确定性、标签分离测试 |
| `sm71_derive_session` | 上述 HMAC 构造 | master + transcript 派生 96B 流量材料 | 两次派生一致 |
| `sm71_channels_init` | `sm7_couple_channel_init`；`src/sm7_couple.c` | client/server 独立 key/nonce | `sm7_couple_separated` |
| 通道认证 | `sm7_couple_seal`、`sm7_couple_verify` | 测试与后续协议层 | 跨通道 tag 不被接受 |
| NHU 帧 | `gm7_htrans_seal`、`gm7_htrans_open`；`src/harden.c` | `nhu_frame_seal/open` | 往返通过，篡改失败 |
| NHU 常量时间/擦除 | `gm7_hcpu_ct_eq`、`gm7_hcpu_scrub` | `nhu_constant_time_equal`、`nhu_scrub` | 编译链接与帧测试 |
| NHU 度量 | SM3 流式接口 | `nhu_measure` | `SM3("abc")` 已知答案 |
| 错误传播 | `gm7_set_errno`、`gm7_strerror`；`src/gm7_core.c` | 所有参数/状态失败路径 | 非法输入断言 |

## 下一批应直接复用

| 目标域 | 现有头文件/实现 | 建议新增 GM7.1 模块 |
| --- | --- | --- |
| 大整数 | `gmssl/num/gm7_bignum.h`、`src/bignum.c` | `math/bigint` 包装、模运算与 NTT 系数桥接 |
| 变换 | `gmssl/num/gm7_litrans.h`、`src/litrans.c` | `math/fourier` 精确小点数论/复变换适配 |
| 多项式 | `gmssl/sm7/sm7_poly.h`、`src/sm7_poly.c` | 小次数整数多项式与 NTT 快速卷积互验 |
| 概率统计 | `gmssl/bayes/gm7_bayes.h`、`src/bayes.c` | 确定性采样、频数/卡方/贝叶斯证据接口 |
| 格与约化 | `gmssl/pq/gm7_pqrsd.h`、`src/pqrsd.c` | `math/lattice` 有界约化/协体积实验层 |
| 拓扑/几何 | `gmssl/topo/gm7_topo.h`、`src/topo.c`、`src/box.c` | 几何对象、网格不变量和计算几何适配 |
| 安全帧/内存 | `gmssl/harden/gm7_harden.h`、`src/harden.c` | NHU 策略、审计、密钥擦除和运行时防护 |
| 组合协议 | `gmssl/closesl/cs7_engine.h`、`src/cs7_engine.c` | NHU 协议状态机与真实连接接入 |

## 禁止事项

1. 不把 `liboqs`、`openssl`、`boringssl` 等第三方源码整体复制进自研导出库；它们只能作为独立上游或外部依赖。
2. 不为了文件数量生成无实现的空壳头文件。
3. 不把固定迭代次数、软件自检或自定义帧描述成硬件可信根、TLS 或认证加密标准证明。
4. 不修改旧 `gmssl` ABI 结构体布局；新增能力放在 `gm71/`、`sm71/`、`nhu/` 命名空间。
