# GM7

独立实现的 GmSSL 兼容国密子集。**公开头文件与上游 GmSSL 保持 ABI/API 一致**：名字、签名、结构体布局、成功/失败返回值语义都不动；变化只发生在内部实现与新增子目录。

`include/gmssl` 里有大量头文件对应符号仍未实现——这不是新问题，但现在有机器检查（见「接口审计」），不再依赖口头约定。

## 目录结构

```
include/gmssl/            上游兼容层（老头文件，冻结，不改不挪）
  gm7_core.h              错误域：gm7_errno()/gm7_set_errno()/gm7_strerror()
  legacy/                 退休登记表 + ABI 冻结基线
    gm7_legacy.h          GM7_LEGACY_ENTRY{name,status,successor}，经访问器读取
    gm7_abi_frozen.h      sizeof/offsetof 常量，编译期自证布局没变
  num/                    gm7_bignum.h  4096-bit 大整数；gm7_litrans.h 拉普拉斯虚数变换
  pq/                     gm7_pqrsd.h   抗后量子平方根降维（格约化 + 协体积）
  bayes/                  gm7_bayes.h   幂等概率（计数器 RNG + Beta-Bernoulli）
  box/                    gm7_box.h     盒化：多维流形乘积，外部只看到等价类
  topo/                   gm7_topo.h    畸形拓扑不变量（亏格/边界环/非流形/朝向）
  harden/                 gm7_harden.h  六轴加固（见下）
src/                      实现；每个 gm7_* 头都有对应 .c，无一「只声明不实现」
tests/                    5 个 C 测试（存量）+ 9 个 googletest 套件（新增）
tools/audit_api.py        头文件声明 vs 源码定义 的机械审计
```

## 老算法的退休方式

不改接口、不删符号、不加 `#error`。退休是**登记**，不是破坏：

| 符号族 | 状态 | 继任 |
| --- | --- | --- |
| `sm2_*` / `sm3_*` / `sm4_*` / `zuc_*` | frozen（冻结，只修 bug） | `harden/` 加固层 |
| `x509_*` / `tls_*` | frozen | `harden/` 加固层 |
| `sm9_*` | deprecated（不推荐新用） | `pq/gm7_pqrsd.h` |

表由 `gm7_legacy_entry(i)` / `gm7_legacy_count()` 读出（dll 只导出函数，不导出数据符号）。只有显式定义 `GM7_LEGACY_DEPRECATION_WARNINGS` 时，老接口才会在编译期发弃用警告——默认静默，因为「一致」优先于「催促」。

`legacy/gm7_abi_frozen.h` 把关键结构体的 `sizeof`/`offsetof` 写成常量，并由 `tests/gtest/gm7_abi.cpp` 与真实结构体比对。布局一旦漂移，测试先红。

## 六轴加固

`harden/gm7_harden.h` 覆盖六个面向，每个面向都有独立可测的行为：

| 轴 | 机制 |
| --- | --- |
| 内存 | canary 守卫池、分配前后越界检测、scrub-on-free |
| 处理器 | `mfence` 屏障、`ct_select`/`ct_eq` 无分支比较、`clflush` 刷缓存 |
| 计算 | checked add/sub/mul/div，溢出返回错误码而非回绕 |
| 传输流 | 密封帧：14B 帧头 + 4B 长度 + HMAC-SM3 tag，单调序号防重放 |
| 缓存交换 | `VirtualLock` 锁定敏感页 + 主动清零 |
| 执行 | SM3 对代码段做 seal/verify，篡改计数经 `gm7_harden_violations()` 上报 |

`gm7_harden_axes()` 返回已启用的轴掩码，`gm7_harden_selfcheck()` 逐轴自检。

## 新增算法的定位

`pq` / `num` / `bayes` / `box` / `topo` 用的是可验证的经典数学：LLL 格约化、Bareiss 行列式、整数平方根、4 点逆 DFT 与 Parseval 质量守恒、计数器式幂等采样、Beta-Bernoulli 证据去重、矩阵望远镜抵消、三角网格的 Euler 特征与亏格。

它们**不是新密码体制，也不构成安全性证明**。它们的用途是：给老代码提供更强的输入约束、更严的错误处理和更早的失败点；数学部分可以用测试向量独立证伪。

## 接口审计

```
py -3 tools/audit_api.py            # 概览
py -3 tools/audit_api.py --md AUDIT.md   # 生成报告
```

结果（当前基线，见 `AUDIT.md`）：

| 分组 | 声明 | 未实现 | 实现率 |
| --- | ---: | ---: | ---: |
| 上游 GmSSL 头文件 | 2233 | 1927 | 14% |
| GM7 新增模块 | 91 | 0 | 100% |

缺口集中在 `tls.h`(413)、`x509_ext.h`(127)、`xmss.h`(96)、`x509_cer.h`(94)、`sm9_z256.h`(87)、`secp256r1.h`/`secp384r1.h`(各 85)、`cms.h`、`ocsp.h`、`kyber.h`、`lms.h`、`asn1.h`。这些是「编得过、链接不上」的部分，README 旧版那句提醒仍然成立。

审计还查出**逐字重复的原型**：`tls.h` 12 个、`sm4.h` 2 个、`sm2_z256.h` 1 个。为保持与上游 diff 干净，本次不修改这些上游头文件；新代码不得复制这种写法。

## 已执行验证

```
cmake -S . -B build -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DGM7_ENABLE_GTEST=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

- `ctest`：14/14 通过（5 个存量 C 测试 + 9 个 gtest 套件，71 个用例）。
- ABI：`gm7_abi` 6 个用例逐项核对冻结的 `sizeof`/`offsetof`。
- 工具链：MSVC 19.52（`/MT`）、CMake + NMake Makefiles；googletest 1.18.0 预编译包，前缀由 `GM7_GTEST_PREFIX` 指定（默认 `T:/`）。
- 大整数：Knuth Algorithm D 除法经 400 组随机回代 `q*b+r==a`，Fermat 自检 \(7^{p-1} \bmod (2^{61}-1)=1\)。

## 未完成

1. **SM9**：Fp4/Fp12、配对、主密钥、签名、密钥交换、加解密。
2. **SM2**：压缩点解码（Issue #1）、完整密钥交换、PEM/PKCS#8；私钥路径仍非常数时间（Issue #2）。
3. **X.509**：完整 TBS/SPKI 解析、扩展语义、NameConstraints、CRL/OCSP、链验证策略。
4. **TLS**：密钥交换、记录保护、Finished、KeyUpdate、连接状态机。
5. **加固层接入老代码**：目前 `harden/` 是可调用、可测试的独立层，尚未替换 `sm2_core.c` 里的裸内存路径。这一步是行为改造，需要单独一轮回归。

## 安全边界

- 固定迭代次数不构成常数时间证明。`ct_select` 只能保证这一层无分支，编译器仍可能把别处优化成分支。
- 流式 `SM4_GCM_CTX` 的 ABI 只缓冲标签，无法撤回已输出的历史明文；只有一次性接口保证认证失败时输出原子性。
- 本仓库是有明确边界的兼容子集，不应宣称替代完整 GmSSL，不应在侧信道问题修复前用于高敏感私钥场景。
