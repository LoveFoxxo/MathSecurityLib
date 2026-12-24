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
  sm7/                    SM7 附加威胁审计层（见「SM7 威胁审计层」）
  closesl/                CloseSSL 组合引擎（见「CloseSSL 组合引擎」）
src/                      实现；每个 gm7_* 头都有对应 .c，无一「只声明不实现」
tests/                    5 个 C 测试（存量）+ 18 个 googletest 套件（9 存量 + 8 SM7 + 1 CS7）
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

## SM7 威胁审计层

`sm7/` 是在 GM7 既有框架上**纯附加**的一层：不改老符号、不重导出、不新增密码体制。八个模块各自对应一类攻击面，全部是定点有界、整数精确、失败报错的可测原语，不变量由 gtest 独立证伪。

| 威胁面 | 模块 | 机器可核验的不变量 |
| --- | --- | --- |
| 量子降开根/平方根搜索 | `sm7_qr.h` | Grover 有效比特 = ⌊n/2⌋；迭代次数比特长 ⌈n/2⌉；参数达标判定 |
| 超算逐位硬撞 | `sm7_brute.h` | 密钥空间最坏 2^n / 平均 2^(n-1)；按 log2 吞吐折算搜索时间比特长 |
| 群代数/流形升降维枚举、状态机重放 | `sm7_perm.h` | n! 精确值与比特长；序号严格递增，重放/乱序拒绝；同序列重放复现同态 |
| 膜增耦（通道间耦合） | `sm7_couple.h` | 双通道密钥/nonce 分离；同明文异密钥标签必异；HMAC-SM3 常数时间校验 |
| CPU 原生算子与分片 | `sm7_ops.h` | XOR/旋转/移位/取余/加乘全部溢出报错；确定性连续分片计划，无线程假设 |
| 超长整数 → 代表型精确引擎 | `sm7_cpx.h` | 高斯整数精确加减乘、共轭、范数；块质量守恒；溢出报错，无浮点截断 |
| tensor 盒化 | `sm7_tensor.h` | 重盒后外部摘要逐位不变；内部因子变更；刷新计数单调；因子不外泄 |
| 多项式约简/退幂拆分 | `sm7_poly.h` | 定点小次数整系数多项式乘法/Horner/二元幂；p^e = p^a·p^b 不变量；有理根探测 |

边界与 `box/topo/pq` 等一致：这是审计与加固底物，**不是抗量子构造、不是代数攻击安全性证明**；`sm7_abi.h` 冻结本层结构体的 `sizeof`/`offsetof`，由 `sm7_abi` 套件逐项核对。

## CloseSSL 组合引擎

`closesl/`（命名空间 `cs7_`）把上面分散的 GM7/SM7 原语真正组装成一条可运行的认证通道管线，而不是平行堆放的独立单元。参照 nginx-hardened `noz` 加固层先例：入口先过 checked size 守卫，再逐层校验。

| 层 | 机制 | 机器可核验的不变量 |
| --- | --- | --- |
| 尺寸守卫 `cs7_guard.h` | checked add/mul/数组守卫/范围检查，失败写 `SIZE_MAX` 哨兵并报错 | 溢出不回绕；零元素哨兵乘积拒绝；越界下标拒绝 |
| 传输密封 | harden 传输帧（长度 + HMAC-SM3 + 单调序号防重放） | 序号严格递增；重放/乱序拒绝；篡改 tag 校验失败 |
| 双通道膜分离 | SM7 couple 通道 A/B，独立密钥与 nonce | 密钥/nonce 未分离则 init 拒绝；两条膜标签独立校验 |
| 张量承诺 | SM7 tensor 盒化等价类摘要绑定消息 | 内部因子变更后摘要校验失败；承诺随消息绑定 |
| 强度门 | qr 有效比特 + brute 经典余量组合判定 | 有效比特不足时 `keybits_ok` 判否 |

线格式：`[harden 传输帧：inner = len(4BE) || commit(16) || 明文][couple-A tag 32][couple-B tag 32]`。

真实并入点：`harden.c` 的 `gm7_harden_axes()` 传输分支在既有 seal/open 链尾追加 `cs7_selfcheck()`（不改任何导出 ABI，仅内部行为）；`cs7_selfcheck()` 用私有固定探针密钥跑一遍 seal→open 往返。`cs7_abi.h` 冻结 `CS7_ENGINE` 的 `sizeof`/`offsetof`，由 `cs7_engine` 套件逐项核对。

边界同上：这是认证封装/盒化底物，**不是新分组密码、不是抗量子构造，也不宣称常数时间或选择明文安全性证明**。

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
| GM7 新增模块（含 SM7 / CS7） | 149 | 0 | 100% |

缺口集中在 `tls.h`(413)、`x509_ext.h`(127)、`xmss.h`(96)、`x509_cer.h`(94)、`sm9_z256.h`(87)、`secp256r1.h`/`secp384r1.h`(各 85)、`cms.h`、`ocsp.h`、`kyber.h`、`lms.h`、`asn1.h`。这些是「编得过、链接不上」的部分，README 旧版那句提醒仍然成立。

审计还查出**逐字重复的原型**：`tls.h` 12 个、`sm4.h` 2 个、`sm2_z256.h` 1 个。为保持与上游 diff 干净，本次不修改这些上游头文件；新代码不得复制这种写法。

## 已执行验证

```
cmake -S . -B build -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DGM7_ENABLE_GTEST=ON
cmake --build build
ctest --test-dir build --output-on-failure
```

- `ctest`：23/23 通过（5 个存量 C 测试 + 18 个 gtest 套件，含 8 个 SM7 套件与 1 个 CS7 套件）。
- ABI：`gm7_abi` + `sm7_abi` + `cs7_abi` 逐项核对冻结的 `sizeof`/`offsetof`。
- 工具链：MSVC 19.52（`/MT`）、CMake + NMake Makefiles；googletest 1.18.0 预编译包，前缀由 `GM7_GTEST_PREFIX` 指定（默认 `T:/`）。
- 大整数：Knuth Algorithm D 除法经 400 组随机回代 `q*b+r==a`，Fermat 自检 \(7^{p-1} \bmod (2^{61}-1)=1\)。

## 未完成

1. **SM9**：Fp4/Fp12、配对、主密钥、签名、密钥交换、加解密。
2. **SM2**：压缩点解码（Issue #1）、完整密钥交换、PEM/PKCS#8；私钥路径仍非常数时间（Issue #2）。
3. **X.509**：完整 TBS/SPKI 解析、扩展语义、NameConstraints、CRL/OCSP、链验证策略。
4. **TLS**：密钥交换、记录保护、Finished、KeyUpdate、连接状态机。
5. **加固层接入老代码**：`closesl/` 引擎已经经 `harden` 自检并入调用链；`sm2_core.c` 里的裸内存路径仍未替换。这一步是行为改造，需要单独一轮回归。

## 安全边界

- 固定迭代次数不构成常数时间证明。`ct_select` 只能保证这一层无分支，编译器仍可能把别处优化成分支。
- 流式 `SM4_GCM_CTX` 的 ABI 只缓冲标签，无法撤回已输出的历史明文；只有一次性接口保证认证失败时输出原子性。
- 本仓库是有明确边界的兼容子集，不应宣称替代完整 GmSSL，不应在侧信道问题修复前用于高敏感私钥场景。
