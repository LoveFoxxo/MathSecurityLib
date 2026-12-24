# MathSecurityLib

数学、机器学习、密码学与自主安全组件的源码集合。本仓库当前的核心自主开发对象是 `lifox-lib-security/GM7`：一个保持部分 GmSSL 公共接口兼容、同时增加数学模块与六轴加固层的 C99 项目。

> **先明确边界**：当前根目录不是一个已经统一的二进制库，也没有根级构建系统。数学与各上游密码库保留各自构建体系；GM7 是当前具有统一 CMake 目标、测试与接口审计的自主子项目。不得把“源码已收拢”理解为“所有组件已经集成、 ABI 一致或可相互替代”。

## 1. 当前状态

| 项目 | 当前定位 | 不应作出的假设 |
| --- | --- | --- |
| `lifox-lib-math/` | 数学、优化、机器学习及序列化上游源码集合 | 尚未形成统一 MathSecurityLib API |
| `lifox-lib-security/GM7/` | 自主 GmSSL 兼容子集、数学模块与加固层 | 不是完整 GmSSL/OpenSSL 替代品 |
| `lifox-lib-security/boringssl/` | 上游密码/TLS 参考实现 | 未自动接入 GM7 |
| `lifox-lib-security/liboqs/` | 上游后量子算法参考实现 | GM7 的 `pq/` 不等同于 liboqs 标准算法 |
| `lifox-lib-security/mbedtls/` | 上游嵌入式密码/TLS 参考实现 | 未形成统一 provider |
| `lifox-lib-security/openssl/` | 上游 OpenSSL 及其附带源码 | 未证明与 GM7 ABI 兼容 |
| `lifox-lib-security/wolfssl/` | 上游密码/TLS 参考实现 | 未形成统一构建或适配层 |

当前没有根级统一版本号、安装包、导出 CMake package 或跨组件 ABI 承诺。GM7 自身在 `CMakeLists.txt` 中标记为 `0.2.0`。

## 2. 仓库布局

```text
MathSecurityLib/
├─ README.md                       本文档：全仓开发与边界说明
├─ lifox-lib-math/
│  ├─ armadillo-code/              C++ 线性代数
│  ├─ bandicoot-code/              加速器方向线性代数
│  ├─ carma/                       Armadillo 与 Python/NumPy 数据转换
│  ├─ cereal/                      C++ 序列化
│  ├─ ensmallen/                   数值优化
│  ├─ FXdiv/                       定点除法
│  ├─ magma/                       异构计算线性代数
│  └─ mlpack/                      C++ 机器学习
└─ lifox-lib-security/
   ├─ README.md                    GM7 的简要说明
   ├─ GM7/
   │  ├─ include/gmssl/             公共兼容头文件与 GM7 新增接口
   │  ├─ src/                      C99 实现
   │  ├─ tests/                    5 个 C 测试与 9 个 googletest 套件
   │  ├─ tools/audit_api.py        声明/定义机械审计
   │  ├─ AUDIT.md                  已生成的接口覆盖基线
   │  └─ CMakeLists.txt            GM7 构建入口
   ├─ boringssl/
   ├─ liboqs/
   ├─ mbedtls/
   ├─ openssl/
   └─ wolfssl/
```

上游组件的版本、构建参数、许可证和平台要求以各目录自己的 README、构建脚本及许可证文件为准。更新上游源码时必须单独记录上游版本、提交或发布包哈希，不能只写“已同步最新版”。

## 3. 分层与依赖原则

当前可分为三层：

1. **上游数学层**：提供线性代数、优化、机器学习和序列化能力。它们可以作为 GM7 数学结果的独立参考，但不应为了“统一”而直接改写其公共 API。
2. **上游密码参考层**：OpenSSL、BoringSSL、mbedTLS、wolfSSL、liboqs 等用于行为对照、测试向量和互操作研究。参考实现必须来自真实构建与真实调用，不能用自洽测试代替外部验证。
3. **自主 GM7 层**：冻结已有兼容接口，以增量方式加入新模块、错误域、ABI 检查和加固机制。

新代码应遵守以下依赖方向：

- GM7 自主核心不得隐式依赖某个上游密码库的全局状态。
- 新增底层功能优先保持 C99、明确所有权、无隐式分配和可独立测试。
- 上游库作为测试 oracle 时，应放在测试/工具侧，不得悄然变成 GM7 的运行时硬依赖。
- 若新增真实依赖，必须同步更新 CMake、README、许可证说明和最小构建测试。
- 不在内核态直接复用用户态库；任何 freestanding/内核移植都需要独立目标、独立测试和明确的 libc 替代层。

## 4. GM7 开发契约

### 4.1 构建产物与语言级别

GM7 的 CMake 目标名为 `gmssl`，默认构建共享库，可通过 `BUILD_SHARED_LIBS=OFF` 改为静态库。

- 库实现：C99，关闭编译器扩展。
- googletest 测试：C++17。
- 最低 CMake：3.16。
- MSVC：`/W4`、`/utf-8`；其他编译器：`-Wall -Wextra`。
- Windows 共享库使用 `WINDOWS_EXPORT_ALL_SYMBOLS`，新增导出函数仍必须保持明确、稳定的 C ABI。

目标名 `gmssl` 表示兼容方向，不表示已实现完整 GmSSL。嵌入大型工程时，应避免与真实 GmSSL 或其他同名目标同时重复接入。

### 4.2 公共头文件

```text
include/gmssl/
├─ gm7_core.h                    GM7 错误域与版本
├─ legacy/
│  ├─ gm7_legacy.h               老接口状态登记
│  └─ gm7_abi_frozen.h           关键结构体布局冻结值
├─ num/
│  ├─ gm7_bignum.h               固定上限大整数
│  └─ gm7_litrans.h              可测试的数学变换
├─ pq/gm7_pqrsd.h                格约化/协体积相关实验模块
├─ bayes/gm7_bayes.h             幂等采样与 Beta-Bernoulli 证据处理
├─ box/gm7_box.h                 多维组合与等价类相关操作
├─ topo/gm7_topo.h               网格拓扑不变量
├─ harden/gm7_harden.h           六轴加固接口
├─ sm7/                          SM7 附加威胁审计层（qr/brute/perm/couple/ops/cpx/tensor/poly）
└─ closesl/                      CloseSSL 组合引擎（cs7_：传输帧+双通道膜+张量承诺+强度门）
```

兼容头文件的名字、函数签名、结构体布局和成功/失败语义不得因内部重构而改变。新增能力应增加新头文件或新函数，不得通过修改旧结构体大小“顺便扩展”。

### 4.3 返回值与错误域

GM7 新增模块通常沿用 GmSSL 风格：**函数返回 `1` 表示成功，返回 `0` 表示失败**。这与 `GM7_OK == 0` 不冲突：后者是错误码，不是函数成功返回值。

典型检查方式：

```c
#include <gmssl/gm7_core.h>
#include <gmssl/num/gm7_bignum.h>

GM7_BIGNUM value;

gm7_errno_reset();
if (!gm7_bn_from_u64(&value, 42)) {
    int err = gm7_errno();
    /* 记录 gm7_strerror(err)，并按调用上下文处理失败。 */
}
```

`gm7_errno()` 在 MSVC 和 GCC 路径上使用线程局部存储；其他编译器若退化为普通全局变量，则不能据此承诺线程安全。错误处理必须满足：

- 失败时给出精确错误码，不把所有失败压成“未知错误”。
- 不用负数、`0`、空指针混合表达同一状态而不写契约。
- 缓冲区不足、认证失败、状态错误、算术溢出和不支持必须可区分。
- 调用方需要读取错误码时，在调用前使用 `gm7_errno_reset()`，避免继承旧错误。
- 新错误码只能追加；已有数值含义不得重排。

### 4.4 ABI 冻结与退休机制

老接口的“退休”是登记状态，而不是破坏调用方：

| 符号族 | 状态 | 新代码方向 |
| --- | --- | --- |
| `sm2_*`、`sm3_*`、`sm4_*`、`zuc_*` | frozen | 修复缺陷并接入可验证加固路径 |
| `x509_*`、`tls_*` | frozen | 保持已有符号，逐步补齐真实协议行为 |
| `sm9_*` | deprecated | 新设计不得把它误当成已完成的全功能 SM9 |

通过 `gm7_legacy_count()`、`gm7_legacy_entry()` 和 `gm7_legacy_lookup()` 查询登记表。DLL 只导出访问函数，不导出登记表数据符号。默认不产生弃用警告；只有调用方主动定义 `GM7_LEGACY_DEPRECATION_WARNINGS` 时才启用编译期提示。

修改公共接口前必须：

1. 证明变化只涉及新增模块，或已有旧 ABI 允许该变化。
2. 更新 `legacy/gm7_abi_frozen.h` 对应约束；旧冻结值不得为通过测试而直接改写。
3. 运行 `gm7_abi` 和 `gm7_contract`。
4. 增加真实编译、链接和运行测试，而不只检查头文件文本。
5. 在提交说明中记录 ABI 影响和迁移方式。

## 5. 自主数学与加固模块

### 5.1 数学模块

| 模块 | 当前实现方向 | 验证重点 |
| --- | --- | --- |
| `num/gm7_bignum.h` | 默认 128 个 32 位 limb，即 4096 位固定容量大整数 | 进位、借位、移位、Knuth D 除法回代、溢出、别名 |
| `num/gm7_litrans.h` | 可独立复现的数学变换 | 小尺寸参考值、逆变换、能量/Parseval 关系、异常输入 |
| `pq/gm7_pqrsd.h` | LLL、行列式、平方根与协体积相关实验 | 已知矩阵、秩亏、极端尺度、收敛与结果复算 |
| `bayes/gm7_bayes.h` | 计数器式采样与 Beta-Bernoulli 证据去重 | 幂等性、顺序影响、边界概率、重复证据 |
| `box/gm7_box.h` | 多维组合与等价类处理 | 维度溢出、空输入、重复项、参考实现对照 |
| `topo/gm7_topo.h` | Euler 特征、边界、亏格、非流形与朝向 | 已知网格、退化面、孤立点、非流形边 |
| `sm7/sm7_qr.h` / `sm7_brute.h` | 量子平方根搜索与逐位硬撞的强度/工作因子审计 | 比特长折算、参数达标判定、边界拒绝 |
| `sm7/sm7_perm.h` / `sm7_couple.h` | 枚举阶界、状态机序号重放、双通道耦合审计 | 重放/乱序拒绝、分离性、标签互异 |
| `sm7/sm7_ops.h` / `sm7_cpx.h` | CPU 原生 checked 算子、分片计划、高斯整数精确引擎 | 溢出报错、分片连续无重叠、范数/质量守恒 |
| `sm7/sm7_tensor.h` / `sm7_poly.h` | 盒化外部摘要不变量、多项式约简与幂拆分 | 重盒摘要不变、因子变更、p^e 拆分不变量、有理根 |
| `closesl/cs7_engine.h` / `cs7_guard.h` | 把 GM7/SM7 原语组装成一条认证通道管线（尺寸守卫+传输帧+双通道膜+张量承诺+强度门） | seal/open 往返、篡改/重放/共享密钥拒绝、强度门判定、冻结 ABI 布局 |

这些模块是**可验证的经典数学实现或实验组件**，不是凭命名形成的新密码体制，也不构成后量子安全证明。任何安全声明都必须另有公开算法定义、独立分析、标准测试向量和跨实现互操作证据。

### 5.2 六轴加固

| 轴 | 主要接口/机制 | 工程边界 |
| --- | --- | --- |
| 内存 | 守卫池、canary、越界检查、使用后清零 | 自检不能替代 ASan、页保护和完整内存安全审计 |
| 处理器 | 屏障、`ct_select`、`ct_eq`、缓存清理 | 固定循环或局部无分支不等于整条私钥路径常数时间 |
| 计算 | checked add/sub/mul/div 与范围检查 | 调用方必须检查失败；不得继续消费未定义输出 |
| 传输流 | 带长度、HMAC-SM3 与单调序号的密封帧 | 是自定义保护格式，不应冒充 TLS；密钥管理仍由上层负责 |
| 缓存/交换 | 页锁定、解锁与敏感区清理 | 页锁定是平台相关的尽力机制，不能阻止所有转储/休眠副本 |
| 执行 | SM3 代码区域 seal/verify 与违规计数 | 软件自检不等于硬件可信根或完整反篡改系统 |

`gm7_harden_axes()` 按轴返回状态，`gm7_harden_selfcheck()` 执行自检。新增加固机制必须同时提供正例、反例和失效路径测试；只有“开启后未崩溃”不算验收。

## 6. 构建

以下命令默认从 `lifox-lib-security/GM7/` 执行。

### 6.1 依赖

必需：

- CMake 3.16 或更新版本。
- 支持 C99 的 C 编译器。
- 与生成器匹配的构建工具，例如 NMake、Ninja 或 Make。

可选：

- C++17 编译器与 googletest：用于完整测试。
- Python 3：用于接口审计。

### 6.2 最小构建与 C 测试

不依赖外部 googletest 的基线：

```sh
cmake -S . -B build -DGM7_ENABLE_GTEST=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
ctest --test-dir build -C Release --output-on-failure
```

仅构建库：

```sh
cmake -S . -B build -DGM7_ENABLE_TESTS=OFF -DBUILD_SHARED_LIBS=OFF -DCMAKE_BUILD_TYPE=Release
cmake --build build --config Release --parallel
```

### 6.3 Windows/MSVC 完整测试

在已初始化 MSVC 环境的终端中执行：

```sh
cmake -S . -B build -G "NMake Makefiles" -DCMAKE_BUILD_TYPE=Release -DGM7_ENABLE_GTEST=ON -DGM7_GTEST_PREFIX=T:/
cmake --build build
ctest --test-dir build --output-on-failure
```

`GM7_GTEST_PREFIX` 默认是 `T:/`，必须改为本机实际的 googletest CMake package 前缀。现有预编译 googletest 使用 `/MT`，因此启用 gtest 时 GM7 也统一选择静态 MSVC CRT。不要混用 `/MD` googletest 与 `/MT` GM7 后用 `/NODEFAULTLIB` 掩盖问题。

### 6.4 作为子目录接入

在父项目根目录使用：

```cmake
set(GM7_ENABLE_TESTS OFF CACHE BOOL "" FORCE)
set(GM7_ENABLE_GTEST OFF CACHE BOOL "" FORCE)
add_subdirectory(lifox-lib-security/GM7 EXCLUDE_FROM_ALL)
target_link_libraries(your_target PRIVATE gmssl)
```

GM7 已公开传播 `include/`，正常通过 `gmssl` 目标链接即可获得头文件路径。当前没有安装规则或 `find_package(GM7)` 支持，不应在文档中虚构 `cmake --install`。

## 7. 测试与接口审计

### 7.1 测试层次

| 层次 | 目标 | 通过标准 |
| --- | --- | --- |
| C 单元测试 | 兼容接口、SM2/SM3/SM4、AEAD、证书等已有路径 | 真实函数执行且结果符合契约 |
| googletest | 数学、加固、ABI、错误与边界契约 | 正例、反例和边界均有断言 |
| ABI 测试 | 关键结构体 `sizeof`/`offsetof` | 与冻结基线一致 |
| API 审计 | 头文件声明与源文件定义差集 | 新增模块无未实现声明；旧缺口不隐瞒 |
| 外部差分 | 与真实上游实现对照 | 同一输入、同一参数、同一输出语义 |
| Sanitizer/fuzz | 内存、未定义行为与畸形输入 | 无新增报告；崩溃样本进入回归测试 |
| 性能测试 | 真实实现与真实调用点比较 | 记录编译参数、数据规模、重复次数和方差 |

随树开发记录为：5 个 C 测试、9 个 googletest 套件，共 14 个 CTest 项；既有记录显示 14/14 通过，gtest 共 71 个用例。该记录不是对任何新机器、任何编译器或当前未提交改动的永久保证。发布前必须重新运行并保存实际结果。

### 7.2 声明/定义审计

在本机 Windows 开发环境中：

```sh
D:\bin\python.exe tools/audit_api.py
D:\bin\python.exe tools/audit_api.py --md AUDIT.md
```

其他环境可使用其明确的 Python 3 解释器。第二条命令会更新 `AUDIT.md`，只应在准备提交审计结果时执行。

随树 `AUDIT.md` 的基线为：

| 分组 | 声明 | 未实现 | 实现率 |
| --- | ---: | ---: | ---: |
| 上游 GmSSL 头文件 | 2233 | 1927 | 14% |
| GM7 新增模块（含 SM7 / CS7） | 149 | 0 | 100% |

审计回答的是“能否找到定义”，不证明算法正确、安全或线程安全。主要缺口仍包括 TLS、X.509、SM9、CMS、OCSP、ASN.1 以及多种后量子算法。禁止为了让比例好看而添加空实现、固定返回值或只打印 PASS 的桩函数。

### 7.3 新功能的最低测试要求

每个新函数至少覆盖：

- 最小、典型和最大合法输入。
- 空指针、零长度、容量不足和截断输入。
- `size_t` 加法/乘法溢出、长度转换和整数下溢。
- 输入与输出重叠、原地操作及别名。
- 认证失败、篡改、重放、错误状态和重复释放/重复初始化。
- 多线程场景下的共享状态；未设计线程安全时必须在接口注释中明确限制。
- 至少一个独立参考结果，不能只用本实现生成 expected 再验证本实现。

修复缺陷时，先加入能稳定复现原问题的回归测试，再修改实现。性能优化必须保留优化前真实实现作为基线，并证明结果完全一致。

## 8. 编码与评审规范

### 8.1 内存与整数

- 所有缓冲区接口明确输入容量、实际输出长度和所有权。
- 在分配、拷贝和指针运算前检查 `size_t` 溢出。
- 认证失败时不得把未认证数据标记为有效；已暴露的历史明文风险必须写入接口契约。
- 敏感数据清零需防编译器优化掉，并说明其无法覆盖已复制、已换出或已转储的副本。
- 禁止用 canary、自检或异常捕获代替正确的边界检查。

### 8.2 状态与并发

- 初始化、更新、结束、复用和销毁的状态迁移必须明确。
- 全局状态必须列出锁要求、线程局部语义和失败后的可恢复性。
- 不得把线程局部错误码误解为整个模块线程安全。
- 新增计数器必须定义回绕、饱和或失败策略。

### 8.3 密码与数学

- 不因算法名称含“PQ”“harden”“constant-time”就作出安全保证。
- 标准算法使用公开测试向量，并与至少一个真实上游实现互操作。
- 自定义格式必须明确版本、域分离、长度编码、序号、密钥生命周期和升级策略。
- 数学优化必须验证数值稳定性、退化输入和结果误差，不只看随机样例。
- 任何“常数时间”声明都需要反汇编、编译器差异和侧信道评估支持。

### 8.4 提交前检查

```text
[ ] 改动范围与提交说明一致，没有混入无关上游文件
[ ] 新声明均有真实实现，audit_api.py 无新增 GM7 缺口
[ ] 旧 ABI 未被破坏，gm7_abi/gm7_contract 通过
[ ] 新功能具有正例、反例、边界和回归测试
[ ] Release 与必要的 Sanitizer 构建均通过
[ ] 未引入秘密、私钥、口令、个人路径或机器专有产物
[ ] README、AUDIT.md 和已知限制同步更新
[ ] 上游代码的版本、许可证与本地修改可以追溯
```

## 9. 安全边界与禁止声明

当前代码树不得被描述为以下任何一种状态：

- 完整实现 GmSSL、OpenSSL、TLS、X.509 或 SM9。
- 已经替代 boringssl、liboqs、mbedtls、openssl 或 wolfssl。
- 已通过 FIPS、国密认证、形式化验证或完整侧信道审计。
- 已证明可抗后量子攻击。
- 已证明所有私钥路径常数时间。
- 已证明所有公共结构体跨编译器、跨平台 ABI 一致。
- 已安全用于高敏感生产私钥、金融或关键基础设施。

特别风险：

1. SM2 私钥相关路径仍存在常数时间问题。
2. 流式 GCM 一旦在认证前释放明文，就无法在最终认证失败时撤回历史输出。
3. TLS/X.509/SM9 仍有大量声明未实现或语义不完整。
4. 加固层目前主要是独立可调用组件，不能据此推定老算法所有裸内存路径已被替换。
5. 上游源码快照可能包含已知漏洞；不能因存放在本仓库就视为已维护或已审计。

生产使用前必须完成独立安全评审、威胁建模、上游版本核查和针对目标平台的完整验证。

## 10. 开发路线图

优先级按“先可证正确，再扩大覆盖，最后谈性能”排列：

### P0：保持可信基线

- 将当前构建、测试、ABI 和 API 审计变成可重复的 CI。
- 清理新增模块中的平台假设、全局状态和错误路径。
- 将加固层接入真实老代码调用点，并逐项做前后差分。
- 对所有失败路径补充回归测试，禁止空实现掩盖接口缺口。

### P1：修复高风险兼容路径

- SM2：压缩点解码、完整密钥交换、PEM/PKCS#8 和私钥侧信道治理。
- AEAD：明确流式明文释放策略，优先提供认证失败时输出原子的一次性接口。
- X.509：补齐 TBS/SPKI、扩展、NameConstraints、CRL/OCSP 和链验证策略。
- TLS：以真实状态机、记录保护和互操作测试推进，不以编解码函数冒充 TLS。

### P2：数学与上游库联动

- 用 Armadillo、独立脚本或高精度实现建立数学 oracle。
- 用 liboqs/OpenSSL 等建立标准算法与编码的外部对照。
- 只在真实调用点证明有收益后引入 SIMD、查表、缓存或内存池。
- 保留原始实现作为正确性与性能基线。

### P3：统一工程化

- 设计明确的根级构建与安装导出，而不是简单把所有目录塞进同一个目标。
- 建立版本、符号可见性、许可证清单、SBOM 与发布归档。
- 对支持的编译器、架构和平台形成测试矩阵。
- 在证据充分后，再讨论系统级密码 provider 或内核/freestanding 适配。

## 11. 发布检查单

每次发布或向其他项目交付前：

1. 从干净目录完成配置、编译和测试。
2. 保存编译器、CMake、构建类型、CRT、平台和依赖版本。
3. 重新生成并审查 `AUDIT.md`，解释新增或删除的接口。
4. 运行 ABI、负向、差分、Sanitizer 和目标平台测试。
5. 对性能结论附原始数据和可复现命令。
6. 检查上游许可证、第三方声明和本地补丁清单。
7. 明确列出仍未实现、未验证和存在风险的模块。
8. 对交付二进制记录哈希，并确保其可由指定源码重建。
9. 不把“构建成功”“进程未崩溃”或“自研测试全绿”单独作为发布依据。

## 12. 文档入口

- 根目录总体架构、流程与边界：`README.md`（本文）。
- GM7 简要设计和当前缺口：`lifox-lib-security/GM7/README.md`。
- 声明/定义覆盖：`lifox-lib-security/GM7/AUDIT.md`。
- 构建选项与测试目标：`lifox-lib-security/GM7/CMakeLists.txt`。
- 各上游数学/密码库：使用其目录内的官方 README、构建文档和许可证。

当文档与代码冲突时，以可复现的代码、构建和测试事实为准，并在同一提交中修正文档。不要为了让文档保持“完成”而降低测试标准。
