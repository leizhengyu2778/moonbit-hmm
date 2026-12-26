# MoonBit HMM 项目申报书

## 1. 项目名称

MoonBit HMM：`hmmlearn` 隐马尔可夫模型库的纯 MoonBit 1.0 忠实移植与可审计概率推理内核（模块名 `moonport/hmm`）

## 2. 项目简介

MoonBit HMM 是面向经典 Python 概率图模型库 **`hmmlearn/hmmlearn`**（BSD-3-Clause）**四大高频核心 MLE/EM 离散与连续模型**（`CategoricalHMM`、`GaussianHMM`、`PoissonHMM`、`GMMHMM`）的纯 MoonBit 1.0 忠实移植项目。项目基于 `moonc >= 1.0.0-rc1`（已实测通过 `moonc v1.0.0-rc3+59b6157b9`），零第三方运行时依赖（仅依赖 `moonbitlang/core`）、零 C FFI、库与 JS 导出层零 `unwrap()` panic 风险，统一支持 JS、Wasm-GC 与 Native 三后端。核心构建了无下溢对数空间（log-space）前向-后向推理、状态后验 $\gamma_t(i)$、边际转移期望 $\xi_t(i, j)$、Viterbi 与 MAP 解码、多序列 `lengths` 批处理、Baum-Welch EM 无监督参数学习与 AIC/BIC 模型选择；完整实现 **`CategoricalHMM`**、**`GaussianHMM`**（全部 4 类协方差：`Spherical`/`Diag`/`Full`/`Tied`）、**`PoissonHMM`** 与 **`GMMHMM`**；并原生提供独立概率守恒与 EM 单调性审计证书（`HmmAuditCertificate`）、严格防重键且兼容 UTF-8 BOM/CRLF 的 JSON 往返编解码、零依赖三面板离线 SVG 可视化及 hardened Node.js CLI（`tools/hmm.cjs`）。超出核心 MLE/EM 范围的扩展分支（变分贝叶斯 `vhmm`、`MultinomialHMM` 与 GPU 加速）明确界定为非目标边界。

## 3. 项目方向与通用性说明

- **方向**：基础科学计算库 / 概率统计与时序机器学习内核 / 可审计 CI 推理引擎。
- **通用性**：核心对数空间前向-后向、Viterbi/MAP、Cholesky 多元高斯密度、Lanczos 对数阶乘与 Baum-Welch EM 引擎不绑定特定业务领域，可直接用于金融多体制切换（Regime Switching）、工业设备传感器故障诊断、服务器请求/错误计数突发检测、生物信息学序列标注、语音/事件流离散状态解码与边缘端 Wasm-GC 在线状态估计。项目严格遵循 MoonBit 1.0 `moon.mod` + `moon.pkg` 规范并通过洁净打包归档与独立外部消费者 `examples/public_consumer` 三后端验证，待发布至 `mooncakes.io` 后即可通过 `moon add moonport/hmm@0.1.0` 作为纯 MoonBit 包嵌入浏览器 Wasm-GC 或原生高性能服务，亦可直接通过 `js/` CJS 导出与 `tools/hmm.cjs` 接入自动化数据处理与 CI 门禁流水线。
- **生态查重与相邻包差异说明（2026-12-24 核查）**：于 **2026-12-24** 对 `mooncakes.io` 本地全量索引（**4,130 个包**）及 GitHub MoonBit 公开仓库按隐马尔可夫模型（`hmm`/`hmmlearn`/`baum-welch`/`viterbi`/`forward-backward`/`regime-switching`/`gmmhmm`）完成概念级双重查重，未发现面向通用生成式隐马尔可夫模型或 `hmmlearn` 移植的同类包。检索到的最相邻序列标注包为 **`PaperY0/crf@0.2.0`**，二者在概率建模范式与能力边界上存在本质差异：`PaperY0/crf@0.2.0` 仅提供判别式线性链条件随机场（Linear-Chain CRF）推理，不包含生成式隐马尔可夫联合概率建模、不支持 Baum-Welch EM 无监督参数学习与多序列似然最大化，也不具备多元高斯（`Spherical`/`Diag`/`Full`/`Tied`）、泊松计数或高斯混合（GMM）发射分布与合成采样能力。相比之下，`moonport/hmm` 填补了 MoonBit 在**生成式隐状态概率图建模、无监督 EM 参数估计、独立概率守恒审计与 Wasm-GC/Native 连续时序体制切换落地场景**上的核心空白。

## 4. 预期使用场景

1. **连续多维时序的体制切换检测与离线可视化（`GaussianHMM` / `GMMHMM`）**
   输入二维或多维金融收益/波动率或工业传感器遥测序列，选择 `Spherical`/`Diag`/`Full`/`Tied` 协方差并调用 `fit`（内建确定性 K-means++ 初始化与 `min_covar` 正定正则化）及 `decode`（Viterbi 或 MAP），一键输出隐状态分割、后验概率、`HmmAuditCertificate` 守恒证书与含状态转移图、EM 收敛曲线和 Viterbi 状态带的单文件离线 SVG 仪表盘。
2. **离散符号与计数事件流的建模与模型选择（`CategoricalHMM` / `PoissonHMM`）**
   针对离散行为日志（如赌场/天气/词性标注）或非负整数到达计数（如服务器流量/错误突发），支持多条独立观测序列 `lengths` 批处理、Dirichlet / `min_prob` / Gamma 平滑防零崩溃、`params` 选择性冻结部分参数、左到右（Bakis）结构零保持以及基于 `aic` / `bic` 的隐状态数选择。
3. **跨端可复现推理与 CI 概率守恒门禁（`HmmAuditCertificate` + `tools/hmm.cjs`）**
   利用 SplitMix64 + Box-Muller + Knuth/Hörmann PTRS 确定性采样与严格 JSON 往返序列化，在 JS、Wasm-GC、Native 三端实现 `< 1e-14` 级别数值一致；配合 `tools/hmm.cjs audit/fit/decode/svg`（支持 `"schema": "moonbit.hmm.v1"`、`--stdin`、`--out`、`--exclusive` 原子写及 `0`/`2`/`3` 确定性退出码）验证模型概率归一化、协方差正定性、前向-后向似然一致性与 EM 单调性。

## 5. 拟实现的核心功能（均已实现并通过验证）

- **数值稳定 Log-Space 推理与线性代数内核 (`math_util.mbt`, `core.mbt`)**：完整实现极值平移 `logsumexp`/`logaddexp`/`log_normalize`、对称正定矩阵 Cholesky 分解与对数行列式/逆矩阵、Godfrey 9 项 Lanczos `lgamma` 与精确 `log_factorial`、部分主元高斯消元+阻尼幂迭代平稳分布求解、确定性 SplitMix64 + Box-Muller + Knuth/Hörmann PTRS 泊松采样器与 K-means++ 初始化；完整实现 log-space Forward、Backward、$\gamma_t(i)$ 后验、$\xi_t(i, j)$ 边际转移期望、Viterbi 与 MAP 解码及多序列 `lengths` 批处理，在 $T=1{,}200$（$\log P < -1{,}500$）长序列零下溢。
- **四大高频核心 MLE/EM 离散与连续模型 (`categorical.mbt`, `gaussian.mbt`, `poisson.mbt`, `gmm.mbt`)**：
  - `CategoricalHMM`：离散观测、Dirichlet 先验与 `min_prob` 平滑、`params` 选择性冻结、结构零保持、`score`/`score_samples`/`decode`/`predict`/`predict_proba`/`fit`/`sample`/`aic`/`bic`/`stationary_distribution`/`audit`。
  - `GaussianHMM`：支持全部 4 种协方差（`Spherical`/`Diag`/`Full`/`Tied`）、中心化协方差 M-step 消除灾难性抵消、`min_covar` 正定保护（含共线/病态矩阵递进抖动与严格 SPD 对角回退）、K-means++ 初始化与共轭先验。
  - `PoissonHMM`：多维非负整数计数、`lambda=0` 边界精确处理、Gamma 先验与精确大/小 $\lambda$ 采样。
  - `GMMHMM`：每状态 $M$ 个高斯混合分量（支持 `Spherical`/`Diag`/`Full`/`Tied` 4 类协方差）、双层 K-means++ 初始化与对数空间分量责任度 $\gamma_t(i, m)$。
- **独立守恒审计、严格 JSON 往返、SVG 可视化与生产 CLI (`json_codec.mbt`, `svg.mbt`, `js/`, `tools/hmm.cjs`)**：独立 `HmmAuditCertificate` 校验初始/转移/发射归一化、Cholesky SPD、后验归一化、$\sum_j \xi_t(i,j)=\gamma_t(i)$、$|\log P_{\text{fwd}}-\log P_{\text{bwd}}|$ 与 EM 单调性；提供防重复键且兼容 UTF-8 BOM/CRLF 的严格 JSON 编解码与 XML 转义三面板 SVG 渲染器；提供 `cmd/main`、`cmd/audit_suite`、`cmd/render_svg` 与 27 项契约测试通过的零依赖 Node CLI `tools/hmm.cjs`；核心库及 `js/` 桥接层全程零 `unwrap()` panic 路径。
- **全量验证数据与明确非目标边界**：基于 `moonc v1.0.0-rc3+59b6157b9`，三后端 **41 项** MoonBit 测试（含 7 项白盒不变式、13 项边界与数值稳定性诊断、5 项综合场景与 4 项 `README.mbt.md` 可执行 `mbt check` 文档测试，`--deny-warn` 零警告）、`moonc >= 1.0.0-rc1` 门禁、`moon fmt --check`、`.mbti` 接口快照检查、Mooncakes 包归档 + 9 项对抗变异拒绝门禁、27 项 CLI 契约测试、独立外部消费者 `examples/public_consumer` 三后端实跑全部通过；**独立 Python+NumPy+SciPy Clean-Room 对照内核覆盖全部 8 组模型/协方差配置，全局最大数值误差 `6.395e-14`，JS/Wasm-GC/Native 三后端最大漂移 `3.553e-15`**，Native Release `cmd/audit_suite` 端到端耗时仅 **`13.69 ms`**（`cmd/main` `54.22 ms`、`cmd/render_svg` `24.75 ms`）；CI 同时自动安装真实上游 `hmmlearn` 进行端到端交叉验证（详见 `VALIDATION.md`）。本项目聚焦上述四大核心 MLE/EM 模型，变分贝叶斯 `vhmm`、多试验计数 `MultinomialHMM` 与 GPU 加速明确列为非目标扩展，不纳入本版本承诺范围。

## 6. 项目移植与原创工程说明

本项目以 **`hmmlearn/hmmlearn`**（v0.3.3，BSD-3-Clause）四大核心 MLE/EM 模型为算法规范与 API 对标蓝本，所有 MoonBit 源码、数值线性代数/特殊函数模块、对数空间推理与 EM 内核、独立概率守恒审计证书 `HmmAuditCertificate`、防重键 JSON 编解码器、离线三面板 SVG 渲染器、hardened Node CLI 及独立 Python+SciPy 对照验证框架均为纯 MoonBit 1.0 Clean-Room 独立实现，未拷贝上游 C++/Cython/Python 源码或链接外部运行时库。

## 7. 依赖与开源合规说明

- **运行时依赖**：无第三方依赖（仅依赖 MoonBit 标准库 `moonbitlang/core`）。
- **上游参考与许可保留**：忠实移植自 **`hmmlearn/hmmlearn`**（`https://github.com/hmmlearn/hmmlearn`，v0.3.3，**BSD-3-Clause License**）。根目录 `NOTICE` 完整保留上游版权与逐字 BSD-3-Clause 许可条款，`SOURCES.md` 详列算法文献与原创合成基准数据溯源。
- **离线验证依赖（未链接、未随包分发）**：`Python 3 + NumPy + SciPy`（`BSD-3-Clause`）及 CI 可选安装的 `hmmlearn`（`BSD-3-Clause`），仅在 `verification/verify_oracle.py` 中作为独立对照测试进程运行。
- **本项目许可证**：**`Apache-2.0`**（根目录 `LICENSE` 为 OSI 官方 11,358 字节逐字节原文，SHA-256 `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`，已通过 `.gitattributes` 锁定 LF 行尾，并由 `tools/verify-package.py` 与 `verification/verify_oracle.py` 持续校验）。

## 8. 仓库信息与验证状态

- **模块名**：`moonport/hmm@0.1.0`（仓库地址：`https://github.com/moonport/moonbit-hmm`）
- **本地目录**：`c:\Users\naxida\Desktop\AI\黑客松\moonbit-hmm`
- **提交与门禁状态**：本地 `main` 分支采用分阶段清晰提交记录（**11 个有效提交**，零大包 dump、零空提交），已基于 `moonc v1.0.0-rc3+59b6157b9` 通过本地全量 16 项门禁（`check-moonc-version.py`、`moon fmt --check`、`moon info`、`moon check --target all --deny-warn`、41 项三后端测试、三后端 Release 构建、`moon package --list` + 9 项变异拒绝门禁、27 项 CLI 契约、独立外部包三后端实跑、全部 `cmd/*` 实跑及独立 NumPy/SciPy 对照验证），工作区 `git diff --exit-code` 洁净。
