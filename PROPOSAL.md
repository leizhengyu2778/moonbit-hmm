# MoonBit HMM 项目申报书 (`PROPOSAL.md`)

## 1. 项目名称

MoonBit HMM：`hmmlearn` 隐马尔可夫模型库的纯 MoonBit 1.0 忠实移植与可审计概率推理内核（模块名 `moonport/hmm`）

## 2. 项目简介

MoonBit HMM 是 Python 经典概率图模型库 **`hmmlearn/hmmlearn`**（BSD-3-Clause）核心模型与算法的纯 MoonBit 1.0 忠实移植库与命令行工具。项目零外部运行时依赖（仅依赖 `moonbitlang/core`）、零 C FFI，统一支持 JS、Wasm-GC 与 Native 三后端。核心完整实现数值稳定对数空间（log-space）前向-后向推理、状态后验 $\gamma_t(i)$、边际转移期望 $\xi_t(i, j)$、Viterbi 与 MAP 解码、多序列 `lengths` 批处理、Baum-Welch EM 训练及 AIC/BIC 模型选择；覆盖 **`CategoricalHMM`**、**`GaussianHMM`**（全部 4 类协方差：`Spherical`/`Diag`/`Full`/`Tied`）、**`PoissonHMM`** 与 **`GMMHMM`** 四大核心模型；并首创独立概率守恒与 EM 单调性审计证书（`HmmAuditCertificate`）、严格防重键 JSON 往返序列化、零依赖三面板离线 SVG 可视化及 hardened Node CLI（`tools/hmm.cjs`）。

## 3. 核心功能与技术亮点

1. **对数空间无下溢数值推理内核 (`math_util.mbt`, `core.mbt`)**：
   - 完整实现极值平移 `logsumexp`/`logaddexp`/`log_normalize`、Cholesky 下三角分解与 SPD 对数行列式/逆矩阵、Godfrey 9 项 Lanczos `lgamma` 与精确 `log_factorial`、部分主元高斯消元+阻尼幂迭代平稳分布求解器、三后端位级确定性 SplitMix64 + Box-Muller + Knuth/Hörmann PTRS 泊松采样器及 K-means++ 聚类初始化。
   - 对长达 $T=1{,}200$、对数似然低于 $-1{,}500$ 的长序列零下溢稳定推理。
2. **四大 `hmmlearn` 核心 HMM 模型 (`categorical.mbt`, `gaussian.mbt`, `poisson.mbt`, `gmm.mbt`)**：
   - `CategoricalHMM`：支持 Dirichlet 先验与 `min_prob` 平滑、`params` 选择性冻结、左到右（Bakis）结构零保持。
   - `GaussianHMM`：支持全部 4 种协方差（`Spherical`/`Diag`/`Full`/`Tied`）、中心化无灾难抵消协方差更新、`min_covar` 正定保护、K-means++ 初始化与共轭先验。
   - `PoissonHMM`：支持多维非负整数计数、`lambda=0` 边界精确处理、Gamma 先验及大计数精确采样。
   - `GMMHMM`：支持每状态 $M$ 个高斯混合分量、4 类协方差、双层 K-means++ 初始化与对数空间分量后验 $\gamma_t(i, m)$。
3. **独立概率守恒与正定性审计证书 (`HmmAuditCertificate`)**：
   - 独立复算初始分布归一化误差、转移矩阵行和误差、发射/混合权重归一化误差、协方差 Cholesky 正定性、帧后验归一化误差、$\sum_j \xi_t(i,j)=\gamma_t(i)$ 边际一致性误差、前向-后向总对数似然一致性误差 $|\log P_{\text{fwd}}-\log P_{\text{bwd}}|$ 与 Baum-Welch EM 单调性，输出结构化 JSON 证书与确定性退出码（`0`/`2`/`3`）。
4. **完整交付闭环与多维度验证**：
   - 33 项三后端零警告测试（含白盒不变式、边界诊断与 `README.mbt.md` 可执行 `mbt check` 文档测试）。
   - 3 个可运行示例（`cmd/main`、`cmd/audit_suite`、`cmd/render_svg`）、`js/` CJS 导出、`tools/hmm.cjs`（27 项真实子进程 CLI 契约测试）、独立外部消费者 `examples/public_consumer` 三后端实跑、Mooncakes 包归档 + 9 项对抗变异拒绝门禁。
   - 独立 Clean-Room Python+NumPy+SciPy 对照验证覆盖全部 8 组模型/协方差配置：**全局最大数值误差 `6.395e-14`**，**JS/Wasm-GC/Native 三后端最大漂移 `3.553e-15`**；CI 流水线并自动安装真实上游 `hmmlearn` 做端到端交叉验证。

## 4. 开源合规与上游溯源

- 本项目采用 **Apache-2.0** 许可证（根目录 `LICENSE` 为 OSI 官方 11,358 字节逐字节原文，SHA-256 `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`，CI 持续校验）。
- 明确溯源并致敬上游 **`hmmlearn/hmmlearn`**（`https://github.com/hmmlearn/hmmlearn`，v0.3.3，**BSD-3-Clause**），在 [`NOTICE`](NOTICE) 中完整保留上游逐字版权与 BSD-3-Clause 许可条款，并在 [`SOURCES.md`](SOURCES.md) 逐项说明算法文献与基准数据来源。
