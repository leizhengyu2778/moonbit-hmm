# MoonBit HMM 项目申报书

## 1. 项目名称

MoonBit HMM：`hmmlearn` 隐马尔可夫模型库的纯 MoonBit 1.0 忠实移植与可审计概率推理内核（模块名 `leizhengyu2778/hmm`）

## 2. 项目简介

MoonBit HMM 是面向经典 Python 概率图模型库 **`hmmlearn/hmmlearn`**（v0.3.3，BSD-3-Clause）**四大高频核心 MLE/EM 离散与连续模型**（`CategoricalHMM`、`GaussianHMM`、`PoissonHMM`、`GMMHMM`）的纯 MoonBit 1.0 忠实移植项目。项目基于 `moonc >= 1.0.0-rc3`（已实测通过 `moonc v1.0.0-rc3+59b6157b9`），零第三方运行时依赖（仅依赖 `moonbitlang/core`）、零 C FFI、全仓所有非测试 `.mbt`（核心库、`js/`、`cmd/*` 与 `examples/public_consumer/`）零 `unwrap()` / 零 `panic()` / 零 `abort()` / 零 `_ => ()` 且零构造/底层越界 panic 路径，统一支持 JS、Wasm-GC 与 Native 三后端。核心构建了无下溢对数空间（log-space）前向-后向推理、因果在线滤波 $P(z_t \mid x_{0:t})$（`filter_proba` / `predict_next_state_proba`）、状态后验 $\gamma_t(i)$、边际转移期望 $\xi_t(i, j)$、Viterbi 与 MAP 解码、多序列 `lengths` 批处理、Baum-Welch EM 无监督训练、确定性多种子重启 `fit_best` 与自动化 AIC/BIC 隐状态数选择（`select_best_*`）；完整实现 **`CategoricalHMM`**、**`GaussianHMM`**（全部 4 类协方差：`Spherical`/`Diag`/`Full`/`Tied`）、**`PoissonHMM`** 与 **`GMMHMM`**（全部 4 类协方差）；内置两大真实科学物理观测数据集（USGS 1900–2006 全球 7 级以上大地震年频次公有领域序列 `17 U.S.C. § 105` 与黄石公园 Old Faithful 间歇泉 272 样本双变量物理观测序列，W. Härdle 1991 录载），并原生提供独立概率守恒与 EM 单调性审计证书（`HmmAuditCertificate`）、防重键/防未知键/防声明维度冲突且兼容 UTF-8 BOM/CRLF 与 64 位 `UInt64` 种子的严格 JSON 编解码（`HmmWorkload::validate`）、零依赖三面板离线 SVG 可视化及 9 子命令 hardened Node.js CLI（`tools/hmm.cjs`）。超出核心 MLE/EM 范围的扩展分支（变分贝叶斯 `vhmm`、`MultinomialHMM` 与 GPU 加速）明确界定为规范外非目标边界。

## 3. 项目方向、通用性与生态复用价值说明

- **方向**：基础科学计算库 / 概率统计与时序机器学习内核 / 可审计跨端推理引擎。
- **通用性与生态可复用原语（非单一细分场景工具）**：本项目并非绑定单一垂直行业的孤立脚本，而是沉淀了一套可被 MoonBit 生态下游项目直接组合复用的通用数值与概率基础设施：
  1. **通用数值与线性代数原语 (`math_util.mbt`)**：无溢/无下溢 `logsumexp` / `logaddexp` / `log_normalize`、对称正定矩阵 Cholesky 分解与 `spd_logdet_and_inv`、Godfrey 9 项 Lanczos `lgamma` 与精确 `log_factorial`、马尔可夫链平稳分布求解器、确定性跨端 SplitMix64 + Box-Muller + Knuth/Hörmann PTRS 采样器与 K-means++ 聚类初始化；
  2. **通用序列隐状态引擎 (`core.mbt`)**：模型无关的 `forward_log`、`backward_log`、因果在线滤波 `compute_filtered_log` / `predict_next_state_proba`、后验平滑 `compute_posteriors_log`、边际转移 `compute_xi_sum_log`、`viterbi_log`、`map_decode` 与 `HmmAuditCertificate` 守恒审计器，既可服务四大内置 HMM 模型，也可作为底座支撑下游自定义发射分布（如语音声学模型、生物序列 HMM、金融波动率状态空间模型与边缘端 Wasm-GC 在线状态估计）；
  3. **多形态集成路径**：项目遵循 MoonBit 1.0 `moon.mod` + `moon.pkg` 规范并通过洁净打包归档及独立外部消费者 `examples/public_consumer` 三后端验证，已正式发布至 `mooncakes.io`（`https://mooncakes.io/docs/leizhengyu2778/hmm`，支持 `moon add leizhengyu2778/hmm@0.2.3` 直接嵌入浏览器 Wasm-GC 应用、Native 服务与下游库），同时提供零依赖 `js/` CJS 导出与 9 子命令 `tools/hmm.cjs`（含 `filter` 与 `select`）接入现有数据处理与 CI 门禁流水线。
- **生态查重与相邻包差异对比（2026-12-28 实时核查）**：于 **2026-12-28** 通过自动化概念与同义词扫描（`hmm`/`hmmlearn`/`hidden-markov`/`baum-welch`/`viterbi`/`forward-backward`/`gmmhmm`/`markov`/`crf`）覆盖 `mooncakes.io` 全量索引（**4,936 个包**）及 GitHub `language:MoonBit` 公开仓库，未发现通用生成式隐马尔可夫模型库或 `hmmlearn` 移植竞品。检索到的全部相邻包对比如下：

| 生态包 / 仓库 | 来源与最新状态 | 建模范式与功能边界 | 与本项目（`moonbit-hmm`）的核心差异 |
| --- | --- | --- | --- |
| **`PaperY0/crf@0.3.1`** | `mooncakes.io`（2026-12-06 更新） | 判别式线性链条件随机场（Linear-Chain CRF）离散序列推理（Viterbi / MBR / n-best） | 仅支持判别式离散特征打分与推理，不包含生成式隐马尔可夫联合概率建模，不支持 Baum-Welch EM 无监督参数学习，也不具备连续多元高斯（4 类协方差）、泊松计数或 GMM 发射分布与采样能力 |
| **`LL124-Arch/mooncrf@0.1.1`** | `mooncakes.io`（2026-11-30 更新） | 判别式线性链 CRF 离散序列标注库 | 同样局限于判别式离散序列标注，缺少生成式 HMM 联合似然、无监督 EM 参数估计、多维连续/计数分布及概率守恒审计能力 |
| **`vv0101v01/markov`** | GitHub（2026-12-12） | 范畴论 Markov Categories 公理检查器 | 属于形式化/范畴论抽象验证，与隐马尔可夫统计建模、EM 参数估计及真实时序推理无关 |
| **本项目（`leizhengyu2778/hmm@0.2.3`）** | `https://mooncakes.io/docs/leizhengyu2778/hmm`（已上线 `HTTP 200`） | 纯 MoonBit 1.0 生成式 HMM 完整核心套件（`Categorical`/`Gaussian` 4 协方差/`Poisson`/`GMM` 4 协方差 + `select_best_*`） | 覆盖生成式联合概率、无监督 Baum-Welch EM 与多种子 `fit_best`、自动化 AIC/BIC 状态数选择、因果在线滤波 `filter_proba`、两大真实物理数据集（USGS + Old Faithful）、独立 `HmmAuditCertificate` 与 12 组 SciPy / 上游 `hmmlearn 0.3.3` 对照验证 |

## 4. 预期使用场景（3 个跨角色端到端真实案例）

1. **地球物理/AIOps 计数事件流的真实历史数据模型选择与在线状态估计（`PoissonHMM` + 真实 USGS 1900–2006 地震数据）**
   - **目标用户与问题**：科研分析、工业监控与 AIOps 团队需要识别非负整数计数序列（地震频次、服务器错误突发、请求到达率）背后的隐状态体制数，并在无未来信息泄露下实时估计当前状态。
   - **真实公开案例与可复现输出**：直接内置美国地质调查局（USGS，`earthquake.usgs.gov`）1900–2006 年全球 7 级以上大地震年频次序列（$T = 107$ 年，公有领域 `17 U.S.C. § 105`，亦为 `hmmlearn` 官方 `PoissonHMM` 基准数据集，位于 `examples/usgs_earthquakes_poisson.json` 与 `benchmark_usgs_earthquakes`）。执行 `moon run cmd/main --target wasm-gc` 或 `node tools/hmm.cjs filter examples/usgs_earthquakes_poisson.json`：多种子 `fit_best` 实测 3 状态（Quiet/Moderate/Active）模型将 BIC 从单状态 i.i.d. 泊松的 **`788.51`** 显著降至 **`708.46`**（$\Delta\text{BIC} = -80.05$，`LL = -328.53`，`certified = true`），同时 `filter_proba` + `predict_next_state_proba` 输出严格因果的逐年滤波后验与下一年体制预测分布（末帧与平滑后验误差 `< 1e-12`）。
2. **连续多维时序的真实物理体制切换、自动 BIC 选模与离线可视化（`GaussianHMM` / `GMMHMM` + 真实黄石 Old Faithful 间歇泉数据 + `svg.mbt`）**
   - **目标用户与问题**：量化研究、工业设备振动/传感器遥测与 Wasm-GC Web 前端工具需要在零 Python 后端依赖下，对二维或多维相关连续序列完成自动状态数选择、非对称转移识别并直接渲染诊断图表。
   - **真实公开案例与可复现输出**：内置黄石国家公园 Old Faithful 间歇泉连续 272 次 `(喷发时长, 等待间隔)` 双变量物理观测序列（`examples/old_faithful_gaussian_full.json` / `benchmark_old_faithful`，W. Härdle 1991 所载经典物理测量数值，区分于 Azzalini & Bowman 1990 的 299 样本序列；仅独立重新编码原始客观测量数值，属不可版权化自然物理事实）。运行 `node tools/hmm.cjs select --min-states 1 --max-states 3 --criterion bic examples/old_faithful_gaussian_full.json` 与 `moon run cmd/main --target wasm-gc`：Full 协方差 `GaussianHMM` 将 BIC 从单态的 **`2607.62`** 骤降至双态的 **`2265.08`**（$\Delta\text{BIC}=-342.54$，3 态精细模式 `2257.28`），精确捕捉物理非对称马尔可夫转移 **$P(\text{Long}\mid\text{Short}) = 0.9382$**（且与独立 SciPy 似然误差 `0.000e+00`、三后端漂移 `0.000e+00`）；执行 `moon run cmd/render_svg --target wasm-gc > regimes.svg` 或 `node tools/hmm.cjs svg --fit examples/regime_gaussian_full.json market.svg` 一键生成含转移图、EM 收敛曲线、Viterbi 色带与 LL/BIC 认证徽章的单文件离线 SVG（Native Release 仅 `19.36 ms`）。
3. **跨端嵌入式库集成与 CI 概率守恒门禁（`examples/public_consumer` + `tools/hmm.cjs`）**
   - **目标用户与问题**：下游 MoonBit 应用与自动化流水线需要保证 JS、Wasm-GC、Native 三端训练/解码结果一致，且能自动拦截非正定协方差、非法参数或未守恒模型上线。
   - **端到端验证与输出**：利用 SplitMix64 + Box-Muller + Knuth/Hörmann PTRS 确定性采样与严格防重键/防未知键 JSON 往返编解码（`HmmWorkload::validate`），外部消费者 `examples/public_consumer` 在 `js`/`wasm-gc`/`native` 三端实现 `< 1e-10` 漂移并生成逐字节一致的 `10,135 B` SVG；CI 流水线调用 `node tools/hmm.cjs validate/score/filter/decode/fit/select/sample/audit/svg`（`"schema": "moonbit.hmm.v1"`、`--stdin`、`--out --exclusive` 原子写及 `0`/`2`/`3` 确定性退出码），在非法字段、错误维度、越界选模参数或不可达零概率序列上 fail-closed 拦截。

## 5. 拟实现的核心功能与验证边界（均已实现并通过验证）

- **数值稳定 Log-Space 推理、在线滤波与线性代数内核 (`math_util.mbt`, `core.mbt`)**：完整实现极值平移 `logsumexp`/`logaddexp`/`log_normalize`、对称正定矩阵 Cholesky 分解与 `spd_logdet_and_inv`、Godfrey 9 项 Lanczos `lgamma` 与精确 `log_factorial`、部分主元高斯消元+阻尼幂迭代平稳分布求解、确定性 SplitMix64 + Box-Muller + Knuth/Hörmann PTRS 泊松采样器与 K-means++ 初始化；完整实现 log-space Forward、Backward、因果在线滤波 `compute_filtered_log` / `predict_next_state_proba`、$\gamma_t(i)$ 后验、$\xi_t(i, j)$ 边际转移期望、Viterbi 与 MAP 解码及多序列 `lengths` 批处理，在 $T=1{,}200$（$\log P < -1{,}500$）长序列零下溢，所有公开底层函数对非法或越界维度均 fail-closed 返回 `Err`。
- **四大高频核心 MLE/EM 离散与连续模型 (`categorical.mbt`, `gaussian.mbt`, `poisson.mbt`, `gmm.mbt`)**：
  - `CategoricalHMM`：离散观测、Dirichlet 先验与 `min_prob` 平滑、`params` 选择性冻结（非法 flag 严格拒收）、结构零保持、`score`/`score_samples`/`filter_proba`/`decode`/`predict`/`predict_proba`/`fit`/`fit_best`/`sample`/`aic`/`bic`/`stationary_distribution`/`audit`。
  - `GaussianHMM`：支持全部 4 种协方差（`Spherical`/`Diag`/`Full`/`Tied`）、中心化缓存协方差 M-step 消除灾难性抵消、`min_covar` 正定保护（含共线/病态矩阵递进抖动与严格 SPD 对角回退）、K-means++ 初始化、共轭先验、`filter_proba` 与 `fit_best`。
  - `PoissonHMM`：多维非负整数计数、`lambda=0` 边界精确处理、Gamma 先验、大/小 $\lambda$ 采样、`filter_proba`、`fit_best` 及内置真实 USGS 1900–2006 地震基准 `benchmark_usgs_earthquakes`。
  - `GMMHMM`：每状态 $M$ 个高斯混合分量（完整支持 `Spherical`/`Diag`/`Full`/`Tied` 4 类协方差）、双层 K-means++ 初始化、对数空间分量责任度 $\gamma_t(i, m)$、`filter_proba` 与 `fit_best`。
- **自动化模型选择、Fail-Closed 守恒审计、严格 JSON 往返、SVG 可视化与生产 CLI (`selection.mbt`, `json_codec.mbt`, `svg.mbt`, `js/`, `tools/hmm.cjs`)**：提供跨四大模型的自动化 AIC/BIC 状态数选择 `select_best_categorical`/`select_best_gaussian`/`select_best_poisson`/`select_best_gmm`（含多种子 `fit_best` 与逐候选审计）；独立 `HmmAuditCertificate` 校验初始/转移/发射归一化、Cholesky SPD、后验归一化、$\sum_j \xi_t(i,j)=\gamma_t(i)$、$|\log P_{\text{fwd}}-\log P_{\text{bwd}}|$ 与 fail-closed EM 单调性；JSON 编解码器（含 `HmmWorkload::validate`）拒绝重复键、未知字段、声明维度冲突、32 位整数溢出并支持全范围 64 位 `UInt64` 种子无损往返且兼容 UTF-8 BOM/CRLF；三面板 SVG 渲染器内置 LL/BIC 认证徽章、零标题重叠转移图布局、零 `NaN` 防护与 XML 转义；提供 `cmd/main`、`cmd/audit_suite`、`cmd/render_svg` 与 39 项契约测试通过的零依赖 Node CLI `tools/hmm.cjs`（9 子命令含 `filter` 与 `select`）；核心库及 `js/` 桥接层全程零 `unwrap()` panic 路径。
- **全量验证数据与明确非目标边界**：基于 `moonc v1.0.0-rc3+59b6157b9`，三后端 **52 项** MoonBit 测试（debug 与 `--release` 双模式全绿，含 7 项白盒不变式、17 项边界/安全/数值稳定性诊断、10 项综合与两大真实物理观测数据集测试及 6 项 `README.mbt.md` 可执行 `mbt check` 文档测试，`--deny-warn` 零警告）、`moonc >= 1.0.0-rc3` 门禁、`moon fmt --check`、`.mbti` 接口快照检查、Mooncakes 包归档 + 9 项对抗变异拒绝门禁、39 项 CLI 契约测试、独立外部消费者 `examples/public_consumer` 三后端实跑全部通过；**独立 Python+NumPy+SciPy Clean-Room 对照内核覆盖全部 12 组模型/协方差配置（全部 4 类 `GaussianHMM`、全部 4 类 `GMMHMM`、`CategoricalHMM`、`PoissonHMM`、107 年真实 USGS 地震 10 步 EM 与 272 样本真实 Old Faithful 间歇泉 10 步 EM + 因果滤波），10 组核心模型最大误差 `6.395e-14`（12 组全局最大误差 `4.547e-12`，Old Faithful 似然误差 `0.000e+00`），三后端最大漂移 `1.137e-12`（Old Faithful `0.000e+00`）**；5 轮中位 Native Release 耗时：`cmd/render_svg` **`19.36 ms`**、`cmd/audit_suite`（12 组含全 4 类 GMM、USGS 与 Old Faithful）仅 **`21.47 ms`**；CI 自动安装真实上游 **`hmmlearn 0.3.3`** 完成全 12 组端到端直连交叉验证（详见 `VALIDATION.md`）。本项目聚焦上述四大核心 MLE/EM 模型，变分贝叶斯 `vhmm`、多试验计数 `MultinomialHMM` 与 GPU 加速明确列为规范外非目标扩展，不纳入本版本承诺范围。

## 6. 项目移植与原创工程说明

- **原项目信息**：`hmmlearn/hmmlearn`（`https://github.com/hmmlearn/hmmlearn`，v0.3.3，原许可证 **BSD-3-Clause**；本项目许可证 **Apache-2.0**）。
- **Clean-Room 原创实现**：本项目以 `hmmlearn` 四大核心 MLE/EM 模型为算法规范与 API 对标蓝本，所有 MoonBit 源码、数值线性代数/特殊函数模块、对数空间推理/因果在线滤波/多种子 EM 与自动选模内核、独立概率守恒审计证书 `HmmAuditCertificate`、fail-closed JSON 编解码器、离线三面板 SVG 渲染器、hardened Node CLI 及 **12 组**独立 Python+SciPy + 上游 `hmmlearn 0.3.3` 对照验证框架均为纯 MoonBit 1.0 Clean-Room 独立实现，未拷贝上游 C++/Cython/Python 源码或链接外部运行时库。
- **与原项目相比的简化与 MoonBit 化重新设计**：聚焦高频核心 MLE/EM 套件，主动剔除 scikit-learn `BaseEstimator` 动态反射继承、`vhmm`、`MultinomialHMM` 与 C++/Cython 编译绑定；全面改为 MoonBit 强类型值结构体、显式枚举（`CovarianceType`/`DecodeAlgorithm`/`ModelSelectionCriterion`）与 `Result[T, String]` fail-closed 错误返回（核心库零 `unwrap()`），并新增原生 `HmmAuditCertificate` 守恒审计、因果在线滤波 `filter_proba`、自动化 AIC/BIC 选模 `select_best_*`、跨端确定性 SplitMix64 采样与零依赖离线 SVG 可视化，实现 JS / Wasm-GC / Native 三端零依赖同源运行。

## 7. 依赖与开源合规说明

- **运行时依赖**：无第三方依赖（仅依赖 MoonBit 标准库 `moonbitlang/core`）。
- **上游参考与许可保留**：忠实移植自 **`hmmlearn/hmmlearn`**（`https://github.com/hmmlearn/hmmlearn`，v0.3.3，**BSD-3-Clause License**）。根目录 `NOTICE` 完整保留上游版权与逐字 BSD-3-Clause 许可条款。
- **测试数据三级溯源（详见 `SOURCES.md` 与 `NOTICE`）**：
  - **Category A（原创合成，Apache-2.0）**：`examples/casino_categorical.json`、`weather_categorical.json`、`regime_gaussian_full.json`、`regime_gaussian_diag.json`、`counts_poisson.json`、`bimodal_gmm.json` 及 `benchmarks.mbt` 对应生成器；
  - **Category B（公有领域与不可版权化自然物理观测数据）**：
    1. `examples/usgs_earthquakes_poisson.json` 与 `benchmark_usgs_earthquakes()`：美国地质调查局（USGS，`earthquake.usgs.gov`）1900–2006 年全球 $M \ge 7.0$ 大地震年频次历史观测记录（$T = 107$，美国联邦政府公有领域 `17 U.S.C. § 105` 及不可版权化地球物理事实）；
    2. `examples/old_faithful_gaussian_full.json` 与 `benchmark_old_faithful()`：黄石公园 Old Faithful 间歇泉 272 次 `(喷发时长, 等待间隔)` 双变量物理测量序列（W. Härdle 1991 *Smoothing Techniques: With Implementation in S* 所载版本，区分于 Azzalini & Bowman 1990 的 299 样本 1985 年序列；仅独立重新编码原始自然测量数值，属不可版权化经验物理事实，参见 *Feist v. Rural*，未拷贝任何 R/GPL 源码或文档）。
  - **Category C（离线对照脚本与外部依赖，已通过 `.moonignore` 排除出发布包）**：`verification/verify_oracle.py` 为本项目原创 Apache-2.0 对照脚本，已通过 `.moonignore` 排除在 `mooncakes.io` 发布归档之外并由 `tools/verify-package.py` 机械校验；其调用的外部 `Python 3 + NumPy + SciPy`（`BSD-3-Clause`）及 CI 自动安装的 `hmmlearn`（`BSD-3-Clause`）仅在离线/CI 进程中运行，从未随库打包或链接。
- **本项目许可证**：**`Apache-2.0`**（根目录 `LICENSE` 为 OSI 官方 11,358 字节逐字节原文，SHA-256 `cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30`，已通过 `.gitattributes` 锁定 LF 行尾，并由 `tools/verify-package.py` 与 `verification/verify_oracle.py` 持续校验）。

## 8. 仓库信息与验证状态

- **仓库地址**：`https://github.com/leizhengyu2778/moonbit-hmm`
- **Mooncakes 在线包**：`leizhengyu2778/hmm@0.2.3`（`https://mooncakes.io/docs/leizhengyu2778/hmm`，支持 `moon add leizhengyu2778/hmm@0.2.3`）。
- **提交与 CI 门禁状态**：`main` 分支采用分阶段清晰提交记录（**20 个有效提交**，零大包 dump、零空提交），已连续通过 GitHub Actions CI **Run `52561355998`**、**Run `52668162416`** 与 **Run `52668576779`**（`ubuntu-24.04` + `moonc v1.0.0-rc3+59b6157b9`，全步骤绿灯：`check-moonc-version.py` 强校验 `moonc >= 1.0.0-rc3`、`moon fmt --check`、`moon info`、`moon check --target all --deny-warn`、52 项三后端 debug + `--release` 双模式测试含 6 项 `README.mbt.md` 文档测试、三后端 Release 构建、`moon package --list` + 9 项变异拒绝门禁、39 项 CLI 契约、独立外部包 `examples/public_consumer` 三后端实跑、全部 `cmd/*` 三后端实跑及 12 组独立 NumPy/SciPy + 上游 `hmmlearn 0.3.3` 实时交叉验证：`max dLL = 1.705e-13`，`max dEM_LL = 2.274e-12`，Old Faithful `dLL = 0.000e+00`）。
