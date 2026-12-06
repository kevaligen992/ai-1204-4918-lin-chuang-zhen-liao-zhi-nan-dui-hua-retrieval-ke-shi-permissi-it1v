# Clinical RAG Guard 规格契约文档 (`docs/SPEC.md`)

## 1. 模块依赖 DAG 与跨模块状态传播

```text
M1 guideline_clause_splitter ──┐
M3 dept_acl_prefilter (WAL)  ──┼──► M4 clinical_hybrid_search ──► M6 evidence_cross_reranker ──► M8 conflict_adjudication ──┐
M5 edition_revocation_hub(WAL)─┘                                                                │                                 ├──► M7 clinical_rag_ledger (WAL + Atomic JSON)
M2 dialogue_coref_resolver ─────────────────────────────────────────────────────────────────────┘                                 │
                                                                                                 └───────────────────────────────────────────────────────────────┘
```

M8 读取 M4 授权活跃命中与 M6 校准排序结果，输出版本化冲突裁决报告；M7 将报告、政策版本/摘要与问诊单幂等键一并落盘。

跨模块状态与版本传播链路：
1. `edition_revocation_hub` 与 `dept_acl_prefilter` 将指南修订状态（含 `row_version` 与生效窗）和科室 ACL 规则持久化至 SQLite WAL，分别输出确定性 SHA-256 摘要 `edition_digest` 与 `acl_digest`。
2. `clinical_hybrid_search` 在任何 BM25 或稠密打分前执行双重硬裁剪（先过滤非活跃/已废止版本，再按科室/职称/密级过滤 ACL 拒绝项），并以 `SHA-256(code_version | edition_digest | acl_digest | config_digest | query_scope)` 作为缓存键；一旦发生版本废止、ACL 变更或超参修改，旧缓存立即失效。
3. `evidence_cross_reranker` 二次核验活跃版本集合，执行温度缩放概率校准与 OOD 距离拒识，并逐句校验引用摘录在原条文中的偏移有效性。
4. `clinical_rag_ledger` 对最终问答证据单执行零废止引用与零越权引用硬断言，写入 SQLite WAL（`qa_evidence_receipts`、`audit_interception_events`）并支持原子 JSON 导出。

## 2. 核心数学定义与数值容限

### 2.1 原文字符偏移映射（M1）
- 对每个基础字符及其后续组合变音符/变体选择符（Unicode 类别 `Mn/Mc/Me`、`\ufe0f`）组成字素簇 `[raw_start, raw_end)`，逐簇执行 NFKC 与变音符剥离，输出字符数组 `norm[0..L-1]` 与逐字符映射表 `span[k] = (raw_start, raw_end)`。
- 任意规范化子区间 `[a, b)` 回映原文半开区间 `[span[a][0], span[b-1][1])`，保证不变量：`raw_text[char_start:char_end] == clause.raw_text`。

### 2.2 权限裁决全序（M3）
对所有命中请求的 ACL 规则按四元组升序排序：
$$K(r) = (\text{priority\_rank},\ \mathbb{I}[\text{effect}=\text{ALLOW}],\ -\text{specificity}(r),\ \text{rule\_id})$$
最小键规则胜出，结果完全独立于规则写入或数据库扫描顺序；同优先级下 `DENY` 严格覆盖 `ALLOW`。

### 2.3 RRF 秩融合与 IPS 纠偏（M4）
- 仅在授权且活跃候选池 $\mathcal{C}_{\text{eligible}}$ 上计算 Okapi BM25（$k_1=1.5, b=0.75$）与 $d=64$ 维 L2 归一化稠密语义余弦相似度。
- 通道秩融合（对任意通道正数倍放缩严格不变）：
$$\text{RRF}(d) = \frac{w_{\text{lex}}}{k_{\text{rrf}} + \text{rank}_{\text{bm25}}(d)} + \frac{w_{\text{dense}}}{k_{\text{rrf}} + \text{rank}_{\text{dense}}(d)}$$
- 历史曝光逆倾向权重（IPS）：
$$p(r) = \max\left(p_{\min}, \frac{1}{r^{\alpha}}\right),\quad w_{\text{IPS}}(r) = \min\left(2.0, p(r)^{-0.35}\right)$$

### 2.4 LogSumExp 稳定相关性归一化（M4）
对任意极端分数向量 $x_1, \dots, x_n$（包含 $\pm 380$、$\pm 600$）：
$$m = \max_i x_i,\quad \text{LSE}(x) = m + \ln \sum_{i=1}^{n} e^{x_i - m},\quad P_i = e^{x_i - \text{LSE}(x)}$$
相对 60 位高精度 `Decimal` 基线的逐元素最大绝对误差要求 `< 1e-9`，且零 `NaN`/`Inf`。

### 2.5 温度缩放概率校准与 ECE（M6）
- 校准概率：$p_i(T) = \sigma((z_i - \delta) / T)$，其中 $T > 0$ 通过验证集二元负对数似然（NLL）最小化拟合。
- 期望校准误差（10 等宽分桶）：
$$\text{ECE} = \sum_{b=1}^{10} \frac{|B_b|}{N} \left| \text{acc}(B_b) - \text{conf}(B_b) \right|$$
- OOD 拒识门限：结合临床术语密度与最高条文词项覆盖率计算 `ood_distance`，当 `ood_distance >= 0.82` 时输出 `ABSTAIN_OOD`；当校准置信度 `< 0.56` 或词项覆盖率 `< 0.16` 时输出 `ABSTAIN_INSUFFICIENT_EVIDENCE`。

### 2.6 冲突剂量条款裁决全序与答复口径（M8）
- 冲突组键：`(condition_family, drug_canonical, renal_stratum_key)`，其中肾分层由剂量语句同段（跨 `。；;\n` 即切段）内的 `CrCl/eGFR` 区间或阈值规范化得到（如 `renal:crcl:15-49`、`renal:egfr:lt30`）；患者实测值（如 `CrCl 38`）从完整问诊文本解析，用于分层匹配特征，不与区间端点混淆。
- 冲突维度：`dose_value`（同固定计量基准下每日剂量差 `> dose_value_tolerance_mg_per_day=0.01` mg）、`dose_basis`（固定剂量 vs 体重剂量）、`frequency`、`route`、`adjustment_rule`（如一方明示“无需/不区分年龄体重减量”而另一方为“减量至/禁用”）。
- 候选排序键按版本化政策 `precedence_dimensions` 顺序构造（`asc` 取原值、`desc` 取负数值）：
  $$K_{conf}(c) = (\text{authority\_rank},\ -\text{stratum\_specificity},\ -\text{effective\_ordinal},\ -\text{calibrated\_prob},\ \text{clause\_id})$$
  权威层级由政策 `authority_tier_overrides`（按 edition_id）或标题关键词分类（`NATIONAL_GUIDELINE=1 < OFFICIAL_PROTOCOL=2 < DEPARTMENT_CONSENSUS=3 < PHARMACY_PROTOCOL=4 < AD_HOC=9`）确定性给出。
- 首个在实质维度（默认排除 `clause_id` 兜底键）上产生差异的维度为 `decisive_dimension`，裁决码取政策 `response_caliber.resolved_codes[dimension]`（如 `CONFLICT_RESOLVED_BY_AUTHORITY_TIER`）；若首个决定性维度仅为校准置信度且差距 `< calibrated_prob_margin=0.05`，按平局处理。
- 答复口径三态：无冲突 `NO_CONFLICT`；可由规则主推 `CONFLICT_PANEL_WITH_RULE_BASED_MAIN`（`decision=MAIN_SELECTED_BY_POLICY`，回执并列全部候选、标注 `is_selected_main` 与逐条取舍依据）；实质维度持平 `CONFLICT_SUBSTANTIVE_TIE_ESCALATE_SENIOR`（`decision=ESCALATE_SENIOR_REVIEW`，不指定主推剂量，并列面板 + 高年资复核）。
- 可复现键：`reproducibility_key = RC-<sha256({policy_version, policy_digest, query_text, 各组候选 clause_id/引文偏移/引文摘要/剂量/特征/排序键})[:20]>`，不含墙钟时间；同政策版本 + 同输入在回滚/重启后逐位一致。

### 2.7 引文逐字对齐与截断不变量（M1/M6/M8 共用）
- 坐标体系为指南原文 body 的 Python 码点半开区间；M1 不变量 `edition_body[clause.char_start:clause.char_end] == clause.raw_text` 成立。
- 任何引文 `q` 必须满足：
  $$\text{edition\_body}[q.char\_start:q.char\_end] = q.quoted\_excerpt$$
  或在仅持有条文时 `clause.raw_text[q.char_start-clause.char_start : q.char_end-clause.char_start] == q.quoted_excerpt`，且 `q.char_end-q.char_start == len(q.quoted_excerpt)`。
- 长条款截断时，摘录由原文切片在强句界（`。；;！？\n`）/弱界（`，、空格：`）处边界安全截取，且不得切入剂量保护区间；记录的起止必须是该实际切片的跨度，禁止“截断字符串但保留整条偏移”。截断标记 `…` 只允许出现在引文包装句中，不得进入 `quoted_excerpt`。M6 引用核验以带 `clause_char_start` 的偏移重切片作为通过条件。

### 2.8 问诊单幂等台账（M7/M8 入口）
- 问诊单标识：请求体 `consultation_id`（别名 `consultation_form_id`/`form_id`）或显式 `idempotency_key`（别名 `request_id`）；流水线内部键为 `"{doctor_id}::{consultation_id}"`，防止跨医师撞单。
- 台账表 `qa_evidence_receipts` 对非空 `idempotency_key` 建部分唯一索引 `ux_qa_receipts_idempotency`；带键回执的 `receipt_id = RCP-<sha256({idempotency_key})[:16]>`，与墙钟无关。
- 重试处理顺序：先按幂等键查台账，命中即返回已持久化回执（`idempotent_replay=true`），不重跑管线、不插入第二行回执、不重复写拦截事件；并校验请求指纹（医师身份/清权/时间戳/全部 turn 文本的规范 SHA-256），同键不同载荷返回 `409 IDEMPOTENCY_KEY_PAYLOAD_MISMATCH`。
- 裁决口径与校准参数版本库位于 `CLINICAL_RAG_CONFLICT_POLICY_DIR`（缺省与文件型 `CLINICAL_RAG_DB` 同级 `conflict_policy/`，再缺省仓库 `var/conflict_policy/`）：`versions/<version>.json` 不可变版本文档（含 `digest`）、`active.json` 活动指针、`activation_log.jsonl` 追加日志；`activate`/`rollback` 原子切换指针，回执固化 `conflict_policy_version`、`conflict_policy_digest` 与完整 `calibration_params` 快照。

## 3. 退化与拦截原因码表

| 原因码 | 产生模块 | 触发条件 |
|---|---|---|
| `ACL_EXPLICIT_DENY` | M3 | 命中显式拒绝规则（含同优先级拒绝覆盖放行） |
| `ACL_NO_MATCH_DEFAULT_DENY` | M3 | 未命中任何放行规则，触发默认拒绝 |
| `ACL_CLEARANCE_NOT_GRANTED` | M3 | 医师个人授权密级不包含目标指南密级 |
| `EDITION_WINDOW_OVERLAP` | M5 | 新注册活跃版本与同指南族现有活跃版本半开区间重叠，转入隔离表 |
| `INVALID_EFFECTIVE_WINDOW` | M5 | `effective_until <= effective_from` 非法时间窗 |
| `STALE_VERSION_CONFLICT` | M5 | 乐观锁 `expected_row_version` 与 WAL 当前 `row_version` 不一致 |
| `EDITION_REVOKED_PREFILTER` | M4 | 检索前裁剪已废止版本条文 |
| `EDITION_OUT_OF_WINDOW` | M4 | 检索前裁剪不在 `[effective_from, effective_until)` 内的过期/未生效条文 |
| `ABSTAIN_OOD` | M6 | 分布外非临床或无领域覆盖问题触发拒答 |
| `ABSTAIN_INSUFFICIENT_EVIDENCE` | M6 | 校准置信度或词项证据覆盖度低于安全门限 |
| `ABSTAIN_NO_AUTHORIZED_EVIDENCE` | M6 | 经权限与版本前置过滤后无可用有效条文 |
| `CONFLICT_RESOLVED_BY_AUTHORITY_TIER` | M8 | 同病症剂量冲突按权威层级优先级选定主推（回执并列全部条款与依据） |
| `CONFLICT_RESOLVED_BY_STRATUM_MATCH` | M8 | 首个决定性维度为患者分层精确匹配 |
| `CONFLICT_RESOLVED_BY_NEWER_EFFECTIVE_EDITION` | M8 | 首个决定性维度为版本生效时间新近性 |
| `CONFLICT_RESOLVED_BY_CALIBRATED_RERANK` | M8 | 实质维度持平时由 M6 校准置信度（差距超门限）裁决 |
| `CONFLICT_SUBSTANTIVE_TIE_ESCALATE_SENIOR` | M8 | 实质裁决维度不可区分，不强行指定剂量，并列面板并转高年资医师复核 |
| `IDEMPOTENCY_KEY_PAYLOAD_MISMATCH` | M7/API | 同一问诊单幂等键携带不同请求指纹，HTTP 返回 409 |
| `POLICY_VERSION_DIGEST_MISMATCH` | M8 | 同名政策版本内容摘要与已落盘版本不一致，拒绝静默改口径 |
