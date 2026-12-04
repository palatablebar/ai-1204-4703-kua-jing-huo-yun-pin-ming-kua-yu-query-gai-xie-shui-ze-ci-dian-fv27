# 契约规范与持久化架构（`docs/SPEC.md`）

## 1. 模块依赖有向无环图（DAG）

所有跨模块依赖均严格通过目标模块的公开契约（`contracts.py`）或服务门面（`service.py`）进行，禁止穿透私有算法文件，亦无任何循环依赖：

- `token_offsets`（M1）-> 无业务模块依赖
- `tariff_glossary`（M2）-> `core.tariff_vault`
- `effective_epoch`（M3）-> `core.tariff_vault`
- `bilingual_expand`（M4）-> `core.tariff_vault`, `token_offsets`, `tariff_glossary`, `effective_epoch`
- `heading_ranker`（M5）-> `core.tariff_vault`, `bilingual_expand.contracts`
- `ambiguity_gate`（M6）-> `heading_ranker.contracts`
- `customs_trace`（M7）-> `core.tariff_vault`, `token_offsets.contracts`, `effective_epoch.contracts`, `bilingual_expand.contracts`, `heading_ranker.contracts`, `ambiguity_gate.contracts`

## 2. SQLite WAL 数据字典

持久化层由 `src/freight_hs_query/core/tariff_vault.py` 管理，文件数据库自动启用 `PRAGMA journal_mode=WAL` 与外键约束。

| 数据表 | 主键 | 核心字段与跨模块传播语义 |
| :--- | :--- | :--- |
| `tariff_epochs` | `epoch_id` | `effective_from`, `effective_until`, `status` (`STAGED`/`ACTIVE`/`RETIRED`/`CONFLICT_OVERLAP`/`ROLLED_BACK`), `lock_version`, `glossary_revision`, `glossary_digest` |
| `synonym_edges` | `edge_id` | 按 `epoch_id` 隔离的多语同义边 `(term_a, term_b, lang_a, lang_b, weight, hs_hint)`；`weight < 归并门槛(默认0.80)` 的边不参与并簇（TRAP-61） |
| `synset_members` | `(epoch_id, normalized_term)` | 顺序无关归并产出的 `synset_id`、`canonical_term`、簇最小边权 `min_edge_weight`、税则章 `chapter_code` 与关联 HS 提示列表；不同章税目永不并簇（TRAP-62） |
| `hs_headings` | `(epoch_id, hs_code)` | 税目中英名称、税率、词法关键词集与 12 维双语语义轴向量 |
| `expansion_cache` | `cache_key` | 绑定 `epoch_id + glossary_revision + glossary_digest + config_digest` 的双语词图缓存，指纹变化自动作废；缓存 JSON 内含逐节点 `edge_weight`、`semantic_similarity` 与 `semantic_evidence` 语义补漏证据 |
| `trace_receipts` | `trace_id` | 报关查询追踪单、跨模块纪元传播一致性标识 `proof_consistent` 与完整 JSON 证据链 |
| `epoch_audit_log` | `event_id` | 纪元登记、元数据修订、激活与回滚的状态迁移审计记录 |

## 3. 跨模块版本传播协议

当运维通过 CLI `activate-epoch` 或 HTTP `POST /api/epochs/activate`（或 `/rollback`）切换活跃税则纪元时：

1. `effective_epoch` 在 SQLite 事务中校验 `expected_version == lock_version` 且目标纪元非 `CONFLICT_OVERLAP`，原子更新旧 `ACTIVE` 为 `RETIRED`/`ROLLED_BACK`、目标纪元为 `ACTIVE` 并递增版本号。
2. `bilingual_expand` 每次读取当前 `ACTIVE` 纪元的 `(epoch_id, glossary_revision, glossary_digest)` 并比对 `expansion_cache` 记录；任何纪元/词典/配置指纹不一致均触发自动失效（`INVALIDATED_EPOCH_CHANGE` / `INVALIDATED_GLOSSARY_CHANGE` / `INVALIDATED_CONFIG_CHANGE`）并重算词图。
3. `heading_ranker` 严格依据 `ExpansionLattice.epoch_id` 从 `hs_headings` 加载对应年度税目目录与向量。
4. `customs_trace` 核验活跃纪元、扩展词图纪元与排序纪元三者完全一致，并生成带防篡改 `proof_digest` 的 `CustomsTraceReceipt`；若出现漂移则强制标记 `EPOCH_DRIFT_DETECTED` 并转为 `MANUAL_REVIEW`。

## 3A. 跨语语义补漏与边权端到端传播协议（TRAP-60 ~ TRAP-65）

1. **语义补漏召回（M2/M4）**：`bilingual_expand` 先做词面/子串匹配；对未产生任何字面命中的英文词元，`tariff_glossary.semantic_recall` 以领域关联词族亲和度叠加词元/字符二元语法与 Jaccard，计算确定性相似度，超过 `semantic_min_similarity`（默认 0.50）且簇 `min_edge_weight >= semantic_min_edge_weight`（默认 0.60）才召回；要求零字面重合，分布外词元相似度近 0 不产生候选。
2. **边权决定成员（M2）**：归并门槛 `min_edge_weight`（默认 0.80）以下的同义边不并簇；连接不同税则章（HS 前两位）词元的边一律拒绝，不同章税目不可并为一簇。归并两阶段顺序无关，打乱/翻转边输入得到相同 `synset_id` 与 `glossary_digest`。
3. **边权逐跳入图（M4）**：扩展节点权重 = 通道基础衰减 × 成员边权（取成员边权与簇边权下限的较小值）；语义节点权重 = `cross_lingual_decay × similarity × edge_weight`，严格低于字面命中。`ExpansionLattice.min_edge_weight` 与 `semantic_evidence` 随缓存持久化并可经追踪单回读。
4. **边权入排位（M5）**：`heading_ranker` 对融合分施加有界折损 `factor = 1 - edge_weight_max_penalty*(1-support)`，排序键以折损融合分优先、支撑边权次之，保证低边权候选不可反超；候选携带 `support_edge_weight` 与 `semantic_only`。
5. **边权入门控（M6）**：`min_edge_weight < min_edge_weight_auto_pass`（默认 0.60）或 Top 候选边权 < `min_top_candidate_edge_weight`（默认 0.65）时拒绝自动放行；仅语义补漏支撑的候选强制 `SEMANTIC_ONLY_RECALL_REVIEW`。排位与门控在同一次 `rewrite` 调用内基于同一份词图一次性切换，不存在半生效状态。


## 4. HTTP JSON API 与 CLI 契约

### HTTP 路由（容器内端口 `8000`，Compose 映射宿主机 `18203`）

- `GET /healthz`：健康检查与当前活跃税则纪元版本号。
- `GET /routes`：返回已注册路由清单。
- `POST /api/rewrite`：入参 `{"query": "...", "declaration_id": "..."}`，输出切分偏移、双语扩展词图、HS 税目候选排序、校准门控决策与追踪单。
- `GET /api/epochs`：列出全部税则纪元。
- `POST /api/epochs`：登记新税则纪元；若生效时间窗重叠返回 `409 Conflict` 并附重叠区间列表。
- `POST /api/epochs/activate`：入参 `{"epoch_id": "...", "expected_version": 1}`；版本号过期或窗口冲突返回 `409 Conflict`。
- `POST /api/epochs/rollback`：入参 `{"epoch_id": "...", "expected_version": 2}`；原子回滚并清理陈旧缓存。
- `GET /api/traces` 与 `GET /api/traces/{trace_id}`：检索持久化追踪单与跨模块纪元一致性汇总。
- `GET /api/cache/stats`：查看扩展词图版本缓存分布。

### CLI 子命令

- `python3 -m freight_hs_query.cli demo`
- `python3 -m freight_hs_query.cli degraded`
- `python3 -m freight_hs_query.cli rewrite --query "..." [--seed]`
- `python3 -m freight_hs_query.cli activate-epoch --epoch-id HS-2026-CN --expected-version 1 [--rollback]`
- `python3 -m freight_hs_query.cli trace [--trace-id TRC-... | --epoch-id HS-2025-CN]`
