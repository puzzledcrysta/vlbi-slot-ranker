# VLBI 观测台时排期优选数据协议与接口规范

## 1. 核心候选对象字段（`AntennaSlotCandidate`）

| 字段名 | 类型 | 取值范围 / 约束 | 语义说明 |
| --- | --- | --- | --- |
| `proposal_id` | `str` | 非空字符串 | 天文观测提案唯一编号（如 `VLBI-26B-014`） |
| `station_code` | `str` | 非空大写代码 | 射电望远镜台站代码（如 `ALMA`、`IRAM`、`JCMT`） |
| `elevation_deg` | `float` | 有效区间 `[0.0, 90.0]` | 目标源地平仰角（度）；越界或非有限值视为遥测哨兵 |
| `uv_coverage_idx` | `float` | 有效区间 `[0.0, 1.0]` | 该台站在此窗口对干涉基线 UV 覆盖的贡献度 |
| `pwv_mm` | `float` | 有效区间 `[0.0, 500.0]` | 台站上空可降水量（毫米）；负值或极大值视为气象哨兵 |
| `system_temp_k` | `float` | 有限浮点数 | 接收机系统温度（K），允许携带大基准偏置（如 `1e8 + 140.0`） |
| `slew_seconds` | `float` | 有限浮点数 | 天线从上一目标转至本目标的耗时（秒），允许携带大偏置 |
| `rfi_occupancy_pct` | `float` | `[0.0, 100.0]` | 频段射频干扰占用率（百分比） |
| `science_merit_score` | `float` | 有限浮点数 | 科学评审目标优先级得分（排序回归监督目标） |
| `station_weight` | `float` | `> 0.0`（收镜槽可为 `0.0`） | 台站天线直径与灵敏度权重 |
| `is_stowed_slot` | `bool` | `True / False` | 标记收镜停机槽位或固定宽度微批补齐槽位（强制零贡献） |
| `window_ts` | `int` | UTC 秒级时间戳 | 观测窗口起始时间戳，大于 `cutoff_ts` 的未来窗口将被截断 |

## 2. 排序特征向量（固定 6 维顺序）

`FEATURE_NAMES = ("elevation_deg", "uv_coverage_idx", "neg_pwv_mm", "neg_system_temp_k", "neg_slew_seconds", "clean_spectrum_ratio")`

- 数值越大表示越有利于提升观测质量：仰角、UV 覆盖与洁净频谱占比取正向；大气水汽、系统温度与转台耗时取负向平移标准化值。
- 线性排序评分函数为：$\hat{y} = b + \sum_{j=0}^{5} w_j \cdot x_j$。
- 所有归约求和（有效权重总和、加权平方误差总和、各维梯度总和、偏置梯度总和）均通过精确二进制有理累加完成，确保不同批大小、打乱顺序与按台站分片结果严格对齐。

## 3. SQLite WAL 持久化表结构（`obs_vault`）

1. **`schedule_weight_versions`**：存储每次提交的排期权重向量、偏置、标定锚点 JSON、步数索引 `step_index`、父版本 `parent_version` 及活跃标记 `is_active`。
2. **`ranker_snapshots`**：保存每个版本的完整不可变快照（权重、标定、RFI 隔离清单快照、校验摘要 `digest_hex`），供原子回滚使用。
3. **`window_commit_log`**：以 `batch_id` 为唯一键记录已提交或被核对阻断（`COMMITTED` / `HELD` / `ROLLED_BACK`）的观测排期批次，实现严格幂等提交。每行附带排期单负载指纹 `payload_digest`（对全部观测槽字段的顺序无关 SHA-256）；同号重传时指纹不一致即拒收（`BatchPayloadMismatchError`），指纹一致则按已裁定回执幂等重放，不产生任何状态变更。
4. **`rfi_quarantine`**：按 `version_id` 与 `batch_id` 记录被隔离的强干扰台站槽位详情，回滚时严格按目标版本快照重建该表状态。

### 3.1 回滚时的提交日志裁定

回滚在与快照恢复相同的事务内对 `window_commit_log` 做单向裁定：

- **撤销（`COMMITTED` → `ROLLED_BACK`）**：结果版本不在回滚后活跃链上的已提交批次被标记为 `ROLLED_BACK`。被撤销的排期绝不重新生效：断线台站重传旧单时按 `ROLLED_BACK` 回执幂等补领，回执携带当前生效版本号 `active_version`，不再创建新版本。
- **暂挂跟随现行版本（`HELD` 重绑定）**：干扰暂挂批次在回滚后一律重绑定至现行版本（列与 `reconcile_json.base_version` 同步更新，并记录 `rollback_rebased_from` 审计字段）；若暂挂记录写入时调用方版本已失效（与回滚/并发提交相撞），落库前即重绑定至现行版本并保留 `original_base_version`。对账查询因此始终反映暂挂结果与现行版本。

## 4. 核对与阻断规则（`slot_reconcile`）

| 检查指标 | 默认阈值 | 触发动作 |
| --- | --- | --- |
| 五模式参考归约权重最大漂移 `max_weight_drift` | `<= 1e-11` | 超限阻断提交（`HELD`） |
| 更新前后参数 L2 跳变幅值 `weight_jump_norm` | `<= 1.5` | 超限阻断提交（`HELD`） |
| RFI 强干扰隔离占比 `quarantine_ratio` | `<= 0.75` | 超限阻断提交（`HELD`） |
| 有效参与归约样本数 `active_count` | `>= 1` | 为零时保持原版本并记录 `HELD` |

## 5. CLI 与 HTTP API 约定

### CLI 子命令（`python3 -m vlbi_slot_ranker.cli`）

- `demo`：在临时 SQLite WAL 库运行完整 VLBI 观测窗摄取、归一化、RFI 门控、归约、更新、核对与 Top-K 分配示例，输出 JSON 摘要。
- `bench --items <N> --batches <B>`：流式压测引擎吞吐率、耗时与 `tracemalloc` 峰值内存。
- `fault-replay`：执行五模式等价性模糊回放、并发乐观锁/幂等/回滚脏态隔离回放，以及并发回滚压测（在既有耗时与峰值内存上限内校验提交链完整性、快照一致性与"撤销不重效"裁定）。
- `serve --host <H> --port <P>`：启动多线程 HTTP JSON API 服务。

### HTTP 路由清单

- `GET /healthz` → `200 OK`，返回 `status`、`active_version`、`step_index`。
- `GET /routes` → `200 OK`，返回支持的所有方法与路径列表。
- `POST /api/vlbi/slots` → 接收 `batch_id`、`expected_version`、`cutoff_ts`、`micro_batch_size`、`top_k`、`slots[]`，执行排期对齐更新并返回核对报告与 Top-K 分配。乐观锁版本冲突返回 `409 optimistic_lock_conflict`；同号更换观测槽（负载指纹不一致）返回 `409 batch_payload_mismatch`；回滚后重传已撤销批次返回 `200` 且回执 `status=ROLLED_BACK`（不重新生效），回执中 `active_version` 为当前生效版本。
- `GET /api/vlbi/versions` → 返回全部版本历史与当前活跃版本。
- `POST /api/vlbi/rollback` → 接收 `target_version`，原子回滚并返回恢复后的快照与隔离区计数，以及本次撤销的提交数 `revoked_commit_count` 与重绑定的暂挂数 `rebased_hold_count`。
- `GET /api/vlbi/reconcile` → 可选参数 `?batch_id=...`，返回最近或指定批次的核对摘要与漂移指标，并附当前生效版本 `active_version`；暂挂批次返回的 `base_version` 为现行版本。
