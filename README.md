> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# vlbi_slot_ranker

射电干涉阵（VLBI）多台站天线观测台时排期优选微批分片聚合与数值对齐引擎。

本仓库面向跨台站天文观测窗口调度与排序评分场景，采用 Python 3.11 纯标准库实现，无第三方运行时依赖，可在本地环境秒级运行单测、CLI 诊断与 HTTP 服务。

## 快速开始（本机纯 Python）

在项目根目录直接运行全量单元测试与核心 CLI 命令：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

如果本地已安装 `pytest`，也可以直接运行：

```bash
PYTHONPATH=src pytest -q
```

运行内置端到端示例、流式压测与故障回放验证：

```bash
PYTHONPATH=src python3 -m vlbi_slot_ranker.cli demo
PYTHONPATH=src python3 -m vlbi_slot_ranker.cli bench --items 600 --batches 30
PYTHONPATH=src python3 -m vlbi_slot_ranker.cli fault-replay
```

启动内置标准库 HTTP 服务（默认监听 `0.0.0.0:18492`）：

```bash
PYTHONPATH=src python3 -m vlbi_slot_ranker.cli serve --host 127.0.0.1 --port 18492
```

## 核心能力与架构概览

项目按严格无环依赖拆分为 8 个业务子包（位于 `src/vlbi_slot_ranker/`）：

- `dish_ingest`：观测台时候选微批切分、收镜填充槽位掩码标记、未来调度窗口截断过滤与按台站分片。
- `baseline_norm`：从持久化版本读取标定基准，完成仰角、UV 覆盖度、大气水汽（PWV）、系统温度（Tsys）与转台耗时的平移不变缩放、气象哨兵隔离及零方差保护。
- `rfi_gate`：强射频干扰（RFI）台站离群检测、平滑降权与隔离裁决，以及有效基线台站数量门限仲裁。
- `array_merge`：基于规范键顺序与精确有理累加的跨台站特征与排序梯度归约器，保障单条、微批、全窗、乱序与台站分片五种执行路径结果一致。
- `window_rank`：排序梯度 L2 范数裁剪、逆时间学习率衰减更新，以及确定性平手裁决的观测台时 Top-K 分配。
- `obs_vault`：基于 SQLite WAL 的排期权重版本库，维护版本快照、提交日志与 RFI 隔离记录，支持乐观锁校验、负载指纹幂等（同号改动拒收）与原子回滚隔离（撤销批次单向转为 `ROLLED_BACK` 不再生效，暂挂批次重绑定至现行版本）。
- `slot_reconcile`：更新前后台时排序得分核对摘要、跨台站漂移观测指标及异常批次提交阻断。
- `array_bench`：五模式数值等价回放验证器、并发版本冲突与回滚脏态隔离回放、并发回滚压测（守住既有耗时与峰值内存上限）以及基于 `tracemalloc` 的线性有界内存流式压测。

详细设计边界与数据协议见 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)。

## HTTP API 端点

服务由标准库 `http.server.ThreadingHTTPServer` 驱动，提供以下 JSON 接口：

- `GET /healthz`：服务存活与当前活跃权重版本健康检查。
- `GET /routes`：返回全部已注册路由与请求说明。
- `POST /api/vlbi/slots`：提交一批多台站观测台时候选记录，执行对齐归约、RFI 门控、核对摘要及可选持久化提交。
- `GET /api/vlbi/versions`：查询历史排期权重版本列表与活跃版本详情。
- `POST /api/vlbi/rollback`：按目标版本执行原子回滚，同步恢复权重与 RFI 隔离态。
- `GET /api/vlbi/reconcile`：查询最近一次或指定批次的数值核对与漂移诊断摘要。

## 可选容器化运行（Docker Compose）

如需在独立容器中启动 HTTP API 服务，可使用单服务容器编排（映射端口 `18492`）：

```bash
docker compose up -d --build
curl -fsS http://127.0.0.1:18492/healthz
```
