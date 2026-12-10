> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# Reef Tank Biotope Alignment Engine (`reef_tank_biotope`)

`reef_tank_biotope` 是一个基于 Python 3.11 纯标准库实现的海洋水族馆大型珊瑚缸造礁群落候选分片聚合与数值对齐服务。系统面向多展区、多采样批次的珊瑚群落（如鹿角珊瑚、火柴头/榔头珊瑚、软珊瑚、钙藻附着群落）生境配型排序场景，保证单条、微批、整批、乱序、分群落分片以及含隔离/填充占位记录输入在最终聚合摘要与排序权重上保持严格一致。

提交语义为"活跃集幂等合并"：缸的活跃群落集合 = 所有 `committed` 分片 payload 按 `colony_id` 去重后的并集。每次生效提交都从该并集与缸的初始权重出发重新计算归一化、精确归约、异常门控与单步排序，因此分片大小、到达顺序、分次或整批提交、回滚后重算都得到同一摘要与权重。空批（全部被检疫/填充/未来日龄截断）与重复载荷记为 `noop`：只写审计记录，不新增版本、不推进围栏纪元、不改变权重与摘要，也不会让期望旧版本的并发提交失败；换幂等键重试同样只去重、不重复计入。

## 本地运行与探测

项目零第三方依赖，在本地 Python 3.11+ 环境可直接运行测试与命令行探测工具。

运行全量单元测试（`unittest` 与 `pytest` 均原生支持）：

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
pytest -q
```

运行内置 CLI 诊断、基准测试与故障回放命令：

```bash
PYTHONPATH=src python3 -m reef_tank_biotope.cli demo
PYTHONPATH=src python3 -m reef_tank_biotope.cli bench --items 240 --batches 12
PYTHONPATH=src python3 -m reef_tank_biotope.cli fault-replay
```

启动本地 HTTP API 服务（默认绑定 `127.0.0.1:8080`）：

```bash
PYTHONPATH=src python3 -m reef_tank_biotope.cli serve --host 127.0.0.1 --port 8080
```

## 架构与模块划分

代码按严格无环依赖（DAG）划分为 7 个独立业务子包与 3 个顶层编排入口：

| 子包 | 核心职责 |
| --- | --- |
| `tank_spec_ingest` | 珊瑚群落候选切片、按驯化天数因果截断、检疫缸与填充占位零贡献隔离、展区与群落规范排序 |
| `salinity_par_norm` | 面向 PAR 光照、碱度 dKH、盐度 PSU、水流速度的锚点平移中心矩标准化、零方差/空桶防护与极端热应激稳定置信缩放 |
| `coral_guild_reduce` | 基于 `fractions.Fraction` 量化有理数的跨群落精确归约器，保证分片合并与迟到群落撤回的代数等价性 |
| `bleach_drift_gate` | 热白化与化感异常群落衰减/隔离门控、极值对数域权重归一化与过期饲养版本号拒绝 |
| `biotope_rank_step` | 微批造礁配型排序梯度精确累积、L2 范数裁剪、成熟度学习率衰减与版本围栏校验 |
| `aquarium_wal_store` | SQLite WAL 持久化账本（`aquarium_revisions`、`biotope_commits`、`bleach_holds`），支持 `BEGIN IMMEDIATE` 乐观并发、幂等去重、迟到撤回与跨模块围栏回滚 |
| `reef_parity_probe` | 六种拓扑（单条/微批/整批/乱序/分群落分片/含占位隔离）数值一致性校验与 `tracemalloc` O(N) 线性内存基线探测 |

顶层入口包含 `pipeline.py`（端到端有状态编排）、`http_api.py`（标准库 `ThreadingHTTPServer` 路由与处理器）以及 `cli.py`（`demo`/`bench`/`fault-replay`/`serve`）。详细架构与接口契约见 [docs/DESIGN.md](docs/DESIGN.md) 与 [docs/SPEC.md](docs/SPEC.md)。

## HTTP API 概览

- `GET /healthz`：服务存活与 SQLite 日志模式检查。
- `GET /routes`：返回已注册路由清单。
- `POST /api/v1/reef/commit`：提交一个展区珊瑚群落微批周期，执行因果过滤、精确归约、异常门控与乐观并发落盘；无新增群落的周期以 `applied=false` 的 `noop` 记账，版本与权重不变。
- `GET /api/v1/reef/revisions?tank_id=<id>`：查询指定珊瑚缸当前活跃版本、历史检查点与隔离/撤回挂起记录。
- `POST /api/v1/reef/rollback`：将指定珊瑚缸原子回滚至目标检查点并递增围栏纪元，隔离所有未完成旧累加器，并按目标版本的分片集合精确重建摘要与权重。
- `POST /api/v1/reef/retract`：按幂等键撤回迟到或异常群落分片，并从剩余活跃分片精确重算摘要。

## 后续迭代方向

当前版本聚焦单机可复现数值内核与 SQLite WAL 事务边界，后续二期演进可沿以下方向扩展：

1. **多珊瑚缸联合配型与跨馆迁移约束**：引入多缸共享光照谱段与备选群落库存约束，支持跨展馆分片联合求解。
2. **异步传感器流式接入与周期快照归档**：增加增量检疫日志回放订阅与按周冷备快照压缩，减少长周期账本扫描开销。
3. **细粒度珊瑚种间化感矩阵排序**：将当前标量化感指数扩展为成对种间拮抗图特征，纳入排序梯度联合更新。

## Optional Docker Deployment

如需在独立容器中验证 HTTP API 服务，可使用内置容器配置一键启停（容器内仅使用 Python 3.11 标准库，无需联网安装依赖，宿主机映射端口 `18442`）：

```bash
docker compose up -d --build
curl -s http://127.0.0.1:18442/healthz
docker compose down
```
