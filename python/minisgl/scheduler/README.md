# `minisgl.scheduler` — 请求调度与批处理

> 核心调度器，管理请求从到达至完成的整个生命周期。

## 文件说明

| 文件 | 用途 |
|------|------|
| `__init__.py` | 重新导出：`Scheduler`, `SchedulerConfig` |
| `config.py` | `SchedulerConfig`：所有调度器配置（模型、TP、缓存类型、批次限制） |
| `scheduler.py` | `Scheduler`：主调度器类，包含 `run_forever()` 循环 |
| `io.py` | `SchedulerIOMixin`：基于 ZMQ 的 I/O，接收消息和发送结果 |
| `cache.py` | `CacheManager`：封装 `kvcache/` 中的 `BaseCacheManager` |
| `table.py` | `TableManager`：管理页表和 token 池，用于请求到页的映射 |
| `prefill.py` | `PrefillManager`, `PrefillAdder`, `ChunkedReq`：Prefill 调度，支持分块 prefill |
| `decode.py` | `DecodeManager`：Decode 批次调度 |
| `utils.py` | `PendingReq`, `ScheduleResult`：调度数据结构 |

## 调度器主循环

调度器有两种循环模式：

### 普通循环（简单）
```
1. 接收消息（空闲时阻塞）
2. 调度下一批次（prefill 优先，然后 decode）
3. 运行前向传播
4. 处理结果（反分词、释放已完成请求）
```

### 重叠循环（优化）
```
1. 接收消息（有批次时不阻塞）
2. 调度下一批次
3. 重叠执行：引擎流上运行前向传播
            + 调度器流上处理上一批次结果
4. 同步流
```

重叠循环将 CPU 调度延迟隐藏在 GPU 计算之后。

## 请求生命周期

```
UserMsg 到达
    │
    ▼
PrefillManager.add_one_req() → PendingReq
    │
    ▼
PrefillManager.schedule_next_batch() → Batch(phase="prefill")
    │
    ▼（prefill 完成后）
DecodeManager.add_reqs() → 活跃 decode 请求
    │
    ▼
DecodeManager.schedule_next_batch() → Batch(phase="decode")
    │（重复直到完成）
    ▼
DetokenizeMsg 发送 → 请求释放
```

## 关键依赖

- **依赖于**：`minisgl.engine`, `minisgl.kvcache`, `minisgl.core`, `minisgl.message`, `minisgl.utils`
- **被依赖**：`server/`, `llm/`
