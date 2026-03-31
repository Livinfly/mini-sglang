# Mini-SGLang 模块指南

> 本文档解释 Mini-SGLang 的架构、数据流和模块间依赖关系。

## 系统总览

Mini-SGLang 是一个轻量级 LLM 推理框架。当用户发送请求时，数据流经以下组件：

```
用户请求
    │
    ▼
┌──────────────┐
│ server       │  FastAPI API 服务器（兼容 OpenAI 协议）
│ (api_server) │  接收 HTTP 请求，管理前端
└──────┬───────┘
       │ ZMQ（push/pull）
       ▼
┌──────────────┐
│ tokenizer    │  分词器工作进程
│ (server)     │  文本 ↔ token ID 互转
└──────┬───────┘
       │ ZMQ
       ▼
┌──────────────┐
│ scheduler    │  核心调度器（大脑）
│ (scheduler)  │  管理请求生命周期、批处理、KV 缓存
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ engine       │  前向推理引擎
│ (engine)     │  执行模型前向传播、CUDA 图
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ models       │  模型架构（Llama, Qwen3）
│ (models)     │  Transformer 解码器层
└──────┬───────┘
       │ 使用
       ▼
┌──────────────┐
│ layers       │  神经网络构建模块
│ (layers)     │  线性层、注意力、归一化、嵌入
└──────┬───────┘
       │ 使用
       ▼
┌──────────────────────────────────────┐
│ attention / kvcache / kernel / distributed │
│ 底层后端和 CUDA 内核                          │
└──────────────────────────────────────┘
```

## 模块间依赖关系图

```
server ──► scheduler ──► engine ──► models ──► layers
                │                       │         │
                ▼                       ▼         ▼
            kvcache ◄──────── attention ◄──── kernel
                │                                  │
                └──────────────────────────────────┘
                              │
                         distributed

core.py  ◄── 几乎所有模块都使用（Req, Batch, Context）
env.py   ◄── scheduler, attention, kernel 使用（环境变量配置）
utils/   ◄── 所有模块使用（logger, ZMQ, registry, 辅助函数）
message/ ◄── server, tokenizer, scheduler 使用（IPC 消息类型）
```

## 模块速查表

| 模块 | 用途 | 主要导出 |
|------|------|----------|
| `core.py` | 核心数据结构 | `Req`, `Batch`, `Context`, `SamplingParams` |
| `env.py` | 环境变量管理 | `ENV` 单例, `EnvInt/Bool/Float/Mem` |
| `utils/` | 通用工具 | `init_logger`, `Registry`, `ZmqPushQueue`, `call_if_main` |
| `message/` | IPC 消息类型 | `UserMsg`, `DetokenizeMsg`, `ExitMsg` |
| `server/` | FastAPI API 服务器 | `launch_server`, `ServerArgs` |
| `tokenizer/` | 分词工作进程 | `tokenize_worker`, `TokenizeManager` |
| `scheduler/` | 请求调度与批处理 | `Scheduler`, `SchedulerConfig` |
| `engine/` | 前向引擎与 CUDA 图 | `Engine`, `ForwardOutput` |
| `models/` | 模型架构 | `create_model`, `load_hf_weight` |
| `layers/` | 神经网络层 | `AttentionLayer`, `RMSNorm`, `Linear*` |
| `attention/` | 注意力后端 | `create_attention_backend`, `BaseAttnBackend` |
| `kvcache/` | KV 缓存管理 | `create_kvcache`, `BaseCacheManager` |
| `kernel/` | 自定义 CUDA 内核 | `indexing`, `store_cache`, `fast_compare_key` |
| `distributed/` | 张量并行 | `DistributedCommunicator`, `set_tp_info` |
| `benchmark/` | 性能工具 | `perf_cuda`, `benchmark_trace` |
| `llm/` | 高级离线 LLM API | `LLM` |

## 推荐阅读顺序（新手适用）

1. **`core.py`** — 先理解 `Req`、`Batch`、`Context`
2. **`env.py`** — 环境变量管理方式
3. **`utils/`** — 到处使用的通用辅助函数
4. **`message/`** — IPC 消息类型
5. **`layers/`** — 构建模块：线性层、注意力、归一化
6. **`models/`** — Llama/Qwen3 如何由层构建
7. **`kvcache/`** — KV 缓存存储和基数树
8. **`attention/`** — FlashAttention/FlashInfer 后端
9. **`kernel/`** — 自定义 CUDA 内核
10. **`distributed/`** — 张量并行
11. **`engine/`** — 带 CUDA 图的前向引擎
12. **`scheduler/`** — 核心调度器
13. **`tokenizer/`** — 分词工作进程
14. **`server/`** — API 服务器
15. **`llm/`** — 高级离线 API
