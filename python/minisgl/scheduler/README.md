# `minisgl.scheduler` — Request Scheduling & Batching

> The core scheduler that manages the entire request lifecycle from arrival to completion.

## Files

| File | Purpose |
|------|---------|
| `__init__.py` | Re-exports: `Scheduler`, `SchedulerConfig` |
| `config.py` | `SchedulerConfig`: All scheduler configuration (model, TP, cache type, batch limits) |
| `scheduler.py` | `Scheduler`: Main scheduler class with `run_forever()` loop |
| `io.py` | `SchedulerIOMixin`: ZMQ-based I/O for receiving messages and sending results |
| `cache.py` | `CacheManager`: Wraps `BaseCacheManager` from `kvcache/` |
| `table.py` | `TableManager`: Manages page tables and token pool for request-to-page mapping |
| `prefill.py` | `PrefillManager`, `PrefillAdder`, `ChunkedReq`: Prefill scheduling with chunked prefill support |
| `decode.py` | `DecodeManager`: Decode batch scheduling |
| `utils.py` | `PendingReq`, `ScheduleResult`: Scheduling data structures |

## Scheduler Main Loop

The scheduler has two loop modes:

### Normal Loop (simple)
```
1. Receive messages (blocking if idle)
2. Schedule next batch (prefill first, then decode)
3. Run forward pass
4. Process results (detokenize, free finished requests)
```

### Overlap Loop (optimized)
```
1. Receive messages (non-blocking if batch exists)
2. Schedule next batch
3. OVERLAP: Run forward pass on engine stream
            + Process last batch's results on scheduler stream
4. Synchronize streams
```

The overlap loop hides CPU scheduling latency behind GPU computation.

## Request Lifecycle

```
UserMsg arrives
    │
    ▼
PrefillManager.add_one_req() → PendingReq
    │
    ▼
PrefillManager.schedule_next_batch() → Batch(phase="prefill")
    │
    ▼ (after prefill completes)
DecodeManager.add_reqs() → active decode requests
    │
    ▼
DecodeManager.schedule_next_batch() → Batch(phase="decode")
    │ (repeat until finished)
    ▼
DetokenizeMsg sent → request freed
```

## Key Dependencies

- **Depends on**: `minisgl.engine`, `minisgl.kvcache`, `minisgl.core`, `minisgl.message`, `minisgl.utils`
- **Depended by**: `server/`, `llm/`
