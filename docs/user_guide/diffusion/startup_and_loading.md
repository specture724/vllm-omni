# Diffusion Startup and Loading

## Unified startup

`--weight-backend unified` opts native MiniMax-H3 video into the new
loader, host storage manager, and offloader. `legacy` remains the default;
the thread controls and measurements below describe legacy loading. Unified
startup builds the model structure without payload reads, plans and confirms
placement, admits host memory, writes final weights, and commits runtime
ownership before compile setup and service admission.

Local host sharing is automatic when workers have compatible content, layout,
plan and kernel identities, and readable local sharing identity. Deployment
scope, boot identity, effective user, network/PID namespaces and memory cgroup are part of the
sharing contract. Incompatible or unavailable identities use private storage;
sharing is not enabled by the pinning flags. A shared writer produces and seals
the host copy; waiters map that copy. `host_share` reports the per-component
`writer`, `waiter`, or `private` role and the reason. Internal producer and
coordinator responsibilities do not make every worker a checkpoint writer.

Existing mappings survive writer exit. A later replica whose writer has exited
rebuilds a new shared copy under the freed socket name. Allow host capacity and
startup time for that rebuild; it does not reuse an exited writer's mapping.

Startup events use this stable prefix:

```text
[weight-management][stage <stage_id>][rank <rank>/<world_size>][startup] <event> key=value ...
```

| Event | What to inspect |
| --- | --- |
| `policy` | Canonical selection, source kind, pinning and registration ceiling |
| `legacy_vae_hint`, `legacy_resident_ignored` | Translation differences requiring a policy decision |
| `meta_materialized` | Per-component reader materialization bytes, including zero |
| `write_transient_peak` | Actual write-time transient peak and quantized-layer bound for quantized components |
| `component_plan`, `component_skipped`, `unit_resident` | Selected role/key, transport, Unit kinds/backend, and residency reasons |
| `host_share`, `host_admission` | Local writer/waiter/private choice and admission occupancy |
| `unit_transfer` | Registered or staging path, reason and bytes |
| `fully_resident` | Component residency; compile-mode downgrade when offloaded reads forbid graph capture |
| `startup_summary` | Private/shared/sharded host bytes, registered/staging/device-slot bytes, startup time |

Read each memory category separately; they overlap and must not be added into a
single footprint. See [weight memory metrics](../../design/metrics.md#path-6-diffusion-weight-memory)
and [host controls](cpu_offload.md#host-memory-controls). Host sharing eligibility
and memory admission are established during startup, not inferred from a model
name or GPU count.

## Legacy startup

Large diffusion models can take several minutes to load at startup. vLLM-Omni
loads safetensors shards in parallel to reduce this initialization time.

Multi-thread weight loading is enabled by default with four threads. No
configuration is needed for the default behavior.

## Configuration

| Parameter | CLI flag | Default | Description |
| --- | --- | --- | --- |
| `enable_multithread_weight_load` | `--disable-multithread-weight-load` | `True` | Pass the flag to disable multi-thread loading |
| `num_weight_load_threads` | `--num-weight-load-threads` | `4` | Number of parallel weight-loading threads |

!!! tip

    The default balances startup speed and disk I/O contention. Fast NVMe
    storage may benefit from more threads, while network storage or hard disks
    may not.

## Online Serving

```bash
# Default: multi-thread loading with four threads
vllm serve Qwen/Qwen-Image --omni --port 8091

# Increase the thread count
vllm serve Wan-AI/Wan2.2-I2V-A14B-Diffusers --omni \
  --num-weight-load-threads 8

# Disable multi-thread loading
vllm serve Qwen/Qwen-Image --omni --disable-multithread-weight-load
```

## Offline Inference

```python
from vllm_omni import Omni

# Default: multi-thread loading with four threads
omni = Omni(model="Qwen/Qwen-Image")

# Increase the thread count
omni = Omni(
    model="Wan-AI/Wan2.2-I2V-A14B-Diffusers",
    num_weight_load_threads=8,
)
```

## Reference Benchmarks

The following measurements were collected on NVIDIA H800 hardware. Treat them
as reference results rather than a guarantee for other storage or hardware
configurations.

| Model | Sequential loading | Multi-thread loading | Speedup |
| --- | ---: | ---: | ---: |
| **Qwen/Qwen-Image** (53.7 GiB) | 168 s | 27 s | **6.2x** |
| **Wan-AI/Wan2.2-I2V-A14B-Diffusers** (64.5 GiB) | 283 s | 56 s | **5.1x** |

For MiniMax-H3-Image on Ascend, see the
[NPU serving and VAE graph options](minimax_h3_image_npu.md). Compatible VAE graphs
default on with single-tile decoding and the native FP32 encoder. Approximate
batching and reduced precision require explicit configuration; eligible unquantized image
deployments also default to host-master AdaLN staging. The guide documents
explicit opt-outs and memory/precision limits.
