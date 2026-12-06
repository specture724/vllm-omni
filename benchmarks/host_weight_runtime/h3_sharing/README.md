# Native H3 shared-weight measurements

This harness prepares and runs native H3 private/shared controls. It does not
establish a performance result. Run its CPU self-checks and every command that
imports, hashes or executes code inside a Slurm allocation. Final measurements
require root's final integrated commit and matching output/reconstruction gates.

The only private/shared intervention is `SysApi.probe_memfd` raising `OSError`.
Capacity admission, actual native constructors, Reader/Writer, online FP8 and
Offloader remain active. N1 records its actual private backend. No full model
or weight tensor is cloned for validation. Every canonical payload is hashed in
at most 4 MiB chunks, and every transferred byte is compared outside its timed
Unit window. AllGather validation broadcasts bounded pieces of actual owned
CPU shards and checks the assembled destination on every rank.

## Freeze inputs

Supply four JSON files. Keep the same files within a comparison:

- `config.json`: actual `OmniDiffusionConfig` constructor arguments for native
  `MiniMaxH3Pipeline`, online FP8, unified weights, the desired module/layer or
  AllGather policy, and the real local model path. Use the final public config
  after the remaining config changes land. There is no alternate config parser.
- `request.json`: the request below or the already accepted public H3 request.
- `assets.json`: local checkpoint/image/dependency/cache paths and thread count.
- `quality.json`: matching `head`, `status: "passed"`, and
  `native_output_gates`, `shared_reconstruction`, `sharded_reconstruction` all
  `"passed"`. Include the supporting evidence paths. This is a prerequisite,
  not a substitute for running those gates.

A current module-profile config is:

```json
{
  "model": "/path/to/MiniMax-H3/FL2VA",
  "model_class_name": "MiniMaxH3Pipeline",
  "task_type": "fl2va",
  "dtype": "bfloat16",
  "enforce_eager": true,
  "trust_remote_code": true,
  "cache_backend": "none",
  "cache_config": {"minimax_h3_adaln_cache": false},
  "model_loaded": {"text_encoder": true, "vae_encoder": true, "vae_decoder": true},
  "diffusion_attention_config": {"default": {"backend": "FLASH_ATTN"}},
  "weight_backend": "unified",
  "diffusion_offload": "module",
  "quantization_config": "fp8",
  "pin_cpu_memory": false,
  "vae_use_tiling": true
}
```

The launcher derives only `num_gpus`, SP=N/TP1/TE1/DP1 and a fresh deployment ID.
Workers construct the public configuration first, then assign the trusted internal
`deployment_id` before runtime launch. The ID is not a constructor keyword.
It records the resolved config. Private/shared runs otherwise use identical
config, source, checkpoint, policy, precision, reservation and placement.

```json
{
  "prompt": "A quiet cinematic night scene with matching ambient sound.",
  "keyframe": [448, 256, [96, 128, 160]],
  "sampling_params": {
    "height": 256, "width": 448, "num_frames": 96, "fps": 24,
    "num_inference_steps": 2, "seed": 42, "num_outputs_per_prompt": 1,
    "output_type": "np",
    "extra_args": {"task": "fl2va", "duration": 4.0, "aspect_ratio": "16:9",
                   "flow_shift": 12.0, "audio_flow_shift": 3.0, "preencode_mp4": false}
  },
  "expected_video_shape": [107, 256, 448, 3], "expected_video_dtype": "uint8",
  "expected_audio_shape": [1, 2, 142400], "expected_audio_dtype": "float32",
  "audio_sample_rate": 32000, "fps": 24
}
```

```json
{
  "checkpoint_root": "/path/to/MiniMax-H3/FL2VA",
  "container_image": "/path/to/native-image.sqsh",
  "runtime_roots": ["/path/to/h3-deps", "/path/to/deps"],
  "pythonpath": ["/path/to/h3-deps", "/path/to/deps"],
  "cache_root": "/path/to/local-runtime-cache",
  "threads_per_rank": 4
}
```

Freeze through a committed bootstrap on a compute node. The repository argument
is used only for Git objects; no author's index or working bytes are inspected.
The archive and its complete extracted tree, input files, runtime image/deps and
checkpoint files are verified. Source/checkpoint/dependency container mounts are
read-only; raw trials and ordinary runtime caches remain writable.

```bash
export PYTHONDONTWRITEBYTECODE=1
export GIT_OPTIONAL_LOCKS=0
unset VLLM_TARGET_DEVICE VLLM_PLUGINS OFFLOADER_TEST_REPO OFFLOADER_LOCAL_CACHE
FINAL_HEAD=<root-frozen-full-sha>
REPO=/path/to/git-repository
RUN=/path/to/audit/run-$FINAL_HEAD
BOOTSTRAP=/path/to/audit/h3-freeze-$FINAL_HEAD.py
git -C "$REPO" show "$FINAL_HEAD:benchmarks/host_weight_runtime/h3_sharing/host.py" > "$BOOTSTRAP"
python "$BOOTSTRAP" freeze --repo "$REPO" --head "$FINAL_HEAD" --root "$RUN" \
  --config /path/to/config.json --request /path/to/request.json \
  --assets /path/to/assets.json --quality /path/to/quality.json
export PYTHONPATH="$RUN/source"
```

## First GPU validation packet

Root chooses a live node with the staged native assets and submits the
allocation. Do not cancel another user's work. An exclusive 8-H20 allocation
with all 192 logical CPUs permits both NUMA cases; a 1536 GiB reservation is an
example ceiling, not a measured requirement. The actual catalog demand,
checkpoint-cache bound and current cgroup baseline must fit that reservation.
Additional demand must also fit the selected NUMA nodes' current free bytes.
An infeasible strict binding fails before backing allocation; the harness does
not spill to another node or serialize ranks to make a run pass.

Use a batch controller inside that allocation, rather than reserving a separate
controller step that would consume the memory needed by its child steps. Each
trial starts a fresh `srun`, process set and cgroup. Steps have a one-hour limit;
no allocation may exceed twelve hours. Split the formal matrix between
allocations if its observed duration will exceed that limit.

First run one N2 pair, without profiling. It is excluded from reported results:

```bash
python -m benchmarks.host_weight_runtime.h3_sharing.host plan --root "$RUN" \
  --ranks 2 --numa one --cpus 192 --memory-bytes 1649267441664 \
  --pairs 1 --validation
python -m benchmarks.host_weight_runtime.h3_sharing.host run --root "$RUN" \
  --ranks 2 --numa one --cpus 192 --memory-bytes 1649267441664 \
  --pairs 1 --validation
```

Inspect both trials' `result.json`, host PID/cgroup proof, rank JSONL, actual
backend, real/dummy quantization counts, canonical payload hashes, readonly
sealed inode inventory and complete bounded byte-validation records. Require
both requests' raw video/audio arrays to match. A partial or failed trial is
retained and cannot enter a performance summary.

## Formal matrix and interpretation

Use at least five adjacent private/shared cold pairs for each N=1/2/4/8 and
placement. For example, these are the formal N8 commands:

```bash
python -m benchmarks.host_weight_runtime.h3_sharing.host run --root "$RUN" \
  --ranks 8 --numa one --cpus 192 --memory-bytes 1649267441664 --pairs 5
python -m benchmarks.host_weight_runtime.h3_sharing.host run --root "$RUN" \
  --ranks 8 --numa two --cpus 192 --memory-bytes 1649267441664 --pairs 5
```

The default order measures the actual first native Worker request before Unit
probes. `--probe-first` selects a separate run directory for first-Unit transfer
measurements; its later first-forward latency must be labelled as having prior
Unit activity. `--pairs 1 --warmup` and `--pairs 1 --diagnostic` create separate,
excluded warm-weight and profiling trials. Perform any desired warmup before
the reported cold pairs, and preserve its artifacts. Cold trials require every
selected checkpoint file to have zero resident pages after FADV_DONTNEED.

Repeat the frozen config for module, layerwise and AllGather as needed; do not
mix them in one comparison. Singleton AllGather remains rejected by production
planning. This harness's unified work guards do not apply to a legacy run:
legacy/unified first-request controls require their own matching public/native
output evidence, and legacy transfers are not `UnitTransfer` measurements.

```bash
python -m benchmarks.host_weight_runtime.h3_sharing.summary \
  "$RUN/n8-two-reported-request-first" > /path/to/audit/summary.json
```

The summary retains failed/incomplete attempts, rejects diagnostic or incomplete
work, checks equal canonical bytes and raw outputs, and reports medians, ranges
and paired ratios. `launch_to_ready` includes worker process spawn, imports and
groups; `startup` is the common pure-load window after preparation. The separate
step-launch clock also includes container/provenance controls. First-request
rank and common wall times are distinct. CUDA-event copy brackets and completed
common Unit walls remain separate. Each common window keeps the requested
logical payload in `requested_unit_bytes`, which the following validation checks.
The window's `h2d_completed_bytes` counts actual copy events completed in that
window, including successor prefetch. The summary derives
`h2d_completed_bytes_per_second` only from that copy count and the common wall.
Per-rank `available_before_enter` identifies a resident or prefetched Unit after
preceding device work completes. Such a Unit can require zero H2D bytes in its
own window. Request-first probes can retain warm ring contents; probe-first
probes can prefetch later Units. Neither resets the production ring.
CUDA event brackets include staging gaps and are not hardware active-DMA
counters. Do not add rates from different windows.

`memory.current` maxima are sampled lower bounds. Kernel `memory.peak`, when
available, PSS, VmHWM, anon/file/shmem and CUDA allocator peaks are separate
fields. File includes shmem. Unique sealed inode allocation is counted once;
per-rank source virtual-page observations are not unique physical PFNs or
independent copies of shared RSS. CPU affinity, strict memory policy, GPU
UUID/PCI locality and actual `numa_maps` are retained with raw trials. Profile a
material regression and name the measured limiter before changing production
code or accepting a speed claim. No numerical acceptance threshold is invented.

## Quantization work counters

Startup records actual Reader returned bytes, concrete preweight bytes after
allocation, compact materialization output bytes, and native FP8 kernel input
elements and bytes. Complete, owned, and dummy paths have separate labels.
Empty and scalar-only shard owners still produce a completed layer record with
zero weight kernel inputs. Shard-group membership and native TP statistic-group
membership are recorded separately. Missing hooks, unfinished layers, or a
kernel input count that differs from the observed producer fail the trial.
These counters describe work. They do not measure physical RAM, raw checkpoint
I/O, or quantization latency.
