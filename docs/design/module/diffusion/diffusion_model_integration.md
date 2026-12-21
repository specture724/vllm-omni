---
title: Diffusion Model Integration
kind: module
status: draft
owners:
  - "@fhfuih"
  - "@Bounty-hunter"
  - "@wtomin"
  - "@RuixiangMa"
  - "@timzsu"
primary_code_paths:
  - vllm_omni/diffusion/models/**
  - vllm_omni/diffusion/model_loader/**
primary_code_path_owners:
  # Additional owner for model pipelines, not the shared loader
  - paths:
      - vllm_omni/diffusion/models/**
    owners:
      - "@wtz2333"
related_code_paths:
  - vllm_omni/diffusion/layers/**
  - vllm_omni/diffusion/lora/**
  - vllm_omni/diffusion/utils/**
depends_on:
  - diffusion_runtime.md
  - ../input_output_modality_contracts.md
validation_paths:
  - tests/diffusion/models/**
  - tests/diffusion/model_loader/**
  - tests/diffusion/layers/**
  - tests/diffusion/lora/**
upstream_refs:
  - diffusers.DiffusionPipeline
last_reviewed: 2026-12-06
---

# Diffusion model integration

Diffusion model integration owns pipeline contracts, registration, checkpoint
loading, adapters, shared layers, and model-specific processing.

## Candidate invariants

### DIFF-MODEL-INV-001: Pipelines implement one runtime contract

**Rule:** A pipeline MUST declare its supported modalities, configuration,
inputs, outputs, loading path, and runtime capabilities (including its
merged-LoRA capability via `SupportsMergedLoRA` or an explicit registry entry in
`vllm_omni/lora/capability.py`).

### DIFF-MODEL-INV-002: Registration is the selection boundary

**Rule:** Runtime code MUST select model implementations through the registry or
loader contract rather than scattered model-name conditionals.

### DIFF-MODEL-INV-003: Model code does not schedule requests

**Rule:** Pipeline code MUST NOT own admission, batching, cancellation, or
cross-stage routing.

### DIFF-MODEL-INV-004: Shared behavior stays shared

**Rule:** Model directories SHOULD contain only genuine model differences.

### DIFF-MODEL-INV-005: Rank-local work stays in step

**Rule:** A pipeline that runs work on a subset of ranks MUST publish that
work's failure to every rank before the next collective, so that no rank
waits on a collective whose peer has already left. The publication reaches
the peers only while every rank that ran the work can still get to the
publication point.

**Why:** The failure is not reported, it is only felt by the peers. The rank
that failed returns to its caller, while its peers block in the next
collective until the collective timeout expires, or - when the failed rank's
process has already died - continue with an empty payload and report
success. The process stays alive and keeps answering health checks, so the
server keeps dispatching work that cannot finish, and every later request
fails for the same reason.

**How to apply:** Wrap rank-local work in a try, publish the exception through
the pipeline's rank-failure helper, and call that helper on every rank
immediately after the rank-local work and before the next collective. The
helper is itself a collective, so every rank must call it even when it did no
rank-local work; a rank that skips it desynchronizes the group.

The publication is not unconditional. A failure that happens while a peer is
still inside a collective strands that peer: the peer blocks in the collective
until the timeout and never reaches the publication point, so the failure
stays unreported. The same holds when the failing rank skips a collective its
peers still have to run. A pipeline that has to publish such a failure has to
exchange the peers' status before they enter the collective they would
otherwise block in.

MiniMax-H3's `encode_prompt` runs the text encoder on the first
`text_encoder_tp_size` DiT ranks and broadcasts the result to the others. The
preparation step already published its failures this way, but the encoder
forward did not, so an encoder operator failure on rank 0 left the other
ranks in the broadcast without the failure.

The publishing helper has to match the set of ranks that ran the work. A
rank-0-only broadcast carries rank 0's failure and ignores every other rank's
payload, so it is the wrong helper as soon as more than one rank runs the
work: with `text_encoder_tp_size > 1` a non-zero encoder rank can fail while
rank 0 succeeds, and the rank-0 broadcast drops that failure. The surviving
ranks then enter the output broadcast, which every DiT rank has to join,
without the failure: they either wait there until the collective times out
or, when the failed rank's process has already died, continue with an empty
payload. That is the same divergence as the rank-0 case, not a smaller one.
When the failing rank is not fixed, the helper has to collect the per-rank
failure status and let every rank raise the same failure.

The encoder's own collectives limit what the publication can reach. With
`text_encoder_tp_size == 1` the encoder has no peer, so every failure of the
encoder work is publishable. With more than one encoder rank only a failure
that happens after the encoder ranks have completed their last internal
collective reaches the peers; a failure that strands a peer inside one of
those collectives, or between two of them, is not published.

Unified Diffusers construction uses the
[weight-management structure path](weight_management.md#diffusers-structure-construction).
The adapter retains orchestration and nonweight setup; declared HF components use
the shared Reader/Writer lifecycle. Legacy full-pipeline pretrained loading is
unchanged. This path adds no model-family migration or rule-table admission.

## Safe-change guide

Test registry selection, checkpoint loading, minimal inference, input and output
contracts, and every declared optional capability.

Qwen-Image-Edit-Plus initializes its Qwen2.5-VL encoder on CPU before sharding
and moving it to the execution device. Its non-persistent FP32 RoPE frequency
buffers must match Diffusers' CPU initialization: computing them on the
accelerator can change BF16 conditioning and image accuracy. The DiT retains
the loader's device context and the selected compilation and attention modes.

HunyuanImage3 uses `OmniDiffusionConfig.revision` for model configuration,
generation configuration, tokenizer, and weight loading, including preprocessing.
The shared-weight runtime pins remote loads to the commit resolved by AR;
local checkpoint directories must remain immutable throughout the session.

MiniMax-H3-Image resolves all requested release assets from the Hub, including
the PDD configuration and fused heads, tokenizer, processor, and VAE. Finding
`model_index.json` in a cold or partially populated cache does not establish
that these other required assets are available.

Native MiniMax-H3 unified construction uses the checkpoint's custom video and
audio VAE classes from configuration, without calling their tensor-reading
`from_pretrained` methods. Each retained video encoder/quant-convolution or
decoder/post-quant-convolution subtree has an explicit source. Audio sources
select retained codec children, including parametrized convolution originals
and persistent anti-aliasing filters. Released audio `weight_g`/`weight_v` keys
map to existing parametrization originals before dtype and completeness checks,
matching the legacy state-dictionary prehook. Decode-only and encode-only pruning,
wrapper aliases and module classes match legacy construction. Native DiT and
the custom 50-layer Qwen encoder retain their existing streamed writers.
Native H3 block forwards read the per-layer reference-KV index only when a
reference-KV state is active. Ordinary regional forwards reuse graphs across
block indices without unused integer guards. Active reference-KV keeps the
original layer routing; compile modes and Dynamo limits remain unchanged.
`test_minimax_h3_compile.py` checks real CPU block forwards with static and
dynamic settings through both regional compilation paths.
Native DiT grouped QKV weights and row scales enter the existing parameter
loader as separate Q/K/V descriptors. The loader selects TP rows and handles
meta destinations before reading payloads. Serialized packed quantization
tensors retain their existing reorder path.
The unified native encoder selects vision rotary arithmetic placement from the
whole pipeline's legacy load policy, including global online quantization.
BF16 CPU-offloaded initialization uses CPU; online FP8 and ordinary resident
CUDA initialization use CUDA. Structure construction retains only a small FP32
CPU table and device metadata. CUDA inverse frequencies and outer products are
computed on use in call-local tensors, without a persistent GPU cache. The
output then moves to the image-grid device. Module dtype casts preserve FP32
arithmetic, and legacy constructor placement remains unchanged.
For a quantized unified Qwen encoder, the existing checkpoint mapper groups
lazy source descriptors by destination layer before loading. Separate K/Q/V and
gate/up keys therefore complete one layer before another layer allocates
preweights. The cache contains descriptors, not checkpoint payloads. Legacy
encoder consumption order remains unchanged.

Unified native H3 Video constructs and invokes the native encoder on every
rank using the generic tiled text-encoder TP groups. Source declarations retain
the actual encoder shard coordinates. Rank zero alone tokenizes and processes
media; real token and vision tensors reach every participant before the generic
prompt-cache wrapper. Tensor-bearing input records coherently bypass that cache
on every rank, including repeated text-only passes. Rank zero remains the
conditioning output producer. External conditioning skips encoder work together.
Legacy and H3-Image retain their first-group-only construction and execution.
AllGather still rejects singleton identity groups and inconsistent estimated
shard layouts; this integration introduces no topology exceptions.

Unified disables the platform-inferred AdaLN host-staging default. Explicit
unified policy owns placement, while explicit legacy AdaLN staging is rejected.
The optional upscaler constructs its resizer from immutable checkpoint metadata
and declares a filtered source with a native dense copy writer. The Offloader
keeps `latent_upscaler.resizer` resident with role `other`; L04 still rejects
explicit offload selection. The legacy eager state reader remains intact.

Native H3 Video and H3-Image accept the strict boolean
`additional_config.text_encoder_cudnn_sdp`, which defaults to `true`.
Set it to `false` to exclude cuDNN SDPA from the Qwen encoder when checking
reproducibility across process restarts. The backend choice can change encoded
states relative to the default. The option applies to legacy and unified
construction; it does not change weight loading or offload policy.

VAE final storage remains FP32, with the existing backend-specific video
decoder linear FP16 rounding applied before catalog assembly. The native
writer captures each tensor's construction dtype before those final casts:
full/decode legacy loading rounds through the ambient stage dtype, while
encoder-only construction explicitly uses FP32. Unified writes preserve that
rounding rather than directly copying FP32 source bytes into final storage. DiT FP32
exceptions retain the native writer's validation. Unified media preparation
uses `execution_device()` and does not cast the whole VAE or install its
private legacy stagers. For requests with multiple outputs, returned decoded
tensors are staged to CPU before the next output's denoise pass, independently
of legacy offloader hooks. Single-output and stepwise requests retain their
outputs; each output entry point resets this decision for the current request.

The initial native unified profile requires eager FL2VA, floating-point checkpoints and
`cache_config.minimax_h3_adaln_cache=false`. Use the release's `FL2VA` directory
for the single-stage public entry point:

```python
from vllm_omni.entrypoints.omni import Omni

omni = Omni(
    model="/path/to/MiniMax-H3/FL2VA",
    model_class_name="MiniMaxH3Pipeline",
    task_type="fl2va",
    num_gpus=1,
    tensor_parallel_size=1,
    text_encoder_tp_size=1,
    dtype="bfloat16",
    trust_remote_code=True,
    enforce_eager=True,
    weight_backend="unified",
    diffusion_offload="module",
    cache_backend="none",
    cache_config={"minimax_h3_adaln_cache": False},
    pin_cpu_memory=False,
)
```

`module` stages text encoders and DiT while VAEs remain resident; `none` keeps
all weights resident. Legacy remains the default. The Loader accepts registered
CUDA per-tensor online FP8 with Cutlass; other quantization methods fail during
construction until their final layouts are registered. Released FastH3 and VDN
fusion-only paths have header-only constructors that retain native serving
checks and create VSA/VDN modules on meta. The unified Reader fuses their
original checkpoint tensors and supplies branch/gate assignments; legacy keeps
its eager fusion streams. Ordinary PEFT, PDD, regenerate adapters, modular
releases, optional sidecars, ControlNet and learned/replacement decoders are
rejected before their tensor reads. Generated adapter arithmetic tests establish
the loading foundation; actual native adapter inference still requires the
compatible release assets and model-output gates. This profile makes no performance or
quality claim. Module-offload acceptance is separate from resident inference.

The CPU fixture tests in
`tests/diffusion/models/minimax_h3/test_minimax_h3_unified.py` accept an explicit
metadata/source snapshot through `MINIMAX_H3_NATIVE_FIXTURE` and generate small
native safetensors locally; they do not download model payloads or establish
full-model GPU offload parity. The small native encoder cases in
`test_minimax_h3_encoder_participation.py` use real Gloo groups and ordered
AllGather transactions to check loaded bytes, outputs, repeated text/vision
passes, cache bypass, and sleep/wake. CPU stream substitutes do not establish
CUDA ordering, native checkpoint parity, or performance.

## Regenerate IC

IC owns its Ref2VA checkpoint, HyperFlow endpoints, silence and window schedule.
It shares the H3 draft, token budget, denoise and decode paths with the FL2VA
refiner. Both the draft and aligned output count toward each window's budget.
For variable-length MP4s, IC blends matching frames before the shared encoder
and copies AAC once. The HTTP layer passes `output_size` separately from `size`.

## HunyuanImage3 AR KV token identity

The HunyuanImage3 AR-to-DiT bridge carries the original prompt and generated
token IDs alongside display text. Scheduler preparation and worker execution
use those generated IDs for CoT sections, then build the uncached image suffix
with the existing template. Decoding and re-encoding generated text is not an
identity operation, even when the token count stays the same.

Before importing AR KV, the conditional prefix must match the original AR
sequence token by token. Dense reuse is bounded by the actual key and value
coverage of every decoder layer; native transfer uses confirmed computed-token
coverage. The closing CoT token remains outside the reused prefix. Dropping
cached thought tokens or receiving incomplete image/CFG coverage is rejected
before injection. Full recomputation can still drop thoughts. Standalone text
requests and AR outputs without a completed CoT retain their template path.

## Shared RMSNorm residual precision on NPU

The shared `RMSNorm.forward_npu` uses `torch_npu.npu_add_rms_norm` when `x`
and `residual` have the same dtype. With different dtypes, it materializes
`residual + x` using PyTorch's dtype promotion, then calls `npu_rms_norm`
with gamma converted to the sum's dtype. The returned residual and normalized
output preserve the promoted dtype.

Selection is automatic. Matching BF16 inputs use fusion, which can normalize
the sum before BF16 rounding; this policy does not enforce the native rounding
boundary for that case. Calls without a residual still use `npu_rms_norm`.

## MAGI-2 TurboVAE on Ascend

Acceleration requires a MindIE-SD build that includes
[MindIE-SD !1174](https://gitcode.com/Ascend/MindIE-SD/merge_requests/1174).
The pinned `mindiesd==3.3.4` CPython 3.12 aarch64 wheel lacks
`channel_rms_norm_act`, so a standard installation uses PyTorch.

With a compatible build, eager NPU inference calls
`channel_rms_norm_act(..., fused=None)` automatically. MindIE-SD selects
the fused kernel or its PyTorch implementation for each call. The kernel
targets BF16 NCTHW tensors with 64, 128, 256 or 512 channels. It rounds
normalized values to BF16 before optional SiLU or ReLU. Small numerical
differences are possible.

The decoder keeps its original PyTorch path when the operator cannot be
imported, on other devices, with gradients enabled and during `torch.compile`
tracing. Errors from the operator propagate.

## Weight reloading

Pipelines that support live RL weight updates opt in with
`supports_weight_reload`. The shared loader integration records upstream vLLM
reload metadata before external checkpoint loading and postprocessing. Their
`load_weights` implementation must dispatch through parameter weight loaders so
upstream WTE can track layer completion and preserve live storage. See the
[weight-transfer contract](../../feature/weight_transfer.md#diffusion-loading-contract)
for support limits and validation requirements.

## Exact conditioning projection reuse

Models with repeated conditioning projections can use `ExactProjectionCache`
from `vllm_omni.diffusion.cache`. It stores actual projection outputs for identical
conditioning tensors and unchanged weights, with a byte budget and TP-wide hit
coordination. It has no model names, sampling schedules, projection layouts, or
artifact formats built in. MiniMax-H3 is its first model integration.

Keep one cache per model instance and prepare each conditioning tensor once
before its projections. For a leaf linear with fixed SiLU preprocessing:

```python
from torch.nn.functional import silu

from vllm_omni.diffusion.cache import ExactProjectionCache

cache = ExactProjectionCache(max_bytes=256 * 1024**2)

# Inside an inference forward, with gradients disabled:
cache.prepare(conditioning)
modulation = cache.project(
    "block.0.modulation",
    projection,
    conditioning,
    lambda: projection(silu(conditioning)),
)
```

The original computation must depend only on the supplied conditioning tensor,
the leaf projection's weights/buffers, and fixed preprocessing. Include prompt,
guidance, modality, or other request-dependent conditioning in the actual input;
a timestep-only key is unsafe when those affect the result. Do not mutate the
input between `prepare` and `project`, or modify outputs returned on cache hits.
Use separate cache instances for concurrent forwards with different inputs.

Call `clear()` when loading or switching adapters, changing projection behavior,
or moving the model. Weight-version checks invalidate individual entries.
Compilation, gradient-enabled execution, projection hooks, and unversioned
inference weights use the original computation. Validate cold/warm parity,
invalidation, and rank-local misses when integrating another model.
Hook checks include global hooks and hooks on wrapped submodules. Numerical
settings are captured at each projection call, so entering an autocast context
after `prepare()` cannot reuse an output from a different precision.

Validated offline results can be supplied through `_lookup_precomputed()`;
this extension is consulted only at TP1 on runtime-cache misses. Artifact
validation, weight binding, and model-specific layouts remain in the adapter.
H3's adapter retains its main/Ref2VA sidecars and their eager-only admission.

The cache retains projection results and leaves all original weights available.
It does not reduce weight residency or cancel layerwise prefetch. A future
integration that skips weight transfers must coordinate with `OffloadPlan`
before prefetch and provide a safe miss path; moving weight storage currently
causes conservative cache invalidation.

Native unified construction registers its component catalog before applying
registry VAE settings and sequence-parallel hooks. Slicing, tiling and VAE
parallel settings apply to every selected VAE root. Legacy initialization keeps
its immediate setup and conventional `vae` lookup. Both modes are covered by
`tests/diffusion/weight_management/loader/test_query_api.py`.
