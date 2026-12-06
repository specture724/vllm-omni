# CPU Offloading for Diffusion Models

## Unified weight management

`legacy` remains the default. The opt-in `unified` implementation currently
supports native MiniMax-H3 video; the legacy model table below does not imply
unified support for those models. Keep existing deployments on their current
stack unless validating a native H3 migration.

```bash
vllm serve /path/to/MiniMax-H3/FL2VA --omni --task-type fl2va \
  --weight-backend unified --diffusion-offload layerwise
```

Choose one preset or one custom JSON policy at a given configuration source.
A higher-priority source replaces the preset/policy pair as a whole; policies
are not merged component by component. New controls require `unified`.

| Preset | Selected roles | Mode | Weight transfer |
| --- | --- | --- | --- |
| `none` | None | No host Units | None |
| `module` | `dit`, `text_encoder`, `image_encoder`, when present | Whole component | `rank-local` |
| `layerwise` | `dit`, when present | Declared repeated blocks | `rank-local` |
| `distributed-layerwise` | `dit`, when present | Declared repeated blocks | `allgather` |

VAE components are excluded from presets. For H3 deployments that need the
legacy VAE memory window, select `vae` explicitly:

```bash
vllm serve /path/to/MiniMax-H3/FL2VA --omni --task-type fl2va \
  --weight-backend unified \
  --diffusion-offload-policy '{"components":{"dit":{"mode":"layer"},"text_encoder":{"mode":"layer"},"vae":{"mode":"module"}}}'
```

### Custom policy reference

The [JSON schema](diffusion-offload-policy.schema.json) is generated from
`weight_management.policy.json_schema()`. The runtime parser also enforces
integer counts, declared selectors, and planning constraints. JSON Schema
alone cannot establish whether a model declares a named unit group.

| Field | Values and meaning |
| --- | --- |
| Top-level `mode` | Optional `module` or `layer` default for component settings |
| `components` | Nonempty object keyed by role or exact component name; `null` excludes a match |
| Setting `mode` | Required unless supplied at top level |
| `weight_transfer` | `rank-local` (default) or `allgather`; AllGather requires `layer` |
| `resident_layers` | Nonnegative integer; first N declared primary blocks; requires rank-local `layer` |
| `units` | Declared group name or list of names; requires `layer`; incompatible with positive `resident_layers` |

An exact component name overrides its role setting completely. Custom keys
must match a declaration; role `other` cannot be selected. `units: []` is a
valid default: it selects ordinary repeated blocks, not an empty set of blocks.
A named group such as native H3 `adaln` selects its declared atomic roots;
other tensors remain resident. See the [H3 recipe](../../../recipes/MiniMaxAI/MiniMax-H3.md#unified-native-video-deployment).

AllGather can stream the DiT while encoders and VAEs use local whole-component
transfers. A top-level mode supplies the default for otherwise empty settings:

```bash
vllm serve /path/to/MiniMax-H3/FL2VA --omni --task-type fl2va \
  --weight-backend unified \
  --diffusion-offload-policy '{"mode":"layer","components":{"dit":{"weight_transfer":"allgather"},"text_encoder":{"mode":"module"},"vae":{"mode":"module"}}}'
```

This module-mode example excludes the exact video-encoder component from the
VAE role setting, keeping that encoder resident. Other-role components such as
an optional latent upscaler remain resident without selecting them:

```bash
vllm serve /path/to/MiniMax-H3/FL2VA --omni --task-type fl2va \
  --weight-backend unified \
  --diffusion-offload-policy '{"mode":"module","components":{"dit":{},"vae":{},"video_vae_encoder":null}}'
```

### Host memory controls

| CLI flag | Default | Unified meaning |
| --- | --- | --- |
| `--pin-cpu-memory` / `--no-pin-cpu-memory` | Pinning enabled | Permit registration, or use unpinned staging without a registration attempt |
| `--diffusion-host-registration-limit-gib` | `0` | Per-worker registration ceiling; zero means no configured ceiling |

The limit accepts finite nonnegative numbers. A positive limit requires an
active policy and pinning. It counts merged page-aligned intervals across
Units and host shards, not checkpoint file size. A registration limit,
unsupported registration, or a failed registration uses staging; inspect
`unit_transfer` for the chosen path and reason. Pinning is irrelevant when
there are no host Units. Host sharing is automatic and independent of these
controls; see [startup and loading](startup_and_loading.md#unified-startup).

```bash
vllm serve /path/to/MiniMax-H3/FL2VA --omni --task-type fl2va \
  --weight-backend unified --diffusion-offload layerwise \
  --diffusion-host-registration-limit-gib 8 --pin-cpu-memory
```

### Legacy flag translation

Under `unified`, old flags are accepted when no new preset or policy is
supplied. Conflicting combinations fail rather than choosing silently.

| Legacy input | Unified selection |
| --- | --- |
| `--enable-cpu-offload` | Module mode for declared DiT and encoders; not VAE |
| `--enable-layerwise-offload` | Layer mode for DiT and streamable encoders; no-block encoders are skipped |
| `--enable-distributed-layerwise-offload` | Layer mode for DiT; transfer follows `--dlo-use-allgather` / `--dlo-no-use-allgather` |
| Several boolean flags | Historical priority: distributed, layerwise, then module |
| Old `--diffusion-offload-config` | Translated component selection and mode; not combined with a new preset/policy |

Resident counts apply only to the existing legacy resident-DiT registry during
translation; ignored counts emit `legacy_resident_ignored`. A custom policy
uses first-N semantics for its selected DiT. See [migration differences and
errors](weight_management_migration.md) before replacing a legacy command.

## Legacy CPU offloading

The remaining strategy overview and model table describe the default legacy
implementation.

vLLM-Omni provides three CPU-offload strategies for diffusion models. Choose
the coarsest strategy that meets your memory target: finer-grained streaming
saves more device memory but adds more transfer and setup overhead.

For the shared factory, discovery, and lifecycle contract, see the
[CPU Offloading design](../../design/feature/offloader/README.md).

## Weight backend during rollout

The default diffusion weight backend is `legacy`. The CLI accepts
`--weight-backend legacy` and its alias `--weight_backend legacy`. Python
and stage YAML also accept `weight_backend: unified` for integration work.
The selector alone does not install the unified loader. Keep `legacy` for
serving until your build provides the unified implementations. Workers in
the same process must select the same backend.

## Choose a strategy

| Strategy | Device residency | Parallel scope | Guide |
| --- | --- | --- | --- |
| Model-level (sequential) | One pipeline component group at a time | Single device | [Model-Level Offloading](offloader/module_offload.md) |
| Layerwise (blockwise) | One transformer block, with next-block prefetch | Single device | [Layerwise Offloading](offloader/layerwise_offload.md) |
| Distributed layerwise | Fixed two-block device buffer; optional host-weight sharding and AllGather | Multiple GPU/NPU ranks | [Distributed Layerwise Offloading](offloader/distributed_layerwise_offload.md) |

All strategies use pinned host memory for faster transfers where applicable.
Configuration priority is:

1. Distributed layerwise offloading.
2. Layerwise offloading.
3. Model-level offloading.

Treat the flags as mutually exclusive. If more than one is enabled, the
higher-priority strategy is selected.

## Quick selection

- Use [model-level offloading](offloader/module_offload.md) when swapping whole
  encoders and DiTs is enough to fit and phase-boundary transfers are
  acceptable.
- Use [layerwise offloading](offloader/layerwise_offload.md) for compute-heavy video
  DiTs where block transfers can overlap computation.
- Use [distributed layerwise offloading](offloader/distributed_layerwise_offload.md)
  when a multi-rank deployment also needs bounded device residency and,
  optionally, sharded host weights.

## Supported models

| Architecture | Example models | DiT class | Model-level | Layerwise | Distributed layerwise | Layerwise block attributes |
| --- | --- | --- | :---: | :---: | :---: | --- |
| Flux2Pipeline | `black-forest-labs/FLUX.2-dev` | `Flux2Transformer2DModel` | yes | yes | — | `transformer_blocks`, `single_transformer_blocks` |
| LongCatImagePipeline | `meituan-longcat/LongCat-Image` | `LongCatImageTransformer2DModel` | — | yes | — | `transformer_blocks`, `single_transformer_blocks` |
| NextStep11Pipeline | `stepfun-ai/NextStep-1.1` | `NextStepModel` | — | yes | — | `layers` |
| OvisImagePipeline | `AIDC-AI/Ovis-Image-7B` | `OvisImageTransformer2DModel` | — | yes | — | `transformer` |
| QwenImagePipeline | `Qwen/Qwen-Image` | `QwenImageTransformer2DModel` | yes | yes | — | `transformer_blocks` |
| StableDiffusionXLPipeline | `stabilityai/stable-diffusion-xl-base-1.0` | `SDXLUNet2DConditionModel` | yes | yes | — | `down_blocks`, `up_blocks` |
| StableDiffusion3Pipeline | `stabilityai/stable-diffusion-3.5-medium` | `SD3Transformer2DModel` | — | yes | — | `transformer_blocks` |
| Wan22I2VPipeline | `Wan-AI/Wan2.2-I2V-A14B-Diffusers` | `WanTransformer3DModel` | yes | yes | — | `blocks` |
| Wan22Pipeline | `Wan-AI/Wan2.2-T2V-A14B-Diffusers` | `WanTransformer3DModel` | yes | yes | — | `blocks` |
| LingBotVideoPipeline | `robbyant/lingbot-video-dense-1.3b`, `robbyant/lingbot-video-moe-30b-a3b` | `LingBotVideoTransformer3DModel` | yes | yes | — | `blocks`; text encoder `model.visual.blocks`, `model.language_model.layers` |
| BagelPipeline | `ByteDance-Seed/BAGEL-7B-MoT` | `Qwen2MoTModel` | — | yes | — | `layers`, customized modules |
| Cosmos3OmniDiffusersPipeline | `nvidia/Cosmos3-Nano`, `nvidia/Cosmos3-Super` | `Cosmos3VFMTransformer`, `Cosmos3LanguageModel` | yes | yes | yes | `layers`, `gen_layers` |
| HyNomasModularPipeline | `tencent/Hy-Nomas-Diffusers` | reference `CPTHYNomasDiffusionTransformer` | yes | — | — | — |
| PAN2ModularPipeline | `IFM/PAN2` | `PAN2Transformer3DModel` | yes | yes | yes | `context_refiner`, `transformer_blocks` |

Model-level support requires discoverable DiT and encoder components.
Layerwise support requires transformer block topology. Distributed support
reuses that topology but still requires validation for the model, checkpoint,
and parallel configuration.

## Compatibility anchors

These headings preserve links to sections that moved into dedicated guides.

## Model-level (Sequential) Offloading

See [Model-Level Offloading](offloader/module_offload.md).

## Layerwise (Blockwise) Offloading

See [Layerwise Offloading](offloader/layerwise_offload.md).

## Distributed Layerwise Offloading

See [Distributed Layerwise Offloading](offloader/distributed_layerwise_offload.md).
