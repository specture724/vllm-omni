# Weight management migration

`legacy` remains the default. `unified` is opt-in for native MiniMax-H3 video;
other model recipes and external/custom pipelines keep their existing legacy
implementation. There is no default switch in this release. External pipelines
registered through `register_diffusion_model` or `load_format="custom_pipeline"`
should explicitly select `--weight-backend legacy` until they implement
the unified declaration and loading contract. No migration is implied by a
legacy model's entry in the CPU-offload table.

## Translate the effective policy

Start with the [legacy translation table](cpu_offload.md#legacy-flag-translation),
then inspect `policy` and `component_plan` events. Presets select roles;
custom policies can override exact declared component names. An override
replaces the full role setting, not individual fields. Omitted components
remain resident. An explicit `none` preset disables offload.

Native H3 declares `transformer` as `dit`, `text_encoder` as `text_encoder`, and
`video_vae_encoder`, `video_vae_decoder`, and `audio_vae` as `vae`. The primary
DiT stack is `blocks`. The `adaln` group contains each primary block's
`adaln_proj.linear` and `final_layer.adaln_proj.linear`, including the final
projection exactly once. It leaves token-refiner and other DiT tensors
resident. Do not substitute undeclared attribute paths for component names.

### VAE and token-refiner differences

The legacy H3 pipeline moves DiT or resident layers around VAE use. The
translation emits `legacy_vae_hint`; generic translation does not add VAE
selection automatically. Preserve the intended memory window with a custom
policy selecting `vae`, for example:

```bash
vllm serve /path/to/MiniMax-H3/FL2VA --omni --task-type fl2va \
  --weight-backend unified \
  --diffusion-offload-policy '{"components":{"dit":{"mode":"layer","weight_transfer":"rank-local"},"text_encoder":{"mode":"layer"},"vae":{"mode":"module"}}}'
```

Compare both component roots and their Unit structure. Native H3's explicit
primary-block declaration leaves `token_refiner` resident. Legacy distributed
layerwise discovery can create an auxiliary token-refiner ring. Equal selected
DiT roots do not imply identical device residency for these auxiliary tensors.

### Resident heads and the one-left boundary

Unified `resident_layers=N` keeps exactly the first N primary blocks resident,
up to the declared count. Legacy H3 distributed layerwise offload promotes the
last block when only one streamed block remains. Thus a four-block structure
with N=3 has four resident blocks in legacy, but three resident blocks and one
streamed block under unified first-N semantics. Neither policy is rewritten to
hide this difference. Measure capacity and warm/cold behavior for the actual
model. Ignored legacy counts emit `legacy_resident_ignored`; counts cannot be
combined with AllGather or named `units` groups.

## Migration errors

| Rejected input or combination | Action |
| --- | --- |
| New preset, policy, dynamic rank or positive registration ceiling with `legacy` | Opt into `unified` on supported native H3, or retain legacy flags |
| Preset plus custom policy at one source, or old offload config/flags mixed with new selection | Supply one selection source; higher-priority sources replace the pair |
| Unknown custom selector, role `other`, or unknown unit group | Use the actual declared roles/component names/group; other-role components, including latent upscalers, remain resident |
| Layer selection without declared repeated blocks | Choose module mode or leave the component resident; translated no-block encoders may be skipped |
| AllGather with module mode or positive resident count | Use layer mode with zero resident count, or rank-local transport |
| Selected HSDP-managed component | Keep HSDP and omit that component, or disable HSDP and choose the intended transport |
| Named text-encoder AllGather with data parallelism and prompt cache | Use rank-local encoder transfers or disable prompt caching |
| Positive registration limit without pinning or an active policy | Enable pinning and offload, or set the ceiling to zero |
| Legacy `dlo_host_registration_limit_gib` or host-weight replication control | Use the unified registration flag; host layout/sharing follows the plan |
| Dynamic rank outside the public enum, or LoRA with pre-sharded HSDP | Follow the [LoRA startup contract](lora.md#unified-native-h3-dynamic-lora) |

Native unified admission still checks task/backend/quantization and optional
features. Legacy AdaLN weight-offload settings and offline AdaLN sidecar files
are not a unified policy. The in-memory exact AdaLN result cache is supported;
external cache files and unrelated unsupported cache backends retain their
guards. Follow the native recipe's supported options rather than assuming an
unrelated legacy feature is migrated.

## Shared storage and operations

Host sharing is automatic for eligible local copies. After a shared writer
exits, existing mappings remain usable; a newly arriving replica rebuilds a
copy under the freed socket name. Reserve host admission headroom and startup
time for this replacement. See [startup events and sharing](startup_and_loading.md#unified-startup).
A shared-memory byte count measures storage, while process PSS measures mapped
physical pages; neither is a sum of all reported memory categories.

The [CPU-offload reference](cpu_offload.md#custom-policy-reference) links the
policy JSON schema. CPU structure checks validate parsing, declared selectors
and AdaLN group planning. They do not establish SM120 numerical equivalence,
capacity, throughput or latency for a new deployment.
