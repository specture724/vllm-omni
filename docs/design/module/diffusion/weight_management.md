---
title: Diffusion Weight Management
kind: module
status: draft
owners:
  - "@specture724"
  - "@david6666666"
  - "@yuanheng-zhao"
primary_code_paths:
  - vllm_omni/diffusion/weight_management/**
related_code_paths:
  - vllm_omni/diffusion/worker/diffusion_worker.py
  - vllm_omni/diffusion/worker/diffusion_model_runner.py
  - vllm_omni/diffusion/offloader/config.py
depends_on:
  - diffusion_runtime.md
  - offloader.md
validation_paths:
  - tests/diffusion/weight_management/**
upstream_refs:
  - torch.distributed
last_reviewed: 2026-12-06
---

# Diffusion weight management

The `vllm_omni/diffusion/weight_management/` package owns the unified startup
transaction, replica-wide coordination, implementation selector, error hierarchy,
and shared interfaces for the unified Loader, Host Weight Manager, and Offloader
(RFC #9536 / RFC #9874), plus component declarations and the tensor catalog
(RFC #9875).

## Backend selection and runtime ownership

The `weight_backend` configuration field selects a `WeightBackend` and
defaults to `legacy`. The process selector tracks worker ownership
independently of the active model.

A successful unified startup returns a `WeightRuntime`. The runner owns it
until `close_weight_runtime()` releases the model, catalog and offload runtime.
Startup errors derive from `WeightManagementError` and use the
`[weight-management]` prefix. The existing rendezvous keys are unchanged.

## Candidate invariants

### WM-INV-001: Explicit ownership chain

**Rule:** Host storage and runtime resources have a single owner at every
startup phase (`Election -> HostStorage -> LoadTransaction -> OffloadRuntime`)
and are released locally without collectives on failure or shutdown.

### WM-INV-002: Coordinated replica failure

**Rule:** Any rank failing before a confirmation point reports its error summary
at the next round so all replica ranks fail together within bounded timeout.

### WM-INV-003: Coexistence isolation

**Rule:** Legacy mode remains unchanged until release gates pass; new unified
branches must be registered under
`tests/diffusion/weight_management/coexistence/sites/` without expanding frozen
allowlists.

### WM-INV-004: Unified component ownership is complete

**Rule:** Planning MUST call `ComponentCatalog.require_complete()` before
selecting placement. Construction records missing or multiple ownership and
rule-produced dtype violations. Planning raises `PlanningError` with all
recorded paths.

### WM-INV-005: Structure construction consumes no checkpoint tensors

**Rule:** One process-wide `StructureContext` owns construction patches and
read traps. A second live context fails immediately. Parameters become meta
without changing their identity, subclass, loader metadata, or ties. Buffers
retain ordinary CPU construction. Module movement retains dtype and layout
requests while discarding device requests. `to_empty` fails during construction.

Sealing restores construction patches and disables declarations. Read traps
remain active until Loader closes, including writing and finalization. Trusted
reader scopes are nested and thread-local. Caught violations remain recorded
for explicit postchecks. Cleanup restores imported aliases and descriptors and
preserves an active original error.

## Unified catalog boundary

`weight_management/components.py` defines model declarations and catalog
metadata without importing a concrete Loader, host manager, or Offloader.
`loader/catalog.py` assembles that metadata after structure construction.
Shared discovery consumers use mode-aware queries while retaining lazy legacy
expressions with their original defaults and filtering.

`declare_components()` records declarations once per pipeline instance in a
weak table. Explicit declarations replace discovery inference, including an
explicit empty declaration list. Otherwise assembly preserves the current
`SupportsComponentDiscovery` attributes and `ModuleDiscovery` fallback order.
Encoder roles depend on the last path segment.

Paths traverse ordinary objects as well as registered modules. Assembly
includes declared roots absent from `named_modules()`, carves nested roots by
module identity, and keeps the first declared or discovered path as canonical. Shared
module and tensor objects retain their other paths as aliases. Components
without parameters, persistent buffers, or source-backed data buffers are
absent on that rank. Unsourced nonpersistent buffers are outside the tensor
catalog.

Declaration validation raises `ConstructionError` for malformed typed fields.
Each repeated-block container must contain equal element classes. Separate
containers may use different classes. Unit-group patterns accept `*` for one
path segment. Construction validates their syntax; planning checks selected
matches. Equal shard-group names require equal size and rank. Fixed-adapter
names are component-local and unique; formats and target-layer support are
validated through the assembly registry. Tensorless ranks skip checks that
require an existing block or adapter-target subtree.

`ComponentCatalog` assembly retains tensor metadata without retaining modules.
Committed overlay bindings hold runtime tensors separately. Process weak
tables support `catalog()` and `pipeline_of()` without attaching
catalog state to a pipeline. Keeping a catalog alive does not keep its pipeline
alive. Discovered blocks, overlay bindings, and committed residency are each
single-assignment. Overlay bindings require the declared shape and dtype.

`loader/test_catalog.py` checks ownership on CPU and meta tensors.
`loader/test_trap.py` exercises checkpoint read guards and cleanup.
`loader/test_context_gpu.py` checks construction on a CUDA device.

`component_paths` returns canonical roots by role in declaration order, excluding
components with no catalog tensors on this rank. `lora_target_paths` adds owned
`_lora_components`, canonicalizes aliases and retains selection order. Residency
queries read committed booleans, including false for nonresident HSDP entries,
and reject precommit reads. `execution_device` delegates to the distributed
device resolver. Each catalog owns a generation counter starting at zero;
`bump_weight_generation` advances it after a dynamic weight change.

## Structure construction boundary

`model_loader/construct.py` supplies `build_component`, `declare_weights`,
`hf_component`, and frozen `WeightSource` and `BufferSource` declarations.
Legacy factories retain their original calls. Unified declarations require
CONSTRUCT, reject duplicate module identities, and preserve ordered sources.
Nested registrations carve inner module ownership. Buffer sources identify
registered meta nonpersistent buffers, including component roots reached
through ordinary objects.

`loader/manifest.py` derives an expected manifest from canonical catalog
entries. Each entry describes a strided storage extent, its aliases and whether
finalization can replace it. A write group identifies tensors that need a
single producer. The final manifest records their actual layout.

`loader/checkpoint.py` inspects checkpoint metadata. `loader/rules/` supplies
versioned loading rules for HF components, including UMT5. The Diffusers
structure adapter reads the model index and constructs weight-bearing
components from configuration. `loader/test_context.py` and
`loader/test_manifest.py` cover the construction and manifest boundaries.

## Local host observations

`host/` owns the Linux factory and frozen, picklable local records (RFC #9876,
03-1). Every `local_record()` call rereads boot, namespace and memory-cgroup
identities, probes memfd sealing with a locally closed descriptor, and samples
capacity. Missing identity or capability disables sharing with reasons.
Capacity is the minimum limited-ancestor headroom plus reclaimable active and
inactive file pages, preferring v1 memory on hybrid systems and falling back to
MemAvailable when no finite level is readable. Mount roots bound discovery and
ancestor traversal. Discovery skips unsafe candidate roots and roots outside the
process path so a later visible mount can identify the exact cgroup directory.
Process paths and mountpoints still reject parent traversal. No visible mount
disables sharing with a reason. `host/test_record.py` covers these contracts on CPU.
The factory holds no system resources. The basic H3 profile validates a configured
deployment identity or proposes a replica-local ID. `host/layout.py` packs local
host tensors by component and dtype with canonical name ordering. Aliases share
one extent. Strides and storage spans are preserved in tensor records and fixed
JSON headers. BF16, F16, and F32 contiguous files have safetensors headers.
Unsupported safetensors dtypes retain private layout metadata and report the
fallback reason.

Local layout eligibility requires nonempty local content, final local shapes,
supported safetensors dtypes, and no finalization replacements in the expected
manifest. Eligible fingerprints contain 32 hexadecimal characters. Ineligible
local layouts append `/private`; layouts without local files use an empty
fingerprint. The fingerprint describes physical local layout and excludes runtime
capacity, local observations, and producer assignments. `share_plan()` groups
eligible equal content using confirmed topology and deployment scope. An
unscoped singleton or unavailable local identity uses private storage.

`flatten_shard_unit()` is the shared pure host and Offloader partition rule.
It sorts dtype groups and canonical names, preserves storage extents, and rounds
each rank's segment to an element boundary. Its records contain no backend
alignment. Host shard layouts place each Unit/dtype group on separate pages using
`max(4096, mmap.PAGESIZE)`. Offloader device alignment remains a separate concern.
Component reservations preserve Unit plan order and retain canonical tensor and
alias metadata. A component can have both local use Units and sharded streaming
Units. Thin components reject replacements anywhere in that component's expected
entries. `bind_groups()` checks actual process-group size and local rank
against the estimates before marking the layout bound.

Capacity terms include pages covering each rank's shard intervals, the largest
padded thin Unit plus the two largest page-rounded tensor storage extents across
thin Units, and complete full-then-trim reservations. Logical tensor and Unit byte
sizes remain unchanged. Physical admission rounds each incomplete tensor's storage
extent up to a base page. An intersecting tensor covers at least one retained page,
so its eligible unowned pages occupy no more than that rounded extent. Staging
reserves two 256 MiB buffers when host Units exist. The transient bound includes
the largest host tensor. The thin cold bound also requires the two-destination
writer limit described below. Layout geometry alone does not establish that bound.

`host/shard_storage.py` owns one anonymous `MAP_NORESERVE`, `MADV_DONTFORK`,
`MADV_NOHUGEPAGE` reservation per sharded component. Checked advice precedes
buffer export; failure releases the mapping and aborts allocation. Disabling
transparent huge pages keeps physical allocation within the base-page capacity
terms above. Private local and shared file mappings retain their existing THP
policy. Creating strided views does not touch payload pages. Thin wholly outside
extents are meta. Intersecting extents retain full
views. Full-then-trim initially exposes every tensor as a full CPU view.
`CompositeHostStorage` owns shards alongside shared local files or private local
fallback. A local waiter and a rank with no local content still allocate their
own private shards. The outer owner verifies the complete host-name union before
sealing its shard, private local, and shared local storage in that order.

Thin completion notifications accumulate eligible unowned base-page bytes once
per canonical name. Credit is the sum of the queued page interval lengths, which
can exceed the tensor's logical out-of-owned bytes. One pending list spans all thin
components. At the largest padded thin Unit's byte threshold, the writing thread
synchronously discards queued
pages covering completed extents, excluding every page containing owned bytes.
Each dtype group occupies separate pages, so outward rounding cannot discard
owned bytes in a neighboring group. Within a group, the two possible boundary
tensors have eligible pages on opposite sides of the retained owned pages. Their
intervals are disjoint, so canonical completion tracking prevents double credit
without a page registry. Partial writes receive no credit.
The native write tracker admits at most two real sharded host destinations in
flight globally, including incomplete destinations and the next operation's
destinations. A third raises a retained `WriteError` before executing the write
or reading its lazy payload, even if that write would complete a whole tensor.
This conservatively includes fully owned tensors. Meta targets, nonsharded
targets, and quantization device preweights do not count. Custom writers must
finish existing partial destinations before starting a third. Unit ordering
alone cannot enforce this contract for arbitrary interleaved partial writers.
Together with synchronous reclamation, this bounds extra retained shard pages
by the threshold plus two largest page-rounded tensor extents. This corrects the
raw-byte accounting in RFC #9876 sections 4.3, 4.6, and 9.2 to satisfy its physical
memory bound. Source buffers are separate transient demand.
Seal flushes all eligible pages, including Loader-approved missing completions.
The Loader remains responsible for semantic completeness. Discard failures abort
startup. Retained pages preserve owned bytes and segment padding. Discarded
anonymous pages read zero. Sealed ranges expose one owned interval per nonempty
dtype group in shared flatten order, with mapping kind `shard`.

Full-then-trim seal accepts declared changed replacements using their final shape,
dtype, and stride. It recomputes Units through `flatten_shard_unit`, rejecting
growth in padded Unit bytes, owned-covering host pages, aligned device shard
slots, or component reservation bytes. Individual tensors may grow within those
aggregate limits and the admitted transient-byte bound. New virtual reservations
receive only owned intervals from the final live tensors. Copying avoids a second
full physical model. Live canonical and alias objects rebind before old pages are
discarded. Offloader commit rechecks ring, shard-slot and use demand, then
rebuilds final device views over the prepared fixed allocations.

`host/test_shard_storage.py` checks real Linux residency and private bytes, zero
readback, partial and duplicate notifications, global threshold reclamation,
strided and empty targets, alias relayout, growth rejection, fork guards, exporter
lifetimes, allocation cleanup, and mixed ownership through the real manager and
election. Synthetic shard coordinates and final manifests establish the host
backend contract. `loader/test_bounded_loading.py` additionally drives public
Loader preflight/write/finalize with real native H3 packed QKV loaders, adversarial
file/source and Unit order, multiple components and dtypes, exact owned bytes and
aliases, payload-read counts, and mincore/smaps sampling before discarded-page
readback. It also rejects a third partial or whole write before touching its
destination. These CPU checks do not establish GPU registration, AllGather
execution, or full H3 inference parity.

The direct-worker ID path validates 32 lowercase hexadecimal characters before
topology exchange. `StageRuntime` generates one ID per runtime lifetime and
propagates it through local startup and master registration before diffusion
process construction. Headless replicas reject a conflicting configuration ID.
The internal configuration field survives worker serialization and deepcopy.
An unset ID produces a replica-local, unscoped HWM proposal. The
[stage runtime contract](../stage_runtime.md) owns this propagation;
`tests/engine/test_diffusion_deployment_id.py` and
`host/test_deployment_id.py` cover it on CPU.

Whole-content sharing plans and `resolve_roles()` are pure. Each representative
atomically binds an abstract Unix `SOCK_SEQPACKET` name or adopts an authenticated
external writer. Roles stay fixed after collection. Local members of this
replica's writer are producers; external replicas are waiters. Independent-set
election failures select private copies before admission.
Coupled TP sets fail the replica before allocation if their selected owner cannot
complete the election; they never retry as private copies. Election records carry
each rank's exact demand and fresh capacity observation.

Point 1 also carries immutable Loader-declared `WriteGroup` values and exact
local-backend canonical names. Groups identify outputs that must have one
producer and may declare a real TP collective. This scheduling metadata has its
own digest and does not alter content or physical-layout fingerprints. HWM
rejects groups split between local host and other targets. Uncovered dense
outputs form singleton groups. After election, HWM accounts for fixed TP cohort
assignments first. It assigns the remaining groups in descending order of final
bytes to the least loaded producer, breaking ties by group name and member order.
The estimate excludes checkpoint conversions and runtime compute costs.

For local TP-dependent outputs, sharing identity also includes the opaque input
identities of their complete TP tile. The physical layout fingerprint is unchanged.
After gathering fingerprints, TP edges connect provisional whole-rank ShareSets.
Any component touching a private or nonlocal materializer becomes private before
election, including unrelated files in each affected whole-rank set. Admission
charges each affected rank's complete local bytes and transient. Collectives with
no local shared outputs leave unrelated sets eligible. The existing pure producer
solver also checks placement feasibility before election. A component without an
exact single-writer cover becomes private, including repeated vertices inside a
TP tile or unequal numbers of physical TP slice copies. Unrelated components stay
eligible. Repeated equivalent SP/CFG/DP tiles remain shareable and are deduplicated
only in the anchor contract.

Each remaining TP component has one abstract-socket anchor on the host of its
lexicographically first physical ShareSet. Its normalized contract removes repeated
SP/CFG/DP tiles and retains physical placement, TP coordinates, group declarations,
and source dependencies. A fresh rank-0 startup identity is propagated at point 0;
it is excluded from sharing identities. The bounded `point1_cohorts` replica round
propagates the anchor's owner to every host before perSet listeners bind. Only the
selected startup may bind, while consumers strictly connect to that owner. PerSet
HELLO/STATUS authenticate both component digest and owner startup identity using
protocol version 1. The provisional component digest is folded once into each
final logical sharing identity. Different TP placement graphs are different eligible sharing sets and
admit independent copies, including overlapping physical slices. The selected
startup epoch derives a separate bounded data endpoint and never enters content,
physical layout or logical sharing identity. An old epoch's surviving listener
therefore cannot block reconstruction or satisfy a new epoch's connection.
Missing listeners and owner death fail dependent startup at election, connection
or finalization boundaries; failures propagate at the next replica confirmation.
The anchor follows Election-to-Storage ownership and closes locally without a
collective. No TP declarations means the original confirmation rounds remain.

For declared TP groups, the pure assignment helper uses confirmed group presence,
local placement, and the independent SP/PP/CFG/DP coordinates to select complete
TP cohorts. Private and independent device/shard materializers force selection;
external local-host waiters forbid it. Every locally produced sharing set must
have one writer. Coupled election gives equivalent replicas one startup owner
before this exact-cover assignment. Actual online-quantization/TP numerical gates
remain separate integration evidence.

`host/test_coupled_plan.py` verifies TP source dependencies, normalized copy counts,
private eligibility closure and capacity accounting. `host/test_coupled_election.py`
uses real Gloo groups, Linux sockets and sealed memfds across two logical hosts on
one machine. It verifies complete producer tiles, scalar MAX traces, concurrent
replicas, late consumers, independent incompatible placement and owner death.
`host/test_coupled_epoch.py` checks reconstruction while an older sealed listener
survives. These logical hosts do not establish cross-machine networking or full
H3 quantization behavior.

`CompositeHostStorage` creates one sealable memfd per component/dtype file on the
coordinator. Other producers initially allocate metadata only. `connect_writer()`
authenticates their rank, stage and PID against Topology and `SO_PEERCRED`, then
grants the existing file descriptors with a group-control digest. Only assigned
tensor views are writable; all other targets are meta. Producer computation and
direct writes can proceed concurrently on disjoint outputs. External replicas
receive no writable grants and map no weight backing before seal. Writable file
descriptors are not sub-file byte ACLs; the public target API limits ownership.

Protocol version 1 bounds packets to 64 KiB and 64 descriptors. Grants contain
control digests and file metadata, not model-sized output-name lists. The
selector listener serves other clients while producers compute or quiesce.
Before sealing, every member reopens descriptors read-only, maps RO with
`MADV_DONTFORK`, and swaps all canonical/alias live objects to final views without
changing identity, subclass or loader metadata. Exported memoryviews prevent
closing an mmap still retained by a writable tensor. Members drop all RW views
and mappings, verify their local inode has no writable mapping, and report
quiescence. The coordinator bounds this completion phase, checks final digests,
and applies all four kernel seals only after every member is quiescent.
A producer failure, timeout, retained RW mapping or seal error poisons startup.

Only sealed read-only descriptors reach HANDOFF. Receivers verify UID, access,
CLOEXEC, all seal bits, exact file keys/sizes, fixed headers and the shared final
digest before rebinding. Producers also verify final inode identity. Read-only
reopen precedes sealing for kernels before 6.7. Election resources transfer only
after successful local allocation. Memfd/mapping/reopen/seal operations use the
injectable SysApi boundary; allocation and reopen fault points are wired.
`host/test_shared_storage.py` exercises the production manager/storage with two
producers and an external consumer, disjoint direct writes, one backing inode,
RO/seal checks, late handoff, producer death, owner-exit survival and cleanup.
These CPU proofs do not establish H3 output parity or sharing performance.

Private storage uses anonymous process-private mappings with `MADV_DONTFORK`.
The Loader receives strided canonical CPU views during writing. Seal checks
complete writes, metadata and every live alias binding before exposing Unit
ranges. Service never writes weights back. Close drops local references; a live
tensor retains its mapping until its final owner releases it. Calls after close
or from a forked child fail. Host mappings use native Linux mapping calls without
CPython's hidden duplicate descriptors. Their actual buffer exporters retain the
mapping through derived tensors, and their final release unmaps only in the
creating process. Retained writable exports still prevent writer sealing.

The first manager installs Python fork hooks once. One process registry covers
memory-file, listener, accepted-peer, waiter, received, duplicate, wakeup and
selector descriptors. Creation, receive registration and native-owner close are
atomic relative to fork. Socket readiness waits run outside the registry lock.
Child cleanup closes and invalidates native owners without acquiring listener
locks or joining vanished threads. Later cleanup cannot close a reused child
descriptor or unmap a reused DONTFORK address. Direct forks from native extensions
that bypass Python's hooks remain unsupported. Finalization replacements are unsupported in this
native profile and fail in preflight before any mapping is allocated.

Pure admission uses fixed election roles and the minimum collected capacity
observation per machine. It counts one local allocation per sharing set produced
by this replica, every private allocation, and every rank's shard, cold-extra,
and staging bytes. Transients count for all local producers and private ranks,
including ranks materializing shards while waiting for external local weights.
External storage adds no local allocation. Each unsealed external sharing set
subtracts its remaining unallocated bytes once from observed capacity. Admission
runs before allocation without system reads. Missing observations produce one
warning per machine. Allocation requires the admitted layout and
election and succeeds at most once per manager.

## Offload policy and placement

`policy.py` parses presets and explicit policies. Name selectors override role
selectors, and a null entry excludes a component. `policy/test_policy_parse.py`
and `policy/test_resolve_selection.py` cover parsing and selector precedence.

## Repeated-block discovery

Planning validates explicit repeated containers and discovers automatic containers
for every present non-HSDP component, including unselected and no-policy entries.
Discovery uses the live pipeline's registered module graph and catalog ownership.
It excludes carved subtrees and uses final strided tensor extents, including quant
outputs and fixed overlays. Canonical tensor membership counts aliases once even
when a binding outside a candidate is tied to a binding inside it.

Automatic candidates are ModuleLists, including subclasses, with at least two
positive-sized registered elements of one Python class with an executable forward.
The component-wide largest candidate element defines the inclusive quarter-size
threshold. Output follows root and child registration order. Qualified containers
suppress nested output; other registered containers remain traversable.

## Pure placement planning

`offload/planner.py` checks catalog completeness before selecting transferable
units. It combines policy, repeated blocks and topology into a placement plan
and host requests. Tied tensors share ownership. Planning allocates no device
buffers and installs no hooks. `offload/test_discovery.py` exercises block
discovery and aliases.

## Native checkpoint preflight

`loader/reader.py` resolves ordered `WeightSource`, `BufferSource`, and existing
native pipeline sources using the configured checkpoint resolver, cache and
revision. Model-relative paths resolve beneath the local model directory.
The reader accepts safetensors and ZIP Torch checkpoints, including `.pt`,
`.pth`, `.bin` and explicitly selected files with other suffixes. Explicit file selections are each
resolved, while unqualified directories use the existing index resolution.
Header preflight checks file extent, tensor metadata, duplicate keys, filters,
and strip/add prefixes without reading tensor payloads. Torch metadata uses
`FakeTensorMode` with `mmap=True` and the declared `weights_only` setting.
`nested_key` selects a state mapping; Torch `BufferSource.key=None` requires a
whole-file tensor. Older Torch serialization and unsupported tensor subclasses
fail explicitly without an eager retry. Ordinary declared state
dictionaries require destination coverage. Native custom writers retain their
packed-name mappings and ignored keys; final write tracking must verify their
destination coverage. Later sources override earlier names before values are
produced. Duplicate keys within one file or shard source remain invalid.

Construction can call `construct.inspect_checkpoint()` for immutable shape,
dtype and child-mapping metadata. It exposes no tensors or trusted scope.
The structure context records file provenance, and Reader rejects changes
between construction inspection and preflight.

Checkpoint-format adapters use existing source quantization dispatch and an
exact native driver registry, separate from LoRA delta fusion. Format conversion
precedes fusion, rule conversion and native TP views. The ModelOpt FP8 adapter
reuses existing mapping/dequantization operations through lazy per-output
transforms. Source winners retain scale dependencies from earlier sources.
FP4, mixed-precision adapters and arbitrary tensor subclasses remain unsupported.
This generic adapter facility does not enable H3 serialized quantization profiles.

`ManifestEntry` and `ExpectedManifest` follow RFC #9875 section 10.2. Their
canonical entries preserve component, kind, final shape/dtype/stride, aliases,
and finalization replacement facts. `nbytes` is the strided storage extent,
including gaps, rather than only the element count. Dynamic slots are excluded.
Host layout consumers use these entries and `digest(names)` directly.

`Preflight` exposes `expected_manifest` and component `content_identities`, plus
Loader-owned `reader_state`. Identities include declarative mappings, selected
file names/sizes/header digests, and final catalog metadata. Resolved cache
paths and process-specific file stamps are excluded. Local payload bytes are
not hashed; local checkpoint immutability remains a startup assumption. The
reader rejects a changed file stamp before materialization.

`NativeReader.iter_tensors(binding, pipeline=False)` yields module-relative
names; `pipeline=True` yields the native pipeline's prefixed stream. For
AllGather, Loader copies only Unit roots from `PlacementPlan.units` into Reader
preflight. Pipeline streams use the longest matching declared source prefix as
their namespace, falling back to the first dot-delimited checkpoint segment.
Streams keep each namespace
contiguous in first-source order, including its resident remainder and adapter
assignments, so native component writers receive one complete stream. Within
each namespace, or across all files and sources of a declared binding, Reader
assigns each prefixed name to the longest dot-delimited Unit root, follows planned Unit order,
then natural key order within each Unit, and places unmatched keys last. Declared
bindings prepend their module path for matching; pipeline names already include
that path. All streams select later-source winners before ordering final names.
This metadata-only schedule retains lazy transforms and uses no payload
prefetch or loading threads. Configured safetensors workers open naturally
ordered files and service selected reads for eligible ordinary streams.
Bounded plans, online quantization, filtered streams and the torchao strategy
disable workers. Other plans preserve source/file iteration order.

Lazy tensor views and dtype conversions retain metadata only. Meta-target copies read no
payload. Other operations read individual tensors through the existing trusted
scope, which ends before control returns to model code. Safetensors `get_slice`
reads only values covered by the composed view, before any dtype conversions.
Exact source rectangles, including row/column TP narrows and permuted views,
use one selection. Regular runs through copying reshapes and contiguous-input
views compose source intervals from metadata, capped at 4,096 intervals. This
includes grouped projection rows followed by native TP slicing. Remaining
supported compositions invert logical indices in tiles of at most 65,536
elements and coalesce contiguous source intervals.
Intermediate dtype rounding is preserved. Public lazy metadata retains shape,
stride, and storage offset; selected materialized payloads use compact storage
instead of allocating the source view's unused gaps. Storage-based
`as_strided` views are rejected. Basic slice/select indexing and copying
reshapes remain lazy; advanced tensor indexing materializes its input first.
Every read releases its file owner, and Loader close invalidates retained lazy
tensors and drains its workers. Torch mmap owners last only for the selected
operation. Releasing a mapping alone leaves clean pages in the kernel cache.
On Linux each rank tracks the source byte ranges selected by its own reads.
Safetensors offsets come from the validated header. Torch ZIP offsets come
from fake storage metadata when available. Unknown offsets are skipped.
The reader combines touching or overlapping runs and rounds inward to whole
pages before requesting `POSIX_FADV_DONTNEED`. Gaps and partial boundary pages
remain cached. File identity is checked again before issuing the advice.

Each rank queues one background batch after 1 GiB of eligible source reads
and drains pending work at close. The threshold controls scheduling and
does not cap memory. The kernel may retain busy pages and readahead beyond the selected
range. The page cache is shared, so readers of the same bytes can still
experience cache misses. HWM mappings are separate.

`meta_materialized` events report zero per component and actual selected bytes
when an unsupported lazy operation forces values despite an explicit meta
destination. Meta `copy_` continues to read no payload.

`loader/test_reader.py`, `test_torch_sources.py`, `test_checkpoint_formats.py`,
`test_reader_scheduling.py` and `test_manifest.py` use generated checkpoints to
verify these contracts. Fake-tensor metadata tests do not prove absent payload
syscalls or page faults. Passing preflight does not imply
native H3 inference or CPU offload.
`loader/test_h3_pipeline_order.py` reproduces the native H3 repeated-source failure
with real pipeline, DiT QKV and encoder writers under actual two-rank placement,
then verifies complete streams and exact owned bytes for thin AllGather,
rank-local and ordinary loading. Native malformed-source rejection stays active.
The same path tests nested source prefixes with planned Units on both components
through a custom pipeline writer that requires complete component streams.

## Startup adapter fusion

`loader/adapters/` implements header-only diffusers, Kohya, released FastH3,
and VDN converters. The registry claims specific native release identities
before generic factor signatures. User fusion precedes declared fused fixed
adapters; intrinsic alpha/rank is applied once, and fusion requires
`lora_scale=1`. Ordinary PEFT and fixed overlays require their separate
construction producers.

Loader prepares immutable file references and ordered operations after catalog
assembly, before placement. Preflight reuses those references, checks source
stamps, target keys and shapes, assignment collisions, and native branch
coverage before writing. Already quantized source tensors reject dense fusion;
registered online quantization still receives dense fused preweights.

Both ordinary and rule-table readers attach operations to original checkpoint
names before renames, merges, grouped layouts or native TP slicing. Only a
materialized target reconstructs its delta. Meta destinations read neither base
nor adapter payload. Full delta reconstruction preserves the legacy product
shape while the base read covers only the selected view. Temporary factors and
deltas are released per target, without a persistent payload cache.

Generic combination rounds both operands to stage dtype. FastH3 reconstructs
and adds in fp32, then returns checkpoint dtype. VDN retains each sorted
adapter's checkpoint-dtype addition separately, before later stage casts.
Collapsing VDN deltas would change bf16 rounding. Native assignment and branch
headers join the same contiguous component and Unit ordering as base weights.
The original native TP loaders and online quantizers remain the only writers.

Component identities include ordered adapter provenance, selected headers,
format arithmetic and fused mode. They exclude resolved cache paths, payload
bytes and runtime adapters. Adapter scratch bounds include live factor uploads,
widening, products, layout copies, selected base/output casts and index tiles.
Device admission adds this bound to existing quantization scratch. Host
admission conservatively adds the same adapter bound to the largest selected
checkpoint-input bound, preserving the existing quant-layer maximum.

`loader/test_adapters.py` compares generated native fixtures with unchanged
legacy arithmetic, including stage/checkpoint dtype differences, sequential VDN
rounding, TP views, rule transforms, fixed order, identities and read elision.
The CUDA packet in `loader/test_adapters_gpu.py` compares native column/row TP
loaders and per-tensor FP8 bytes/scales at TP1 and TP2 with resident and host
targets. Passing generated linear fixtures does not establish native H3 adapter
inference quality or another pipeline's migration.

## Native materialization

`loader/writer.py` binds every canonical final tensor to the actual
`transaction.target(name)` host view, or allocates permanent execution-device
storage in the weights pool when the target is `None`. Parameters retain
identity, subclass, grad flags, loader attributes, and ties through tensor
swaps. Registered buffers and their aliases bind to the same final view.
Buffers use detached views so later placeholder rebinding releases host storage
without retaining the backing view's base tensor.
Wrong target layouts, invalid host devices, and overlapping canonical storage
ranges fail before writing. Shape/dtype/stride-correct meta host targets retain
observed write coverage without reading lazy payloads. Fixed overlays use the
same destination tracker. Selected finalization replacements retain their
initial targets until whole-model work completes.

Declared writers, module `load_weights`, and the native pipeline's existing
`load_weights` consume the lazy streams. The generic path uses existing
parameter loaders. Returned names receive no completeness credit. A dispatch
mode observes actual destination storage/offsets and counts disjoint
semantic element regions, including packed QKV/MLP slices and `.data` aliases.
It supports copy, fill, zero, index-copy, index-put, masked-fill and scatter.
Indexed operations require concrete indices and contiguous destinations;
accumulating writes cannot initialize previously unwritten storage.
Only complete host tensors call `storage.note_written`, once. Missing regions,
overlapping writes, unsupported mutation operations, and caught write failures
fail startup. Full strided destinations and contiguous packed slices are
supported; partial noncontiguous destinations are explicitly unsupported.
Native model loaders retain their own mappings and fused-source validation.
Loader does not separately invoke model post-load hooks.
Rollback clears unwound traceback locals in cause/context chains and retained
write violations before restoring bindings, preserving diagnostics and chains.
Exception arguments or application caches retaining destination views remain
unsupported.

`loader/finalize.py` selects registered operations during construction and
records canonical replacement names and shape-finality before planning.
The empty production registry is a supported no-op. Operations allocate
permanent device replacements in `weights()` and keep temporary work outside
sleep pools. A byte guard protects undeclared tensors. Equal-layout replacements
copy into the original target, and aliases point to the canonical object.
Changed-layout replacements stay live until seal rebuilds private local storage
or the admitted full-then-trim shard layout. Unknown finality is legal on full
paths; thin loading requires final shapes without replacements. Existing host
sharing eligibility excludes replacement and unknown layouts.

Finalization verifies actual canonical/alias bindings and creates the RFC #9875
section 10.3 `FinalEntry`/`FinalManifest` records from live tensors. Host storage
keys are canonical names. `live(name)` returns the actual bound objects;
process-local live references cannot be pickled and are excluded from the
metadata digest. Write provenance is also excluded from the final digest. CPU destinations have
`self` provenance, local shared meta destinations have `shared` provenance, and
Loader-declared sharded meta targets have `out_of_range` provenance.

Storage seals before model evaluation. It may rebind host objects to final CPU
views during seal. Loader verifies canonical/alias identity, shape, dtype,
stride, and disjoint extents, then snapshots the new storage before evaluation.
Shared targets must become CPU; thin out-of-range targets may remain meta.
Sharded parameters use temporary execution-device placeholders during evaluation
and restore sealed bindings even on failure. Skip-softmax calibration runs before
every pipeline evaluation under the same guard, including shared waiters.
A dispatch guard rejects managed
byte writes during seal/eval, and retained read-trap violations fail finalization. Loader keeps read traps
until close; the startup driver closes Loader before commit. Closing or failing
before successful finalization restores original parameter/buffer bindings and
drops new device references. Closing after success preserves final model
tensors. Host storage remains owned by the transaction throughout.

`loader/hsdp.py` reuses `PipelineModules.outermost_dits` to mark managed
component ownership before planning. Nested DiT declarations inherit the same
outermost owner. The existing L03 policy check excludes those components from
offloading; no-policy placement is `hsdp` with false fully-resident facts.
Managed weights never acquire HWM targets.

Full HSDP loading uses the same Reader, native writers, fusion and immediate
layerwise quantization. Managed meta parameters and final quantization outputs
materialize on CPU. Initialized constructor buffers retain their values and
aliases, including checkpoint-absent persistent buffers. After write completion,
the existing FP8 FSDP preparation and `apply_hsdp_to_model` execute inside
`weights()`. Loader refreshes live logical DTensor bindings after sharding and
emits `hsdp` final residency without host storage keys. Physical range checks use
local shard storage. No legacy post-load hooks or `to_empty` calls are added.

`loader/test_hsdp_loader.py` checks actual CPU FSDP storage, native and default
writers, retained buffers, aliases, placement exclusions, and failure rollback.
CPU checks do not establish two-GPU forwarding or native sleep-pool behavior.

Known FP8 FSDP layout replacements are recorded from the authoritative method
types and declared quant output layouts before planning. Final shape/stride
changes therefore reach the normal commit verifier as declared replacements.
HSDP finality does not affect HWM shape eligibility because HSDP owns those
weights independently.

Pre-sharded HSDP passes Reader-selected canonical names, raw keys and resolved
files into the existing checkpoint binding planner. The planner retains its
custom-loader policy and runtime shape/dtype checks. It preserves real buffers
absent from the selected checkpoint and includes explicitly sourced data buffers.
File filters, prefixes, aliases and later-source winners remain Reader-owned.
Non-safetensors DCP sources, format adapters and unsupported transformations fail
before allocation. Legacy source planning keeps its default behavior.

The Loader reuses existing HSDP preparation, meta group/root sharding, and DCP
rank-slice reading. A child-first, meta-only `Module._apply` materializer retains
real constructor buffers and updates FSDP's internal local storage. Permanently
replicated ignored parameters and local shards allocate inside `weights()`.
Swap-on-conversion is restored on success and failure. DCP reads run synchronously
in the trusted Reader scope under the same physical write tracker; missing or
duplicate slices fail. Loader checks source stamps before materialization and
DCP access, skips legacy meta/post-load hooks, and excludes DCP-owned names from
native streams. P28 still rejects pre-sharded LoRA and quantization.

`test_hsdp_finality.py` runs the actual layout helper and transaction commit with
a CPU-only registered metadata driver. `test_hsdp_presharded.py` checks real DCP
values and FSDP internal storage, initialized/source-backed buffers, exact write
coverage, source immutability and P28 rejection. These metadata tests do not
establish FP8 kernel execution or two-GPU pre-sharded performance.

`loader/test_writer.py` uses generated safetensors, real host views sharing a
storage arena, and actual native-style packed loaders to verify values,
intermediate dtype rounding, subclass/alias preservation, missing fused bytes,
false name reports, cleanup, and post-seal mutation rejection. This is a dense
materialization proof; actual H3 decoder/inference and service-time offload
remain separate integration evidence.

## Layerwise quantization

`loader/quant.py` registers exact quantization method types and declares their
preweights, final output layouts, stable transform identity, and native kernel.
The catalog substitutes final `quant_output` tensors for transient preweights.
The initial native adapter supports CUDA per-tensor online FP8 with the Cutlass
kernel, including its transposed weight and alignment padding. Unknown methods,
other kernels, and requantization sources fail during construction. Registering
a method requires explicit output metadata and a stable identity that includes
its weight-transform options; no object representation is used as a fallback.

Loader unwraps vLLM's deferred online loaders and retains the original loaders.
Its replacement hooks allocate one layer's device preweights outside sleep
pools, preserve native TP slicing and packed writes, and process immediately
after every preweight is complete. Writes that bypass an unallocated preweight's
loader fail. The real method initializes runtime attributes; Loader checks its
outputs against the declarations, copies into final storage, rebinds the original
parameter objects, and releases preweight storage before starting another layer.
Incomplete layers and output layout mismatches fail startup. The write tracker
updates only the current layer’s temporary bindings. Final destinations stay
indexed across layers.

`ExpectedManifest.write_groups` declares opaque sets of final outputs that need
one producer. Their separate control digest includes any actual TP collective
dependency. Point-one fingerprints carry each rank's declarations and exact
local-host tensor membership; assignments do not enter content or layout
fingerprints. Registered transform identities, input/output layouts, native
kernels and package/registry versions do enter component content identities.
Host scheduling selects complete TP cohorts, and Loader independently checks
producer flags and processing order on the actual TP CPU group before reading
payloads. Mixed local-host/independent output groups fail preflight. Crossed
independent elections that leave no complete producing TP cohort fail closed;
cohort election needs further integration. Planned sharded output groups may
mix real and meta host targets across dtype groups. Every output in a mixed
group must be a planned host shard; partial plans and mixed local shared groups
fail before payload reads.

For thin shards, the registered native FP8/Cutlass producer captures original
loader copies into meta preweights and processes layers in catalog order.
Storage supplies authoritative tensor-relative physical ownership; the load
transaction pairs it with the confirmed AllGather group. A full local interval
and an empty interval both participate in the same partial protocol.
Loader inverts transpose and static padding using at most two boundary rows
and one rectangular source range, then retains only compact owned preweights.
Shard MAX statistics precede the native conditional TP MAX, scale calculation
and quantization operations. Only owned weight, scale, bias and padding bytes
are written. Native preprocessed initialization preserves runtime dimensions,
logical output width and the padded reload loader. Aliases and original
packed/TP loaders retain their ordinary coverage and validation.

Complete local, resident, HSDP and full-then-trim producers retain the complete
method. Entirely meta outputs skip checkpoint reads. The Cutlass FP8 consumer
uses the same preprocessed initialization as thin shards, without allocating
zero-filled device preweights or running quantization. Methods without that
initializer retain bounded dummy processing. Process-group timeouts and startup
confirmation bound peer failures; local abort and close add no collectives.
The generic AllGather runtime is described below.

`TransientNeed.quant_layer_bytes` describes preweights only. The native method
also allocates FP8 output and possible padded output while preweights are live;
resident final storage is allocated separately in the weights pool. The
preweight bound does not claim to bound total GPU write peak.

`loader/transient.py` observes actual execution-device transient storage during
quantized writes. `write_transient_peak` emits once per quantized component,
including zero: `peak_bytes` counts simultaneous distinct real storage capacities;
`quant_layer_bytes` retains the catalog's preweights-only allowance. Permanent
targets, meta/fake tensors and storage-less wrappers do not count. Weak storage
references preserve view lifetimes without retaining allocations. Reader lazy
materialization resumes only this observer so short-lived fusion/scratch tensors
are visible without reactivating semantic write coverage. This is not whole-process
physical RAM or a global allocator peak. `loader/test_transient.py` checks actual
lifetimes, nested reads, meta consumers and component events.

`loader/test_quant.py` exercises catalog, lazy-reader and final-storage behavior.
`loader/test_quant_multiproc.py` uses real Gloo TP groups to check statistics,
order and read elision. `loader/test_quant_gpu.py` compares native FP8 bytes and
runtime attributes for host/resident targets and checks native storage expiry
across multiple layers while Loader remains alive. `loader/test_quant_partition.py`
counts actual source, allocation and quantizer elements across thin owners and
checks physical padding inversion without per-element index allocations. These tests do not establish
full-model shared quantized inference or performance.

## Unified resident Offloader

`offload/` implements no-policy planning and the resident transaction (RFC #9877,
04-1). Plans snapshot canonical/alias placements and byte demand without model
mutation or allocation. Group confirmation precedes capacity admission; declared
overlay slots and unique unsourced nonpersistent buffers allocate in the weights
pool. Preparation failure restores buffer bindings and leaves host storage with
its caller. A returned transaction owns storage until commit or abort.

Commit validates the entire final manifest and live bindings before publishing
slots or one-time residency. It installs reversible instance movement guards on
owned non-HSDP modules, then transfers the existing resource ledger to runtime.
Guards validate conversions on small probes and preserve managed storage for
same-device no-ops, including `to_empty`. Carved and HSDP ownership is respected.
Execution, sleep and close share a nonblocking lock; local exceptions and cleanup
start no collectives. `offload/test_plan_none.py`, `test_transaction.py`,
`test_guard.py` and `test_dependencies.py` cover these contracts on CPU.

Basic module transfers and execution use the transaction and runtime described
below. Loader and private HWM supply final host storage and overlay attachment.
Compilation follows committed residency as described below. Legacy defaults are unchanged; CPU telemetry
substitutes do not establish native memory-pool behavior.

`offload/transfer.py` supplies `UnitTransfer`, fixed Unit records, and rank-local
registered and staged transfers for 04-5.
It captures detached final host views before rebinding live tensors to empty
execution-device placeholders. A Unit uses one allocation and the same typed
extent layout as planning. Module allocations of at least 10 MiB round up to a
2 MiB multiple in both admission and final binding. This keeps live activations out of
the split tail of a large CUDA segment so yielding can release the whole segment.
Host extents and copy lengths exclude this padding. Two shared CPU chunks bound
copy memory. Pinned copies wait for completion events before chunk reuse and
live publication. Unpinned copies run synchronously. Yield restores placeholders
and drops device storage without writing back to host. Local cleanup uses the existing
resource ledger and remains idempotent after partial allocation or copy failure.
`offload/test_module_transfer.py` checks bytes, strides, aliases, tensor identity
and event ordering on CPU. Event doubles establish no native pinned-memory claim.
The shared transaction prepares staging after capacity admission, returns
canonical host views only while OPEN, and validates CPU residency and storage
keys before commit. Final live references supply the sealed host sources;
commit never reacquires writable views. Preparation records cataloged host slots
and aliases, including outputs registered by quantization after preparation.
Abort resolves current parameter/buffer objects, tolerates absent outputs, and
detaches storage before host close. Ownership activates only after successful
preparation handoff.

Movement guards capture original dtype/stride metadata before placeholder
rebinding, so an empty placeholder cannot hide a format conversion. Commit
transfers module resources through the existing ledger; close removes guards,
detaches aliases and releases local host ownership once. The public module
preparation entry point commits automatic use/trigger hooks.
`offload/test_module_transaction.py` checks admission,
targets, sealed-source commit, malformed manifests and fault/abort cleanup on
CPU with telemetry substitutes; native hardware proof remains separate.

`offload/registration.py` adds the registration bridge from RFC #9877 unit
04-5. Preparation queries platform capabilities only for pinned host Units and
uses a conservative component/dtype estimate without requesting unsealed ranges.
It allocates two bounded staging buffers when currently needed. HWM admission
continues to reserve their full capacity, including possible late fallback.

Commit validates final ranges and live source coverage, aligns within mapping
bounds, and admits complete Units in registration order against the union of
unique mapped bytes. Zero limits are unlimited. Unsupported access modes and
Units exceeding the limit use staging. Each successful interval enters the
existing resource ledger before first/last-page verification. Failed intervals
stage every touching Unit; successful intervals survive only while another
fully registered Unit needs them. Unregister failures fail commit and retain
ledger responsibility for abort. Malformed metadata never becomes a fallback.
Late fallback allocates staging before publishing residency or hooks.

At commit each Unit records zero-copy byte spans, merging adjacent ranges in
the same host storage only when their device offsets also line up. Registered
and staged transfers reuse these spans on every activation. Registered copies
are nonblocking. Staged Units keep the existing alternating bounded
chunks and completion waits. Close drains device work before unregistering and
detaches live views before releasing host storage. Per-Unit transfer logs report
`registered` or `staging` and `limit`, `unsupported`, `failed`, or `pin_disabled`;
registered-byte accounting counts only surviving intervals. The CPU cases in
`offload/test_registration_transaction.py` exercise limits, shared pages,
fallback, corrupt sources and ownership using small actual Linux mappings.
Preparation also allocates one fixed buffer per present Transport ring, two
AllGather shard slots, and one int64 order receive buffer per AllGather component
in `slots()`. Capacity admission adds eight permanent bytes for each AllGather
Unit order tensor beyond the pure plan demand. Each ring holds its largest two Units, or its sole Unit. HEAD starts
at zero; TAIL ends at the ring buffer end. Typed views share these addresses.
Overlays, moved unsourced nonpersistent buffers and fixed per-AllGather-Unit
order tensors use `weights()`. Unsourced HSDP buffers remain with their owner.
The transaction prepares slots, overlays, copy resources, unsourced buffers,
and typed views in that order. Normal tensors and version counters survive
outer inference/no-grad contexts because fixed allocation and view construction
explicitly disable those modes, restoring the caller's mode afterward.

Before point 2, preparation validates canonical host-request coverage against
placement and Units. Writable `HostStorage.view()` access requires the later
`connect_writer()` phase. Shared waiters can have metadata-only targets before
that barrier. Preparation does not connect waiters or read payloads. `target()`
resolves actual canonical views only during the connected Loader phase.

Commit permits planned sharded meta targets. Declared final replacements rebuild
rank-local and shared flattened layouts. Ring top-two demand, maximum shard-slot
demand and service-use demand must fit their original admission. Successful
rebuilds keep fixed backing addresses. Rank-local records retain detached final
host views. AllGather records retain zero-copy uint8 views of owned sealed ranges,
one per positive dtype group, after validating exact counts, lengths, flatten
order and mapping bounds. They do not read full meta or outside-shard tensors.

The existing transaction ledger owns fixed buffers, streams/events, order
tensors, registrations, staging and placeholder actions together. It drains work,
removes hooks, releases device resources, unregisters intervals, releases staging,
rebinds placeholders, and closes host storage in `ResourceKind` order. Preparation
failure restores original unsourced buffer bindings and leaves storage with the
caller. Commit failure retains transaction ownership until explicit abort.
`offload/test_fixed_transaction.py` and `offload/test_fixed_commit.py` check fixed
layouts, owned shard records,
replacement admission, gradient-mode boundaries and failure/close ownership.
`UnitTransfer.copy_into(unit_id, destination, stream=...)` enqueues the actual
registered or bounded staged bytes into a ring-position Unit byte slice or a
shard-slot buffer. It uses final record offsets, preserves live placeholders,
and leaves readiness and scheduling to its caller. Use-triggered loading reuses
this primitive before waiting and rebinding its live tensors.
Rank-local ring scheduling is implemented. AllGather execution remains RFC 04-7
and fails explicitly until that runtime dependency lands.

`offload/hooks.py` uses the existing HookRegistry without replacing cache
`new_forward` implementations. Unit roots and direct tensor owners enter a
nested use depth; normal and exceptional exits balance that depth. Hook-only
components record use without moving their own weights. All hooks require
the thread owning `runtime.execution()`. Component transitions validate idle
victims, release them and empty cache before allocating an incoming Unit.
Encoders may coexist, while unselected VAE remains resident and hook-free.

The runtime holds one nonblocking execution/lifecycle lock. Forward failure
yields local Units and retains sealed host bytes for a later request. Sleep
yields Units before allocator sleep; wake permits fresh copies. Close drains
copies and compute before dropping device storage, removes owned hooks/guards
and closes host storage locally. Capture cannot load or yield managed Units.
Rank-local rings use the fixed resources described below. AllGather execution follows the fixed ring path below. Compilation uses the
committed catalog boundary described below.
`offload/test_module_runtime.py` exercises real CPU forwards, nested failures,
cache-hook composition, role transitions, thread ownership and sleep/wake.

Runner C17 enters execution and gradient contexts before request/step preparation,
cache work and pipeline calls. The same paths serve memory profiling.
`offload/test_runner_scope.py` invokes managed CPU modules in preparation and
cache callbacks and verifies exceptional/early-return scope release.

## Rank-local Unit runtime

`offload/runtime.py` owns the single nonblocking execution/lifecycle lock,
thread authorization, component yielding, Unit depths, and global streaming
exclusion. `ring.py` owns one independent two-position table per Transport.
`transfer.py` continues to own physical buffers, final host sources, prepared
views, and bounded copies. Runtime binding uses `activate()` and `detach()`;
startup retains its one-time `bind()` operation.

Each rank-local ring uses the admitted top-two allocation. HEAD begins at zero;
TAIL ends at the buffer boundary. Entry waits for readiness and binds prepared
views. A miss replaces the side opposite the preceding Unit and updates its
successor prediction. Prefetch runs on the copy stream and waits for the
displaced position's compute-done event before writing. The compute stream waits
for readiness before any model or cache hook reads weights. Normal execution
retains the local ring; sleep and exceptional recovery drain and clear it.
No ring Unit allocates another device backing during execution.

A TP=1 H3 vocabulary embedding that forms its own rank-local remainder Unit
opts into host lookup. The use hook selects the requested rows from the sealed
host tensor and passes only the copied rows to the embedding forward. The full
table stays behind its placeholder. TP-sharded embeddings, whole modules and
ring blocks keep the regular transfer and binding path.

HookRegistry ring/use hooks retain existing cache `new_forward` overrides.
Both roots and direct tensor owners balance depth. Different streaming Units
cannot nest, including across Transports. Current HookRegistry invokes
`on_forward_error` for hooks whose entry completed. Runtime scope recovery
handles propagated errors; a prefetch failure recovers immediately because its
pre hook did not complete. Entry recovery preserves any enclosing use Unit's
weights and depth. Neither recovery starts a collective.

Managed hooks reject execution on another thread or outside `execution()`.
Ring/use hooks reject capture; trigger hooks reject capture when yielding is
required. Ring execution uses `no_grad`; resident/module execution uses
`inference_mode`, with HSDP retaining `no_grad`. C17 scopes include request
preparation, cache refresh, forward, and stepwise work. Unified dummy loads keep
their existing gradient behavior without querying the legacy offload resolver.
Native H3 encoder entry points and the denoise sampler preserve the unified
caller's inference state, so ring activations retain version counters and
module calls retain inference mode. Legacy encoder and denoise calls still
enter inference mode. The actual ring controls are in
`offload/test_h3_encoder_grad_mode.py` and `offload/test_h3_denoise_grad_mode.py`.
C19 dispatch scopes extension methods, including unchanged DreamZero decode
methods, and excludes custom pipeline reinitialization so it can close runtime.

Sleep yields use allocations, empties both ring tables and live bindings, and
preserves host storage plus permanent/fixed addresses. Wake retains empty rings
for reload. Terminal close drains through the resource ledger, removes owned
hooks/guards, and releases local resources without CPU restoration or a new
collective.

`test_ring_rank_local.py` checks actual CPU bytes, padded fixed-buffer bounds,
misses, interleaved DiTs, cache hooks, nesting, failure recovery, event submission
order, and sleep/wake addresses. `test_worker_extension_scope.py` checks actual
DreamZero dispatch and selected VAE reload. `test_runtime_runner_grad.py` checks
the HSDP context in both runner paths. CPU stream doubles do not establish
asynchronous CUDA safety, physical device peaks, H3 output parity, or performance.
`test_ring_rank_local_gpu.py` exercises actual queued forwards with pinned
asynchronous staging and synchronous pageable fallback. It checks fixed backing,
steady live allocation, error recovery, and runtime sleep/reset. It does not
measure allocator-reserved cache or end-to-end H3 performance.

## AllGather Unit runtime

`UnitTransfer.gather_into()` alternates the two prepared shard inputs. It waits
on the host for a slot's prior assembly before enqueueing another host read.
The dedicated assembly stream gathers a fixed int64 canonical Unit identity and
asserts equality on the device while H2D and prior compute can still run. Only
the uint8 payload gathers wait for H2D and the destination compute-done event.
Each flattened dtype group has its own payload. Readiness and
slot completion record on assembly. Every operation uses `plan.group(component)`.
Normal execution exit waits for the last assembly event to surface asynchronous
assertions before outputs return. Compute can remain queued.
Canonical identities distinguish components sharing a process group and do not
change with rank-local Unit presence. Preparation rejects local ID collisions.

Successor learning and prefetch stay within the AllGather component. Normal
execution clears AllGather identities and placeholders, retaining physical
compute-done dependencies for the next execution. The first Unit therefore
assembles on every forward. In mixed plans, local destination reuse also waits
on the host before H2D. These waits keep host-copy streams independent of a
stuck assembly stream. Pure rank-local scheduling retains its existing overlap.

A lifetime submission counter and each execution's starting count distinguish
current participation from previous forwards. An escaping error after current
participation makes the runtime unavailable and requires replica termination.
Runtime scope preserves the original exception. Normal exit rejects a caught
terminal assembly failure. A completed assembly event permits ordinary local
cleanup. An incomplete event, query failure, or partial collective submission
quarantines possible device targets until process exit.

Quarantine retains device storage before aliases become placeholders. The set
includes fixed rings, shards, order tensors, permanent manifest tensors, overlay
slots, moved buffers, active use allocations, streams, events, bound groups, and
pool owners. A deliberately unmatched CPython reference keeps the immutable
owner tuple alive after module globals and native shutdown callbacks run. Native
pool snapshots retain every current MemPool and pluggable allocator, including
pools created after startup. The ledger still drains independent H2D, removes hooks and guards,
releases registration and staging, and closes host storage. It skips assembly
and device-wide waits when assembly is unsafe. Quarantine retains no host
mapping or source view. Fatal worker shutdown preserves external device owners
and skips graph frees, group destruction, device probes, and native pool frees.
An external LoRA owner can retain CPU adapter caches on this terminal path.
A later engine in the same process is rejected.

`test_ring_allgather_multiproc.py` uses real Gloo groups, committed transactions,
and actual shard storage for byte reconstruction, component groups, partial
local presence, and order mismatch. `test_allgather_lifecycle.py` checks event
ordering and terminal cleanup, including a pinned native free-callback control.
`test_allgather_fatal_dispatch.py` checks the real dispatcher error paths.
`test_ring_allgather_gpu.py` exercises real NCCL reconstruction with queued
compute, fixed addresses, and pinned or pageable staging.
CPU and Gloo checks do not establish CUDA ordering, native H3 encoder
participation, H3 output parity, or performance. For H3 with encoder TP=1,
rank zero alone encodes and publishes errors, hidden states and tags unless
the encoder itself uses AllGather. DiT AllGather alone does not require peer
encoding. Encoder AllGather and unified multi-rank encoder TP retain collective
input distribution and error publication across the replica.

## Basic unified activation

`--weight-backend unified --diffusion-offload module` selects module
offload of DiT and text/image encoders with admitted CPU storage and rank-local
registered copies when supported, with bounded staging fallback. Eligible colocated replicas share sealed local weights; private
fallback remains available. VAEs stay resident. `none` or an omitted preset keeps weights
resident. Python, CLI and stage configuration preserve the preset through the
same engine projection as the weight backend selector. Legacy remains the default and
keeps its existing offload options. New presets require unified. Unified parsing
also translates legacy flags and structured policies, rejects conflicting old
and new selections, and reports obsolete host options with migration guidance.
Advanced policy activation is described below. Shard execution and unavailable
quantization producers retain their explicit runtime gates. Native-extension forks that bypass Python's hooks remain
unsupported.

## Policy source boundary

RFC #9878 policy configuration retains raw documents through stage and worker
transport. `policy.merge_offload_pair` owns same-source preset/custom exclusion
and whole-choice replacement across sources. Both stage projections reconcile
that pair before applying runtime overrides. Registration limits and diffusion
LoRA ranks remain separate config values and do not affect content identity.

RFC 05-3 accepts `none`, `module`, `layerwise`, `distributed-layerwise`, custom
policies, and registration limits. It folds prompt-cache environment inputs once
at terminal construction after DP normalization, then stores an immutable policy
cache. Startup resolves deferred legacy resident counts by model and emits
migration hints. Execution facts consume the cached policy without environment
reads or logs. Raw policy fields remain the worker serialization contract.
Dynamic diffusion LoRA rank remains gated until RFC 05-4.

Policy validation checks cache/AllGather topology combinations and full
compilation before startup. Late checks run after quantization parsing and model
enrichment. At the first point-1 collection, the driver intersects strict unmatched
keys across ranks and reports L01 before allocation. D20 and D22 register the
late-enrichment and projection migration checks. Legacy offloading, its default,
and pinning precedence retain existing behavior. Accepting a policy does not
remove explicit unsupported producer or AllGather runtime gates.

## Startup diagnostics and memory records

`observability.py` uses the standard library without importing Loader, Host
Weight Manager, Offloader, or Torch. The runner binds stage and rank context
before startup and logs a summary before `IN_SERVICE`. Producer events use the
same escaped single-line format.

Native Reader events retain component identity and actual materialization bytes.
Header-only preparation emits zero; ordinary meta copies do not read payloads.
Explicit materialization despite a meta destination reports the bytes actually read.

Host mapping records contain address, length, and kind metadata. Tensor aliases
share one record. Closing a storage owner forgets its mappings even when live
tensor exporters retain the underlying pages. Offloader commit records merged
registration bytes and fixed staging and device slots. Runtime close clears
those counters. The worker's memory report only reads those records and PSS.
See [memory metric semantics](../../metrics.md#path-6-diffusion-weight-memory).

## Storage lifetime and allocation

Private storage releases each temporary mapping reference after creating its
views. Otherwise a traceback from a later allocation failure can retain an
earlier mapping after cleanup.

The planner rounds module allocations of at least 10 MiB to 2 MiB boundaries.
This keeps a live activation in a split allocator segment from retaining the
module after its weights are released. `offload/test_planner.py` covers
placement, ties, layout and capacity checks.
