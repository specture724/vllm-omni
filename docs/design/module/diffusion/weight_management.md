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
last_reviewed: 2026-12-05
---

# Diffusion weight management

The `vllm_omni/diffusion/weight_management/` package owns the unified startup
transaction, replica-wide coordination, implementation selector, error hierarchy,
and shared interfaces for the unified Loader, Host Weight Manager, and Offloader
(RFC #9536 / RFC #9874), plus component declarations and the tensor catalog
(RFC #9875).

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

## Unified catalog boundary

`weight_management/components.py` defines model declarations and catalog
metadata without importing a concrete Loader, host manager, or Offloader.
`loader/catalog.py` assembles that metadata after structure construction.
These APIs do not change legacy discovery consumers.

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

`tests/diffusion/weight_management/loader/test_catalog.py` exercises these
contracts on CPU and meta tensors. Rule execution, tensor output declarations,
overlays, and the later consumer query migration populate the remaining
catalog metadata in their own RFC units.
