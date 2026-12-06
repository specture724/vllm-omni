---
title: Diffusion Offloader
kind: module
status: draft
owners:
  - "@yuanheng-zhao"
  - "@david6666666"
  - "@lishunyang12"
primary_code_paths:
  - vllm_omni/diffusion/offloader/**
related_code_paths:
  - vllm_omni/diffusion/models/**
  - vllm_omni/diffusion/worker/**
depends_on:
  - diffusion_runtime.md
  - ../execution_platforms.md
validation_paths:
  - tests/diffusion/offloader/**
upstream_refs:
  - torch.nn.Module.to
last_reviewed: 2026-12-05
---

# Diffusion offloader

The three backends under `diffusion/offloader` retain the default legacy
implementation. Native MiniMax-H3 video can opt into unified catalog/planner
ownership; see [weight management](weight_management.md), the [overall RFC](https://github.com/vllm-project/vllm-omni/issues/9536)
and [configuration RFC](https://github.com/vllm-project/vllm-omni/issues/9878).
This migration does not remove legacy factories or migrate other model callers.

The offloader owns component residency, transfer scheduling, memory accounting,
prefetch, and teardown for diffusion execution.

The unified resident foundation is documented in
[Weight management](weight_management.md#unified-resident-offloader). Its
no-policy transaction is separate from the legacy strategy implementations.

## Candidate invariants

### OFFLOAD-INV-001: Residency is explicit

**Rule:** Each managed component MUST have one known residency state and one
owner responsible for transitions.

### OFFLOAD-INV-002: Use follows readiness

**Rule:** Runtime execution MUST NOT consume a component until its transfer to
the required device is complete.

### OFFLOAD-INV-003: Transfers preserve model state

**Rule:** Offloading MUST preserve parameter and buffer identity, dtype, device,
and correctness required by the selected execution mode.

### OFFLOAD-INV-004: Memory is bounded and released

**Rule:** Retained host and device copies MUST respect configured limits and
provide deterministic teardown.

Allocator-cache retention MUST remain local to an explicit component owner,
declare both cache and physical-free-memory bounds, release conservatively
when telemetry is unavailable, and force release on failure or memory
pressure. It MUST NOT replace unconditional executor shutdown cleanup.

## Safe-change guide

Test enabled and disabled paths, repeated execution, asynchronous transfer,
memory limits, failure, teardown, and numerical equivalence.
