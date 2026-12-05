![localx-llama — Shared foundations for the LocalX tools.](docs/assets/readme-banner.svg)

<div align="center">
  <h1>localx-llama</h1>
  <p><strong>Shared Rust libraries for model launching, runtime management, and evaluation.</strong></p>
  <p><a href="#which-crate-do-i-need">Crates</a> · <a href="#consuming-this-repo">Integration</a> · <a href="#toolchain">Development checks</a></p>
</div>

## Choose your route

| I want to… | Start here |
|---|---|
| Run models or use LocalX | [Install the applications](https://github.com/C0deGeek-dev/LocalPilot#install-localx) |
| Reuse model and launch definitions in Rust | `localx-llama-core` |
| Integrate runtime and process management | `localx-llama-runtime` |
| Reuse benchmark and grading primitives | `localx-eval-core` |

**This repository is for developers.** The LocalX apps already include the
libraries they need; there is no separate end-user installation. LocalBox,
LocalBench, and LocalPilot consume these crates through pinned dependencies.

## Which crate do I need?

| Crate | Responsibility |
|---|---|
| `localx-llama-core` | Pure domain: model definitions, `llama-server` argv builder, per-build launch capabilities (read from a binary's `--help`), VRAM/quant-fit math, config precedence, tuner/AutoBest schema. No I/O. |
| `localx-llama-runtime` | Process/network side behind cross-platform traits: server lifecycle, a bounded `--help` read for capability detection, a `llama-fit-params` runner, pin-verify + asset-selection *decision logic* (the HTTP fetch/install shell lives in the consuming app), CPU-only embed-serve, and the in-process no-think proxy (method/header-faithful forwarding + per-delta SSE `<think>` stripping). |
| `localx-eval-core` | Evaluation primitives extracted from LocalPilot's harness: scorecard, blind judge, ablation, stack-detected grader, and the gated check runner (timeout, cancellation, a host reap hook for the whole process tree, bounded capture, environment policy). Shared by LocalPilot and LocalBench. |

The check runner can carry a host-owned `CommandProcessGuard` from its gated
spawn through direct-child release and bounded cleanup confirmation. Hosts may
reuse OS job/group owners without duplicating command preparation, permissions,
timeouts or capture. The result distinguishes `NotStarted`, `Unverified` and
`Confirmed` cleanup; exit0 and closed pipes never imply that descendants are gone.
Existing hosts keep their original spawn/reap behaviour and report `Unverified`.
A guard must terminate its owned tree on drop, including an abandoned execution
future, and must return `Unverified` when drain cannot be established. Stop and
confirmation hooks each have a five-second ceiling included in elapsed time;
hosts composing a total deadline must budget those cleanup phases explicitly.

<details>
<summary><strong>Runtime compatibility, memory fitting, and tuner versioning</strong></summary>

llama.cpp builds disagree about launch flags: mainline replaced `--no-mmap` and
`--mlock` with `--load-mode` and rejects the old spellings, while the forks keep
them. The argv builder therefore takes the *intent* (`mlock`, `no_mmap`) plus
the target build's `LoadFlags`, read from that binary's own help text; a
launcher that cannot read it gets the long-standing flags. The same help text
says whether the build has `--fit`: a launcher may then set `auto_fit` so an
unplaced launch (no `-ngl`, no MoE offload, no tensor override) omits `-ngl` and
lets llama.cpp place the model, optionally with a `--fit-target` margin. It
also says whether the build has `--lazy-mode`: such a build reads a per-layer
embedding table larger than 4 GiB from disk on demand and keeps it mapped even
without mmap, which a caller needs to know to size a model's private memory.

MoE models can also keep every expert in system memory (`cpu_moe`) or the
experts of the first layers (`n_cpu_moe`), optionally behind a VRAM expert
cache (`moe_cache_mib`, with `moe_cache_cpu_share` for the share of cache
misses the CPU computes). Any of these is an explicit placement, so `auto_fit`
no longer applies. The help text says which cache flags a build has
(`MoeCacheSupport`): some forks have the cache without the CPU share, and a
build without a flag never receives it. Settings that do not describe one
placement (both `cpu_moe` and `n_cpu_moe`, a cache with no experts in system
memory, a share without a cache) are a typed error.

Speculative decoding runs one engine per launch. A resolved draft model or MTP
head runs with the given `draft-*` spec type (`draft-simple` when none is
set). An MTP type with no draft depth drafts 1 token, and a depth of `0` turns
drafting from a model or head off.

llama.cpp ships its own memory fitter, `llama-fit-params`: given a model and
a launch shape it prints, in seconds and without loading tensor data, how many
layers and which MoE expert tensors fit in free VRAM. `fit` (core) builds its
arguments from the exact server argv — placement flags removed, server-only flags
dropped, a `--fit-target` margin added — and reads its answer; `fit` (runtime)
runs it. The fitter cannot see a vision projector or draft model, so callers
widen the margin by their size.

The tuner store keeps its document schema and measurement methodology as
separate compatibility axes. Schema-1 files remain readable, but consumers
only replay entries whose `tuner_version` matches the shared
`CURRENT_TUNER_VERSION` constant; superseded measurements remain on disk for
migration and diagnosis.

</details>

## Consuming this repo

Product repos depend on these crates via a **rev-pinned Cargo git dependency**
(not a submodule):

```toml
[dependencies]
localx-llama-core = { git = "https://github.com/C0deGeek-dev/localx-llama", rev = "<pinned-sha>" }
```

During active development, a local `[patch]` / path override is used for
velocity; the rev is pinned at each checkpoint.

## Toolchain

MSRV **1.89**, edition **2021**, exact-pinned workspace deps, `#![forbid(unsafe_code)]`.
Windows / Linux / macOS are equal tier-1 (matches the stack's ADR-0007).

```
cargo fmt --check
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo check --workspace
```

Part of the LocalX ecosystem.

## License

![License: PolyForm Noncommercial 1.0.0](https://img.shields.io/badge/license-PolyForm_Noncommercial_1.0.0-blue.svg)

LocalX-owned source is available under the
[PolyForm Noncommercial License 1.0.0](LICENSE). Commercial use requires a
separate license. See [LICENSING.md](LICENSING.md) for the commercial contact,
the 30 August 2026 licensing boundary, and third-party terms.
