# BIG_CHIEF_UNSLOP — PR1 audit

**REQUEST_CHANGES for merge readiness:** the bounded Native SM70 T2VA implementation justifies the current LOC, and the concrete script/modern-kernel/installation defects found during preparation are corrected; **0 further cuttable LOC (0.00%)** are justified by this review, but mandatory hardware/quality gates and final packaging review remain open.

This verdict does not prevent the user from considering an explicitly incomplete Draft; it does not waive CONTRIBUTING's applicable pre-PR gates.

## Source identity and scope

- Date: 2026-12-11 JST.
- Base: `33e2ec1f4055d247b93fad6ae9064147fcc39a1e`.
- Reviewed head: `e43760affe086d09b459be90353892869b6399d3`.
- Reviewed Git tree: `c016ec1d3dceae520a5e7e0ef15ba4d640df2474`.
- `git diff --binary upstream/main` SHA256: `f4b764e6c78278b3b2b9821b2f69e317cdc3b82c05990c97a3782df062014bd9`.
- Diff-plus-untracked SHA256: `f4b764e6c78278b3b2b9821b2f69e317cdc3b82c05990c97a3782df062014bd9`; untracked files at final snapshot: none.
- Final snapshot: **103 files, +8810/-816, net +7994**.
- Audit mode: read-only. Only this report and the preceding extensibility report were written outside the candidate checkout.

Read CODING_STYLE first, then PERF_ENGINEERING, AGENTS and the House persona. Reviewed every changed file's interface, changed implementation/test assertions and owning call paths; the 103/103 coverage table below records the final content hash of each. The moving-tree review began before the three logical commits were made, and was reconciled against the frozen head above. Deleted prototype-only files are absent from this final diff; no verdict is claimed for them as shipped files. Future user docs/notice revisions need a packaging addendum before declaring this the final audit of the eventual head.

## LOC breakdown

Line counts are Git diff lines, not nonblank SLOC. Categories are disjoint; model-owned CUDA operations are counted as kernels. Loaders include checkpoint/schema/configuration owners.

| Category | Files | + | - | Net | % of + |
|---|---:|---:|---:|---:|---:|
| Docs/CI | 2 | 26 | 0 | 26 | 0.3% |
| Wiring/core/CMake | 19 | 728 | 172 | 556 | 8.3% |
| Models / nn / apps | 37 | 2748 | 330 | 2418 | 31.2% |
| Production kernels | 21 | 1986 | 37 | 1949 | 22.5% |
| Loaders/exporters | 7 | 354 | 257 | 97 | 4.0% |
| Tests | 17 | 2968 | 20 | 2948 | 33.7% |
| **Total** | **103** | **8810** | **816** | **7994** | **100.0%** |

## Structural and bug audit

1. **Verified bug, fixed in `e43760a`: sanitizer gate silently accepted an incomplete build.**
   Original new `scripts/racecheck.sh:86–106` appended a test only when its executable existed. A directory containing only `test_volta_component` therefore reported success for two sanitizer invocations while silently omitting five mandatory executables. Violates CODING_STYLE §6 real gate coverage and §7 honest proof.

   The auditor reproduced this with an isolated temporary build directory and a fake sanitizer that exited zero: **exit 0; 2 passed, 0 skipped, 0 failed**. This is a shell gate reproduction, not a GPU sanitizer run.

   The final `scripts/racecheck.sh:86` uses a fixed six-test array and the existing missing-binary error. `scripts/test_racecheck.py:9` executes the actual shell script for every partial suite and then the complete suite. The auditor ran it successfully. The fix removes **17 script LOC**; the added regression is justified. No threshold or suppression was loosened.

2. **Modern codegen risk, corrected during review.**
   The intermediate added `native/src/kernels/norm/adaln.cu` replaced upstream's vectorized, unpack-once AdaLN kernel with scalar loads inside the row loop. That was a codegen/performance change, not a pure extraction, and had no modern-device proof. CODING_STYLE §§1 and 5 require preserving the established owner and verifying actual effects.

   The file is now deleted from the candidate. `native/src/kernels/norm/norm.cu:719` retains the original vectorized kernel and launch; its only current difference is an upfront null/positive-shape guard. No scalar alternative or duplicate projection implementation ships. No modern performance regression was measured or claimed by this auditor.

3. **Earlier extensibility findings, corrected in the final source snapshot.**
   `native/src/models/h3/pipeline_dense.cpp:130` and its probe explicitly set `supports_image=false` using the actual `spatial_multiple` member. `native/cmake/VoltaPipeline.cmake` retains the MSVC application manifest and Unix/Windows library aliases, and installs Tela/dependency licenses. `native/cmake/Volta.cmake:28` requires both pinned dependency roots. These close the source findings in `audit-extensibility.md`; actual Windows/install execution still needs its own result.

4. **Mandatory remaining proof: current code is not merge-ready.**
   CUDA kernels and the native model adapter require fresh SM70 tests, sanitizer and spill checks, actual render/quality/lifecycle verification, and the upstream-mandated modern SM86+SM89 canonical/golden/CFG1+CFG2 graph proof. Windows build/UTF8/C ABI behavior is unverified by this audit. CODING_STYLE §6 and CONTRIBUTING apply even when the new build is separate.

   `native/src/models/h3/kernels/dit_embed.cu` still adds typed FP32 overloads and compile-time specialization/unroll choices around existing BF16 code. Source inspection retains legacy rounding defaults and arithmetic intent; it cannot establish identical ptxas choices, register use, quality or runtime. Keep baseline-versus-candidate measurements and unexecuted gates explicit. Existing upstream failures must remain failures and be compared under the same conditions.

No additional reproducible data-corruption or ownership bug was established in the reviewed final source. This is not a proof that no bug exists.

## Structural decisions and boundaries

- The separate SM70 source closure excludes modern ISA leaves while reusing the generic engine, C API, CLI, request packing, output ownership and media path. It is a constrained H3 implementation selected by the build, not a new model family or a mixed-SM fat binary. The 23-line alternate registry provides unsupported-operation errors at the existing registry boundary. This deserves maintainer review, but a speculative backend framework would enlarge PR1 without adding verified behavior.
- Normalization, schedule creation, tokenizer discovery, Qwen configuration, VAE plans and spatial blending have a canonical owner for actual second callers. Regions/alias validation is now under `kernels/common/regions.h`; no orphaned linear-specific regions header remains.
- The larger CUDA leaves remain cohesive because warp layouts, shared storage and MMA instantiations are coupled. The trajectory and render adapter remain sequential phase owners without a fat internal header or hidden temporary pointer on `this`. No arbitrary split is requested merely to reduce a line count.
- New state is object-owned and device/stream-bound; graph keys rely on immutable block descriptors and reject source/version/generation changes. Shared workspaces retain sticky fatal status until the explicit owner reset. Host oracles remain under tests.
- New specialized kernels supply missing SM70 execution. Upstream SM70 has no working reference workload, so the optimization-only “<0.1% end-to-end gain” cutoff cannot honestly be calculated against main. Treat these as compatibility-enabling operations and report real end-to-end time, not a fabricated speedup.
- The retained `tela-volta-text/codecs/trajectory` programs are source diagnostics used for token/TE/VAE/trajectory evidence. They are not substitutes for the required ordinary `tela render` proof; they are not installed production commands.

## Before / after LOC targets

| Item | Before review | Reviewed result | Further target |
|---|---:|---:|---:|
| Racecheck conditional suite block | 21 lines | 4 lines | 0 additional cut |
| Racecheck incomplete-suite regression | absent | 32 lines | retain |
| AdaLN implementation owner | intermediate scalar alternative plus removed original | original vectorized kernel; scalar alternative absent | retain one owner |
| Submitted diff | development history carried experiments/prototypes | 103 files, +8810/-816 | no speculative cut; add only required user docs/notice |
| Justified additional source cuts | — | 0 lines / 0.00% | fix only a demonstrated defect |

## Verification actually executed by this auditor

| Check | Result |
|---|---|
| `git diff --check upstream/main` | Pass, no output |
| `python3 scripts/style_scan.py . --include-tests --strict` | Pass, zero dirty files; informational duplicate report preserved |
| `python3 scripts/perf_lint.py --strict` | Pass, zero violations |
| Partial-build shell reproduction before fix | Reproduced false success; fake sanitizer only |
| `python3 scripts/test_racecheck.py` after fix | Pass, 1 regression covering all five incomplete prefixes plus full suite |
| Dependency source roots / licenses / historical header closure | Inspected; see extensibility audit; candidate closure still needs fresh build proof |
| Build, CTest, spills, compute-sanitizer, model render, visual/audio quality, memory profile, modern GPU or Windows | **Not executed by this auditor**; primary agent's fresh artifacts determine these gates |

## Complete 103/103 file verdict table

`CLEAN` means no unresolved source-specific defect established by this review after the corrections above. It does not mark associated hardware, golden or portability gates as passed. Hashes are SHA256 prefixes of final file contents at the reviewed head.

| File | Verdict | SHA256 prefix | Concrete review note |
|---|---|---|---|
| THIRD_PARTY_NOTICES.txt | CLEAN | 8912e67bb6e6 | Pinned BSD header scope and installed license paths; no weights bundled. |
| native/CMakeLists.txt | CLEAN | 56a0c0ab32b1 | SM70-only source closure; modern targets retained; explicit extracted owners. |
| native/apps/tela/doctor.h | CLEAN | 8ffcd5d07b9a | Support display follows compiled backend capability before picking profile. |
| native/apps/volta/codecs.cpp | CLEAN | 1815c9dcd13f | Bounded latent/schema checks and explicit diagnostic output; device 0 diagnostic. |
| native/apps/volta/text.cpp | CLEAN | 32e6b62b64f2 | Native token/TE diagnostic; no runtime Python dependency. |
| native/apps/volta/trajectory.cpp | CLEAN | 090642585b3f | Explicit diagnostic parameters and timing scope; no automatic fixture download. |
| native/cmake/Volta.cmake | CLEAN | 741ca34ec816 | Full SM70 target closure; both pinned roots required; explicit tests. |
| native/cmake/VoltaDense.cmake | CLEAN | cfc00f274174 | Pinned HEAD/clean checks, isolated include roots and copied BSD texts. |
| native/cmake/VoltaPipeline.cmake | CLEAN | 2e4e66615f45 | Normal CLI/shared engine; manifest, aliases and full licenses installed. |
| native/include/h3/engine.h | CLEAN | 22e5982bb436 | Comment-only quant label addition; ABI v5 layout/signatures unchanged. |
| native/src/core/arena.h | CLEAN | 975a122383fa | Slots moved to canonical owner with overflow and atomic-allocation guards. |
| native/src/core/check.h | CLEAN | 611066f0a3af | One checked device-pointer ownership primitive. |
| native/src/core/ring.cpp | CLEAN | e0b6213e0abc | Optional trace events preserve upload/FIFO ownership; absent traces stay empty. |
| native/src/core/ring.h | CLEAN | 3c961dd41492 | Non-owning trace spans have explicit constructor extent contract. |
| native/src/engine/banner.cpp | CLEAN | 560eaafa7a80 | FP32/A16 label derived from profile state. |
| native/src/engine/engine.cpp | CLEAN | 7e56ae07bb76 | Generic quantization entry rejects unavailable compiled hardware backend. |
| native/src/engine/registry_dense.cpp | CLEAN | 001e7ef453fb | Small build-selected registry with unsupported operation errors. |
| native/src/gpu/capability.cpp | CLEAN | d590f6c9cc89 | Runtime hardware plus compiled-ISA admission; no modern family removal. |
| native/src/gpu/capability.h | CLEAN | ea355d2ee078 | Typed build/capability and closed block policy; historical stage flags retained. |
| native/src/gpu/profile.cpp | CLEAN | 2dc87aada681 | Modern default math retained; SM70 profile rejects unsupported overrides. |
| native/src/gpu/profile.h | CLEAN | c4d2ff083831 | Additive internal FP32-state metadata. |
| native/src/kernels/attn/compat.h | CLEAN | 979c6aadc793 | Typed views/topology/status API; explicit counts/strides and move-only component. |
| native/src/kernels/attn/compat/component.cpp | CLEAN | 4428debb539f | Host plan validates spans, aliases, device and immutable stream binding. |
| native/src/kernels/attn/compat/component.h | CLEAN | 138391f6ca15 | Bounded component scratch and launch data; no family dimensions. |
| native/src/kernels/attn/compat/kernel.cuh | CLEAN | ec0170f7278a | Small external BSD kernel instantiation and FP32 output contract. |
| native/src/kernels/attn/compat/layout.h | CLEAN | 2accc383afd9 | Overflow-safe stride/span checks before launch. |
| native/src/kernels/attn/compat/leaf.cu | CLEAN | 3f8960a483f1 | Separate fast/general hot kernels; FP32 softmax/output; sanitizer/spill proof required. |
| native/src/kernels/attn/compat/numeric.cuh | CLEAN | e35888415115 | Canonical scale/admission helpers inside device leaf. |
| native/src/kernels/attn/compat/prepare.cu | CLEAN | 62488f998a8e | Transform/narrow/restore and error flags stay distinct; empty inputs guarded. |
| native/src/kernels/common/numeric.h | CLEAN | 3fbdcad0c591 | Shared closed numeric policy; no model-specific literals. |
| native/src/kernels/common/regions.h | CLEAN | abf7612a3cb8 | One canonical checked alias/alignment primitive for kernel callers. |
| native/src/kernels/linear/compat.h | CLEAN | 5819d6118f59 | Bounded shape and optional timing event views. |
| native/src/kernels/linear/compat/a16.cu | CLEAN | 1740eddc74e4 | Prepared immutable snapshot, version/device checks and chunked FP32 outputs. |
| native/src/kernels/linear/compat/a16.h | CLEAN | 6f667873034d | Typed plan/prepared/binding separation; explicit scratch extents. |
| native/src/kernels/linear/compat/layout.h | CLEAN | 8f89706c3d95 | Positive shapes, byte-overflow and trace-count checks. |
| native/src/kernels/norm/f32.cu | CLEAN | c4be4bbe5fd9 | Bounded modulation, disjoint status and sticky finite checks. |
| native/src/kernels/norm/f32.h | CLEAN | 50a85d40b86c | Explicit row/modulation topology and numeric status interface. |
| native/src/kernels/norm/norm.cu | CLEAN | 4f30f5287ded | Original vectorized AdaLN body retained; only upfront input guard added. |
| native/src/models/common/checkpoint.cpp | CLEAN | b028fea3e96e | Shared ConvRot/BF16 schema owner for actual DiT and TE callers. |
| native/src/models/common/checkpoint.h | CLEAN | 8185d1ad02f6 | One narrow checkpoint-format query API. |
| native/src/models/h3/audio_vae.h | CLEAN | 8d5a74bb6266 | Adds model-owned decoder schema validation entry. |
| native/src/models/h3/audio_vae_weights.cpp | CLEAN | 48193530e685 | Single decoder visitor shares schema/load order; modern loader traversal retained. |
| native/src/models/h3/checkpoint.cpp | CLEAN | e28d75cd2c55 | H3-only BF16-rounding contract for AdaLN bias. |
| native/src/models/h3/checkpoint.h | CLEAN | ff096e7b8237 | Family-owned bias conversion declaration. |
| native/src/models/h3/codecs.cpp | CLEAN | ceb3b1ea8e18 | Tokenizer search extracted; FP16 label exhaustive. |
| native/src/models/h3/dense.cpp | CLEAN | bbf7a86750f8 | Shared workspace leases, immutable graph bindings and sticky status. |
| native/src/models/h3/dense.h | CLEAN | 27254c9f4b2a | Explicit source/version/generation and move-only block ownership. |
| native/src/models/h3/dit_sampler.cpp | CLEAN | 27690dd94ae3 | Local Slots class removed in favor of canonical core owner. |
| native/src/models/h3/kernels/dit_embed.cu | CLEAN | 32c2094f772e | FP32 overloads/rounded legacy defaults; modern codegen needs hardware proof. |
| native/src/models/h3/kernels/dit_embed.h | CLEAN | 38e56c14ed25 | Legacy default rounding retained; FP32 overloads explicit. |
| native/src/models/h3/kernels/video_vae_kernels.h | CLEAN | 653f6995a5c8 | Explicit native FP16 decoder operation interfaces. |
| native/src/models/h3/kernels/video_vae_patch.cu | CLEAN | 561d09873f18 | FP16 path plus alias/bounds checks; modern quantized instantiation retained. |
| native/src/models/h3/options.cpp | CLEAN | 725efb21b6bf | Existing schedule creation reused; explicit FP16 decoder option retained. |
| native/src/models/h3/options.h | CLEAN | beee77422da8 | Tracks explicit decoder precision so requests cannot be silently changed. |
| native/src/models/h3/options_precision.cpp | CLEAN | 00cdc270081c | Modern precision discovery moved intact into independent owner. |
| native/src/models/h3/pipeline.cpp | CLEAN | ca9e2a1542c6 | Shared schedule owner; unsupported new precision rejected before modern load. |
| native/src/models/h3/pipeline_dense.cpp | CLEAN | 9bbd1260cd92 | Sequential native T2VA adapter; fail-fast unsupported options/geometry; pending full gates. |
| native/src/models/h3/prompt_encode.cpp | CLEAN | 2d75ea874242 | Encoder-dependent format overloads separated without duplicate implementation. |
| native/src/models/h3/prompt_format.cpp | CLEAN | a3aab190f63c | Tokenizer-only formatting remains in the common source closure. |
| native/src/models/h3/stages.h | CLEAN | 27e5676c7543 | Declares shared tokenizer discovery at current owner boundary. |
| native/src/models/h3/tokenizer_path.cpp | CLEAN | 4fac2006cd26 | Existing ordered search and UTF8 asset path conversion retained. |
| native/src/models/h3/trajectory.cpp | CLEAN | cd309cc38868 | Typed input extents, residency/stream validation and RAII run lifetime. |
| native/src/models/h3/trajectory.h | CLEAN | 7810f038387a | Model-owned trajectory options/results; diagnostic overload distinguished. |
| native/src/models/h3/video_vae.cpp | CLEAN | fe153afe8fda | Modern tiling/L2/default overlap retained through extracted plan. |
| native/src/models/h3/video_vae.h | CLEAN | f623f927f020 | Internal additive FP16 precision enum; modern decoder rejects it. |
| native/src/models/h3/video_vae_blend.cpp | CLEAN | d936b06e0f07 | One canonical spatial blend implementation for both decoders. |
| native/src/models/h3/video_vae_fp16.cpp | CLEAN | 1cb813a2b0b3 | Bounded full decoder, stage-scoped weights, finite-before-clamp checks. |
| native/src/models/h3/video_vae_fp16.h | CLEAN | c96c2a64587a | Move-disabled state owner and explicit device/budget API. |
| native/src/models/h3/video_vae_plan.h | CLEAN | 71f77e51f6e3 | Pure tiling/frame plan reused; native shape cap separate from modern policy. |
| native/src/models/qwen3vl/f32.cpp | CLEAN | 853a79381aff | LM-only loader and bounded TE; release/reload, stream and vocabulary guards. |
| native/src/models/qwen3vl/f32.h | CLEAN | a3820b02e662 | Private implementation resource ownership; no new virtual hot-path API. |
| native/src/models/qwen3vl/qwen3vl.h | CLEAN | 79a8f74acad4 | Shared configuration/prefix declaration extracted for second caller. |
| native/src/models/qwen3vl/qwen3vl_config.cpp | CLEAN | daa168280d81 | Checkpoint-driven current configuration body extracted intact. |
| native/src/models/qwen3vl/qwen3vl_weights.cpp | CLEAN | 4a83017a8f61 | Duplicate configuration owner deleted; existing weight loader remains. |
| native/src/nn/bounds.cpp | CLEAN | 48e990183f24 | Existing bounds error functions isolated from modern numeric implementation. |
| native/src/nn/f32/linear.cpp | CLEAN | 2c4815c7f315 | One production forward for input types; measured scratch and status accumulation. |
| native/src/nn/f32/linear.h | CLEAN | c66a553a5574 | Explicit execution binding/status with plain weight/shape state. |
| native/src/nn/f32/mlp.cpp | CLEAN | dcb0e60894f4 | Chunked AdaNorm/MLP/gate forward with scoped scratch lifetime. |
| native/src/nn/f32/mlp.h | CLEAN | 04a3389173b1 | Plain two-projection MLP definition, no speculative hierarchy. |
| native/src/nn/f32/norm.cpp | CLEAN | 95179a99c794 | Typed shape validation and canonical norm/gate kernel calls. |
| native/src/nn/f32/norm.h | CLEAN | 0a06d5600419 | Plain typed modulation/row map boundary. |
| native/src/nn/norm.cpp | CLEAN | 608edc4b6e7f | Duplicated layer methods removed; unrelated primitive bodies retained. |
| native/src/nn/norm_layer.cpp | CLEAN | af80b3a2b81f | Same canonical norm layer implementations compiled by both closures. |
| native/src/plan/make.cpp | CLEAN | 50bf2cbc8abe | Option parsing removed from CUDA/model plan construction owner. |
| native/src/plan/options.cpp | CLEAN | 4e3b1241b764 | Latest upstream parser including cuda-graph and swiglu-quant retained. |
| native/tests/cpu/core_arena.cpp | CLEAN | 7c531f5af912 | Real Slots fault/overflow test; allocation failure leaves zero state. |
| native/tests/cpu/engine_options.cpp | CLEAN | 905bea9b7585 | Explicit FP16 parsing and modern pre-load rejection regression. |
| native/tests/cpu/gpu_pick.cpp | CLEAN | b7fcfe300845 | Synthetic build facts separate policy tests from actual binary ISA coverage. |
| native/tests/volta/a16.cpp | CLEAN | be2c89c2eedd | Real GEMM FP64 oracle, dynamic range, graph/status and recovery cases. |
| native/tests/volta/component.cpp | CLEAN | 2af3e2919537 | Real attention format/topology/graph/masked/precision cases and traces. |
| native/tests/volta/component_oracle.h | CLEAN | 5759f029d14b | FP64 transform/softmax oracle is test-only and per-row/head bounded. |
| native/tests/volta/contract.cpp | CLEAN | 16d69ff6cfde | CPU capability matrix plus malformed-binding errors before launch. |
| native/tests/volta/integration.cpp | CLEAN | 26a70bf07e25 | Real DiT block/Ring sequence, sticky status, graph and exception recovery. |
| native/tests/volta/integration_oracle.h | CLEAN | 1fbf54a2b818 | Independent test-only full-row/column/key reference. |
| native/tests/volta/pipeline.cpp | CLEAN | b8d01db4fd0e | Real C ABI, progress, full repeat/cancel/retry and early shape errors. |
| native/tests/volta/text.cpp | CLEAN | 164c60e899bf | Two-layer real production TE versus independent FP64 all-output oracle. |
| native/tests/volta/trajectory.cpp | CLEAN | ba520b3b06dc | Full-width projection/head oracle, scheduler and sticky finite flags. |
| native/tests/volta/trajectory_api.cpp | CLEAN | 0da6c62c8ff8 | Full production trajectory graph/stream/cancel/retry and release checks. |
| native/tests/volta/trajectory_repeat.cpp | CLEAN | 5c02f3fe8a12 | Complete repeated graph/stream latent equality and allocation-release assertions. |
| native/tests/volta/video_ops.cpp | CLEAN | e6057dd11eba | Real FP16 decoder operations vs FP64 plus bounds/alias rejection. |
| native/tests/volta/video_plan.cpp | CLEAN | 319711c62416 | Real schema/temporal/tiling plan; native limits do not change modern still plan. |
| scripts/racecheck.sh | CLEAN | ef6f1697923b | Fixed mandatory six-test Volta suite; missing binaries now fail. |
| scripts/test_racecheck.py | CLEAN | 20f7c7d99fdc | Actual shell gate test fails every incomplete Volta suite; executed successfully. |


## Final frozen-head addendum — `f0a96dd`

**Source and packaging review: APPROVE (no unresolved concrete source blocker found); merge readiness: REQUEST_CHANGES until the mandatory verification gates in the preparation report are closed.** This distinction does not waive pre-PR requirements or convert historical evidence into fresh candidate measurements. Further justified cuts remain **0 LOC (0.00%)**.

### Immutable identity and coverage correction

This addendum supersedes the earlier moving-worktree identity and 103-file table:

- Base: `33e2ec1f4055d247b93fad6ae9064147fcc39a1e`.
- Frozen candidate commit: `f0a96dd0db002b396234f011c3c82c7bb6d3484a`.
- Frozen candidate Git tree: `c6542cfff1e48c92ceec99316e58b336ea6e7fa2`.
- `git diff --binary <base> <candidate>` SHA256: `6a5f9aa73bea7e046eac9b2aee9361f44266c98d2290f06d17aa41af17bd9d78`.
- Full committed delta: **105 files, +8928/-816, net +8112**.
- Hashing method: SHA256 of `git show <candidate>:<path>`, not working-file content.
- The earlier audit's pending THIRD_PARTY_NOTICES content had already been present in the working tree, although it was committed only in `f0a96dd`. Its recorded file hash was correct; the earlier HEAD tree alone did not bind that pending file. This immutable table fixes that ambiguity.

Compared with the earlier recorded content hashes, 101 files are byte-identical, two new files were added, and two existing files changed. The five files changed between committed `e43760a` and committed `f0a96dd` were all reviewed; the notice is the fifth file and has the same content already reviewed in the earlier working-tree audit.

### Delta findings

| File | Source verdict | Review |
|---|---|---|
| `native/src/kernels/norm/f32.cu` | CLEAN | `cb8b2cb` validates the writable modulation/gate output against status and range/row metadata before launch; status is checked against shift/scale/dual inputs as well. The change is host-side validation and leaves admitted device arithmetic unchanged. |
| `native/tests/volta/contract.cpp` | CLEAN | Added real-production prelaunch cases exercise row-mod/range output aliasing, shift/scale status aliasing and SwiGLU source/status aliasing. They cover the shared validation failure class without a device mock. |
| `docs/SM70.md` | CLEAN | Minimal English build/support/CLI instructions name the fixed dependency revisions, CUDA12.9/GCC14, separate SM70 build, full-residency/32GB limits, explicit unsupported modes and unvalidated Windows/other-checkpoint/W16 quality. Modern canonical/golden/human review remains required. |
| `THIRD_PARTY_NOTICES.txt` | CLEAN | Lists consumed 1Cat headers and external CUTLASS header roots at fixed revisions, both BSD notices and installation locations. Tela LICENSE/CLA is unchanged; weights are not included. Actual dependency texts were read in the earlier dependency audit. |
| `native/tests/fixtures/volta_t2va.txt` | CLEAN | Exactly matches the preexisting `scripts/volta/benchmarks/comfy_baseline.py::PROMPT`: 424 bytes, SHA256 `c199f6442aec8387cd62021c5f047a191a933d00e3eb61637c7417a781aef1b5`. No terminal newline was added because verbatim fixture identity is intentional. The prior harness identifies the text as CC0-1.0; no reference media, speech or new prompt was introduced. |

No new concrete defect was found. The documentation does not claim toy-boat smoke as the locked canonical gate or claim an infinite speedup over unsupported upstream SM70 execution. The source review does not grant new rights to model weights or substitute for the contributor reading/signing the CLA personally.

### Verification update

The auditor re-ran `git diff --check <base> <candidate>`, strict style/perf lint and `python3 scripts/test_racecheck.py`: all passed. Fixture equality was checked using the prior Python assignment's literal bytes against the committed candidate file.

The primary agent reports a clean V100 build and CTest **8/8** after the guard fixes. That result must remain linked to its actual primary-agent build/test artifact; it was not run by this read-only auditor. Long renders were still running when this addendum was prepared. The final preparation report must determine fresh render/lifecycle/oracle/memory/sanitizer/spill results from completed runs, and retain unavailable modern-golden/SM86+SM89/Windows/human audiovisual gates explicitly. A passing source audit is not a merge-readiness claim.

### Updated LOC breakdown

| Category | Files | + | - | Net | % of + |
|---|---:|---:|---:|---:|---:|
| Docs/CI | 3 | 121 | 0 | 121 | 1.4% |
| Wiring/core/CMake | 19 | 728 | 172 | 556 | 8.2% |
| Models / nn / apps | 37 | 2748 | 330 | 2418 | 30.8% |
| Production kernels | 21 | 1995 | 37 | 1958 | 22.3% |
| Loaders/exporters | 7 | 354 | 257 | 97 | 4.0% |
| Tests | 18 | 2982 | 20 | 2962 | 33.4% |
| **Total** | **105** | **8928** | **816** | **8112** | **100.0%** |

The target is now this frozen 105-file candidate plus completed evidence, with no additional feature work. Ref2VA/I2V/FL2VA/LoRA/W4A16/Spark remain separate PRs.

### Final 105/105 committed-file verdict and full SHA256 table

This table supersedes the earlier table. Unchanged files inherit the completed source review; all delta files were inspected again. CLEAN records the source-specific review result, not a passed hardware or portability gate.

| File | Verdict | SHA256 | Concrete review note |
|---|---|---|---|
| THIRD_PARTY_NOTICES.txt | CLEAN | 8912e67bb6e6a9d30bbb4e390c611842a031849a6eac25c7e34a219452363800 | Pinned BSD header scope and installed license paths; no weights bundled. |
| docs/SM70.md | CLEAN | 96015b3d63a62e5f247f4a7a39772a6c675945c836a2bc1f240ca24c3d8f3933 | Exact separate build/CLI and scope; smoke/canonical and unverified modern/Windows gates distinguished. |
| native/CMakeLists.txt | CLEAN | 56a0c0ab32b1d9ab39ac88cc11b2dbedf9de51d562c7b2b398c05d41f3a044a1 | SM70-only source closure; modern targets retained; explicit extracted owners. |
| native/apps/tela/doctor.h | CLEAN | 8ffcd5d07b9ab17dc81dda3f6bdb333f192c11eab2c1af1325ce9b5167bd86fc | Support display follows compiled backend capability before picking profile. |
| native/apps/volta/codecs.cpp | CLEAN | 1815c9dcd13f114225718c95f593401f89b96f77981975519b964c3b59316c09 | Bounded latent/schema checks and explicit diagnostic output; device 0 diagnostic. |
| native/apps/volta/text.cpp | CLEAN | 32e6b62b64f2c454ac76aed4507de91f5fc0305896ca29f026557dfb3d2e7a1f | Native token/TE diagnostic; no runtime Python dependency. |
| native/apps/volta/trajectory.cpp | CLEAN | 090642585b3f2d35d1473166b35e29c13c3547a138cf44c945055ba0dd8f4ef7 | Explicit diagnostic parameters and timing scope; no automatic fixture download. |
| native/cmake/Volta.cmake | CLEAN | 741ca34ec8160c06c6be72e252bfbc8a4c97e2405faf98bc05f03fc84c80f27f | Full SM70 target closure; both pinned roots required; explicit tests. |
| native/cmake/VoltaDense.cmake | CLEAN | cfc00f274174f8bea69150fd108a0a412d69f85a3e9e5cba87f8e8c66f4e7ce4 | Pinned HEAD/clean checks, isolated include roots and copied BSD texts. |
| native/cmake/VoltaPipeline.cmake | CLEAN | 2e4e66615f45e65963847a0991743b32466a65e495c1a153a0e3b3d655d38b58 | Normal CLI/shared engine; manifest, aliases and full licenses installed. |
| native/include/h3/engine.h | CLEAN | 22e5982bb4368ee66f81b6d05596d027f09f45363a6f5c17bf6e77064632a469 | Comment-only quant label addition; ABI v5 layout/signatures unchanged. |
| native/src/core/arena.h | CLEAN | 975a122383fa8b96398e6c32729f79578e32a3d00d3e565895696e2c2e031184 | Slots moved to canonical owner with overflow and atomic-allocation guards. |
| native/src/core/check.h | CLEAN | 611066f0a3af8314537f651435d07c0c4214ef4991484391cf9edb1c281adb76 | One checked device-pointer ownership primitive. |
| native/src/core/ring.cpp | CLEAN | e0b6213e0abc4411bc067a2fddf6410bb70ec473ed46710aa3ca50b0c4a51920 | Optional trace events preserve upload/FIFO ownership; absent traces stay empty. |
| native/src/core/ring.h | CLEAN | 3c961dd4149287f725d78f4a1bef0dc0af962800104282a4bddf5e59b0d99552 | Non-owning trace spans have explicit constructor extent contract. |
| native/src/engine/banner.cpp | CLEAN | 560eaafa7a8072078c7277f496216264c235872e6e7e99dae1027cd14dec8885 | FP32/A16 label derived from profile state. |
| native/src/engine/engine.cpp | CLEAN | 7e56ae07bb764c67732027495970674b56d0e3e2a2362d837795317d39f894ff | Generic quantization entry rejects unavailable compiled hardware backend. |
| native/src/engine/registry_dense.cpp | CLEAN | 001e7ef453fb8b00197ae598667ad758b07ca9b331605d9c7891e7429dcb1d1e | Small build-selected registry with unsupported operation errors. |
| native/src/gpu/capability.cpp | CLEAN | d590f6c9cc89c022f22d0545ad1c0ded58ae2307e121bc92c5becbc3c18279a2 | Runtime hardware plus compiled-ISA admission; no modern family removal. |
| native/src/gpu/capability.h | CLEAN | ea355d2ee078b25f9d5c9eeb1a43c18e88539dc20295a9382cc52c9ac922155d | Typed build/capability and closed block policy; historical stage flags retained. |
| native/src/gpu/profile.cpp | CLEAN | 2dc87aada6818f47b1216bb5ed892921ece2ff429a2fbc58085e57ae0746e37f | Modern default math retained; SM70 profile rejects unsupported overrides. |
| native/src/gpu/profile.h | CLEAN | c4d2ff083831c912030b93c01c5f95e2a455532a96f82109f1a9882ed8e25dfe | Additive internal FP32-state metadata. |
| native/src/kernels/attn/compat.h | CLEAN | 979c6aadc7934d898f5b053082fb69933ec801bf85a326cea1973ac7f0bfce6c | Typed views/topology/status API; explicit counts/strides and move-only component. |
| native/src/kernels/attn/compat/component.cpp | CLEAN | 4428debb539f98c1db7ce698b4786f39022630ca506d47fea7dabdf682f1f00d | Host plan validates spans, aliases, device and immutable stream binding. |
| native/src/kernels/attn/compat/component.h | CLEAN | 138391f6ca159130679480b1d056bc65d3f52bd4cf9744aa501184ac87901267 | Bounded component scratch and launch data; no family dimensions. |
| native/src/kernels/attn/compat/kernel.cuh | CLEAN | ec0170f7278a403bf43011ee0e9f77aa668a0a5b033b0ee765c5a742123655c9 | Small external BSD kernel instantiation and FP32 output contract. |
| native/src/kernels/attn/compat/layout.h | CLEAN | 2accc383afd9f5cff8743d171d05fed737540e6d8bcd2fee2f0eca5ebbe780f3 | Overflow-safe stride/span checks before launch. |
| native/src/kernels/attn/compat/leaf.cu | CLEAN | 3f8960a483f1a7531360a0909a62c44614e31e1eff018c2df6494b08b581fbfd | Separate fast/general hot kernels; FP32 softmax/output; sanitizer/spill proof required. |
| native/src/kernels/attn/compat/numeric.cuh | CLEAN | e358884151158d7c2d500ff3825f5b5bd9871f1865bf73e99e5f8f442c9d4692 | Canonical scale/admission helpers inside device leaf. |
| native/src/kernels/attn/compat/prepare.cu | CLEAN | 62488f998a8e2acbdd84bd6bdd676e6aba4f49ebac56113e7d26d2ed629f4488 | Transform/narrow/restore and error flags stay distinct; empty inputs guarded. |
| native/src/kernels/common/numeric.h | CLEAN | 3fbdcad0c591fc2e77cd45fa88f0c6880eb989d5d02c647db56f6d5cb47ecc79 | Shared closed numeric policy; no model-specific literals. |
| native/src/kernels/common/regions.h | CLEAN | abf7612a3cb8d33d56fc8500ebe7f98b0aac3656930131c285ce70a74b08e002 | One canonical checked alias/alignment primitive for kernel callers. |
| native/src/kernels/linear/compat.h | CLEAN | 5819d6118f59c66f0a867245910928e5d0ae683255ef3556df065255769effa7 | Bounded shape and optional timing event views. |
| native/src/kernels/linear/compat/a16.cu | CLEAN | 1740eddc74e4b0f6d1f495b76ce2de996e87f4d383e5603749321695b8024960 | Prepared immutable snapshot, version/device checks and chunked FP32 outputs. |
| native/src/kernels/linear/compat/a16.h | CLEAN | 6f667873034d8b23c85930d53711297af9cbea1ba4878597aeff287ee7941513 | Typed plan/prepared/binding separation; explicit scratch extents. |
| native/src/kernels/linear/compat/layout.h | CLEAN | 8f89706c3d95beaaac2565540240347a0518afbf80a7d7d4e06ffe3f3c852c87 | Positive shapes, byte-overflow and trace-count checks. |
| native/src/kernels/norm/f32.cu | CLEAN | b6481b266ae5dda1d55941549836dfa41c57619985aef36e850ec64ee439c883 | Writable output/status disjoint from row/range metadata and shift/scale/dual before launch. |
| native/src/kernels/norm/f32.h | CLEAN | 50a85d40b86c02e41c2c88351a6d8ccd313b156b655cd914aae66e31ce81dd71 | Explicit row/modulation topology and numeric status interface. |
| native/src/kernels/norm/norm.cu | CLEAN | 4f30f5287deddb9f78b314a3738efb686b2ae9e9c25019be3f23fc2c95cdfbb2 | Original vectorized AdaLN body retained; only upfront input guard added. |
| native/src/models/common/checkpoint.cpp | CLEAN | b028fea3e96e733370711a043979be7737139623c56555391e1f725d7d385330 | Shared ConvRot/BF16 schema owner for actual DiT and TE callers. |
| native/src/models/common/checkpoint.h | CLEAN | 8185d1ad02f633a3a5c912a8c301c72bf3d7e39bbac65626a48738bc6ab72959 | One narrow checkpoint-format query API. |
| native/src/models/h3/audio_vae.h | CLEAN | 8d5a74bb6266748f552953a7b6b04906852486fa695b793d5f15d67876dfef73 | Adds model-owned decoder schema validation entry. |
| native/src/models/h3/audio_vae_weights.cpp | CLEAN | 48193530e685f53d11fc126ee05de05597a346668d195c12e0f985516e50ae60 | Single decoder visitor shares schema/load order; modern loader traversal retained. |
| native/src/models/h3/checkpoint.cpp | CLEAN | e28d75cd2c558ea3f5c24eabdf82cf93c5e49292805b963f3a20ad3a36f779c5 | H3-only BF16-rounding contract for AdaLN bias. |
| native/src/models/h3/checkpoint.h | CLEAN | ff096e7b8237dd5c042b4fc823677e3681d52beadb5f2e82110222d1c83daef4 | Family-owned bias conversion declaration. |
| native/src/models/h3/codecs.cpp | CLEAN | ceb3b1ea8e1849660ca79cff8c990873dc706111057fd0b7084470f7a142d181 | Tokenizer search extracted; FP16 label exhaustive. |
| native/src/models/h3/dense.cpp | CLEAN | bbf7a86750f8fc7b2e569565551f3019573a483d658c64ad50f0e371629ab7d4 | Shared workspace leases, immutable graph bindings and sticky status. |
| native/src/models/h3/dense.h | CLEAN | 27254c9f4b2a6d44e5218d9aefbfa03bb0929707ac03e590c29045de6d64c7d8 | Explicit source/version/generation and move-only block ownership. |
| native/src/models/h3/dit_sampler.cpp | CLEAN | 27690dd94ae35c067c5920c4230400e66134d4c4af6065a40375ba8a91cf7f02 | Local Slots class removed in favor of canonical core owner. |
| native/src/models/h3/kernels/dit_embed.cu | CLEAN | 32c2094f772eac02230d049ff19d38828637057b42a14c2faf090bccf23e49b3 | FP32 overloads/rounded legacy defaults; modern codegen needs hardware proof. |
| native/src/models/h3/kernels/dit_embed.h | CLEAN | 38e56c14ed257dd8e540160c2faf847cb8e172802406827f9dd3603b525fc15c | Legacy default rounding retained; FP32 overloads explicit. |
| native/src/models/h3/kernels/video_vae_kernels.h | CLEAN | 653f6995a5c889ddcd78b6d9c5ee5a3065fa4bdbbefe308431ef679b4bcb6bb1 | Explicit native FP16 decoder operation interfaces. |
| native/src/models/h3/kernels/video_vae_patch.cu | CLEAN | 561d09873f1822ab6aecb2ab710f3ef6485b64643be53cce058d841234dd8b73 | FP16 path plus alias/bounds checks; modern quantized instantiation retained. |
| native/src/models/h3/options.cpp | CLEAN | 725efb21b6bf440889a9d7b609593da831780710c9f953f5cf687c1f350994c3 | Existing schedule creation reused; explicit FP16 decoder option retained. |
| native/src/models/h3/options.h | CLEAN | beee77422da895e0b3c8767a24fd98c19cd5826fb714cfc233ef02b3e736d025 | Tracks explicit decoder precision so requests cannot be silently changed. |
| native/src/models/h3/options_precision.cpp | CLEAN | 00cdc270081cf37d0e9e2a5056b242b782b14975a4599df35413d20a53e7dac4 | Modern precision discovery moved intact into independent owner. |
| native/src/models/h3/pipeline.cpp | CLEAN | ca9e2a1542c64c4767d307ba019b88ed5fd0e0de1a1cec244d17b9655d6a4584 | Shared schedule owner; unsupported new precision rejected before modern load. |
| native/src/models/h3/pipeline_dense.cpp | CLEAN | 9bbd1260cd926690ab0e08b38915b7d805564c80c00e14679060ed744773218a | Sequential native T2VA adapter; fail-fast unsupported options/geometry; pending full gates. |
| native/src/models/h3/prompt_encode.cpp | CLEAN | 2d75ea87424261bfa8098d433fdf658fa3f434f45a9b8be205df13f99645d8ff | Encoder-dependent format overloads separated without duplicate implementation. |
| native/src/models/h3/prompt_format.cpp | CLEAN | a3aab190f63cf9b29d46af2943d9fdd4eaa9da4e7ebeed8a1d85ee4ba5c03e12 | Tokenizer-only formatting remains in the common source closure. |
| native/src/models/h3/stages.h | CLEAN | 27e5676c75434482d4c9b88abd74a2d758b2b17e3a4132ccc267c6e67bc3daae | Declares shared tokenizer discovery at current owner boundary. |
| native/src/models/h3/tokenizer_path.cpp | CLEAN | 4fac2006cd26f81861753e29f42b253428a5faa35a37fb8897044ef083df22d6 | Existing ordered search and UTF8 asset path conversion retained. |
| native/src/models/h3/trajectory.cpp | CLEAN | cd309cc388683d3c62492ca548528ac3a0fae2895c8cfd07a27e0f857b1df469 | Typed input extents, residency/stream validation and RAII run lifetime. |
| native/src/models/h3/trajectory.h | CLEAN | 7810f038387a35061a963338e454f7f6193d3c174008399a0da04379128fbd4c | Model-owned trajectory options/results; diagnostic overload distinguished. |
| native/src/models/h3/video_vae.cpp | CLEAN | fe153afe8fda272d8967fda748688eecab24626f97f0303c67f65b3a5567a81e | Modern tiling/L2/default overlap retained through extracted plan. |
| native/src/models/h3/video_vae.h | CLEAN | f623f927f0205b344281a254b6c6aa9c721e64030ff9c8fda423d0c1fa1eda85 | Internal additive FP16 precision enum; modern decoder rejects it. |
| native/src/models/h3/video_vae_blend.cpp | CLEAN | d936b06e0f07a1388bbbc1632d730a2f2a4eef7427d90a3c8659cfc5250de5ac | One canonical spatial blend implementation for both decoders. |
| native/src/models/h3/video_vae_fp16.cpp | CLEAN | 1cb813a2b0b3aeba6d473a0392e5bdf4a3ab40be3650534233aba5b8da72b003 | Bounded full decoder, stage-scoped weights, finite-before-clamp checks. |
| native/src/models/h3/video_vae_fp16.h | CLEAN | c96c2a64587a210607952132e4452aa5206ba8d32b881356ea42c936e2e45708 | Move-disabled state owner and explicit device/budget API. |
| native/src/models/h3/video_vae_plan.h | CLEAN | 71f77e51f6e389928c6de41376c899da1b47e6db61fec6a3d13e3664b1cfb73a | Pure tiling/frame plan reused; native shape cap separate from modern policy. |
| native/src/models/qwen3vl/f32.cpp | CLEAN | 853a79381affe51e93e670c6277f3647c3523eafb190553da06a47be49b3e50f | LM-only loader and bounded TE; release/reload, stream and vocabulary guards. |
| native/src/models/qwen3vl/f32.h | CLEAN | a3820b02e66217c08a0f0a993ba9c49dafbba597d2e0e739c5e1fe1000b0b000 | Private implementation resource ownership; no new virtual hot-path API. |
| native/src/models/qwen3vl/qwen3vl.h | CLEAN | 79a8f74acad425183424ea9fd4abfcede379fde83e12fc439142fbe9d649cf4d | Shared configuration/prefix declaration extracted for second caller. |
| native/src/models/qwen3vl/qwen3vl_config.cpp | CLEAN | daa168280d81d2f51aa474a46cf925982b77b9eaab4c6bcf874639865cb30345 | Checkpoint-driven current configuration body extracted intact. |
| native/src/models/qwen3vl/qwen3vl_weights.cpp | CLEAN | 4a83017a8f615577ab81c8689ff7f79912f428f50dff389c8a41ba053d34453d | Duplicate configuration owner deleted; existing weight loader remains. |
| native/src/nn/bounds.cpp | CLEAN | 48e990183f24ddd2b84033647fe4a6d63de6dc316feb84b5dbaefa36e76cc934 | Existing bounds error functions isolated from modern numeric implementation. |
| native/src/nn/f32/linear.cpp | CLEAN | 2c4815c7f315c8cabf1684fac02eca10c3b33d87efdf9ace6563802c9fec9066 | One production forward for input types; measured scratch and status accumulation. |
| native/src/nn/f32/linear.h | CLEAN | c66a553a55748b5436cc813f21176663667345452c9a13c22a451b75cfb87235 | Explicit execution binding/status with plain weight/shape state. |
| native/src/nn/f32/mlp.cpp | CLEAN | dcb0e60894f4f589aa113a2d58ee82c43c44cd3b904a9d61b15e88cb5c0978b7 | Chunked AdaNorm/MLP/gate forward with scoped scratch lifetime. |
| native/src/nn/f32/mlp.h | CLEAN | 04a3389173b1fd40366042730745eb584ac430a44dbfb53a6fe82ba4ea17d633 | Plain two-projection MLP definition, no speculative hierarchy. |
| native/src/nn/f32/norm.cpp | CLEAN | 95179a99c794d15dc6f087586c7e211d5e36a4ca867cf0544f0df7ed98b99b6c | Typed shape validation and canonical norm/gate kernel calls. |
| native/src/nn/f32/norm.h | CLEAN | 0a06d5600419851e330a999ca6334a762b38dce567c4ba4dae0ca68a2bb474c2 | Plain typed modulation/row map boundary. |
| native/src/nn/norm.cpp | CLEAN | 608edc4b6e7fc5d76c5970f1f2ed97b28ba61b2766824d23a3a2f20189420010 | Duplicated layer methods removed; unrelated primitive bodies retained. |
| native/src/nn/norm_layer.cpp | CLEAN | af80b3a2b81f04f0b5ec62324099ba9546c22373d0a2fea5433bc0b142bb2006 | Same canonical norm layer implementations compiled by both closures. |
| native/src/plan/make.cpp | CLEAN | 50bf2cbc8abe8afcabcb1507e323959110e01791d212c8ae2ce990b6d374d0a4 | Option parsing removed from CUDA/model plan construction owner. |
| native/src/plan/options.cpp | CLEAN | 4e3b1241b764b5cfe445f6899d2ed71e16b53ec1d4028fe3108221f9377ece6f | Latest upstream parser including cuda-graph and swiglu-quant retained. |
| native/tests/cpu/core_arena.cpp | CLEAN | 7c531f5af912eceeac9c1f1c0f3ccadeaae1d379bba8baf0318edcc5c1b69049 | Real Slots fault/overflow test; allocation failure leaves zero state. |
| native/tests/cpu/engine_options.cpp | CLEAN | 905bea9b75852e80432fc044d1c10645f9956e48d0c1c9fec9d9f120e7b91874 | Explicit FP16 parsing and modern pre-load rejection regression. |
| native/tests/cpu/gpu_pick.cpp | CLEAN | b7fcfe30084522a5b816f52baba24b50a6184adc7fc9e24a8a5c0afc5a33b43f | Synthetic build facts separate policy tests from actual binary ISA coverage. |
| native/tests/fixtures/volta_t2va.txt | CLEAN | c199f6442aec8387cd62021c5f047a191a933d00e3eb61637c7417a781aef1b5 | 424-byte verbatim existing CC0 boat; SHA256 checked against prior PROMPT; no media/reference. |
| native/tests/volta/a16.cpp | CLEAN | be2c89c2eeddf4fc2d8ac235db3c1d119feb8a4f6db8ce3934f1aecdf090c7f1 | Real GEMM FP64 oracle, dynamic range, graph/status and recovery cases. |
| native/tests/volta/component.cpp | CLEAN | 2af3e29195376314547aedf5b6b59737188d80065040b8e02d0196498e9b079e | Real attention format/topology/graph/masked/precision cases and traces. |
| native/tests/volta/component_oracle.h | CLEAN | 5759f029d14ba5f5a9f085106ee4b8e139d66320808e289cbe091ccc11a93e26 | FP64 transform/softmax oracle is test-only and per-row/head bounded. |
| native/tests/volta/contract.cpp | CLEAN | 818701e4317a7427abfe361cd23a87da6d5d3a4c63bcb90245c33fbbe6eaf5bf | Adds real prelaunch regressions for output/metadata and status/input alias classes. |
| native/tests/volta/integration.cpp | CLEAN | 26a70bf07e25edea240034723e21153ecba2b7f324b0b5a0efe61c49fd374be6 | Real DiT block/Ring sequence, sticky status, graph and exception recovery. |
| native/tests/volta/integration_oracle.h | CLEAN | 1fbf54a2b818b09da4ff04b951ba77450d8c56d5472b534c7875f8249e7468b1 | Independent test-only full-row/column/key reference. |
| native/tests/volta/pipeline.cpp | CLEAN | b8d01db4fd0e89f10e02bb5a67d370cbafc4efc8358f62420056a6d92b126d27 | Real C ABI, progress, full repeat/cancel/retry and early shape errors. |
| native/tests/volta/text.cpp | CLEAN | 164c60e899bfe8c1cf8511f38e3adcf0bb8dc5b2daf676d7382bf05c1830edde | Two-layer real production TE versus independent FP64 all-output oracle. |
| native/tests/volta/trajectory.cpp | CLEAN | ba520b3b06dcc9cf45a3d2d4fba20235c733f05bff0ec1d835f45fad132f9e5e | Full-width projection/head oracle, scheduler and sticky finite flags. |
| native/tests/volta/trajectory_api.cpp | CLEAN | 0da6c62c8ff833b9009eabdfd6b05df3fc793280ea5292fa5860df5ccb4769fe | Full production trajectory graph/stream/cancel/retry and release checks. |
| native/tests/volta/trajectory_repeat.cpp | CLEAN | 5c02f3fe8a125c97190f85535782a9976a063d7b0f7045c1d86b0848e82da1e6 | Complete repeated graph/stream latent equality and allocation-release assertions. |
| native/tests/volta/video_ops.cpp | CLEAN | e6057dd11eba7657688c2d3ffe2b134df0cbc4fb355bdb0e536a67013db65652 | Real FP16 decoder operations vs FP64 plus bounds/alias rejection. |
| native/tests/volta/video_plan.cpp | CLEAN | 319711c624163c49a1107c57c09df94b6cbbcd6c920fdc3ab1cf0631bcf7705b | Real schema/temporal/tiling plan; native limits do not change modern still plan. |
| scripts/racecheck.sh | CLEAN | ef6f1697923ba93ccfb609442532acede38858e6faee0346a48531fbdaa4c16e | Fixed mandatory six-test Volta suite; missing binaries now fail. |
| scripts/test_racecheck.py | CLEAN | 20f7c7d99fdca2e007ad26283b0eaf0c91e59909a40a5c165b32a389826a097d | Actual shell gate test fails every incomplete Volta suite; executed successfully. |


## Submission-history addendum — `189712f`

**Final source and packaging verdict remains APPROVE; merge readiness remains conditional on the explicitly open verification gates.** No new concrete blocker was found. This docs-only addendum supersedes the submission identity above and accounts for **106/106 files**.

The submitter combined their unpublished implementation/fix commits into three logical commits before push. The auditor inspected the resulting history and independently ran:

```bash
git diff --exit-code f0a96dd 189712f14fedaab8d420d2f9d85641d167103660 -- native scripts
git diff --check 33e2ec1 189712f14fedaab8d420d2f9d85641d167103660
```

Both exited zero. The runtime, tests and scripts are byte-identical to the measured frozen source; the commit rewrite does not require attributing measurements to changed implementation bytes. It does require naming the final submitted commit alongside the measured predecessor.

| Identity | Final value |
|---|---|
| Base | `33e2ec1f4055d247b93fad6ae9064147fcc39a1e` |
| Submitted candidate | `189712f14fedaab8d420d2f9d85641d167103660` |
| Whole tree | `fd8127a7dd234334ba2fab2b9276867161a5f9c2` |
| Native subtree, equal to `f0a96dd:native` | `075b999836713d8a9791f65ca26cf9eeb9c4e439` |
| Scripts subtree, equal to `f0a96dd:scripts` | `67546486ec70fecd77f74fc0867405a6529e2058` |
| Binary diff SHA256 against base | `697900e90d37ca91e132ee057bf69e984cfe85d4ba324a8400b239e7f9572ed2` |
| Final diff size | **106 files, +8943/-816, net +8127** |

Logical commits:

1. `f98ca4b`: shared bounded owners/extractions.
2. `4d54a81`: Native SM70 Dense T2VA and regression gates, including the audited corrections.
3. `189712f`: user docs, notices and verbatim fixture.

### Docs delta coverage

The entire content difference since `f0a96dd` is two documentation files with **15 additions and no deletions**. No production, test, script, dependency version or fixture byte changed.

| File | Verdict | Final SHA256 | Review |
|---|---|---|---|
| README.md | CLEAN | `70d80f1367728e071c279521ba0e4f545cc0250b4d682aa3fe6837a006587b40` | Adds a discoverable relative link to the separate SM70 requirements/support document, without altering modern build instructions. |
| docs/SM70.md | CLEAN | `87b281425bf5918c503427b598c3bd47dccc8e82a9642351b2a60d1a2975cb61` | Adds explicit manual sparse-checkout acquisition at the same fixed 1Cat/CUTLASS revisions. Cone-mode sparse checkout retains the root license file and the required selected subtrees. Existing clean roots remain usable. These are instructions only; no acquisition/download was executed by this auditor. |

Coverage accounting: the previous **105/105** table covers all existing paths; its `docs/SM70.md` hash is replaced by the row above, and README.md is the one newly added path. Thus the union is **106/106** with every final content identity accounted for. The previous source findings, dependency-license inspection, exact fixture-byte verification and static checks carry over through the proven native/scripts equality. Hardware and quality gate results must still be taken from completed primary-agent evidence, not inferred from this history cleanup.


## Late upstream advance — compatibility addendum

This is a bounded read-only compatibility assessment, **not a rebase, a merge, or a new build/runtime validation**. The task-start fixed base remains `33e2ec1f4055d247b93fad6ae9064147fcc39a1e`; the submitted candidate remains `189712f14fedaab8d420d2f9d85641d167103660`. Its measured native/scripts bytes and the fixed-base source approval above remain unchanged. **Latest upstream is not validated, and the candidate is not fully merge-ready.**

Latest observed upstream is `d8f1785f81b0cfaa34056107552168c5566c66bc`, tree `632757c64515f9c97e5f1ff094f9f022875a6c6e`. Two commits follow the fixed base, but only the second contributes net source changes:

| Commit | Actual delta from the fixed base |
|---|---|
| `b96b9b5fb209040c171694e03d65118b8a8bf193` — preset/LoRA replay fix | **0 files**: its tree and `33e2ec1`'s tree are exactly equal, both `7e261f766ced2804cae32adf6da1f1afc8041f88`. The auto-preset boundary events, universal same-file LoRA deduplication and active-preset metadata described by its commit message already exist in the fixed base and candidate. |
| `d8f1785f81b0cfaa34056107552168c5566c66bc` — latent upscaler/SelfLift | Net **39 files, +3663/-241**: adds the latent-upscaler model/staged render path, latent-only/stop/resume controls, audio-latent output API, related CMake/kernel/CLI/tests. |

CONTRIBUTING, AGENTS, CODING_STYLE, PERF_ENGINEERING and the PR template have no delta across this advance. The commit message alone was not treated as proof that another preset fix had to be ported.

### Exact merge probe and limits

The auditor ran:

```bash
git merge-tree --write-tree --name-only 189712f14fedaab8d420d2f9d85641d167103660 d8f1785f81b0cfaa34056107552168c5566c66bc
```

It returned **exit 1** and exactly these textual conflicts:

1. `native/src/models/h3/options.h`.
2. `native/src/models/h3/pipeline.cpp`.

The candidate working tree and branch refs were not changed. All other reported auto-merges are only a textual result, not evidence that the combined code builds or behaves correctly. In particular, option parsing, CLI latent-output behavior and the additive C API require semantic integration even where Git reports no conflict.

### Minimum future compatibility work

These are follow-up requirements, **not extra PR1 features being implemented now**:

1. Prepare a separate updated candidate from the newly chosen upstream base; preserve the saved implementation branches and this measured submission point. Resolve the two conflicts by retaining both upstream's latent-upscaler declarations/modern guard and PR1's explicit FP16 precision/schedule extraction. Keep current modern behavior and its new CMake/tests intact; do not add the modern upscaler kernels to the SM70 source closure.
2. Extend the existing single SM70 admission boundary to reject an **active `latent-upscaler`**, **`stop-after-step > 0`**, **`resume-step > 0`** and **`decode=off`** before expensive loading/encoding. Defaults/inactive values remain allowed. Reject a nonzero packed-request `stop_after_step` where that field can reach the adapter. Upstream's new parser must not make the restricted backend silently ignore these requests. Add production-path regressions proving rejection and unchanged T2VA output; do not implement SelfLift/upscaling/resume as part of this compatibility fix.
3. Preserve the existing auto-preset replay boundary events, LoRA same-file resolution/deduplication and active-preset reporting. They are already present at the fixed base, so no separate cherry-pick of the tree-equivalent `b96b9b5` is required.
4. Preserve the new additive `h3_get_audio_latent` API when updating the generic engine/C API. The public **ABI version remains 5**, and function declarations increase **20 → 21**. The new `RenderResult` audio-latent fields and ownership/normalization/reset semantics must be respected. Rebuild both libraries, compare actual exports against the new upstream baseline (expected **21** `h3_*` API exports), and update the C consumer/API tests. Do not reuse the old “20 exports preserved” result as proof against the newer API.
5. Build/test the actual combined revision: independent updated-upstream and updated-candidate modern/SM70 builds, CPU/L0 and affected new upstream tests, strict lint/spill/sanitizer gates, C ABI/install/UTF8 checks, and supported canonical/lifecycle/memory/quality gates with exact new base/head IDs. The new generic GN/3D-conv, geometry/pack and CLI changes require this rebuild even though restricted SM70 rejects the new feature. Repeat changed supported-workload proof and keep unavailable mandatory modern/Windows/official-asset checks open.

No latest-upstream build, render, benchmark, export measurement or conflict resolution was performed in this addendum. Existing candidate results remain valid only for their recorded fixed-base source; they do not close the integration work above. `upstream-advance.json` stores the bounded identities and probe result.


## Final test-only follow-up — `55bb9b5`

**Fixed-base production source/packaging approval remains APPROVE.** The initcheck finding required a real test correction; no sanitizer success is inferred from source inspection. The parent is rerunning the affected Release/ASAN/component/memory/race/initcheck gates. Their actual completed evidence, including any remaining failures, must determine gate status.

The final candidate is `55bb9b517f91b6d39e60cd311c5cfe9d2f624ef3`, whole tree `1af75253dc973e5b1a7e26bd0d34dd98d6e286fa`, native tree `513a54df9d3ddd07759185994ccbe92657ebdb6f`. The binary diff against `33e2ec1f4055d247b93fad6ae9064147fcc39a1e` has SHA256 `3040e723784b8fc26f4fb58927d44e8920c4863526a7b0073dae1ba88d38e3d7`. Its size remains **106 files, +8943/-816, net +8127**. This fourth commit changes exactly one test line relative to `189712f`; it does not rewrite the preceding three logical commits.

| Delta file | Verdict | Final SHA256 | Review |
|---|---|---|---|
| native/tests/volta/component.cpp | CLEAN after correction; GPU revalidation pending | `899b701e0da6ce457cf3a7cb04395941b42cfe1d90fa90d4fb372cb6208e4c16` | Line 81 allocates exactly the output span declared at line 182; removes the fixture-only two-thirds padding previously copied to the host. |

### Padding proof and all-caller review

The auditor reviewed `Fixture`, its `upload()`, `Device::download()`, `component_oracle.h::layout()`, and **every output use in component.cpp**, including normal/negative/numeric-policy cases, graph poison/replay, BF16/FP16 outputs and the alias-rejection case.

For positive Q, both admitted output layouts have batch stride `Q*H*Dv`. Kind 0 has row/head strides `H*Dv, Dv`; kind 1 has `Dv, Q*Dv`. Both have maximum valid index `B*Q*H*Dv-1`; input-only padded kinds 2/3 are mapped to output kind 0. Output upload only binds the base pointer and adds no offset. The negative test's sole replacement output aliases the input and is required to be rejected before launch; it does not consume the removed allocation. Empty-query downloads use count zero. The minimum Arena allocation does not increase the logical download count.

Previously, `Device::download()` copied all `3*B*Q*H*Dv` allocated elements, while kernels were only asked to write the first logical third. The parent's reported initcheck offset **17408 of 52224 bytes** is exactly that logical boundary. This source inspection supports the test-padding diagnosis; it is not a replacement for examining the rerun's device diagnostics.

The correction adds **no initialization of first-run output**. Therefore initcheck can still expose any unwritten logical output. Existing graph poison/comparisons now operate on the declared logical extent. The real sanitizer run is the general regression gate; a second test that merely asserts the allocation expression would not add meaningful coverage.

### Exact retained production identity and coverage

The auditor independently ran:

```bash
git diff --exit-code f0a96dd0db002b396234f011c3c82c7bb6d3484a 55bb9b517f91b6d39e60cd311c5cfe9d2f624ef3 -- native/src native/apps native/cmake native/include native/CMakeLists.txt native/tests/cpu scripts
git diff --check 33e2ec1f4055d247b93fad6ae9064147fcc39a1e 55bb9b517f91b6d39e60cd311c5cfe9d2f624ef3
```

Both exited zero. Thus **production/CMake/public headers, modern CPU tests and scripts retain exact measured-source bytes**; the complete native subtree no longer equals the old measured tree because this one test changed. Hardware evidence for the prior test binary must not be represented as a run of the corrected test. The existing 106/106 coverage remains complete by replacing only the component.cpp hash/verdict with the row above; no new path or LOC category was introduced.

The auditor also repeated the read-only merge-tree probe using final `55bb9b5` against latest observed `d8f1785`: exit 1, exactly `native/src/models/h3/options.h` and `native/src/models/h3/pipeline.cpp` conflict. The preceding compatibility requirements are unchanged. `b96b9b5` remains exactly tree-equal to the fixed base; **only d8 contributes new net source**. No latest-upstream integration/build/runtime validation was performed. **Final fixed-base source approval does not mean latest-upstream compatibility or full merge readiness.**
