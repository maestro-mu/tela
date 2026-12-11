# House Maintainability and Test-Rigor Audit — PR1 preparation

Date: 2026-12-11 JST. Read-only review of the candidate worktree while its owner resolves upstream integration. This is a provisional audit, not a claim that the final pushed tree has passed all gates.

Fixed base: `33e2ec1f4055d247b93fad6ae9064147fcc39a1e`.
Reviewed native/racecheck diff SHA256 at report creation: `7fb5cf3797e0b482511189b838cdc905e5b0d0b29d69a7ee9e1c8b865206f208`.

Read first: candidate `docs/CODING_STYLE.md`, `AGENTS.md`, `docs/HOUSE/AUDITOR_CODE_MAINTAINABILITY.md`; test-rigor requirements were also read from the preserved preparation tree. The candidate's latest upstream engine callers, options replay, C ABI, DiT trajectory, shared workspace/graph ownership, text encoder, FP16 decoder, uploader/ring teardown and associated tests were traced. Complete changed-file/numstat inventory was inspected. No upstream actions, model downloads, edits to candidate code, or changes to preserved branches were performed.

## Verdict

**BLOCK pending the findings below and fresh verification.** The narrow Native T2VA implementation has coherent local ownership and an appropriate fail-closed feature boundary, but new numeric wrappers lack required malformed-binding checks and some unsupported settings/shapes are not rejected early. Hardware and sanitizer evidence must refer to the final candidate, not the preserved feature branch.

## Findings requiring resolution

1. **New F32 primitive entry points accept invalid aliases and alignment.** `native/src/kernels/norm/f32.cu:47–85` validates nonnull/basic dimensions but not alignment, address overflow, aliased outputs/status, or `begin + rows` overflow. `swiglu(dual, dual + 1, ...)` is accepted despite overlapping `__restrict__` operands; `accumulate(nullptr, source, stream)` launches an invalid write. This is a static, directly traced boundary violation, not a claim that a production render produced corruption. CODING_STYLE §4/§6 requires host rejection before launch. Reuse canonical `compat::Region`, `aligned`, and `disjoint` checks. Keep device ownership at the established nn/component binding boundary to avoid adding CUDA attribute queries to every hot primitive. Add real production tests covering null/misaligned/overlapping/status aliases and overflowing row offsets for every new norm wrapper. Prove test sensitivity by removing guards once.
2. **Decoder-specific shape bounds are checked after text/DiT work.** `native/src/models/h3/pipeline_dense.cpp:166–169` admits raw shapes using sequence limits, whereas `video_vae_fp16.cpp:307` first calls `check_fp16_decode_shape` at decode time. For example, five frames at 16384×16384 has two latent time slices and roughly 524k video sequence rows, under the pipeline's one-million-row bound, but 1024×1024 latent area exceeds the decoder's indexing limit. Reject this class before ENCODE_START with `check_fp16_decode_shape(geometry.video_t, geometry.height/16, geometry.width/16)`. Extend the real request/API test to assert oversized input fails without encode progress, output publication, or changing engine usability. This is fail-fast validation, not new supported functionality.
3. **Native accepts tuning choices it never executes.** `pipeline_dense.cpp:27–45` does not reject `qkv-chunk=64` or `swiglu-quant=off`; the generic parser stores them, but native pipeline/trajectory never reads `attention.qkv_chunk` or `attention.swiglu_quant`. CODING_STYLE §1/§6 and the task's no-silent-explicit-changes requirement call for rejecting unsupported explicit choices rather than implementing additional optimization modes. Add h3_set rejection cases, plus successful supported retry. The default auto qkv policy should be distinguished from an explicit requested chunk size.

The owner was notified of all three findings during review and indicated that fixes/tests were being prepared. They are not marked resolved here until the final diff and results are reviewed.

## Ownership and integration observations

- `DensePipeline::configure` builds options, encoder, tokenizer and GPU name locally before its move-only state commit. No live pipeline weight mutation followed by manual rollback was introduced. Engine `set` retains upstream family/device transition behavior.
- DiT graphs belong to immutable per-Block instances; shape, addresses, policy, stream, device, source/version/generation cannot be rebound without rebuilding the object. A graph key containing only version is safe in this particular local lifetime, unlike a shared cross-plan graph cache. The shared workspace is validated for device, stream, policy and capacity; destruction drains before graph/scratch release.
- Text encoder/decoder own device IDs and restore the original device for teardown. Local trajectory objects, engine cancellation checks and stream guards prevent exposing a result after cancelled queued work. The normal API has exception containment in `engine/c_api.cpp`.
- Modern extraction deltas preserve Qwen config, normalization forward bodies, tile overlap32 and explicit live L2 input. New FP16 decode uses its own overlap64 choice. No modern precision behavior change was identified in these extracts by source comparison; this is not hardware non-regression proof.
- Newer upstream `upscaler` is resolved/validated by shared `engine::set` before pipeline configure; an unregistered upscaler fails explicitly. The common `cuda-graph` option is replayed by `options.cpp:397–398` into the typed attention setting. Auto-preset begin/end events are preserved, and later caller overrides take precedence. `cuda-graph=auto` choosing eager execution is policy, not an ignored explicit-on request.
- `gpu-limit` is enforced by the shared engine DutyScope and native calls to `gpu::pace`; it is not silently dropped. RAM budget affects `os::host_mem_info` through the shared engine RamBudgetGuard. Hard cap behavior still needs an actual final-candidate profile; bounded dimensions alone do not establish that host result-vector allocations respect available memory.
- Shared process RAM-budget state and same-handle serialization are existing engine contracts; no new locking model was inferred or imposed on the candidate. Concurrent independent-engine/device tests remain useful, especially because a single V100 cannot prove cross-device isolation.

## Maintainability matrix

| Dimension | Result | Evidence / closure |
|---|---|---|
| Single source of truth | Partial | Existing owners reused; remove ignored native tuning controls as above |
| Atomic state and RAII | Source review pass | Staged configure, immutable block plans, local graph/workspace ownership, drain guards |
| Fail-fast and bounds | Block | F32 aliases/alignment/row overflow and decoder preflight findings |
| CUDA/concurrency discipline | Partial | Device/stream bindings traced; final sanitizer and concurrent engine proof pending |
| Debuggability | Partial | Native backend/precision telemetry exists; late unsupported shape should be early error |
| Durable tests | Partial | Real production tests and small FP64 oracles exist; malformed norm bindings and pre-TE oversized geometry need coverage |

## Test-rigor requirements before merge

- Fresh candidate CPU CTest with zero skips; native L0 suite and strict SM70 spill report from a clean build. Preserve unsupported modern-device errors.
- Run the new malformed-boundary and early-rejection tests under Release and ASan/UBSan, and retain mutation evidence for guards. Existing native tests cover tiny text FP64 oracle, norm/rotary/A16 integration, graph eager parity, sticky numeric status, Ring FIFO cancellation/reuse, queued and final-X0 cancellation, failed set retaining outputs, warm RGB/PCM/latent equality and free-VRAM restoration. These local tests do not replace official full-model goldens.
- memcheck plus racecheck/synccheck on changed multi-warp kernels; ASan/UBSan/LSan and five TSan loops on CPU concurrency tests. A known baseline failure remains a failure and must be compared on the same base/toolchain/environment.
- Actual full-candidate toy-boat re-render and repeat/cancel/retry profile, including bounded RAM, warm write count, zero VRAM leak and no orphan process. Retain exact command, base/head, hashes, cache state and measurement boundaries.
- Official full-model CFG1/CFG2 graph bit-exact and golden comparisons, dual sm86/sm89 same-seed canonical before/after videos, frame strips/detail crops, Windows build/ABI/UTF8 and CPU suites remain mandatory merge gates. A limited CFG1 SM70 scope cannot convert missing official canonical modes into passing measurements.

## Commands executed by this auditor

`python3 scripts/perf_lint.py --strict` returned 0 with zero violations. `python3 scripts/style_scan.py . --include-tests --strict` returned 0; its duplicate pre-scan also listed baseline/alternative-source similarities. This is a linter exit result, not a statement that every listed duplicate is invalid or that a full structural audit is complete. No GPU run was started by this auditor, to avoid competing with the owner's locked V100 verification.

## Re-audit at e43760affe086d09b459be90353892869b6399d3

The early decoder-shape check and C API tests now cover both 8192-square and 16384-square five-frame requests before encode events. `qkv-chunk>0` and disabled SwiGLU quantization are now rejected by the typed native options boundary, with h3_set regression cases. Those two original findings are resolved in source; execution and mutation results remain the owner's verification evidence.

The canonical buffer-region helper was moved to `kernels/common/regions.h` and reused by A16, model/video and the new F32 wrappers, which is the correct owner. It preserves read/read overlap and avoids new CUDA pointer-attribute calls on the hot primitives. Count/address/alignment checks and explicit CPU malformed-call tests are present. Three residual write/read alias holes remain in `kernels/norm/f32.cu`, so the source verdict remains **BLOCK** for the F32 boundary finding:

- Lines 81/96 skip status-vs-input checks when the input pointer equals status. That exemption also applies to an actual shift/scale/y read exactly bound to status. Check values↔status once; iterate only actual reads, checking both values↔read and status↔read unconditionally.
- Rows metadata (`map.ranges` and `map.row_mod`) is validated against status only, allowing it to overlap the writable x/h range. Include metadata in the actual read regions.
- SwiGLU checks output↔dual and output↔status, but not status↔dual. Add the missing disjoint relation.

Add corresponding malformed-call cases in `volta_contract`, using exact-pointer status/read alias, writable output/row-map alias and status/dual alias. Existing healthy production bindings place these arrays in separate Ctx/fixed/map allocations, so these guards should introduce no legitimate false positives. No expensive GPU lookup is needed.

The newly added racecheck completeness test verifies the shell harness fails if any required native GPU binary is absent; it does not claim mock shell binaries exercise CUDA. The real GPU sanitizer evidence must still come from the final candidate build. No tests were rerun during this source re-audit.

## Final source re-audit — cb8b2cb3a24b5044616913c7eb3c4f0d8171b393

Reviewed the full fix and its six added CPU cases at source fix `cb8b2cb3a24b5044616913c7eb3c4f0d8171b393`, with final documentation HEAD `f0a96dd` at inspection time. Working tree was clean and `git diff --check 33e2ec1..HEAD` returned 0.

**Final source verdict: PASS for the three maintainability findings raised by this audit.** This supersedes their earlier provisional BLOCK status. It is not an overall merge approval: mandatory hardware/canonical/Windows and any unclosed sanitizer/cap gates retain their independently recorded status.

- Status is excluded from the actual-read lists, and each real shift/scale/y input is unconditionally compared against both writable values and status. Exact-pointer input/status aliases can no longer bypass checks.
- Modulation metadata is compared against both status and the writable output span. Both direct row maps and range maps are guarded.
- SwiGLU's dual input is explicitly disjoint from status as well as output.
- Six CPU calls cover output/direct-map alias for modulate and gate, output/range-map alias, exact status/shift and status/scale alias, and status/dual alias. Each calls the production wrapper and requires a host-boundary error; no CUDA model or copied implementation is used. Existing null, misalignment, overflow, output/input overlap and duplicate status cases remain.
- The new checks preserve legitimate read/read overlaps. Traced production call sites use separate Ctx/fixed/map allocations for every writable/read relation now prohibited, so no valid caller false positive was identified. The guards add arithmetic span checks only; they do not add CUDA device-pointer lookups inside hot wrappers. Device ownership remains at the typed Block/nn/component bindings.
- The previously resolved raw decoder preflight and native tuning-rejection tests remain present. No further source changes are requested by this audit.

Re-executed `python3 scripts/perf_lint.py --strict` and `python3 scripts/style_scan.py . --include-tests --strict` on the final source tree: both returned 0; perf lint reports zero violations. The style pre-scan's baseline/alternative-source duplicate listings remain informational, as above. The owner reports V100 build-final CTest 8/8 passed; this auditor did not independently execute a GPU suite or inspect that log, so the preparation manifest should provide the measured evidence rather than citing this source audit as the run record. Guard mutation evidence, if not yet run for these latest six cases, must remain Not run until actually collected.

## Final review-history equivalence

Final candidate history was consolidated as `189712f14fedaab8d420d2f9d85641d167103660`. Independently verified `git diff --exit-code f0a96dd0db002b396234f011c3c82c7bb6d3484a 189712f14fedaab8d420d2f9d85641d167103660 -- native scripts` returns 0 and no differences. Final native Git tree `075b999836713d8a9791f65ca26cf9eeb9c4e439` is therefore the same reviewed source. The final source PASS above applies to that tree, while all pending merge verification remains separate.
